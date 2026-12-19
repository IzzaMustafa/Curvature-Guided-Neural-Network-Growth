"""
curvature_growth.py
===================

Curvature-guided NEURON-to-NEURON connection growth for existing (e.g. ImageNet-pretrained) PyTorch models.

What it does
------------
Every `every` epochs (default 25) -- NOT every epoch:

1. Weight curvature:    every single weight of every Conv2d / Linear layer gets its own second derivative
                        (Hessian-diagonal entry, Hutchinson estimator with exact Hessian-vector products).
2. Nearest weight:      all weights of the network are sorted by that scalar. In 1-D the nearest neighbour is
                        adjacent in sorted order, so the closest ELIGIBLE weight of every weight is found
                        exactly (k = 1, nothing farther). Eligible = a weight of a different layer that is not
                        the previous/next layer (execution order gap >= 2).
3. Neuron -> neuron:    a neuron is ONE activation unit (channel, y, x) (Linear: (token, unit)). Weight a
                        (layer A) and its nearest weight b (layer B) create ONE new learnable scalar connection
                        from a single neuron of A (channel of a) to a single neuron of B (channel of b),
                        earlier layer -> later layer. The spatial position is a deterministic hash of the weight
                        pair (same relative position in both feature maps, so no resampling is needed), so the
                        same pair always gives the same connection. No cap on the number of connections.
4. Initialization:      He/Kaiming on the *enlarged* fan-in of the destination neuron
                        (original fan-in + number of new incoming connections).
5. Backprop:            new weights are real nn.Parameters (one flat tensor per source layer and event), live
                        in the autograd graph, and are registered in your optimizer as a new param group (and
                        scheduler if given).

The pretrained model is never modified structurally: connections are injected with forward hooks, so the
original modules, their names and their `state_dict()` are untouched.

How the forward pass is parallelised
------------------------------------
Sparse unit-to-unit edges have no dense block, so tensor cores do not apply; the work is memory-bound and is
laid out so every memory access is coalesced and there are only a few large kernels per layer:
  * Batch is the contiguous axis: a source layer's activation is transposed ONCE to (units, batch); the
    values of all its outgoing edges are then fetched with ONE row gather (each edge reads a contiguous
    batch-long row) and scaled by the edge weights in ONE fused elementwise op (activation dtype, bf16/fp16).
  * the contributions are split per destination layer (views); each destination layer receives them with ONE
    concat + ONE fp32 index_add_ (atomics, fp32 accumulation) and one out-of-place add on its output.
  * ~4 kernels per source layer and ~4 per destination layer, independent of the number of edges or layer
    pairs (the old channel-pair design needed thousands of tiny kernels).
  * Parameters: one flat tensor per (event, source layer) -> the fused/foreach optimizer updates them in a
    few kernels.

Minimal usage
-------------
    model = torchvision.models.resnet50(weights="IMAGENET1K_V2").cuda()
    opt   = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9)
    grow  = CurvatureGrowth(model, criterion=nn.CrossEntropyLoss(), every=25)

    for epoch in range(100):                       # epoch is 0-indexed
        train_one_epoch(model, train_loader, opt)  # your normal loop, nothing special inside
        info = grow.on_epoch_end(epoch, train_loader, opt, scheduler)   # grows after epochs 25, 50, ...

Checkpointing
-------------
    torch.save({"model": model.state_dict(), "growth": grow.state_dict()}, path)
    # restore: build model + CurvatureGrowth(model, ...), then
    #   model.load_state_dict(ck["model"]); grow.load_state_dict(ck["growth"], optimizer=opt, scheduler=sch)
    #   opt.load_state_dict(ck["opt"])      # AFTER grow.load_state_dict (it recreates the param groups)
    (checkpoints written by the earlier channel-based versions are NOT compatible)

Notes / limits (deliberate, documented):
  * Only Conv2d and Linear layers that are executed exactly once per forward pass are considered.
  * Connections join layers of the same kind (conv->conv, linear->linear); Linear layers must share the same
    token/leading shape. The input resolution must not change between growth events / resumes.
  * The last executed layer (classifier) is excluded from growth by default.
  * Call it on the plain model, before wrapping in DDP/DataParallel (they freeze the parameter set).
  * If you call sub-modules of the model directly (not `model(x)`), the injected connections are
    only active for full `model(x)` calls.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from contextlib import contextmanager, nullcontext
from typing import Any, Callable, Dict, Iterable, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["CurvatureGrowth", "hutchinson_hessian_diag", "kmeans"]

_GID_BITS = 31  # global unit ids must stay below 2**31


# --------------------------------------------------------------------------------------
# small utilities
# --------------------------------------------------------------------------------------
def _kind(m: nn.Module) -> str:
    return "conv" if isinstance(m, nn.Conv2d) else "linear"


def _to_device(obj: Any, device: torch.device) -> Any:
    if torch.is_tensor(obj):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_device(o, device) for o in obj)
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    return obj


def _slice_batch(obj: Any, n: int, bs: int) -> Any:
    """Keep the first n samples of every tensor whose leading dim is the batch size bs."""
    if torch.is_tensor(obj):
        return obj[:n] if obj.dim() > 0 and obj.shape[0] == bs else obj
    if isinstance(obj, (list, tuple)):
        return type(obj)(_slice_batch(o, n, bs) for o in obj)
    if isinstance(obj, dict):
        return {k: _slice_batch(v, n, bs) for k, v in obj.items()}
    return obj


def _leading_size(obj: Any) -> Optional[int]:
    if torch.is_tensor(obj):
        return obj.shape[0] if obj.dim() > 0 else None
    if isinstance(obj, (list, tuple)):
        obj = list(obj)
    elif isinstance(obj, dict):
        obj = list(obj.values())
    else:
        return None
    for o in obj:
        r = _leading_size(o)
        if r is not None:
            return r
    return None


@contextmanager
def _math_attention_backend():
    """Fused attention kernels may lack double-backward; the math backend always has it."""
    ctx = nullcontext()
    try:  # torch >= 2.3
        from torch.nn.attention import SDPBackend, sdpa_kernel

        ctx = sdpa_kernel(SDPBackend.MATH)
    except Exception:  # pragma: no cover - older torch
        ctx = nullcontext()
    with ctx:
        yield


@contextmanager
def _double_backward_safe_ops():
    """
    A few ops (e.g. hardsigmoid in MobileNetV3 / EfficientNet-style SE blocks) have no double-backward
    in some PyTorch versions. Swap in an identical-valued composition only while curvature is measured.
    """
    orig = F.hardsigmoid

    def hardsigmoid(input, inplace=False):
        return (input / 6.0 + 0.5).clamp(0.0, 1.0)

    F.hardsigmoid = hardsigmoid
    try:
        yield
    finally:
        F.hardsigmoid = orig


def kmeans(x: torch.Tensor, k: int, iters: int = 100, seed: int = 0) -> torch.Tensor:
    """Deterministic k-means (k-means++ init) on CPU. x: (n, d) float. Returns labels (n,)."""
    x = x.detach().float().cpu()
    n = x.shape[0]
    k = max(1, min(int(k), n))
    g = torch.Generator().manual_seed(seed)
    centers = torch.empty(k, x.shape[1])
    centers[0] = x[torch.randint(n, (1,), generator=g).item()]
    d2 = ((x - centers[0]) ** 2).sum(1)
    for i in range(1, k):
        s = d2.sum()
        idx = (
            torch.randint(n, (1,), generator=g).item()
            if s <= 0
            else torch.multinomial(d2 / s, 1, generator=g).item()
        )
        centers[i] = x[idx]
        d2 = torch.minimum(d2, ((x - centers[i]) ** 2).sum(1))
    labels = torch.full((n,), -1, dtype=torch.long)
    for _ in range(iters):
        dist = torch.cdist(x, centers)
        new = dist.argmin(1)
        if torch.equal(new, labels):
            break
        labels = new
        for c in range(k):
            m = labels == c
            if m.any():
                centers[c] = x[m].mean(0)
            else:  # re-seed an empty cluster on the worst-fit point
                centers[c] = x[dist.min(1).values.argmax()]
    return labels


def hutchinson_hessian_diag(
    loss: torch.Tensor,
    params: List[torch.Tensor],
    n_probes: int,
    generators: Dict[torch.device, torch.Generator],
    accumulate_into: Optional[List[torch.Tensor]] = None,
) -> Optional[List[Optional[torch.Tensor]]]:
    """
    Unbiased estimate of diag(d^2 loss / d params^2):  E_v[ v * (H v) ]  with Rademacher v.
    H v is an exact Hessian-vector product (double backprop).

    If `accumulate_into` (one zero-initialised buffer per param) is given, the estimate is ADDED into
    it in place (memory friendly) and None is returned; otherwise a list with one tensor per param
    is returned (None where the loss does not depend on that param).
    """
    grads = torch.autograd.grad(loss, params, create_graph=True, allow_unused=True)
    used = [i for i, g in enumerate(grads) if g is not None and g.requires_grad]
    if not used:
        return None if accumulate_into is not None else [None] * len(params)
    gs = [grads[i] for i in used]
    ps = [params[i] for i in used]
    if accumulate_into is not None:
        acc = [accumulate_into[i] for i in used]
    else:
        acc = [torch.zeros_like(p) for p in ps]
    for k in range(n_probes):
        vs = []
        for p in ps:
            v = torch.empty_like(p).bernoulli_(0.5, generator=generators[p.device]).mul_(2).sub_(1)
            vs.append(v)
        hv = torch.autograd.grad(gs, ps, grad_outputs=vs, retain_graph=(k < n_probes - 1), allow_unused=True)
        for a, v, h in zip(acc, vs, hv):
            if h is not None:
                a.addcmul_(v, h.detach(), value=1.0 / n_probes)
        del vs, hv
    if accumulate_into is not None:
        return None
    out: List[Optional[torch.Tensor]] = [None] * len(params)
    for i, a in zip(used, acc):
        out[i] = a
    return out




def _nearest_eligible_sides(spos: torch.Tensor, elig: torch.Tensor):
    """
    spos: (N,) int32 layer id of every weight in curvature-sorted order.  elig: (L, L) bool.
    Returns int32 (left, right): the closest position to the left / right of every position whose layer is
    eligible for it (-1 / N if none). Exact, fully vectorised, O(L * N) (running max/min per layer),
    independent of how long same-layer runs are in the sorted order.
    """
    N, L = spos.numel(), elig.shape[0]
    dev = spos.device
    ar = torch.arange(N, dtype=torch.int32, device=dev)
    neg = torch.full_like(ar, -1)
    big = torch.full_like(ar, N)
    left, right = neg.clone(), big.clone()
    elig = elig.to(dev)
    for j in range(L):
        col = elig[:, j]
        if not bool(col.any()):
            continue
        ok = col.index_select(0, spos)  # is layer j eligible for the layer at each position?
        is_j = spos == j
        prev = torch.cummax(torch.where(is_j, ar, neg), 0).values
        nxt = torch.flip(torch.cummin(torch.flip(torch.where(is_j, ar, big), [0]), 0).values, [0])
        left = torch.maximum(left, torch.where(ok, prev, neg))
        right = torch.minimum(right, torch.where(ok, nxt, big))
    return left, right


_NN_CHUNK = 1 << 22  # weights processed per chunk during the nearest-weight search (bounds temp memory)


def _hash_uv(a: torch.Tensor, b: torch.Tensor, seed: int):
    """Deterministic pseudo-random (u, v) in [0, 1) from an int64 pair (int64 wrap-around mixing)."""
    h = a * 2685821657736338717 + b * 1442695040888963407 + (seed * 7919 + 1)
    h = h ^ (h >> 29)
    h = h * 2685821657736338717
    h = h ^ (h >> 32)
    u = (h & 0xFFFFF).double() / 1048576.0
    v = ((h >> 20) & 0xFFFFF).double() / 1048576.0
    return u, v


def _to_rows(out: torch.Tensor, kind: str) -> torch.Tensor:
    """(B, ...) activation -> (units, B), batch contiguous. conv: unit = (y*W + x)*C + c; linear: row-major."""
    B = out.shape[0]
    if kind == "conv":
        return out.permute(2, 3, 1, 0).reshape(-1, B)
    return out.reshape(B, -1).t().contiguous()


def _from_rows(acc: torch.Tensor, out: torch.Tensor, kind: str) -> torch.Tensor:
    """(units, B) -> tensor shaped like `out` (a view / one copy)."""
    B = out.shape[0]
    if kind == "conv":
        return acc.t().reshape(B, out.shape[2], out.shape[3], out.shape[1]).permute(0, 3, 1, 2)
    return acc.t().reshape(out.shape)


# --------------------------------------------------------------------------------------
# the new connections
# --------------------------------------------------------------------------------------
class _SrcPlan(nn.Module):
    """
    All new connections of ONE growth event that START in ONE source layer (to any destination layers).
    rows[e]   : unit index (in the transposed (units, batch) activation) of the source neuron of edge e
    weight[e] : the learnable scalar of edge e (the only parameter)
    Edges are ordered by destination layer; sizes[k] edges go to dst_names[k].
    """

    def __init__(self, name, kind, rows, dst_names, sizes, weight, event, edge_keys=None):
        super().__init__()
        self.name, self.kind, self.event = name, kind, int(event)
        self.dst_names = list(dst_names)
        self.sizes = [int(x) for x in sizes]
        self.register_buffer("rows", rows)
        self.register_buffer("edge_keys", edge_keys if edge_keys is not None else torch.empty(0, dtype=torch.long))
        self.weight = nn.Parameter(weight)

    def forward(self, T: torch.Tensor):
        R = T.index_select(0, self.rows)  # (E, B): ONE coalesced row gather for every outgoing edge
        c = R * self.weight.to(R.dtype).unsqueeze(1)  # one fused scale in the activation dtype
        return c.split(self.sizes)  # per-destination views, no copies


class _DstPlan(nn.Module):
    """
    All new connections of ONE growth event that END in ONE destination layer.
    rows[e] : unit index of the destination neuron of edge e, ordered by (source layer, edge id) -- exactly the
              order in which the source layers deliver their parts.
    """

    def __init__(self, name, kind, rows, n_src, units, event):
        super().__init__()
        self.name, self.kind, self.event = name, kind, int(event)
        self.n_src, self.units = int(n_src), int(units)
        self.register_buffer("rows", rows)

    def forward(self, parts, out: torch.Tensor) -> torch.Tensor:
        c = parts[0] if len(parts) == 1 else torch.cat(parts)  # (E, B)
        acc = torch.zeros(self.units, c.shape[1], dtype=torch.float32, device=c.device)
        acc.index_add_(0, self.rows, c.float())  # ONE scatter-add, fp32 accumulation
        return out + _from_rows(acc.to(out.dtype), out, self.kind)


# --------------------------------------------------------------------------------------
# manager
# --------------------------------------------------------------------------------------
class CurvatureGrowth:
    """
    Parameters
    ----------
    model            : any nn.Module (torchvision / timm / custom, pretrained or not).
    criterion        : loss used for curvature, called as criterion(model(x), y) on batches (x, y, ...).
    loss_fn          : alternative to criterion: loss_fn(model, batch) -> scalar loss (batch already on
                       the model's device). Use this for non-(x, y) batches or custom heads.
    every            : grow after every `every`-th epoch (epoch is 0-indexed, so epochs 25, 50, ...).
    max_events       : stop after this many growth events (None = unlimited; 1 = one single growth).
    max_layer_gap    : largest execution-order distance between connected layers (None = unlimited).
    max_new_edges    : deterministic random cap on new edges per event (None = unlimited).
    curvature_batches: number of batches used for the Hessian-diagonal estimate.
    curvature_samples: only the first N samples of each batch are used for curvature (bounds GPU memory
                       independently of your training batch size; None = whole batch). Lower it on OOM.
    hutchinson_probes: Rademacher probes per batch.
    min_layer_gap    : minimum execution-order distance between connected layers (2 = "not
                       subsequent layers"; same layer and adjacent layers are never connected).
    init             : 'kaiming_normal' (default) | 'kaiming_uniform' | 'zeros' (function-preserving).
    init_scale       : multiplier on the init std (1.0 = plain He init).
    exclude_last     : do not touch the last executed layer (the classifier).
    eval_mode        : compute curvature with the model in eval() (no dropout, BN running stats are
                       not touched). Training mode is restored afterwards.
    lr_mult / weight_decay : lr multiplier / weight decay for the new param group (None = inherit).
    """

    def __init__(
        self,
        model: nn.Module,
        criterion: Optional[Callable] = None,
        loss_fn: Optional[Callable] = None,
        every: int = 25,
        max_events: Optional[int] = None,
        curvature_batches: int = 4,
        curvature_samples: Optional[int] = 4,
        hutchinson_probes: int = 4,
        min_layer_gap: int = 2,
        init: str = "kaiming_normal",
        init_scale: float = 1.0,
        exclude_last: bool = True,
        eval_mode: bool = True,
        lr_mult: float = 1.0,
        weight_decay: Optional[float] = None,
        seed: int = 0,
        max_new_edges: Optional[int] = None,
        max_layer_gap: Optional[int] = None,
        exact_layer_gap: Optional[int] = None,
    ):
        if criterion is None and loss_fn is None:
            raise ValueError("provide `criterion` or `loss_fn`")
        if init not in ("kaiming_normal", "kaiming_uniform", "zeros"):
            raise ValueError("init must be kaiming_normal | kaiming_uniform | zeros")
        if every < 1 or min_layer_gap < 2:
            raise ValueError("every must be >= 1 and min_layer_gap >= 2")
        if max_new_edges is not None and max_new_edges < 1:
            raise ValueError("max_new_edges must be >= 1 or None")
        if max_layer_gap is not None and max_layer_gap < min_layer_gap:
            raise ValueError("max_layer_gap must be >= min_layer_gap")
        if exact_layer_gap is not None and exact_layer_gap < min_layer_gap:
            raise ValueError("exact_layer_gap must be >= min_layer_gap")
        self.model = model
        self.criterion, self.loss_fn = criterion, loss_fn
        self.every, self.max_events = int(every), max_events
        self.max_new_edges = max_new_edges
        self.max_layer_gap = max_layer_gap
        self.exact_layer_gap = exact_layer_gap
        self.curvature_batches = int(curvature_batches)
        self.curvature_samples = curvature_samples
        self.hutchinson_probes = int(hutchinson_probes)
        self.min_layer_gap, self.init, self.init_scale = int(min_layer_gap), init, float(init_scale)
        self.exclude_last, self.eval_mode = bool(exclude_last), bool(eval_mode)
        self.lr_mult, self.weight_decay, self.seed = float(lr_mult), weight_decay, int(seed)

        self.src_plans = nn.ModuleList()
        self.dst_plans = nn.ModuleList()
        self.events: List[Dict[str, Any]] = []
        self._modules = {n: m for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))}
        self._by_src: Dict[str, List[_SrcPlan]] = {}
        self._by_dst: Dict[str, List[_DstPlan]] = {}
        self._pending: Dict[Any, List[torch.Tensor]] = {}
        self._hooked: set = set()
        self._hooks: List[Any] = []
        self._uoff: Dict[str, int] = {}  # persistent global unit-id offset of every layer
        self._units: Dict[str, int] = {}
        self._unext = 0
        self._in_counts: Dict[str, torch.Tensor] = {}
        self._keys = torch.empty(0, dtype=torch.long)  # encoded existing edges (for de-duplication)

        self._hooks.append(model.register_forward_pre_hook(lambda m, a: self._pending.clear()))
        self._hooks.append(model.register_forward_hook(lambda m, a, o: self._pending.clear()))

    # ------------------------------------------------------------------ public API
    def parameters(self) -> List[nn.Parameter]:
        """All new (grown) parameters."""
        return list(self.src_plans.parameters())

    def to(self, *args, **kwargs) -> "CurvatureGrowth":
        """Move grown parameters (call together with model.to(...)). Rebuild the optimizer after."""
        self.src_plans.to(*args, **kwargs)
        self.dst_plans.to(*args, **kwargs)
        return self

    def remove(self) -> None:
        """Detach every hook: the model behaves exactly as the original again."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._by_src.clear()
        self._by_dst.clear()

    def on_epoch_end(self, epoch: int, data_loader: Iterable, optimizer=None, scheduler=None):
        """Call once at the end of every epoch (0-indexed). Grows only when it is time."""
        if self.max_events is not None and len(self.events) >= self.max_events:
            return None
        if (epoch + 1) % self.every != 0:
            return None
        return self.grow(data_loader, optimizer, scheduler, epoch=epoch)

    def grow(self, data_loader: Iterable, optimizer=None, scheduler=None, epoch: Optional[int] = None):
        """Force one growth event now. Returns an info dict (or None if nothing could be grown)."""
        model = self.model
        device = next(model.parameters()).device
        was_training = model.training
        if self.eval_mode:
            model.eval()
        try:
            with torch.autocast(device_type=device.type, enabled=False), _math_attention_backend(), \
                    _double_backward_safe_ops():
                try:
                    stats = self._measure(data_loader, device)
                except RuntimeError as e:
                    if "not implemented" in str(e) and "derivative" in str(e):
                        raise RuntimeError(
                            "Second derivatives are unavailable for an op in this model on this PyTorch "
                            f"version ({e}). Replace that op with an equivalent one that supports double "
                            "backward (or upgrade PyTorch) and retry."
                        ) from e
                    raise
        finally:
            model.train(was_training)
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if stats is None:
            return None
        info = self._plan_and_build(stats, epoch, optimizer, scheduler)
        return info

    # ------------------------------------------------------------------ step 1: curvature
    def _loss(self, batch, device):
        batch = _to_device(batch, device)
        if self.curvature_samples:
            bs = _leading_size(batch)
            if bs is not None and bs > self.curvature_samples:
                batch = _slice_batch(batch, int(self.curvature_samples), bs)
        if self.loss_fn is not None:
            return self.loss_fn(self.model, batch)
        x, y = batch[0], batch[1]
        return self.criterion(self.model(x), y)

    def _measure(self, data_loader, device):
        cand = {n: m for n, m in self._modules.items() if m.weight.requires_grad}
        names_all = list(cand)
        params = [cand[n].weight for n in names_all]
        gens: Dict[torch.device, torch.Generator] = {}
        for p in params:
            if p.device not in gens:
                gens[p.device] = torch.Generator(device=p.device).manual_seed(self.seed + len(self.events))
        acc = [torch.zeros_like(p) for p in params]
        order, calls, shapes = [], Counter(), {}
        n_used = 0
        with torch.enable_grad():
            for bi, batch in enumerate(itertools.islice(iter(data_loader), self.curvature_batches)):
                hooks = []
                if bi == 0:  # record execution order + output shapes during the first forward
                    def mk(name):
                        def h(m, i, o):
                            calls[name] += 1
                            if calls[name] == 1:
                                order.append(name)
                                shapes[name] = tuple(o.shape)
                        return h
                    hooks = [cand[n].register_forward_hook(mk(n)) for n in names_all]
                try:
                    loss = self._loss(batch, device)
                finally:
                    for h in hooks:
                        h.remove()
                hutchinson_hessian_diag(loss, params, self.hutchinson_probes, gens, accumulate_into=acc)
                n_used += 1
                del loss
        if n_used == 0:
            raise ValueError("data_loader produced no batches")
        idx = {n: i for i, n in enumerate(names_all)}
        names = [n for n in order if calls[n] == 1]
        if self.exclude_last and len(names) > 1:
            names = names[:-1]
        if len(names) < self.min_layer_gap + 1:
            return None
        # per-weight second derivatives (flattened in logical (out, in, kh, kw) order), kept on the device
        hess = {}
        for n in names:
            hess[n] = (acc[idx[n]] / n_used).reshape(-1).float()
            acc[idx[n]] = None  # free memory early
        return {"names": names, "shapes": {n: shapes[n] for n in names}, "hess": hess}

    # ------------------------------------------------------------------ steps 2-5
    def _nearest_weight_keys(self, names, hess, elig, geom, dev):
        """
        Sort ALL weights by second derivative; for each weight find the closest eligible weight (exact, 1-D)
        and turn the pair into ONE neuron->neuron edge (earlier layer -> later layer). Returns the unique
        encoded edge keys  src_unit_gid << 31 | dst_unit_gid  on the CPU.
        """
        L = len(names)
        Hh, Ww, Cc, goff = [t.to(dev) for t in geom]
        sizes = torch.tensor([hess[n].numel() for n in names], dtype=torch.long)
        fanin = torch.tensor([self._modules[n].weight[0].numel() for n in names], dtype=torch.long)
        starts = torch.cumsum(sizes, 0) - sizes
        h = torch.cat([hess[n].to(dev) for n in names])
        h = torch.nan_to_num(h, nan=0.0, posinf=0.0, neginf=0.0)
        pos = torch.repeat_interleave(torch.arange(L, dtype=torch.int32, device=dev), sizes.to(dev))
        vals, order = h.sort()
        del h
        spos = pos[order]
        del pos
        N = vals.numel()
        left, right = _nearest_eligible_sides(spos, elig)
        starts, fanin = starts.to(dev), fanin.to(dev)

        def unit(p, c, u, v):  # neuron of layer position p: channel c at the hashed relative position (u, v)
            y = (u * Hh[p]).long()
            x = (v * Ww[p]).long()
            return (y * Ww[p] + x) * Cc[p] + c

        chunks = []
        for a in range(0, N, _NN_CHUNK):
            b = min(a + _NN_CHUNK, N)
            lo, hi = left[a:b].long(), right[a:b].long()
            v0 = vals[a:b]
            inf = torch.full_like(v0, float("inf"))
            dl = torch.where(lo >= 0, v0 - vals[lo.clamp(min=0)], inf)
            dr = torch.where(hi < N, vals[hi.clamp(max=N - 1)] - v0, inf)
            nb = torch.where(dl <= dr, lo, hi)  # the single nearest eligible weight
            t = torch.arange(a, b, device=dev)
            ok = (nb >= 0) & (nb < N)
            t, nb = t[ok], nb[ok]
            pa, pb = spos[t].long(), spos[nb].long()
            ga, gb = order[t], order[nb]
            ca = (ga - starts[pa]) // fanin[pa]  # owner output neuron (channel) of each weight
            cb = (gb - starts[pb]) // fanin[pb]
            u, v = _hash_uv(torch.minimum(ga, gb), torch.maximum(ga, gb), self.seed)  # symmetric in (a, b)
            swap = pa > pb  # connection always goes from the earlier layer to the later layer
            sp, sc = torch.where(swap, pb, pa), torch.where(swap, cb, ca)
            dp, dc = torch.where(swap, pa, pb), torch.where(swap, ca, cb)
            gs = goff[sp] + unit(sp, sc, u, v)
            gd = goff[dp] + unit(dp, dc, u, v)
            chunks.append(torch.unique((gs << _GID_BITS) | gd).cpu())
        if not chunks:
            return torch.empty(0, dtype=torch.long)
        return torch.unique(torch.cat(chunks))

    def _plan_and_build(self, stats, epoch, optimizer, scheduler):
        names, shapes, hess = stats["names"], stats["shapes"], stats["hess"]
        L = len(names)
        kinds = [_kind(self._modules[n]) for n in names]

        # ---- unit geometry per layer: positions H x W (Linear: tokens x 1), channels C; persistent global ids
        Hh, Ww, Cc = [], [], []
        for n, k in zip(names, kinds):
            sh = shapes[n]
            if k == "conv":
                Hh.append(sh[2]); Ww.append(sh[3]); Cc.append(sh[1])
            else:
                Hh.append(int(math.prod(sh[1:-1])) if len(sh) > 2 else 1); Ww.append(1); Cc.append(sh[-1])
            if n not in self._uoff:
                self._uoff[n] = self._unext
                self._units[n] = Hh[-1] * Ww[-1] * Cc[-1]
                self._unext += self._units[n]
        if self._unext >= (1 << _GID_BITS):
            raise RuntimeError("network has too many neurons for the 31-bit unit id encoding")
        geom = (torch.tensor(Hh), torch.tensor(Ww), torch.tensor(Cc),
                torch.tensor([self._uoff[n] for n in names]))
        units = [self._units[n] for n in names]

        # ---- which layer pairs may be connected: gap >= 2, same kind, compatible shape (symmetric mask)
        allowed = torch.zeros(L, L, dtype=torch.bool)
        for i in range(L):
            for j in range(i + self.min_layer_gap, L):
                if self.max_layer_gap is not None and j - i > self.max_layer_gap:
                    break
                if self.exact_layer_gap is not None and j - i != self.exact_layer_gap:
                    continue
                if kinds[i] != kinds[j]:
                    continue
                si, sj = shapes[names[i]], shapes[names[j]]
                if kinds[i] == "conv":
                    ok = len(si) == 4 and len(sj) == 4
                else:
                    ok = len(si) == len(sj) and si[1:-1] == sj[1:-1]
                allowed[i, j] = ok
        elig = allowed | allowed.T

        # ---- nearest eligible weight of every weight -> neuron->neuron edges (GPU if it fits, else CPU)
        dev = next(self.model.parameters()).device
        try:
            keys = self._nearest_weight_keys(names, hess, elig, geom, dev)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            keys = self._nearest_weight_keys(names, hess, elig, geom, torch.device("cpu"))
        del hess, stats
        if keys.numel() == 0:
            return None

        # ---- drop edges that exist from earlier events, then decode to (layer position, unit id)
        keys = keys[~torch.isin(keys, self._keys)]
        if self.max_new_edges is not None and keys.numel() > self.max_new_edges:
            generator = torch.Generator(device="cpu").manual_seed(self.seed + 104729 * (len(self.events) + 1))
            selected = torch.randperm(keys.numel(), generator=generator)[:self.max_new_edges]
            keys = keys[selected].sort().values
        E = keys.numel()
        if E == 0:
            return None
        goff = geom[3]
        sorted_off, perm = goff.sort()
        gs, gd = keys >> _GID_BITS, keys & ((1 << _GID_BITS) - 1)
        sp = perm[torch.bucketize(gs, sorted_off, right=True) - 1]
        dp = perm[torch.bucketize(gd, sorted_off, right=True) - 1]
        su, du = gs - goff[sp], gd - goff[dp]
        del gs, gd

        # ---- He init on the enlarged fan-in of every destination neuron (per-unit incoming edge counts)
        gen = torch.Generator().manual_seed(self.seed + 7919 * (len(self.events) + 1))
        fan = torch.empty(E, dtype=torch.float64)
        od = torch.argsort(dp, stable=True)
        uniq, counts = torch.unique_consecutive(dp[od], return_counts=True)
        start = 0
        for l, cnt in zip(uniq.tolist(), counts.tolist()):
            idx = od[start:start + cnt]
            start += cnt
            n = names[l]
            c = self._in_counts.setdefault(n, torch.zeros(units[l], dtype=torch.long))
            c.index_add_(0, du[idx], torch.ones(cnt, dtype=torch.long))
            fan[idx] = self._modules[n].weight[0].numel() + c[du[idx]].double()
        del od
        std = math.sqrt(2.0) * self.init_scale / torch.sqrt(fan)
        if self.init == "kaiming_normal":
            w = torch.randn(E, generator=gen, dtype=torch.float64) * std
        elif self.init == "kaiming_uniform":
            w = (torch.rand(E, generator=gen, dtype=torch.float64) * 2 - 1) * math.sqrt(3.0) * std
        else:
            w = torch.zeros(E, dtype=torch.float64)
        del fan, std

        # ---- one plan per source layer (all its edges, ordered by destination) and one per destination layer
        # (edges ordered by source layer); both orders are stable in the edge id, so the k-th edge of every
        # (source, destination) block lines up between the two plans.
        event = len(self.events)
        src_plans, dst_plans = [], []
        o_s = torch.argsort(sp * L + dp, stable=True)
        uniq, counts = torch.unique_consecutive(sp[o_s], return_counts=True)
        start = 0
        for l, cnt in zip(uniq.tolist(), counts.tolist()):
            idx = o_s[start:start + cnt]
            start += cnt
            d_uniq, d_cnt = torch.unique_consecutive(dp[idx], return_counts=True)
            mod = self._modules[names[l]]
            dt = mod.weight.dtype if mod.weight.dtype.is_floating_point else torch.float32
            src_plans.append(_SrcPlan(names[l], kinds[l], su[idx], [names[d] for d in d_uniq.tolist()],
                                      d_cnt.tolist(), w[idx].to(dt), event, keys[idx].cpu()).to(mod.weight.device))
        del o_s
        o_d = torch.argsort(dp * L + sp, stable=True)
        uniq, counts = torch.unique_consecutive(dp[o_d], return_counts=True)
        start = 0
        for l, cnt in zip(uniq.tolist(), counts.tolist()):
            idx = o_d[start:start + cnt]
            start += cnt
            dst_plans.append(_DstPlan(names[l], kinds[l], du[idx], int(torch.unique(sp[idx]).numel()), units[l],
                                      event).to(self._modules[names[l]].weight.device))
        del o_d
        self._register(src_plans, dst_plans)
        self._keys = torch.cat([self._keys, keys]).sort().values

        new_params = [p.weight for p in src_plans]
        if optimizer is not None:
            self._add_param_group(optimizer, new_params, scheduler)
        info = {
            "event": event,
            "epoch": epoch,
            "n_layers": L,
            "n_new_edges": int(E),
            "n_plans": len(src_plans),
            "n_new_params": int(sum(p.numel() for p in new_params)),
            "new_params": new_params,
        }
        self.events.append({k: v for k, v in info.items() if k != "new_params"})
        return info

    # ------------------------------------------------------------------ wiring
    def _register(self, src_plans: List[_SrcPlan], dst_plans: List[_DstPlan]) -> None:
        for p in src_plans:
            self.src_plans.append(p)
            self._by_src.setdefault(p.name, []).append(p)
        for p in dst_plans:
            self.dst_plans.append(p)
            self._by_dst.setdefault(p.name, []).append(p)
        for n in set(self._by_src) | set(self._by_dst):
            if n not in self._hooked:
                self._hooked.add(n)
                self._hooks.append(self._modules[n].register_forward_hook(self._make_hook(n)))

    def _make_hook(self, name):
        # ONE hook per layer: first receive the grown edges that end here, then send the edges that
        # start here (from the already-updated output, so a layer can be destination and source).
        kind = _kind(self._modules[name])

        def hook(module, inputs, output):
            for dp in self._by_dst.get(name, ()):
                parts = self._pending.pop((dp.event, name), None)
                if parts is not None and len(parts) == dp.n_src:
                    output = dp(parts, output)
            srcs = self._by_src.get(name)
            if srcs:
                T = _to_rows(output, kind)  # ONE transpose per layer, shared by all growth events
                for sp in srcs:
                    for d, part in zip(sp.dst_names, sp(T)):
                        self._pending.setdefault((sp.event, d), []).append(part)
            return output

        return hook

    def _add_param_group(self, optimizer, params, scheduler) -> None:
        g0 = optimizer.param_groups[0]
        group = {k: v for k, v in g0.items() if k != "params"}
        group["lr"] = g0["lr"] * self.lr_mult
        if "initial_lr" in group:
            group["initial_lr"] = group["initial_lr"] * self.lr_mult
        if self.weight_decay is not None:
            group["weight_decay"] = self.weight_decay
        group["params"] = params
        optimizer.add_param_group(group)
        for sch in (scheduler if isinstance(scheduler, (list, tuple)) else [scheduler]):
            self._patch_scheduler(sch, group)

    def _patch_scheduler(self, sch, group) -> None:
        """Best effort so common LR schedulers (incl. ReduceLROnPlateau) also drive the new param group."""
        if sch is None:
            return
        for sub in getattr(sch, "_schedulers", []) or []:  # SequentialLR / ChainedScheduler
            self._patch_scheduler(sub, group)
        if hasattr(sch, "base_lrs") and isinstance(sch.base_lrs, list):
            group.setdefault("initial_lr", sch.base_lrs[0] * self.lr_mult)
            sch.base_lrs.append(group["initial_lr"])
        if hasattr(sch, "lr_lambdas") and isinstance(sch.lr_lambdas, list):
            sch.lr_lambdas.append(sch.lr_lambdas[0])
        if hasattr(sch, "min_lrs") and isinstance(sch.min_lrs, list):
            sch.min_lrs.append(sch.min_lrs[0])
        if hasattr(sch, "_last_lr") and isinstance(sch._last_lr, list):
            sch._last_lr.append(group["lr"])

    # ------------------------------------------------------------------ checkpointing
    def state_dict(self) -> Dict[str, Any]:
        return {
            "events": self.events,
            "uoff": dict(self._uoff),
            "units": dict(self._units),
            "unext": int(self._unext),
            "in_counts": {k: v.clone() for k, v in self._in_counts.items()},
            "keys": self._keys.clone(),
            "src": [
                {"name": p.name, "kind": p.kind, "event": p.event, "rows": p.rows.cpu(),
                 "dst_names": list(p.dst_names), "sizes": list(p.sizes), "weight": p.weight.detach().cpu(),
                 "edge_keys": p.edge_keys.cpu()}
                for p in self.src_plans
            ],
            "dst": [
                {"name": p.name, "kind": p.kind, "event": p.event, "rows": p.rows.cpu(),
                 "n_src": p.n_src, "units": p.units}
                for p in self.dst_plans
            ],
        }

    def load_state_dict(self, state: Dict[str, Any], optimizer=None, scheduler=None) -> None:
        """Rebuild grown connections on a fresh manager. Call BEFORE optimizer.load_state_dict."""
        if len(self.src_plans):
            raise RuntimeError("load_state_dict needs a fresh CurvatureGrowth (no grown edges yet)")
        device = next(self.model.parameters()).device
        self.events = list(state["events"])
        self._uoff, self._units, self._unext = dict(state["uoff"]), dict(state["units"]), int(state["unext"])
        self._in_counts = {k: v.clone() for k, v in state["in_counts"].items()}
        self._keys = state["keys"].clone()
        src_by_ev: Dict[int, List[_SrcPlan]] = {}
        dst_by_ev: Dict[int, List[_DstPlan]] = {}
        for d in state["src"]:
            dt = self._modules[d["name"]].weight.dtype
            p = _SrcPlan(d["name"], d["kind"], d["rows"], d["dst_names"], d["sizes"],
                         d["weight"].to(dtype=dt), d["event"], d.get("edge_keys")).to(device)
            src_by_ev.setdefault(p.event, []).append(p)
        for d in state["dst"]:
            p = _DstPlan(d["name"], d["kind"], d["rows"], d["n_src"], d["units"], d["event"]).to(device)
            dst_by_ev.setdefault(p.event, []).append(p)
        for ev in sorted(src_by_ev):
            self._register(src_by_ev[ev], dst_by_ev.get(ev, []))
            if optimizer is not None:
                self._add_param_group(optimizer, [p.weight for p in src_by_ev[ev]], scheduler)
