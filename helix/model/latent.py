"""Latent-prediction (JEPA) objectives for the coefficient FM: the pieces ``FMModel`` composes
when it is built with ``latent="proto"`` or ``latent="l2"``.

The teacher is an exponential moving average (EMA) of the student's encoder: its embedding, FiLM,
band and plane identities and blocks, plus (``proto``) its prototype head. It encodes the WHOLE
event, every token visible -- the representation the probes read -- and its output at each hidden
token is the target. The student is the model as it trains today: the encoder over the visible
tokens and the cross-attention decoder's queries at the hidden ones.

``proto`` (a likelihood over a learned discrete latent; DINO / iBOT / CAPI family):

    teacher code   q_i = SinkhornKnopp( <n(P_xi LN t_i), n(C_xi)> / tau_t )      (rows sum to 1, columns
                                                                                  to N/K: a uniform marginal)
    student        p_i = softmax( <n(P_theta u_i), n(C_theta)> / tau_s )
    loss           L_lat = -(1/|M|) sum_i sum_k q_ik log p_ik                      (nats per hidden token)

With the code's marginal pinned uniform (H(code) = log K), ``log K - L_lat`` is a Barber-Agakov
lower bound on the mutual information between the visible context and the hidden token's code:
the categorical cross-entropy is a proper (conditional) log-likelihood of a discrete variable,
whose alphabet the teacher learns rather than the value grid fixing it.

``capi`` (CAPI, Darcet et al. 2025, arXiv 2502.08769, as published): the codes come from an ONLINE CLUSTERING of the
teacher's L2-normalised outputs by prototypes ``C`` that are NOT part of the teacher and are trained by their own
cross-entropy against the Sinkhorn codes (only ``C`` takes that gradient); Sinkhorn equalises the prototypes'
mass PER GROUP (per plane here; CAPI: per image position), so a code cannot carry the group; the student's head
is linear, ``p_i = softmax(W u_i / tau_s)``.

``l2`` (I-JEPA / data2vec 2.0): ``L_lat = mean_i ||W u_i - LN(t_i)||^2 / d`` -- a Gaussian NLL with
fixed unit variance, up to constants; the reference JEPA loss.

No piece here imports anything outside torch.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

#: ``latent`` values FMModel accepts (None: the pixel objective only, every run before this).
LATENT_MODES = ("proto", "l2", "capi")

#: The student modules the teacher mirrors (attribute names on FMModel and on the teacher).
TEACHER_PARTS = ("embed", "film", "band_emb", "plane_emb", "enc")


class ProtoHead(nn.Module):
    """``x (n, d) -> cosine logits (n, K)`` against ``K`` learned prototypes: a linear projection
    to ``dp``, L2-normalised, dotted with the L2-normalised prototypes. Divide by a temperature.
    ``mult`` scales the projection (muP's readout multiplier); the normalisation makes it a
    pure gradient scale."""

    def __init__(self, d, k, dp):
        super().__init__()
        self.proj = nn.Linear(d, dp)
        self.protos = nn.Parameter(torch.randn(k, dp) / dp ** 0.5)

    def forward(self, x, mult=1.0):
        z = F.normalize(self.proj(x).float() * mult, dim=-1)
        return z @ F.normalize(self.protos.float(), dim=-1).t()


@torch.no_grad()
def sinkhorn(logits, iters=3):
    """SwAV / DINOv2 Sinkhorn-Knopp: ``logits (n, K)`` -> soft codes ``(n, K)`` whose rows sum to
    1 and whose column sums are equal (each prototype holds n / K of the mass). Over every rank's
    rows when torch.distributed is initialised with more than one rank (the column sums and the
    row count are all-reduced), so the uniform marginal is the step's, not one event's."""
    q = logits.float()
    q = torch.exp(q - q.max())                                   # one global shift: SK is invariant to it
    dist = torch.distributed.is_available() and torch.distributed.is_initialized() \
        and torch.distributed.get_world_size() > 1
    n = torch.tensor([float(q.shape[0])], device=q.device)
    if dist:
        torch.distributed.all_reduce(n)
        m = q.max().reshape(1)                                   # ranks shifted differently: rescale to a common max
        g = m.clone(); torch.distributed.all_reduce(g, op=torch.distributed.ReduceOp.MAX)
        q = q * torch.exp(m - g)
    K = q.shape[1]
    tot = q.sum().reshape(1)
    if dist:
        torch.distributed.all_reduce(tot)
    q = q / tot.clamp_min(1e-30)
    for _ in range(int(iters)):
        col = q.sum(0)                                            # (K,) prototype mass
        if dist:
            torch.distributed.all_reduce(col)
        q = q / col.clamp_min(1e-30) / K
        q = q / q.sum(1, keepdim=True).clamp_min(1e-30) / n
    return q * n


@torch.no_grad()
def sinkhorn_grouped(logits, group, n_groups, iters=3):
    """:func:`sinkhorn` with the prototypes' mass equalised WITHIN each group (``group (n,)`` in
    ``[0, n_groups)``): rows sum to 1, and in every group each prototype holds ``n_g / K``. One
    collective per iteration whatever the groups (the (G, K) column sums), so every rank makes
    the same calls even with a group absent."""
    q = logits.float()
    dist = torch.distributed.is_available() and torch.distributed.is_initialized() \
        and torch.distributed.get_world_size() > 1
    K, G = q.shape[1], int(n_groups)
    m = q.max().reshape(1) if q.numel() else torch.zeros(1, device=q.device)
    if dist:
        torch.distributed.all_reduce(m, op=torch.distributed.ReduceOp.MAX)
    q = torch.exp(q - m)
    g = group.long()
    n = torch.zeros(G, device=q.device).index_add_(0, g, torch.ones_like(g, dtype=torch.float32))
    if dist:
        torch.distributed.all_reduce(n)
    for _ in range(int(iters)):
        col = torch.zeros(G, K, device=q.device).index_add_(0, g, q)
        if dist:
            torch.distributed.all_reduce(col)
        q = q / col[g].clamp_min(1e-30) / K
        q = q / q.sum(1, keepdim=True).clamp_min(1e-30)
    return q


@torch.no_grad()
def effective_rank(x, max_rows=2048):
    """exp of the entropy of the normalised singular-value spectrum of the centred rows of ``x``
    (Roy & Vetterli 2007): 1 for a collapsed set, ``min(n, d)`` for an isotropic one. Over at most
    ``max_rows`` rows (evenly strided), in fp32."""
    x = x.float()
    if x.shape[0] > max_rows:
        x = x[torch.linspace(0, x.shape[0] - 1, max_rows, device=x.device).long()]
    if x.shape[0] < 2:
        return torch.ones((), device=x.device)
    s = torch.linalg.svdvals(x - x.mean(0, keepdim=True))
    p = s / s.sum().clamp_min(1e-12)
    return torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum())


def perplexity(p):
    """exp(H(p)) of a distribution ``p (K,)``."""
    p = p.float() / p.float().sum().clamp_min(1e-30)
    return torch.exp(-(p * torch.log(p.clamp_min(1e-30))).sum())


def ema_momentum(ema, step, ema_steps):
    """The step's teacher momentum: ``ema`` itself if a number, else ``(m0, m1)`` ramped linearly
    over ``ema_steps`` steps (I-JEPA's 0.996 -> 1), held at ``m1`` after."""
    if isinstance(ema, (list, tuple)):
        m0, m1 = float(ema[0]), float(ema[1])
        if not ema_steps or step is None:
            return m0
        return m0 + (m1 - m0) * min(1.0, max(0.0, float(step) / float(ema_steps)))
    return float(ema)


def make_teacher(model, parts):
    """A frozen deep copy of ``model``'s modules ``parts``, as one ``nn.Module`` with the same
    attribute names (``FMModel._encode(..., net=teacher)`` runs it)."""
    import copy
    t = nn.Module()
    for nm in parts:
        setattr(t, nm, copy.deepcopy(getattr(model, nm)))
    for p in t.parameters():
        p.requires_grad_(False)
    return t


@torch.no_grad()
def ema_update(teacher, model, parts, m):
    """``teacher <- m teacher + (1 - m) student``, parameter by parameter over ``parts``."""
    tp, sp = [], []
    for nm in parts:
        a, b = list(getattr(teacher, nm).parameters()), list(getattr(model, nm).parameters())
        assert len(a) == len(b), nm
        tp += a; sp += [x.detach().to(y.dtype) for x, y in zip(b, a)]
    if tp:
        torch._foreach_lerp_(tp, sp, 1.0 - float(m))
