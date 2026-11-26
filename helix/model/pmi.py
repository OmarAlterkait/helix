"""A PMI term for the coefficient FM: the encoder's features are trained so that a bilinear score of
two contexts matches the pointwise mutual information a frozen teacher FM assigns to them
(RePR, arXiv 2610.20533: ``<R(A), R(B,p) - R(B)> ~ log P(p|A,B) - log P(p|B)``; here the teacher is
a masked FM's own likelihood, not a diffusion model).

One draw per PMI step, all on the event's own tokens:

* target units ``P``: ``n_units`` locations (a plane's 16-wire column over a 128-tick bin, every band
  in it), spread so no two are within 2 columns and 2 bins in one plane; hidden in every condition;
* contexts: ``B`` (5-25% of the rest) and ``A`` (10-50% of what is left), drawn either token by token
  or location by location (each draw picks one family at random);
* teacher target per unit: ``sum_bands [ll(p_b | A, B, p_<b) - ll(p_b | B, p_<b)]``, the bands of P
  revealed one at a time in a random order (chained PMI), compressed as ``4 asinh(t / 4)``;
* student: the encoder run on A, on B and on B+P (with gradients); for each unit and context, its
  neighbourhood tokens (same volume, within 256 ticks; same plane within 6 columns or another plane)
  are pooled by attention with relative-position terms; score ``<W1 r_A, W2 (r_BP - r_B)>``.

The teacher is not a submodule: it is never saved, never trained, and DDP never sees it.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

#: Neighbourhood of a unit: ticks either side, and columns either side in its own plane.
NB_TICKS, NB_COLS = 256.0, 6


def loc_codes(B):
    """Per token: its location id (plane, 16-wire column, 128-tick bin) and the parts."""
    gid = B["plane_id"].long()
    wc = torch.round(B["wire_pos"].double() / 16).long()
    tb = torch.floor(B["t_phys"].double() / 128).long()
    return gid, wc, tb


def draw(B, n_units, gen):
    """Target units and the two contexts. Returns (P, unit_of_P, A, Bm, units) with boolean masks
    over tokens; ``units`` are (gid, col, bin) rows, ``unit_of_P`` the unit index of each P token."""
    gid, wc, tb = loc_codes(B)
    code = (gid << 40) | (wc << 20) | (tb + 1000)
    L, linv = torch.unique(code, return_inverse=True)
    Lc = L.cpu().numpy()
    perm = torch.randperm(len(Lc), generator=gen).numpy()
    taken, U = set(), []
    for li in perm:
        g, w, t = int(Lc[li] >> 40), int((Lc[li] >> 20) & 0xFFFFF), int(Lc[li] & 0xFFFFF)
        if any((g, w + a, t + b) in taken for a in range(-2, 3) for b in range(-2, 3)):
            continue
        U.append(li)
        taken.add((g, w, t))
        if len(U) >= n_units:
            break
    dev = gid.device
    U = torch.as_tensor(np.asarray(U, np.int64), device=dev)
    slot = torch.full((len(Lc),), -1, dtype=torch.long, device=dev)
    slot[U] = torch.arange(len(U), device=dev)
    unit_tok = slot[linv]                                     # -1 off-target
    inP = unit_tok >= 0
    r = lambda lo, hi: float(lo + (hi - lo) * torch.rand((), generator=gen))
    rb, ra = r(.05, .25), r(.10, .50)
    if bool(torch.rand((), generator=gen) < 0.5):             # token by token
        u = torch.rand(len(gid), generator=gen).to(dev)
    else:                                                     # location by location
        u = torch.rand(len(Lc), generator=gen).to(dev)[linv]
    Bm = (u < rb) & ~inP
    A = (u >= rb) & (u < rb + ra * (1 - rb)) & ~inP
    Lu = L[U]
    units = torch.stack([Lu >> 40, (Lu >> 20) & 0xFFFFF, (Lu & 0xFFFFF) - 1000], 1)
    return inP, unit_tok, A, Bm, units


@torch.no_grad()
def teacher_target(teacher, B, inP, unit_tok, A, Bm, n_units, gen):
    """Chained PMI per unit from the frozen teacher (nats, uncompressed)."""
    band = B["band_id"].long()
    order = torch.randperm(int(band.max()) + 1, generator=gen).tolist()
    out = torch.zeros(n_units, dtype=torch.float64, device=band.device)
    rev = torch.zeros_like(inP)
    for b in order:
        rows = torch.nonzero(inP & (band == b))[:, 0]
        if len(rows):
            l0 = teacher.rows_loglik(B, Bm | rev, rows)
            l1 = teacher.rows_loglik(B, A | Bm | rev, rows)
            out.index_add_(0, unit_tok[rows], (l1 - l0).double())
        rev = rev | (inP & (band == b))
    return out.float()


class PMIHead(nn.Module):
    """Per unit and context: attention pooling of the context's neighbourhood features (the
    encoder's output, layer-normed), queries per (unit view), relative-position logits and values.
    ``score(rA, rB, rBP) = <W1 rA, W2 (rBP - rB)> / sqrt(k) + b``."""

    def __init__(self, d, k=64, h=128):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.key = nn.Linear(d, h)
        self.val = nn.Linear(d, h)
        self.q = nn.Parameter(torch.randn(3, h) * 0.1)
        self.rel = nn.Sequential(nn.Linear(4 + 9, 64), nn.GELU(), nn.Linear(64, 1 + h))
        self.W1 = nn.Linear(h, k, bias=False)
        self.W2 = nn.Linear(h, k, bias=False)
        self.b = nn.Parameter(torch.zeros(()))
        self.h, self.k = h, k

    def pool(self, feats, B, idx, units):
        """feats (len(idx), d) for tokens ``idx`` -> (U, h); a unit with no neighbour gets zeros."""
        gid, wc, _ = loc_codes(B)
        g, w, t = gid[idx], wc[idx], B["t_phys"][idx].float()
        ug, uw = units[:, 0], units[:, 1]
        ut = units[:, 2].float() * 128 + 64
        dt = (t[None, :] - ut[:, None]) / NB_TICKS                        # (U, N)
        same = g[None, :] == ug[:, None]
        dc = (w[None, :] - uw[:, None]).float() / NB_COLS
        nb = ((g[None, :] // 3) == (ug[:, None] // 3)) & (dt.abs() <= 1) & ((same & (dc.abs() <= 1)) | ~same)
        pair = (g[None, :] % 3) * 3 + (ug[:, None] % 3)
        rel = torch.cat([dt[..., None], same[..., None].float(), torch.where(same, dc, 0)[..., None],
                         (dt.abs())[..., None], F.one_hot(pair, 9).float()], -1)  # (U, N, 13)
        x = self.norm(feats.float())
        kx, vx = self.key(x), self.val(x)                                 # (N, h)
        rr = self.rel(rel)                                                # (U, N, 1+h)
        logit = (self.q[ug % 3] @ kx.T) / math.sqrt(self.h) + rr[..., 0]
        a = logit.masked_fill(~nb, -1e4).softmax(-1) * nb.any(-1, keepdim=True)
        return (a[..., None] * (vx[None] + rr[..., 1:])).sum(1)

    def score(self, rA, rB, rBP):
        return (self.W1(rA) * self.W2(rBP - rB)).sum(-1) / math.sqrt(self.k) + self.b


def compress(t):
    return 4 * torch.asinh(t / 4)


def pmi_loss(model, B, teacher, gen, n_units=64):
    """The PMI term for one event: (loss, diagnostics). ``model`` is the student FMModel."""
    inP, unit_tok, A, Bm, units = draw(B, n_units, gen)
    U = len(units)
    if U == 0 or not bool(A.any()) or not bool(Bm.any()):
        z = sum(p.sum() for p in model.pmi_head.parameters()) * 0
        return z, {}
    y = compress(teacher_target(teacher, B, inP, unit_tok, A, Bm, U, gen))
    at, aw = model._angles(B)
    r = []
    for m in (A, Bm, Bm | inP):
        idx = torch.nonzero(m)[:, 0]
        x, _ = model._encode(B, idx, at[idx], None if aw is None else aw[idx])
        r.append(model.pmi_head.pool(x, B, idx, units))
    s = model.pmi_head.score(*r)
    loss = F.huber_loss(s, y, delta=2.0)
    with torch.no_grad():
        r2 = 1 - ((s - y) ** 2).mean() / y.var().clamp(min=1e-6)
    return loss, {"pmi": loss.detach(), "pmi_r2": r2.detach(), "pmi_target": y.mean().detach()}
