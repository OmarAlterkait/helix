"""What a pretraining step hides: one transform, :func:`hide`, and the step's draw, :func:`draw_mask`.

A hidden region is a union of BOXES in (plane set, wire, drift time). Without detector geometry a
box spanning several views cannot cut their wires consistently, so it spans all of them; that
leaves three families:

  box    one view, ``LOCATION`` x 2**s (16 wires x 128 ticks, doubled s times on both axes);
  slab   every view of a TPC volume, all wires, 128 x 2**s ticks of drift time (every view of a
         volume shares drift time, so a slab hides the same times in all of them);
  view   one whole view of each volume. Always one: hiding two of a volume's three views left
         one, and the reconstruction collapsed (var_expl 0.015 against 0.506 for one).

Every placement is data-independent: boxes lie on a grid at a random offset over the whole
detector -- every position a token could occupy (:func:`helix.model.tokenize.token_grid`), empty
or not -- and per volume they are hidden in a random order until ``ratio`` of the volume's tokens
are (the box crossing it hidden if its midpoint is below: the hidden share is ``ratio`` within
half a box's tokens, short of the whole volume -- below). An empty box is hidden like a full one: its emptiness is part of what is
hidden. A view step ignores ``ratio``.

A volume never loses all its tokens: the box that would complete it is not hidden, and a view
step hides the first view, in its random order, whose hiding leaves the volume a token (any view,
unless the volume's tokens all lie in one). Without that, a scale-3 slab -- a fifth of a volume's
drift -- at a high ratio hid whole volumes, and could hide every volume of an event: a step with
nothing visible, which has no objective and no encoder input.

So a hidden position may hold no token. The FM's objective is the likelihood of the whole hidden
region -- which positions hold a token (existence), which slots of those are occupied, and the
values -- so the empty hidden positions are queried too. They are many (~3 per hidden token on
the f3 corpus), and the existence term is a sum over them, so each step samples them at the rate
that queries about as many as it hides tokens, ``min(1, hidden tokens / hidden empty)``, each
weighted 1 / rate: an unbiased estimate of the sum, at no knob. ``exact`` queries all of them
(evaluation).

The mask is drawn by the model (``FMModel.make_mask``), not by a data transform: it is part of the
objective, the evaluator draws the same masks with a fixed generator, and nothing that reads
features without a mask (probes, the denoiser) sees it.
"""
from __future__ import annotations

from typing import NamedTuple

import torch

from helix.model.tokenize import unpack_cell_key

#: Views (U, V, Y) per TPC volume: a plane gid's volume is ``gid // VIEWS_PER_VOLUME``.
VIEWS_PER_VOLUME = 3

#: A location: 16 wires by the coarsest band's 8 coefficients at level 4 = 128 ticks. A box at
#: scale s is LOCATION x 2**s; a slab is its time extent x 2**s.
LOCATION = (16, 128)

FAMILIES = ("box", "slab", "view")


class Mask(NamedTuple):
    """A step's hidden region: ``tokens`` (N,) bool, the hidden tokens; ``empty`` the queried
    hidden EMPTY positions, ``(row, wire block, tick block)`` into the batch's ``grid_*`` tables, or
    None for a region drawn among the tokens (no existence term); ``w_empty`` the weight of each
    (1 / the rate it was sampled at)."""
    tokens: torch.Tensor
    empty: tuple | None = None
    w_empty: float = 1.0


def check_policy(p_view, p_slab, max_scale, ratio_lo, ratio_hi):
    """Refuse a masking policy :func:`draw_mask` cannot draw from (at build, not on the first step)."""
    if not (0.0 <= p_view and 0.0 <= p_slab and p_view + p_slab <= 1.0):
        raise ValueError(f"p_view={p_view}, p_slab={p_slab}: need p_view, p_slab >= 0 and p_view + p_slab <= 1")
    if int(max_scale) != max_scale or max_scale < 0:
        raise ValueError(f"max_scale={max_scale}: a non-negative integer")
    if not 0.0 <= ratio_lo <= ratio_hi <= 1.0:
        raise ValueError(f"ratio_lo={ratio_lo}, ratio_hi={ratio_hi}: need 0 <= ratio_lo <= ratio_hi <= 1")


def _rng(B, gen):
    """``(device, generator or None)``: ``gen`` if it lives on the batch's device, else the global RNG."""
    dev = B["plane_id"].device
    return dev, (gen if gen is not None and gen.device.type == dev.type else None)


def draw_mask(B, *, p_view, p_slab, max_scale, ratio_lo, ratio_hi, gen=None):
    """One step's :class:`Mask`: a view step with probability ``p_view``, a slab step with
    ``p_slab``, a box step otherwise; a box or slab step draws its hidden share uniformly from
    [``ratio_lo``, ``ratio_hi``] and its scale uniformly from 0..``max_scale``."""
    dev, g = _rng(B, gen)
    u = float(torch.rand((), generator=g, device=dev))
    if u < p_view:
        return hide(B, "view", gen=gen)
    r = ratio_lo + (ratio_hi - ratio_lo) * float(torch.rand((), generator=g, device=dev))
    s = int(torch.randint(0, int(max_scale) + 1, (), generator=g, device=dev))
    return hide(B, "slab" if u < p_view + p_slab else "box", r, s, gen=gen)


def hide(B, family, ratio=0.75, scale=0, gen=None, exact=False):
    """The :class:`Mask` of one draw of ``family`` (:data:`FAMILIES`) over the batch ``B`` (its
    tokens' ``cell_key`` and the tokenizer's ``grid_*`` tables).

    ``ratio`` of each volume's tokens are hidden in boxes of ``scale``, drawn without looking at
    the tokens (module docstring); a view step hides one view of each volume. Every position of a
    hidden box is hidden; the empty ones are sampled for the existence term (all of them if
    ``exact``)."""
    if family not in FAMILIES:
        raise ValueError(f"mask family must be one of {FAMILIES}, got {family!r}")
    dev, g = _rng(B, gen)
    gid = B["grid_gid"].to(dev).long()
    nwb = B["grid_nwb"].to(dev).long()
    gt = B["grid_t"].to(dev).double()
    gw = B["grid_wire"].to(dev).double()
    G, T = gt.shape
    W = gw.shape[0]
    vol = torch.div(gid, VIEWS_PER_VOLUME, rounding_mode="floor")
    _, wb, tb = unpack_cell_key(B["cell_key"].to(dev))
    o = torch.argsort(gid)
    row = o[torch.searchsorted(gid[o], B["plane_id"].to(dev).long())]     # each token's grid row
    valid = (torch.arange(W, device=dev)[None, :, None] < nwb[:, None, None]).expand(G, W, T)

    if family == "view":
        plane = torch.zeros(G, dtype=torch.bool, device=dev)
        held_rows = torch.bincount(row, minlength=G)
        for v in torch.unique(vol).tolist():
            rows = torch.nonzero(vol == v)[:, 0]
            perm = rows[torch.randperm(rows.numel(), generator=g, device=dev)]
            # the first view, in a random order, whose hiding leaves the volume a token
            left = held_rows[rows].sum() - held_rows[perm]
            plane[perm[int(torch.argmax((left > 0).to(torch.uint8)))]] = True
        hidden = valid & plane[:, None, None]
    else:
        bt = float(LOCATION[1] << int(scale))
        it = torch.floor((gt + float(torch.rand((), generator=g, device=dev)) * bt) / bt).long()
        it = it - it.min()                                                  # (G, T) time box
        nt = int(it.max()) + 1
        if family == "box":
            bw = float(LOCATION[0] << int(scale))
            iw = torch.floor((gw + float(torch.rand((), generator=g, device=dev)) * bw) / bw).long()
            key = (torch.arange(G, device=dev)[:, None, None] * (int(iw.max()) + 1)
                   + iw[None, :, None]) * nt + it[:, None, :]               # (plane, wire box, time box)
        else:
            key = (vol[:, None, None] * nt + it[:, None, :]).expand(G, W, T)  # (volume, time box)
        hidden = torch.zeros(G, W, T, dtype=torch.bool, device=dev)
        tkey, tvol = key[row, wb, tb], vol[row]
        for v in torch.unique(vol).tolist():
            pos = valid & (vol == v)[:, None, None]
            boxes, inv = torch.unique(key[pos], return_inverse=True)
            mine = tkey[tvol == v]
            cnt = torch.bincount(torch.searchsorted(boxes, mine), minlength=boxes.numel())
            order = torch.randperm(boxes.numel(), generator=g, device=dev)
            c = cnt[order].cumsum(0)
            h = torch.zeros(boxes.numel(), dtype=torch.bool, device=dev)
            # the box that would complete the volume never is: a volume keeps a visible token
            h[order] = ((c - cnt[order] / 2) < float(ratio) * mine.numel()) & (c < mine.numel())
            hidden[pos] = h[inv]

    tokens = hidden[row, wb, tb]
    held = torch.zeros(G, W, T, dtype=torch.bool, device=dev)
    held[row, wb, tb] = True
    cand = hidden & ~held
    rate = 1.0
    if not exact:
        n_e = int(cand.sum())
        rate = min(1.0, max(int(tokens.sum()), 1) / max(n_e, 1))
        if rate < 1.0:
            cand &= torch.rand(G, W, T, generator=g, device=dev) < rate
    return Mask(tokens, cand.nonzero(as_tuple=True), 1.0 / rate)
