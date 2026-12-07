"""Held-out nats: the FM's own objective on fixed held-out events under fixed masks.

Every checkpoint is scored on the same ``n_events`` events of its corpus's ``probe`` role (the
first ones, in the dataset's order) under the same masks per event, so a difference between
checkpoints is the model's -- no mask luck, no batch luck, no data order:

  block75   75 % of the tokens hidden in whole location blocks drawn AMONG the tokens (the masking
            before helix.model.mask, kept here as it was so the number stays comparable with every
            run scored on it: :func:`location_blocks`), seed ``1000 + i``; content only;
  view      one whole view per volume (:func:`helix.model.mask.hide` ``"view"``, seed ``2000 + i``:
            the same views the earlier plane mask drew, so its content stays comparable too);
  box75     75 % of each volume's tokens in single-view location boxes (``"box"``, scale 0), seed
            ``4000 + i``;
  slab75    75 % of each volume's tokens in 128-tick drift-time slabs across its views (``"slab"``,
            scale 0), seed ``3000 + i``.

view, box75 and slab75 are drawn without looking at the tokens, and EVERY empty position they hide
is queried, so their existence term is exact, not sampled.

The number is the training objective: nats per occupied hidden slot, ``exist`` (the existence
map's: a model with the existence head, a mask with empty positions; else None), ``occ`` and
``val``; ``content = occ + val``, ``total = exist + content``. Runs that tokenize alike see
identical tokens and masks, so their numbers pair.

Beside them, ``none``: what the slot terms lose by being independent. Given that a hidden token
exists, at least one of its slots is occupied, but independent slot probabilities put ``P0 = prod
(1 - p_slot)`` on none being; ``none`` is ``-sum log(1 - P0)`` over the hidden tokens in the same
unit (what conditioning on existence would remove), ``p_none`` the mean ``P0``.

Part of it no model can remove: the noise. :data:`NOISE_FLOOR` is that part, measured on these 60
events and masks (the loss of the exact noise posterior, 1,024 noise realisations per event;
``f3train/noise_floor``, 2026-12): content block75 3.23 nats (occ 1.12, val 2.10), view 3.25. A
result reports ``reducible = content - floor`` beside it; widths and training lengths compare on
it. The existence map's floor (``exist``; the same 1,024 realisations, 2026-12-07) is 0.104 nats on
view, box75 and slab75 alike, three quarters of it at positions with no signal (where a noise token
may or may not appear); ``exist_reducible = exist - exist floor``.
"""

from __future__ import annotations

import numpy as np

#: The noise floor of the held-out masks on coeff_tpc_f3 (60 probe events, ``basis_digest``
#: b24257cf...): the nats per occupied hidden slot of the exact noise posterior. ``total`` is the
#: content's (occ + val; ``range``: its stated uncertainty, the spread of the extrapolation in the
#: number of noise realisations); ``exist`` the existence map's (Miller-Madow binary entropy of each
#: hidden position's existence over 1,024 realisations; 0.1038-0.1042 from 128 to 1,024).
NOISE_FLOOR = {
    "block75": dict(total=3.226, occ=1.123, val=2.103, range=(3.177, 3.264)),
    "view": dict(total=3.247, occ=1.138, val=2.109, range=(3.198, 3.284), exist=0.1042),
    "box75": dict(exist=0.1039),
    "slab75": dict(exist=0.1042),
}
#: The corpus the floor was measured on; a run on another reports no reducible loss.
FLOOR_BASIS = "b24257cf5d4949f3f686f5be29c4b97cc7b45ac9822319d43b556fe70170c266"
N_EVENTS = 60
MASKS = ("block75", "view", "box75", "slab75")


def location_blocks(B, ratio, offset, gen):
    """block75's mask: ``ratio`` of the tokens hidden in whole location blocks (16 wires x 128
    ticks of one view, on a grid shifted by ``offset`` (2,) in [0, 1) of a block) that hold tokens,
    drawn in a random order until that share is hidden (the block crossing it if its midpoint is
    below). The masking of every run before helix.model.mask, unchanged."""
    import torch
    from helix.model.mask import LOCATION
    bw, bt = LOCATION
    off = offset.to(device=B["plane_id"].device, dtype=torch.float64)
    w = torch.div(B["wire_pos"].double() + off[0] * bw, bw, rounding_mode="floor").long()
    t = torch.div(B["t_phys"].double() + off[1] * bt, bt, rounding_mode="floor").long()
    _, inv, cnt = torch.unique(torch.stack([B["plane_id"].long(), w, t], 1), dim=0,
                               return_inverse=True, return_counts=True)
    order = torch.randperm(cnt.numel(), generator=gen, device=cnt.device)
    c = cnt[order].cumsum(0)
    hide = torch.zeros(cnt.numel(), dtype=torch.bool, device=cnt.device)
    hide[order] = (c - cnt[order] / 2) < ratio * B["plane_id"].shape[0]
    return hide[inv]


def fixed_masks(B, i):
    """``{mask: Mask}``: event ``i``'s held-out masks over its tokens ``B``
    (:class:`helix.model.mask.Mask`; block75's has no empty positions)."""
    import torch
    from helix.model.mask import Mask, hide
    g = torch.Generator().manual_seed(1000 + i)
    G = lambda s: torch.Generator().manual_seed(s + i)
    return {"block75": Mask(location_blocks(B, 0.75, torch.rand(2, generator=g, dtype=torch.float64), g)),
            "view": hide(B, "view", gen=G(2000), exact=True),
            "box75": hide(B, "box", 0.75, 0, gen=G(4000), exact=True),
            "slab75": hide(B, "slab", 0.75, 0, gen=G(3000), exact=True)}


def held_out_dataset(run, corpus=None):
    """``(dataset, info)``: the probe role of ``run``'s corpus (its coefficients only), found at
    this site and held to the run's recorded identity (:func:`helix.eval._corpus`)."""
    from helix.eval import _corpus
    from helix.eval.events import identity
    ds, info = _corpus(run, corpus, modalities=("coeff",))
    return ds, dict(info, basis_digest=identity(ds)["basis_digest"])


def held_out_events(ds, tokenizer, n_events=N_EVENTS, rejected=None):
    """The first ``n_events`` positions of ``ds`` tokenized by ``tokenizer``, each ``(position,
    batch, masks)`` on the CPU (:func:`helix.eval.events.events`); a position the dataset rejects
    is skipped (appended to ``rejected``)."""
    import torch
    from helix.eval.events import events
    return [(ev.index, ev.batch, fixed_masks(ev.batch, ev.index))
            for ev in events(ds, tokenizer, torch.device("cpu"), range(min(int(n_events), len(ds))), rejected)]


def nats(model, events, device):
    """``{mask: {total, content, exist, occ, val, n_occ, none, p_none}}``: ``model``'s nats per
    occupied hidden slot over ``events`` (:func:`held_out_events`), summed over the events before
    dividing (module docstring)."""
    import torch
    import torch.nn.functional as F
    from helix.eval.events import autocast
    from helix.model.loss import cat_head_sparse

    acc = {k: np.zeros(6) for k in MASKS}          # occ, val, n, exist, none, sum P0
    ntok = {k: 0 for k in MASKS}
    scored = {k: False for k in MASKS}
    for _, B, M in events:
        Bd = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in B.items()}
        for k, mk in M.items():
            ex = model.existence and mk.empty is not None
            empty = model.empty_queries(Bd, tuple(x.to(device) for x in mk.empty)) if ex else None
            with torch.no_grad(), autocast(device):
                feat, rows = model.forward_feat(Bd, mk.tokens.to(device), masked_only=True, empty=empty)
                feat = feat.float()
                nr = rows.numel()
                occ, val, n = cat_head_sparse(model, feat[:nr], Bd, rows)
                e = model.exist_nats(feat[:nr], feat[nr:], mk.w_empty) if ex else 0.0
                logit = (model.occ_head(feat[:nr]) * model.readout_mult).float()
                logp0 = (F.logsigmoid(-logit) * Bd["valid"][rows]).sum(1)      # log P(no slot occupied)
                lp = logp0.clamp(max=-1e-7)                                     # P0 -> 1: 16 nats, not inf
                none = -torch.where(lp < -0.693, torch.log1p(-lp.exp()), torch.log(-torch.expm1(lp)))
            acc[k] += [float(occ), float(val), float(n), float(e), float(none.sum()), float(logp0.exp().sum())]
            ntok[k] += nr
            scored[k] = ex
    out = {}
    for k, a in acc.items():
        content = (a[0] + a[1]) / a[2]
        ex = a[3] / a[2] if scored[k] else None
        out[k] = dict(total=content + (ex or 0.0), content=content, exist=ex, occ=a[0] / a[2], val=a[1] / a[2],
                      n_occ=a[2], none=a[4] / a[2], p_none=a[5] / max(ntok[k], 1))
    return out


def reducible(result, basis_digest):
    """``result`` (:func:`nats`) with ``reducible = content - floor`` and ``exist_reducible = exist -
    exist floor`` per mask that has the measured floor, or ``None`` when the events are not the ones
    the floor was measured on (another corpus, or not 60 events) or the term was not scored."""
    out = {}
    on = basis_digest == FLOOR_BASIS
    for k, r in result.items():
        f, fe = (NOISE_FLOOR.get(k, {}).get(x) if on else None for x in ("total", "exist"))
        out[k] = dict(r, floor=f, reducible=r["content"] - f if f is not None else None,
                      exist_floor=fe, exist_reducible=r["exist"] - fe if fe is not None and r.get("exist") is not None else None)
    return out


def evaluate_heldout(paths, *, n_events=N_EVENTS, corpus=None, device=None, log=print):
    """Held-out nats of every checkpoint in ``paths`` (run directories or weight files) on the same
    events and masks (the first one's corpus and tokenizer; every other must tokenize alike).
    Returns ``{"events": ..., "results": {path: {mask: {...}}}}``; the reducible loss is reported
    only on the events the floor was measured on (:data:`N_EVENTS` events of coeff_tpc_f3)."""
    import torch
    from helix.provenance import provenance
    from helix.model.checkpoint import load_run

    paths = [str(p) for p in paths]
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    first = load_run(paths[0], device="cpu")
    ds, info = held_out_dataset(first, corpus)
    info["rejected"] = []
    events = held_out_events(ds, first.tokenizer, n_events, info["rejected"])
    floor_ok = info["basis_digest"] == FLOOR_BASIS and int(n_events) == N_EVENTS and not info["rejected"]
    log(f"[helix.eval heldout] {len(events)} events of {info['resolved']} ({info['check']}); "
        f"tokens median {int(np.median([B['plane_id'].shape[0] for _, B, _ in events]))}")
    res = {}
    for p in paths:
        run = load_run(p, device=dev)
        if run.tokenizer != first.tokenizer:
            raise ValueError(f"{p} tokenizes as {run.tokenizer}, {paths[0]} as {first.tokenizer}: "
                             f"held-out nats pair only on identical tokens")
        r = nats(run.model, events, dev)
        res[p] = dict(reducible(r, info["basis_digest"] if floor_ok else None), run=run.provenance)
        log(f"  {p}: " + ", ".join(f"{k} " + " ".join(f"{t} {r[k][t]:.4f}" for t in ("exist", "occ", "val")
                                                       if r[k][t] is not None) for k in MASKS))
        del run
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return dict(n_events=len(events), corpus=info, tokenizer=str(first.tokenizer), floor=NOISE_FLOOR if floor_ok else None,
                code=provenance(), results=res)
