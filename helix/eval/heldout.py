"""Held-out nats: the FM's own objective on fixed held-out events under fixed masks.

Every checkpoint is scored on the same ``n_events`` events of its corpus's ``probe`` role (the
first ones, in the dataset's order) under the same two masks per event, so a difference between
checkpoints is the model's -- no mask luck, no batch luck, no data order:

  block75   75 % of the tokens hidden in whole location blocks (:func:`helix.model.fm.block_mask`,
            ``block_scales`` 0), the grid offset and the block order seeded by the event
            (``1000 + i``);
  view      one whole view per volume (:func:`helix.model.fm.make_mask` ``"plane"``, seed
            ``2000 + i``).

The number is the training objective: nats per occupied hidden slot, occupancy (``occ``) plus
value (``val``). Runs that tokenize alike see identical tokens and masks, so their numbers pair.

Part of it no model can remove: the noise. :data:`NOISE_FLOOR` is that part, measured on these 60
events and masks (the loss of the exact noise posterior, 1,024 noise realisations per event;
``f3train/noise_floor``, 2026-12): block75 3.23 nats (occ 1.12, val 2.10), view 3.25. A result
reports ``reducible = total - floor`` beside the total; widths and training lengths compare on
it.
"""

from __future__ import annotations

import numpy as np

#: The noise floor of the held-out masks on coeff_tpc_f3 (60 probe events, ``basis_digest``
#: b24257cf...): the nats per occupied hidden slot of the exact noise posterior. ``range``: its
#: stated uncertainty (the spread of the extrapolation in the number of noise realisations).
NOISE_FLOOR = {
    "block75": dict(total=3.226, occ=1.123, val=2.103, range=(3.177, 3.264)),
    "view": dict(total=3.247, occ=1.138, val=2.109, range=(3.198, 3.284)),
}
#: The corpus the floor was measured on; a run on another reports no reducible loss.
FLOOR_BASIS = "b24257cf5d4949f3f686f5be29c4b97cc7b45ac9822319d43b556fe70170c266"
N_EVENTS = 60
MASKS = ("block75", "view")


def fixed_masks(B, i):
    """``{mask: bool tensor}``: event ``i``'s two held-out masks over its tokens ``B``."""
    import torch
    from helix.model.fm import block_mask, make_mask
    g = torch.Generator().manual_seed(1000 + i)
    blk = block_mask(B, 0.75, 0, torch.rand(2, generator=g, dtype=torch.float64), g)
    pln = make_mask(B, "plane", 0.75, 1, gen=torch.Generator().manual_seed(2000 + i))
    return {"block75": blk, "view": pln}


def held_out_dataset(run, corpus=None):
    """``(dataset, info)``: the probe role of ``run``'s corpus (its coefficients only), found at
    this site and held to the run's recorded identity (:func:`helix.data.verify.resolve_corpus`)."""
    from helix.data import CoeffTPCDataset
    from helix.data.verify import resolve_corpus
    from helix.eval.events import identity

    d = run.config["data"]["train"]
    root, check = resolve_corpus(d["data_root"], override=corpus,
                                 identity=(run.provenance.get("corpus") or {}).get("identity"),
                                 dataset_name=d.get("dataset_name", "sim_wire"), split=d.get("split"))
    ds = CoeffTPCDataset(data_root=root, split=d.get("split", ""), dataset_name=d.get("dataset_name", "sim_wire"),
                         modalities=("coeff",), holdout=d.get("holdout"), split_role="probe")
    return ds, dict(recorded=d["data_root"], resolved=root, check=check, basis_digest=identity(ds)["basis_digest"])


def held_out_events(ds, tokenizer, n_events=N_EVENTS, rejected=None):
    """The first ``n_events`` positions of ``ds`` tokenized by ``tokenizer``, each ``(position,
    batch, masks)`` on the CPU; a position the dataset rejects is skipped (appended to
    ``rejected``)."""
    import torch
    from helix.model.tokenize import CoeffTokenize

    tok = CoeffTokenize(part="coeff", cfg=tokenizer)
    read = getattr(ds, "_get_data", None) or ds.get_data
    out = []
    for i in range(min(int(n_events), len(ds))):
        s = read(i)
        if s is None:
            if rejected is not None:
                rejected.append(i)
            continue
        c = tok(dict(s))["coeff"]
        B = {k: torch.as_tensor(v) for k, v in c.items() if isinstance(v, np.ndarray)}
        B["n_cells"] = B["plane_id"].shape[0]
        out.append((i, B, fixed_masks(B, i)))
    return out


def nats(model, events, device):
    """``{mask: {total, occ, val, n_occ}}``: ``model``'s nats per occupied hidden slot over
    ``events`` (:func:`held_out_events`), summed over the events before dividing."""
    import torch
    from helix.eval.recon import autocast
    from helix.model.loss import cat_head_sparse

    acc = {k: np.zeros(3) for k in MASKS}
    for _, B, M in events:
        Bd = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in B.items()}
        for k, mk in M.items():
            with torch.no_grad(), autocast(device):
                feat, rows = model.forward_feat(Bd, mk.to(device), masked_only=True)
                occ, val, n = cat_head_sparse(model, feat.float(), Bd, rows)
            acc[k] += [float(occ), float(val), float(n)]
    return {k: dict(total=(a[0] + a[1]) / a[2], occ=a[0] / a[2], val=a[1] / a[2], n_occ=a[2])
            for k, a in acc.items()}


def reducible(result, basis_digest):
    """``result`` (:func:`nats`) with ``reducible = total - floor`` per mask, or ``None`` when the
    events are not the ones the floor was measured on (another corpus, or not 60 events)."""
    out = {}
    for k, r in result.items():
        f = NOISE_FLOOR[k]
        ok = basis_digest == FLOOR_BASIS
        out[k] = dict(r, floor=f["total"] if ok else None,
                      reducible=r["total"] - f["total"] if ok else None)
    return out


def evaluate_heldout(paths, *, n_events=N_EVENTS, corpus=None, device=None, log=print):
    """Held-out nats of every checkpoint in ``paths`` (run directories or weight files) on the same
    events and masks (the first one's corpus and tokenizer; every other must tokenize alike).
    Returns ``{"events": ..., "results": {path: {mask: {...}}}}``; the reducible loss is reported
    only on the events the floor was measured on (:data:`N_EVENTS` events of coeff_tpc_f3)."""
    import torch
    from helix.integrations._bootstrap import provenance
    from helix.model.checkpoint import load_run

    paths = [str(p) for p in paths]
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    first = load_run(paths[0], device="cpu")
    ds, info = held_out_dataset(first, corpus)
    info["rejected"] = []
    events = held_out_events(ds, first.tokenizer, n_events, info["rejected"])
    floor_ok = info["basis_digest"] == FLOOR_BASIS and int(n_events) == N_EVENTS and not info["rejected"]
    log(f"[helix.eval heldout] {len(events)} events of {info['resolved']} ({info['check']}); "
        f"tokens median {int(np.median([B['n_cells'] for _, B, _ in events]))}")
    res = {}
    for p in paths:
        run = load_run(p, device=dev)
        if run.tokenizer != first.tokenizer:
            raise ValueError(f"{p} tokenizes as {run.tokenizer}, {paths[0]} as {first.tokenizer}: "
                             f"held-out nats pair only on identical tokens")
        r = nats(run.model, events, dev)
        res[p] = dict(reducible(r, info["basis_digest"] if floor_ok else None), run=run.provenance)
        log(f"  {p}: " + ", ".join(f"{k} {r[k]['total']:.4f}" for k in MASKS))
        del run
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return dict(n_events=len(events), corpus=info, tokenizer=str(first.tokenizer), floor=NOISE_FLOOR if floor_ok else None,
                code=provenance(), results=res)
