"""Evaluating a trained run: one library, one entry point.

An FM checkpoint is scored three ways, each on fixed events so two checkpoints pair:

    python -m helix.eval heldout FM_RUN [FM_RUN ...] --out h.json     # held-out nats (helix.eval.heldout)
    scripts/card.sh FM_RUN card.json                                    # the probe card (helix.eval.card)
    python -m helix.eval pairs CARD_A.work CARD_B.work                  # two cards, paired

* held-out nats: the training objective on 60 probe events under fixed masks, reported as the
  reducible loss above the measured noise floor (:data:`helix.eval.heldout.NOISE_FLOOR`);
* the probe card: linear (headline) and MLP heads for particle type and PID on frozen final-layer
  features, fit on 2,000 fixed training events and scored on 200 probe events, as balanced
  accuracy and as headroom between the untrained encoder and a fine-tuned one; the along-wire
  probe beside it is a diagnostic only (its pretraining-seed spread is larger than any width
  effect).

A denoiser run is scored on its corpus's probe events:

    python -m helix.eval DENOISER_RUN --out e.json
    python -m helix.eval compare --a A.windows.npz [A2 ...] [--b B.windows.npz ...] --out d.json

-- detection on the windows (the presence log-odds against the fit-free amplitude, on identical
windows; the headline is the LAUC, the efficiency averaged over log-FPR in [1e-3, 1e-1]) and per
cell, charge accuracy in bins of the predicted charge, and the presence calibration, on the
natural covered cells (:mod:`helix.eval.denoise`).

A run is a pimm run directory (its ``model/last``) or one checkpoint inside it. Everything else
comes from the run: the events are its config's corpus restricted to the ``probe`` role of its
holdout -- every probe event is scored, except one the dataset rejects (its truth off its planes;
recorded under ``rejected``) -- tokenized as its FM run tokenizes (:mod:`helix.eval.events`).

A run records absolute paths -- its corpus, a denoiser's FM run -- and a run trained at another
site names paths this one does not have. Both are found here (:func:`helix.data.verify.
resolve_corpus`, :func:`resolve_exp`) or given (``corpus``, ``fm``), and the corpus is held to
the run's recorded identity (a different ``basis_digest`` is refused). The JSON records what was
evaluated: ``run`` (the run's provenance), ``corpus`` (recorded and resolved path, the identity
check, the evaluated shards' ``basis_digest``), ``fm`` (likewise), ``truth`` (the per-sample charge
cut the cells truth carries) and ``code``.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass

__all__ = ["Context", "evaluate", "resolve_exp"]


@dataclass
class Context:
    """What the denoiser's metric is built from: the run (its tokenizer), the predictor, the
    window seed, the bootstrap and the per-cell sampling (:mod:`helix.eval.denoise`)."""
    run: object
    denoiser: object                 # predict(event, keys) -> (y, logit[, q_mean[, y_sd]])
    presence_q: float                # the presence label, q > presence_q (e-): the run's support_min_q
    seed: int = 0
    n_boot: int = 200
    level: float = 0.95              # the bootstrap interval's coverage
    dump_cells: str = None           # a directory for each event's per-cell outputs, or None


def resolve_exp(recorded, *, override=None):
    """``(path, note)``: a run path another run recorded (a denoiser's ``model.fm``), at THIS
    site. In order: ``override``; the recorded path, if it exists; the same path relative to
    another site's ``HELIX_EXP`` (``helix/sites/*.yaml``) under this site's -- an S3DF
    ``/sdf/.../exp/helix/fm_cooldown`` is NERSC's ``$HELIX_EXP/fm_cooldown``."""
    from helix import paths

    if override:
        if not os.path.exists(str(override)):
            raise FileNotFoundError(f"--fm {override}: no such run or checkpoint")
        return str(override), "given"
    recorded = str(recorded)
    if os.path.exists(recorded):
        return recorded, "as recorded"
    try:
        here, _ = paths.resolve("HELIX_EXP")
    except paths.SiteError:
        here = None
    for site in paths.available_sites():
        base = os.path.expandvars(str((paths._read_profile(site).get("roots") or {}).get("HELIX_EXP") or ""))
        if not base or "$" in base or here is None:
            continue
        rel = os.path.relpath(recorded, base)
        if not rel.startswith("..") and (here / rel).exists():
            return str(here / rel), f"relocated from {site}'s HELIX_EXP"
    raise FileNotFoundError(f"{recorded}: not at this site, and not under another site's HELIX_EXP that "
                            f"maps onto this one's ({here}); pass its location (--fm)")


def _corpus(run, override, role="probe", modalities=("coeff", "cells")):
    """The run's corpus at this site, held to its recorded identity: ``(dataset, info)``, the
    dataset its ``role`` with ``modalities`` (:func:`helix.eval.events.dataset`)."""
    from helix.data.verify import resolve_corpus
    from helix.eval.events import dataset

    d = run.config["data"]["train"]
    root, check = resolve_corpus(d["data_root"], override=override,
                                 identity=(run.provenance.get("corpus") or {}).get("identity"),
                                 dataset_name=d.get("dataset_name", "sim_wire"), split=d.get("split"))
    return dataset(run, root, role, modalities), dict(recorded=d["data_root"], resolved=root, check=check)


def _score(run, ds, metric, max_events, log):
    """Feed the probe events at the first ``max_events`` positions to ``metric``, a position the
    dataset rejects skipped (:func:`helix.eval.events.events`); ``(n_scored, rejected positions,
    identity)``."""
    from helix.eval.events import events, identity

    n = len(ds) if not max_events else min(int(max_events), len(ds))
    if not n:
        raise ValueError(f"{run.provenance['run']}: the probe split of the run's corpus is empty")
    import time
    dev = next(run.model.parameters()).device
    rejected, k, t0 = [], 0, time.time()
    for ev in events(ds, run.tokenizer, dev, range(n), rejected=rejected):
        metric.add(ev)
        k += 1
        if ev.index % 100 == 0 or ev.index + 1 == n:
            log(f"  event {ev.index + 1}/{n} ({time.time() - t0:.0f} s)")
    if rejected:
        log(f"  rejected (truth off its planes, not scored): positions {rejected}")
    return k, rejected, identity(ds)


def _record(run, n, rejected, ident, corpus, seed, n_boot):
    from helix.provenance import provenance
    return dict(run=run.provenance, tokenizer=asdict(run.tokenizer), n_events=n, rejected=rejected, seed=seed,
                n_boot=n_boot, code=provenance(), corpus=dict(corpus, basis_digest=ident["basis_digest"]),
                truth=dict(q_cut=ident["truth_q_cut"], q_cut_source=ident["truth_q_cut_source"]))


def _load(path, fm, device):
    """``(predict, fm record)``: :func:`helix.eval.denoise.load_denoiser` on the denoiser run at
    ``path``, its FM run found at this site (:func:`resolve_exp`)."""
    import json

    from helix.eval.denoise import load_denoiser
    from helix.model.checkpoint import run_dir

    recorded = (json.load(open(os.path.join(run_dir(path), "resolved_config.json"))).get("model") or {}).get("fm")
    fm_path, fm_note = resolve_exp(recorded, override=fm) if recorded or fm else (None, "none recorded")
    predict, _ = load_denoiser(path, device, fm=fm_path)
    return predict, dict(recorded=recorded, resolved=fm_path, note=fm_note)


def evaluate(path, *, corpus=None, fm=None, max_events=None, seed=0, n_boot=200,
             level=0.95, dump_cells=None, device=None, log=print):
    """Score the fine-tuned denoiser at ``path`` on its own probe events; returns the results as
    one JSON-able dict, the window scores under ``metrics.denoise._windows``; ``dump_cells`` a
    directory for each event's per-cell outputs (:meth:`helix.eval.denoise.Denoise.dump`). A cell
    is charged above the run's own presence threshold (its head's ``support_min_q``)."""
    from helix.eval.denoise import Denoise

    predict, fmrec = _load(path, fm, device)
    run = predict.run
    ds, cinfo = _corpus(run, corpus)
    log(f"[helix.eval] {run.provenance['run']} weights={run.provenance['weights']} step={run.provenance['step']}"
        f" corpus={cinfo['resolved']} ({cinfo['check']}) fm={fmrec['resolved']} ({fmrec['note']})")
    presence_q = float(run.model.head.support_min_q)
    m = Denoise(Context(run, predict, presence_q, seed, n_boot, float(level), dump_cells))
    n, rejected, ident = _score(run, ds, m, max_events, log)
    out = _record(run, n, rejected, ident, cinfo, seed, n_boot)
    out.update(fm=fmrec, presence_q=presence_q, level=float(level), dump_cells=dump_cells,
               metrics={"denoise": m.result()})
    return out

