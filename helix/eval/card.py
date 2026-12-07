"""The probe card of an FM checkpoint: what a frozen encoder knows about the particles.

Stages, each resumable (a stage whose output exists is skipped), all under one work directory;
``scripts/card.sh`` runs them on one node (extraction over several processes, the uprobe beside it):

    extract   the final-layer features of the label rows of every card event (:func:`extract`; one
              share of the events per rank)  -> WORK/feat/
    fit       linear and MLP heads for particle type (``motif``) and ``pid`` (:func:`fit`)
                                             -> WORK/labels.json, WORK/pred_<arm>_<task>_s<seed>.npy
    uprobe    the along-wire probe (:class:`helix.eval.probe.UProbe`; a diagnostic, never a
              ranking: its pretraining-seed spread is +-0.03) on probe events (:func:`uprobe`)
                                             -> WORK/uprobe.json
    assemble  the card                       -> OUT.json (:func:`assemble`)

Events, fixed for every checkpoint so cards pair:

  fit   the first :data:`S_FIT` of ``default_rng(7).permutation`` of the train role of the corpus
        holdout -- events the FM pretrained on (its inputs only; no label is used in pretraining);
        id ``100000 + j``; at most :data:`CAP_FIT` rows each;
  test  probe-role positions :data:`S_TEST` (200 events), at most :data:`CAP_TEST` rows each.

Rows: the particle-label rows -- signal cells a token covers, with a motif or pid class
(:func:`helix.data.cells.cell_class`); the covering token's features plus the aux columns
(:func:`helix.model.cells_join.cell_inputs`) -- a uniform sample per event under ``[0, id, 3]``. Heads: :func:`helix.eval.probe.fit_probe`, one linear layer
(``*_lin``, the headline) or the MLP (``*_mlp``), balanced accuracy on the test events with its
event-bootstrap interval. ``baselines`` adds the same heads on an untrained encoder of the
architecture (seed 0) and on the raw tokenizer inputs: once per architecture, not per checkpoint.

Headroom (:func:`headroom`): ``(score - floor) / (ceiling - floor)`` with the floor the card of
the untrained encoder of the run's own width (:data:`FLOOR`) and :data:`CEILING` the d768 encoder
fine-tuned on the same rows (provisional: the PID ceiling was still rising). A width with no
measured floor gets no headroom. Two cards of the same corpus pair event
by event (:func:`paired`).
"""

from __future__ import annotations

import glob
import json
import os
import time

import numpy as np

S_FIT, S_TEST, CAP_FIT, CAP_TEST, OFF, PERM_SEED = 2000, (1820, 2020), 2500, 4000, 100000, 7
TASKS = ("motif", "pid")
#: arm -> (feature block, linear head)
ARMS = {"final_lin": ("final", True), "final_mlp": ("final", False)}
BASELINE_ARMS = {"unt_lin": ("unt", True), "unt_mlp": ("unt", False), "raw_lin": ("raw", True), "raw_mlp": ("raw", False)}


def _floor(motif_lin, motif_mlp, pid_lin, pid_mlp, uprobe):
    return {"motif/final_lin": motif_lin, "motif/final_mlp": motif_mlp, "pid/final_lin": pid_lin,
            "pid/final_mlp": pid_mlp, "uprobe/trained_r2": uprobe}


#: The card's floor per width ``d``: the architecture untrained (seed 0; the ``unt_*`` arms of
#: ``card.sh --baselines``) and the uprobe of that encoder, measured 2026-12-07
#: (``/pscratch/sd/o/oalter/helix_work/consolidate-code/floors``; d768 reproduces
#: ``probe3d/floor.json`` to 0.001). The floor rises with width.
FLOOR = {512: _floor(0.3914, 0.5687, 0.4095, 0.5859, 0.0435),
         768: _floor(0.4005, 0.5721, 0.4281, 0.5907, 0.0509),
         1024: _floor(0.4058, 0.5743, 0.4412, 0.5926, 0.0591),
         1536: _floor(0.4131, 0.5756, 0.4573, 0.5951, 0.0726)}
#: The card's ceiling: the d768 encoder fine-tuned on the same fit rows, scored on the same test
#: rows (``probe3d/ceil.json``); provisional.
CEILING = {"motif/final_lin": 0.9472, "motif/final_mlp": 0.9472, "pid/final_lin": 0.9133,
           "pid/final_mlp": 0.9133, "uprobe/trained_r2": 0.7857}


def default_corpus():
    """The card's events: the corpus with its 1 x 4 truth (``$HELIX_SCRATCH/data_1x4_f3``, the
    denoiser's data), where the cell classes are read fastest."""
    from helix.paths import root
    return str(root("HELIX_SCRATCH") / "data_1x4_f3")


def _log(*a):
    print(f"[card {time.strftime('%H:%M:%S')}]", *a, flush=True)


def card_datasets(run, corpus):
    """``(probe, train, info)``: the probe and train roles of ``run``'s corpus at ``corpus``."""
    from helix.eval import _corpus
    from helix.eval.events import dataset
    probe, info = _corpus(run, corpus)
    return probe, dataset(run, info["resolved"], "train"), info


def _card_events(mine, tokenizer, device, rejected):
    """``(item, Event)`` for each card item ``(id, dataset, position, cap)`` of ``mine``, in order
    within each dataset (:func:`helix.eval.events.events`); a rejected item's id goes to
    ``rejected``."""
    from helix.eval.events import events
    for ds in dict.fromkeys(it[1] for it in mine):
        items = {it[2]: it for it in mine if it[1] is ds}
        rej = []
        for ev in events(ds, tokenizer, device, list(items), rejected=rej):
            yield items[ev.index], ev
        rejected += [items[p][0] for p in rej]


def extract(path, work, rank=0, world=1, *, baselines=False, corpus=None, log=_log):
    """The label rows of this rank's share of the card events: features per block (``final``, and
    with ``baselines`` ``unt`` / ``raw``) -> ``WORK/feat/<block>_r<rank>.npy``, labels and aux
    columns -> ``WORK/feat/meta_r<rank>.npz``."""
    import torch
    from helix.data.cells import cell_class
    from helix.eval import probe as P
    from helix.model.cells_join import cell_inputs
    from helix.model.checkpoint import load_run

    out = f"{work}/feat"
    os.makedirs(out, exist_ok=True)
    if os.path.exists(f"{out}/meta_r{rank}.npz"):
        log(f"extract rank {rank}: exists, skipped")
        return
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = load_run(path, device=dev)
    probe, train, _ = card_datasets(run, corpus or default_corpus())
    perm = np.random.default_rng(PERM_SEED).permutation(len(train))[:S_FIT]
    items = [(OFF + j, train, int(perm[j]), CAP_FIT) for j in range(min(S_FIT, len(perm)))] + \
            [(p, probe, p, CAP_TEST) for p in range(*S_TEST) if p < len(probe)]
    mine = items[rank::world]
    unt = P.untrained_model(run, 0) if baselines else None
    nmax = sum(it[3] for it in mine)
    mm, meta, n, t0, rej = {}, {}, 0, time.time(), []
    for j, ((eid, _, _, cap), ev) in enumerate(_card_events(mine, run.tokenizer, dev, rej)):
        c = ev.cells
        keys = np.asarray(c["key"], np.int64)
        sig = np.asarray(c["q"], np.float64) > 0
        cls = {t: cell_class(c, P.TASKS[t][0])[sig] for t in TASKS}
        idx, aux = (np.asarray(a) for a in cell_inputs(keys[sig], ev.cell_key, ev.band_lengths, run.tokenizer, ev.grid))
        sel = np.nonzero((idx >= 0).any(1) & ((cls["motif"] >= 0) | (cls["pid"] >= 0)))[0]
        pick = sel if len(sel) <= cap else np.sort(np.random.default_rng([0, eid, 3]).choice(sel, cap, replace=False))
        k = len(pick)
        tok = idx[pick, 0]
        tp = torch.as_tensor(np.maximum(tok, 0), device=dev)
        valid = torch.as_tensor(tok >= 0, device=dev)[:, None]
        feats = {"final": ev.features(run.model)}
        if baselines:
            feats.update(unt=ev.features(unt), raw=ev.raw_inputs())
        for b, F in feats.items():
            if b not in mm:
                mm[b] = np.lib.format.open_memmap(f"{out}/{b}_r{rank}.npy", mode="w+", dtype=np.float16,
                                                  shape=(nmax, F.shape[1]))
            mm[b][n:n + k] = (F[tp] * valid).half().cpu().numpy()
        for kk, v in dict(ev=np.full(k, eid, np.int32), y_motif=cls["motif"][pick].astype(np.int8),
                          y_pid=cls["pid"][pick].astype(np.int8), aux=aux[pick].astype(np.float16)).items():
            meta.setdefault(kk, []).append(v)
        n += k
        if j % 50 == 0:
            log(f"extract rank {rank}: {j + 1}/{len(mine)} events ({time.time() - t0:.0f} s)")
    for x in mm.values():
        x.flush()
    np.savez(f"{out}/meta_r{rank}.npz", n=n, blocks=np.array(list(mm)),
             rejected=np.asarray(rej, np.int64),
             **{k: np.concatenate(v) for k, v in meta.items()})
    log(f"extract rank {rank}: done, {len(mine) - len(rej)} events, {n} rows, {time.time() - t0:.0f} s")


def _rows(work):
    """``(parts, offsets, meta, rejected)`` of the extracted shards in rank order."""
    metas = sorted(glob.glob(f"{work}/feat/meta_r*.npz"), key=lambda p: int(p.split("_r")[-1][:-4]))
    if not metas:
        raise FileNotFoundError(f"{work}/feat: nothing extracted")
    parts = [(p.split("_r")[-1][:-4], np.load(p)) for p in metas]
    ns = [int(m["n"]) for _, m in parts]
    meta = {k: np.concatenate([m[k][:n] for (_, m), n in zip(parts, ns)]) for k in ("ev", "y_motif", "y_pid", "aux")}
    rejected = sorted(int(x) for _, m in parts for x in m["rejected"])
    return parts, np.r_[0, np.cumsum(ns)], meta, rejected


def fit(work, *, baselines=False, seeds=(0,), n_boot=200, log=_log):
    """The heads of every arm on the fit rows, scored on the test rows -> ``WORK/labels.json``
    (``arms.<arm>.<task>``: ``bal_acc`` (seed ``seeds[0]``), its event-bootstrap ``boot``
    ``[point, lo, hi]``, per-class ``recall``, the confusion matrix, ``seeds``) and each seed's test
    predictions ``WORK/pred_<arm>_<task>_s<seed>.npy`` (rows: prediction, truth, event), which
    :func:`paired` reads."""
    import torch
    from helix.eval import probe as P
    from helix.eval.events import bootstrap

    outp = f"{work}/labels.json"
    res = json.load(open(outp)) if os.path.exists(outp) else {}
    arms = dict(ARMS, **(BASELINE_ARMS if baselines else {}))
    if all(a in res.get("arms", {}) for a in arms):
        log("fit: exists, skipped")
        return
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parts, off, meta, rejected = _rows(work)
    ev = meta["ev"]

    def take(b, rows):
        mm = [np.load(f"{work}/feat/{b}_r{r}.npy", mmap_mode="r") for r, _ in parts]
        out = np.empty((len(rows), mm[0].shape[1]), np.float16)
        for i in range(len(parts)):
            s = (rows >= off[i]) & (rows < off[i + 1])
            if s.any():
                out[s] = mm[i][rows[s] - off[i]]
        return out

    te, tr = np.nonzero(ev < OFF)[0], np.nonzero(ev >= OFF)[0]
    res.update(n_fit_events=int(len(np.unique(ev[tr]))), n_test_events=int(len(np.unique(ev[te]))),
               n_fit_rows=int(len(tr)), n_test_rows=int(len(te)), rejected=rejected)
    res.setdefault("arms", {})
    A, E, Ate = meta["aux"][tr].astype(np.float32), ev[tr], meta["aux"][te].astype(np.float32)
    for blk in dict.fromkeys(b for b, _ in arms.values()):
        todo = [a for a, (b, _) in arms.items() if b == blk and a not in res["arms"]]
        if not todo:
            continue
        t0 = time.time()
        Xg = torch.from_numpy(take(blk, tr)).to(dev)
        Xt = torch.from_numpy(take(blk, te))
        log(f"fit: {blk} rows loaded {tuple(Xg.shape)} ({time.time() - t0:.0f} s)")
        for arm in todo:
            linear = arms[arm][1]
            t0, o = time.time(), {}
            for t in TASKS:
                names = P.TASKS[t][1]
                K = len(names)
                y = meta[f"y_{t}"][tr].astype(np.int64)
                yt = meta[f"y_{t}"][te].astype(np.int64)
                ok = yt >= 0
                et = ev[te][ok]
                evs_t, wi = np.unique(et, return_inverse=True)
                preds, val = [], None
                for s in seeds:
                    pr = P.fit_probe(Xg, A, y, E, n_classes=K, seed=int(s), device=dev, linear=linear,
                                     rows=np.nonzero(y >= 0)[0])
                    p = pr.predict(Xt, Ate)[ok]
                    np.save(f"{work}/pred_{arm}_{t}_s{int(s)}.npy", np.stack([p, yt[ok], et]))
                    preds.append(p)
                    val = pr.val_score if val is None else val
                p, yo = preds[0], yt[ok]
                boot = bootstrap(lambda m: {"b": P.balanced_accuracy(p, yo, K, m[wi].astype(np.float64))},
                                 len(evs_t), n_boot, 0)["b"]
                o[t] = dict(bal_acc=round(P.balanced_accuracy(p, yo, K), 4), boot=boot,
                            seeds=[round(P.balanced_accuracy(q, yo, K), 4) for q in preds],
                            acc=round(float((p == yo).mean()), 4),
                            recall={nm: round(float((p[yo == i] == i).mean()), 4) for i, nm in enumerate(names)},
                            confusion_rows_true=np.bincount(yo * K + p, minlength=K * K).reshape(K, K).tolist(),
                            val_bal_acc=round(float(val), 4))
            o["seconds"] = round(time.time() - t0, 1)
            res["arms"][arm] = o
            log(f"fit: {arm} motif {o['motif']['bal_acc']} pid {o['pid']['bal_acc']} ({o['seconds']} s)")
            json.dump(res, open(outp + ".tmp", "w"), indent=1)
            os.replace(outp + ".tmp", outp)
        del Xg
        if dev.type == "cuda":
            torch.cuda.empty_cache()


def uprobe(path, work, n_events=400, *, baselines=False, corpus=None, log=_log):
    """The along-wire probe on the first ``n_events`` probe events (fit on the first two thirds)
    -> ``WORK/uprobe.json``; the trained and geometry arms, and with ``baselines`` the untrained and
    raw ones."""
    outp = f"{work}/uprobe.json"
    if os.path.exists(outp):
        log("uprobe: exists, skipped")
        return
    from helix.eval import _corpus, _score
    from helix.eval import probe as P
    from helix.model.checkpoint import load_run
    t0 = time.time()
    arms = P.ARMS if baselines else ("geo", "trained")
    run = load_run(path)
    ds, _ = _corpus(run, corpus or default_corpus())
    n = min(int(n_events), len(ds))
    ctx = P.ProbeContext(run, run.model, P.untrained_model(run, 0) if baselines else None, P.split_events(n),
                         arms=arms)
    m = P.UProbe(ctx)
    n, rejected, _ = _score(run, ds, m, n, log)
    u = m.result()
    keep = {a: {k: u[a][k] for k in ("r2", "r2_U", "r2_V", "r2_Y", "r2_ev", "val_r2") if k in u[a]}
            for a in arms if a in u}
    keep.update({k: v for k, v in u.items() if k.startswith("d_over_") and not k.endswith("_ev")})
    out = dict(n_events=n, n_train_events=u["n_train_events"], n_fit_rows=u["n_fit_rows"],
               n_patch=u["n_patch"], rejected=rejected, arms=keep, seconds=round(time.time() - t0, 1),
               note="helix.eval.probe.UProbe on probe-split events [0, N), fit on the first 2/3; r2 = pooled "
                    "within-(event, plane) R^2 of u, [point, lo, hi] (200 event-bootstrap, 95%)")
    json.dump(out, open(outp + ".tmp", "w"), indent=1)
    os.replace(outp + ".tmp", outp)
    log(f"uprobe: trained r2 {keep['trained']['r2']} ({out['seconds']} s)")


def headline(labels, up=None):
    """``{"<task>/<arm>": balanced accuracy, "uprobe/trained_r2": r2}`` of a card's parts."""
    head = {f"{t}/{arm}": o[t]["bal_acc"] for arm, o in labels["arms"].items() for t in TASKS}
    if up:
        head["uprobe/trained_r2"] = up["arms"]["trained"]["r2"][0]
    return head


def headroom(head, floor, ceiling=None):
    """``{key: (score - floor) / (ceiling - floor)}`` for every headline key with both ends
    (``floor``: the run's width's, :data:`FLOOR`; default ceiling :data:`CEILING`); ``{}`` with
    no floor."""
    ceiling, floor = ceiling or CEILING, floor or {}
    return {k: round((v - floor[k]) / (ceiling[k] - floor[k]), 4) for k, v in head.items()
            if k in floor and k in ceiling and ceiling[k] != floor[k]}


def assemble(path, work, out, *, corpus=None, log=_log):
    """The card JSON: the checkpoint and its provenance, the headline with its headroom, the label
    and uprobe results, the stage times (``WORK/time_*.json``, written by ``scripts/card.sh``)."""
    from helix.model.checkpoint import load_run
    run = load_run(path, device="cpu")
    lab = json.load(open(f"{work}/labels.json"))
    up = json.load(open(f"{work}/uprobe.json")) if os.path.exists(f"{work}/uprobe.json") else None
    times = {}
    for f in glob.glob(f"{work}/time_*.json"):
        times.update(json.load(open(f)))
    head = headline(lab, up)
    d = int(getattr(run.model, "fm", run.model).d)
    floor = FLOOR.get(d)
    card = dict(checkpoint=os.path.abspath(str(path)), run=run.provenance, corpus=corpus or default_corpus(),
                headline=head, headroom=headroom(head, floor), d=d, floor=floor, ceiling=CEILING, labels=lab, uprobe=up,
                stage_seconds=times, protocol=__doc__)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump(card, open(out + ".tmp", "w"), indent=1, default=str)
    os.replace(out + ".tmp", out)
    log(f"card -> {out}: {json.dumps(head)}")
    return card


def paired(work_a, work_b, *, arms=("final_lin", "final_mlp"), seed=0, n_boot=1000, level=0.95):
    """``{"<task>/<arm>": [A - B, lo, hi]}``: the balanced-accuracy difference of two cards' heads on
    the same test rows, with its paired event-bootstrap interval (both cards resampled with the
    same events). Refuses cards whose test rows differ."""
    from helix.eval.events import bootstrap
    from helix.eval.probe import TASKS as PT, balanced_accuracy

    out = {}
    for arm in arms:
        for t in TASKS:
            K = len(PT[t][1])
            a = np.load(f"{work_a}/pred_{arm}_{t}_s{seed}.npy")
            b = np.load(f"{work_b}/pred_{arm}_{t}_s{seed}.npy")
            if not (np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])):
                raise ValueError(f"{work_a} and {work_b}: different test rows for {arm} {t}; the cards do not pair")
            y, e = a[1], a[2]
            _, wi = np.unique(e, return_inverse=True)

            def stat(m):
                w = m[wi].astype(np.float64)
                return {"d": balanced_accuracy(a[0], y, K, w) - balanced_accuracy(b[0], y, K, w)}
            out[f"{t}/{arm}"] = bootstrap(stat, int(wi.max()) + 1, n_boot, seed, level=level)["d"]
    return out
