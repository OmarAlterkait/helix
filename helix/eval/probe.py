"""Frozen-feature probes: a head fitted in memory on FROZEN encoder features, the probe card's
machinery (:mod:`helix.eval.card`).

:func:`fit_probe` fits one head (one linear layer, or an MLP) on training rows and selects it on
held-out training events; :func:`balanced_accuracy` scores a classifier. :class:`UProbe` is the
card's along-wire probe: the coordinate along a wire, per patch, from one plane's tokens.

Arms (:data:`ARMS`), compared on the same rows:

  geo        the layout columns alone (geometry: plane, mean wire and tick, presence bits)
  trained    the FM run's encoder features (+ the same columns)
  untrained  the SAME architecture with random weights (:func:`untrained_model`), the same
             tokenizer: what architecture + probe give for free
  raw        the covering tokens' raw tokenizer inputs (``inp``, ``occ``): what the input carries

Protocol:

* rows are split by EVENT, never by row (rows of one event are not independent); inside the
  training events the last ~10% are held out for early stopping on the reported metric: for a
  regression with ``group`` the pooled within-group R^2 (:func:`group_r2`), for a classifier
  (``n_classes``) the balanced accuracy, its loss cross-entropy weighted by inverse class
  frequency, so a rare class is not traded away for the common ones;
* every input column -- features and ``extra`` alike -- is STANDARDISED from the training rows
  (one massive-activation channel otherwise sets the input scale, and ``extra`` in its own units
  beside thousands of unit-variance features is ignored). A column constant over the training
  rows is centred, not scaled, and no column is scaled by more than 1e3;
* the budget is in EPOCHS (at least :data:`MIN_STEPS` steps), so a larger split does not train
  the head less; seeded.
"""

from __future__ import annotations

from dataclasses import dataclass

import time

import numpy as np

from helix.data.cells import MOTIF_NAMES, PID_NAMES, grid_of, unkey
from helix.model.cells_join import cell_inputs
from helix.eval.events import VIEWS, bootstrap

#: The arms (module docstring), the references trained is compared with, and the arms that read
#: per-token features.
ARMS = ("geo", "trained", "untrained", "raw")
REFS = ("geo", "untrained", "raw")
FEATURE_ARMS = ("trained", "untrained", "raw")
#: The particle-class tasks: the cells record's track column and its class names.
TASKS = {"motif": ("trk_motif", MOTIF_NAMES), "pid": ("trk_pid", PID_NAMES)}
#: Fraction of the probe events :class:`UProbe` is fitted on; the rest are scored.
TRAIN_FRAC = 2 / 3
#: Rows :class:`UProbe` is fitted on, at most (an equal seeded sample of each training event).
FIT_ROWS = 1_000_000
EPOCHS, MIN_STEPS, BATCH, LR = 6, 300, 4096, 1e-3
CHUNK = 16384                       # rows per inference / statistics chunk


@dataclass
class ProbeContext:
    """What :class:`UProbe` is built from: the run, the encoder it probes and the same
    architecture untrained (:func:`untrained_model`), how many leading events it fits on, the
    seed, the bootstrap and the arms."""
    run: object
    model: object
    untrained: object
    n_train: int
    seed: int = 0
    n_boot: int = 200
    arms: tuple = ARMS               # a subset of ARMS: "trained" always; "untrained" needs ``untrained``

    def __post_init__(self):
        self.arms = tuple(self.arms)
        if "trained" not in self.arms or set(self.arms) - set(ARMS):
            raise ValueError(f"arms={self.arms}: a subset of {ARMS} holding 'trained'")

    @property
    def refs(self):
        """The references in :attr:`arms` (the ``d_over_<ref>`` differences)."""
        return tuple(a for a in REFS if a in self.arms)

    @property
    def feature_arms(self):
        """The arms in :attr:`arms` that read features."""
        return tuple(a for a in FEATURE_ARMS if a in self.arms)


def untrained_model(run, seed):
    """The run's architecture (:func:`helix.model.checkpoint.build_model` of its recorded config)
    with its own random initial weights, drawn under ``seed`` without touching the global RNG,
    frozen on the run's device: the ``untrained`` arm."""
    import torch
    from helix.model.checkpoint import _frozen, build_model
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        model = build_model(run.config, n_bins=getattr(run.model, "fm", run.model).n_bins)
    return _frozen(model, next(run.model.parameters()).device)


def split_events(n_events):
    """How many of ``n_events`` (in evaluation order) are probe-training events."""
    if n_events < 3:
        raise ValueError(f"{n_events} events: a probe needs at least 3 (fit, early stop, score)")
    return min(n_events - 1, max(2, int(round(TRAIN_FRAC * n_events))))


def fit_rows(n, n_train, rng):
    """The rows (sorted indices into ``n``) one of ``n_train`` training events gives the fit: all
    of them, or a uniform sample of ``FIT_ROWS // n_train``."""
    k = max(1, FIT_ROWS // n_train)
    return np.arange(n) if n <= k else np.sort(rng.choice(n, k, replace=False))


def gather(feats, idx):
    """Per row, the features of its covering token -> (n, d) float16 on the features' device:
    band 0's column of ``idx`` (a token holds every band, so the columns name the same token but
    near its edge); zeros where there is no token (``idx == -1``; the caller carries the absence as
    presence bits)."""
    import torch
    idx = torch.as_tensor(np.asarray(idx, np.int64), device=feats.device)[:, :1]
    X = feats.half()[idx.clamp(min=0)] * (idx >= 0)[..., None]
    return X.reshape(idx.shape[0], feats.shape[1])


def plane_group(e, g):
    """One id per (event, plane gid); :func:`group_event` inverts it."""
    return np.asarray(e, np.int64) * 16 + np.asarray(g, np.int64)


def group_event(k):
    return np.asarray(k, np.int64) // 16


def group_r2(p, y, group):
    """Per group: ``(keys, sse, sst)`` of prediction ``p`` against truth ``y`` once both are
    centred within the group, so a per-group offset costs nothing. The pooled within-group
    ``R^2 = 1 - sum(sse) / sum(sst)``; unlike a correlation it also charges a prediction of the
    wrong scale."""
    keys, inv = np.unique(np.asarray(group), return_inverse=True)
    inv, G = inv.ravel(), len(keys)
    n = np.bincount(inv, minlength=G)
    p, y = np.asarray(p, np.float64), np.asarray(y, np.float64)
    dp = p - (np.bincount(inv, p, G) / n)[inv]
    dy = y - (np.bincount(inv, y, G) / n)[inv]
    return keys, np.bincount(inv, (dy - dp) ** 2, G), np.bincount(inv, dy * dy, G)


class Probe:
    """A fitted head: ``predict(X, extra) -> np.ndarray`` (a classifier's: the class). ``X`` (n, d)
    features (zero columns for a geometry-only arm) and ``extra`` (n, k): torch on any device, or
    numpy."""

    def __init__(self, net, mu, sd, device, n_classes=None):
        self.net, self.mu, self.sd, self.device, self.n_classes = net, mu, sd, device, n_classes
        self.val_score = None

    def inputs(self, X, extra):
        import torch
        A = extra if isinstance(extra, torch.Tensor) else torch.from_numpy(np.asarray(extra, np.float32))
        return (torch.cat([X.to(self.device).float(), A.to(self.device).float()], 1) - self.mu) / self.sd

    def _out(self, X, extra, f):
        import torch
        with torch.no_grad():
            out = [f(self.net(self.inputs(X[s:s + CHUNK], extra[s:s + CHUNK])).float()).cpu()
                   for s in range(0, len(extra), CHUNK)]
        return torch.cat(out).numpy() if out else np.zeros(0, np.int64 if self.n_classes else np.float32)

    def predict(self, X, extra):
        return self._out(X, extra, (lambda o: o.argmax(1)) if self.n_classes else (lambda o: o.squeeze(-1)))


def fit_probe(X, extra, y, event, *, group=None, n_classes=None, seed=0, device=None, linear=False,
              rows=None):
    """Fit the probe head on training rows.

    ``X``: (n, d) features (torch, on any device; d = 0 for geometry alone); ``extra``: (n, k) float32
    appended to them; ``y``: (n,) target -- a class index with ``n_classes``; ``event``: (n,)
    event index; ``group``: (n,) int -- select on the within-group R^2 rather than validation
    MSE. A classifier selects on, and reports as ``val_score``, the balanced accuracy. ``linear``:
    one linear layer instead of the MLP. ``rows``: the indices of the rows to fit on (default all),
    so a subset needs no copy of ``X``.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    y = np.asarray(y, np.int64 if n_classes else np.float32)
    rows = np.arange(len(y)) if rows is None else np.asarray(rows, np.int64)
    event = np.asarray(event)[rows]
    n = len(rows)
    A = torch.as_tensor(np.asarray(extra, np.float32))
    Xg, Ag = X.to(dev), A.to(dev)
    s1 = torch.zeros(X.shape[1] + A.shape[1], dtype=torch.float64, device=dev)
    s2 = torch.zeros_like(s1)
    for s in range(0, n, CHUNK):                             # chunked: no float copy of the matrix
        ix = torch.as_tensor(rows[s:s + CHUNK], device=dev)
        c = torch.cat([Xg[ix].double(), Ag[ix].double()], 1)
        s1 += c.sum(0)
        s2 += (c * c).sum(0)
    mu = (s1 / n).float()
    sd = (s2 / n - (s1 / n) ** 2).clamp(min=0).sqrt().float()
    sd = torch.where(sd > 1e-6, sd.clamp(min=1e-3), torch.ones_like(sd))
    din, k = X.shape[1] + A.shape[1], n_classes or 1
    net = (nn.Linear(din, k) if linear else
           nn.Sequential(nn.Linear(din, 1024), nn.GELU(), nn.Linear(1024, 512), nn.GELU(), nn.Linear(512, k))).to(dev)
    probe = Probe(net, mu, sd, dev, n_classes)

    evs = np.unique(event)
    if len(evs) < 2:
        raise ValueError("a probe fit needs rows from at least 2 events (one held out to stop on)")
    va = np.isin(event, evs[-max(1, int(round(0.1 * len(evs)))):])
    tri, vai = rows[~va], rows[va]
    yg = torch.from_numpy(y).to(dev)
    if n_classes:
        cnt = np.bincount(y[tri], minlength=n_classes).astype(np.float64)
        wcls = torch.as_tensor(np.where(cnt > 0, cnt.sum() / np.maximum(cnt, 1) / n_classes, 0.0),
                               dtype=torch.float32, device=dev)
        loss_fn = lambda out, t: F.cross_entropy(out, t, weight=wcls)              # noqa: E731
    else:
        loss_fn = lambda out, t: F.mse_loss(out.squeeze(-1), t)                    # noqa: E731

    def score():
        p = probe.predict(Xg[vai], Ag[vai])
        if n_classes:
            return balanced_accuracy(p, y[vai], n_classes)
        if group is None:
            return -float(np.mean((p - y[vai]) ** 2))
        _, sse, sst = group_r2(p, y[vai], np.asarray(group)[vai])
        return float(1 - sse.sum() / sst.sum()) if sst.sum() > 0 else float("nan")

    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    steps = max(MIN_STEPS, EPOCHS * len(tri) // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps)
    every = max(1, steps // 6)
    tri_d = torch.from_numpy(tri).to(dev)
    best, best_sd = -np.inf, None
    for s in range(steps):
        b = tri_d[torch.randint(len(tri_d), (BATCH,), device=dev)]
        loss = loss_fn(net(probe.inputs(Xg[b], Ag[b])), yg[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (s + 1) % every == 0 or s + 1 == steps:
            v = score()
            if v > best:
                best, best_sd = v, {k: t.clone() for k, t in net.state_dict().items()}
    if best_sd is None:
        raise ValueError("probe: no validation score at any check (a validation set with no "
                         "variance or no class, or a NaN loss)")
    net.load_state_dict(best_sd)
    probe.val_score = float(best)
    return probe


def balanced_accuracy(p, y, n_classes, w=None):
    """The mean over the classes present in ``y`` of each one's recall (rows weighted by ``w``,
    default 1): every class counts the same however rare. NaN without rows."""
    y, hit = np.asarray(y, np.int64), (np.asarray(p) == np.asarray(y)).astype(np.float64)
    w = np.ones(len(y)) if w is None else np.asarray(w, np.float64)
    n_c, h_c = np.bincount(y, w, n_classes), np.bincount(y, w * hit, n_classes)
    return float(np.mean(h_c[n_c > 0] / n_c[n_c > 0])) if (n_c > 0).any() else float("nan")


def arm_rows(ev, ctx, arm, idx):
    """What arm ``arm`` reads for rows of covering tokens ``idx`` (n, n_bands): the trained or
    untrained encoder's features of each, or their raw tokenizer inputs, :func:`gather`-ed; zero
    columns for ``geo``. Each encoder encodes the event once (:meth:`helix.eval.events.Event.
    features` caches per model) however many probes read it."""
    import torch
    if arm == "geo":
        return torch.zeros((len(idx), 0))
    feats = ev.raw_inputs() if arm == "raw" else ev.features(ctx.model if arm == "trained" else ctx.untrained)
    return gather(feats, idx)


SCORE_CHUNK = 65536             # rows gathered at once when scoring: peak memory independent of event size


def score_rows(ev, ctx, arm, idx, extra, fns):
    """``[fn(X, extra) for fn in fns]`` over all rows of covering tokens ``idx``, gathered and
    scored :data:`SCORE_CHUNK` rows at a time: a 1x1-truth event has millions of signal cells, and
    gathering them in one go needs more GPU memory than the encoder (a 10.5 GiB block on format 3)."""
    out = [[] for _ in fns]
    for s in range(0, len(idx), SCORE_CHUNK):
        X = arm_rows(ev, ctx, arm, idx[s:s + SCORE_CHUNK])
        for o, fn in zip(out, fns):
            o.append(fn(X, extra[s:s + SCORE_CHUNK]))
        del X
    return [np.concatenate(o) if o else fn(arm_rows(ev, ctx, arm, idx[:0]), extra[:0]) for o, fn in zip(out, fns)]


def to_device(chunks, ctx):
    """The training events' row chunks (float16, CPU) stacked into one matrix on the probed
    encoder's device, each chunk freed as it moves: no second host copy of up to ~6 GB."""
    import torch
    dev = next(ctx.model.parameters()).device
    out = torch.empty((sum(len(x) for x in chunks), chunks[0].shape[1]), dtype=chunks[0].dtype, device=dev)
    i = 0
    while chunks:
        x = chunks.pop(0)
        out[i:i + len(x)] = x.to(dev)
        i += len(x)
    return out


# ---- uprobe ----------------------------------------------------------------------------------

#: Along-wire unit vector (y, z) per plane gid, SBND: U +120 deg, V -120 deg, Y 180 deg, in each
#: of the two volumes. The geometry registry carries no wire orientation; this was fitted
#: (``wire ~ a*y + b*z`` per event over ~600k deposits, three shards) and is exactly the
#: +-60 / 0 degree wire orientations to four decimals, residual 0.30 wires on every plane.
ALONGWIRE = np.array([[-0.5, np.sqrt(3) / 2], [-0.5, -np.sqrt(3) / 2], [-1.0, 0.0]] * 2)
DOM_THRESHOLD = 0.5
WIRE_SCALE, TICK_SCALE = 2000.0, 4321.0          # the geometry columns' units


def u_of(gid, y, z):
    """``u`` (m) of points (y, z) (mm) on plane ``gid``."""
    aw = ALONGWIRE[np.asarray(gid, np.int64)]
    return ((np.asarray(y, np.float64) * aw[:, 0] + np.asarray(z, np.float64) * aw[:, 1]) / 1000.0)


def patch_rows(cells, cell_rows, n_planes):
    """Cells -> patch rows. ``cell_rows`` (n, n_bands): each cell's covering token per band.

    Returns ``tok`` (the rows' token tuples), ``y`` (u, m), ``geo`` and ``plane``; rows whose
    tuple is all -1 (no covering token) or that have no dominant cell are dropped.
    """
    grid = grid_of(cells)
    g, fw, ft = unkey(cells["key"])
    q = np.asarray(cells["q"], np.float64)
    dom = np.asarray(cells["dom_frac"], np.float64) >= DOM_THRESHOLD
    u = u_of(g, cells["dom_y"], cells["dom_z"])
    use = (q > 0) & (cell_rows >= 0).any(1) & np.isfinite(u)
    cell_rows, g, fw, ft, q, dom, u = (x[use] for x in (cell_rows, g, fw, ft, q, dom, u))
    uniq, grp = np.unique(cell_rows, axis=0, return_inverse=True)
    grp = grp.ravel()
    ng = len(uniq)
    wq = q * dom
    wsum = np.bincount(grp, weights=wq, minlength=ng)
    keep = np.bincount(grp, weights=dom.astype(float), minlength=ng) > 0
    y = np.bincount(grp, weights=wq * u, minlength=ng) / np.maximum(wsum, 1e-12)
    n = np.bincount(grp, minlength=ng)
    wmean = np.bincount(grp, weights=fw * grid.fw + grid.fw / 2, minlength=ng) / np.maximum(n, 1)
    tmean = np.bincount(grp, weights=ft * grid.ft + grid.ft / 2, minlength=ng) / np.maximum(n, 1)
    plane = np.zeros(ng, np.int64)
    plane[grp] = g                                     # a token tuple names its plane
    geo = np.concatenate([np.eye(n_planes, dtype=np.float32)[plane],
                          (wmean / WIRE_SCALE)[:, None], (tmean / TICK_SCALE)[:, None],
                          (uniq >= 0).astype(np.float32)], 1).astype(np.float32)
    return dict(tok=uniq[keep], y=y[keep].astype(np.float32), geo=geo[keep], plane=plane[keep])


class UProbe:
    """The ``uprobe`` metric: the along-wire coordinate ``u`` from frozen encoder features.

    ``u`` is the degree of freedom a single wire plane cannot determine -- a wire fixes only the
    pitch coordinate -- so recovering it from one plane's tokens needs information the encoder
    combined across planes. That is what makes it the probe target.

    Truth, from the cells record: per fine cell, its dominant hits group's 3D centroid (``dom_y``,
    ``dom_z``) and that group's share of the cell's charge (``dom_frac``). ``u`` is the centroid
    projected on the plane's along-wire axis (:data:`ALONGWIRE`), in metres.

    Rows are PATCHES -- distinct tuples of covering tokens (one per band, :func:`helix.data.cells.
    cell_inputs`). Cells sharing a tuple share every feature the probe can see, so they are one row
    and scoring them separately would weight the metric by cell count. A row's label is the
    charge-weighted mean ``u`` over its DOMINANT cells (``dom_frac >= 0.5``); a patch with none is
    dropped, and so are cells no token covers.

    The arms (:data:`ARMS`), all with the geometry columns (plane one-hot, mean wire, mean tick,
    presence bits) appended: ``geo`` is those alone -- it includes drift time, so any ``u``
    leaking through timing is already in it. Scored with ``r2``: the pooled R^2 WITHIN each (event, plane)
    (:func:`group_r2`), so the coarse between-event and between-plane structure
    any position-only baseline reproduces is removed (97.4% of ``u``'s variance is between groups)
    while a prediction of the wrong scale is still charged (a correlation is not: geometry alone
    has within-group r 0.15 but R^2 0.03); also per view. ``r2_ev`` weighs every (event, plane)
    group equally (each group's sums divided by its row count) where ``r2`` pools rows.
    ``d_over_<ref>`` = trained - ref, bootstrapped paired.
    """
    name = "uprobe"

    def __init__(self, ctx):
        self.ctx = ctx
        self.n_planes = int(ctx.run.config["model"]["n_plane"])
        self.fit = dict(y=[], geo=[], grp=[], e=[], **{a: [] for a in self.ctx.feature_arms})   # the training events' fit rows
        self.probes, self.n_fit, self.n_patch = None, None, 0
        self.p = {}                                                       # the scored events', per arm
        self.y, self.grp = [], []

    def add(self, ev):
        c = self.ctx
        idx, _ = cell_inputs(ev.cells["key"], ev.cell_key, ev.band_lengths, c.run.tokenizer, ev.grid)
        pr = patch_rows(ev.cells, idx, self.n_planes)
        n = len(pr["y"])
        self.n_patch += n
        scored = ev.index >= c.n_train
        if scored and self.probes is None:
            self._fit()
        if not n:
            return
        grp = plane_group(ev.index, pr["plane"])
        if not scored:
            keep = fit_rows(n, c.n_train, np.random.default_rng([c.seed, ev.index, 2]))
            f = self.fit
            f["y"].append(pr["y"][keep]); f["geo"].append(pr["geo"][keep]); f["grp"].append(grp[keep])
            f["e"].append(np.full(len(keep), ev.index))
            for a in self.ctx.feature_arms:
                f[a].append(arm_rows(ev, c, a, pr["tok"][keep]).cpu())
            return
        for a in self.ctx.arms:
            pd, = score_rows(ev, c, a, pr["tok"], pr["geo"], [self.probes[a].predict])
            self.p.setdefault(a, []).append(pd)
        self.y.append(pr["y"]); self.grp.append(grp)

    def _fit(self):
        import torch
        f, self.fit = self.fit, None
        if not f["y"]:
            raise ValueError("uprobe: no patch with a dominant cell in any training event")
        t0 = time.time()
        y, geo, grp, e = (np.concatenate(f[k]) for k in ("y", "geo", "grp", "e"))
        self.probes, self.n_fit = {}, len(y)
        for a in self.ctx.arms:
            X = torch.zeros((len(y), 0)) if a == "geo" else to_device(f.pop(a), self.ctx)
            self.probes[a] = fit_probe(X, geo, y, e, group=grp, seed=self.ctx.seed)
            del X
        self.fit_seconds = round(time.time() - t0, 1)

    def result(self):
        c = self.ctx
        if not self.y:
            raise ValueError("uprobe: no patch with a dominant cell in any scored event")
        y, grp = np.concatenate(self.y), np.concatenate(self.grp)
        evs = np.unique(group_event(grp))
        _, n_g = np.unique(grp, return_counts=True)            # group_r2's keys, in its order
        terms = {}                               # each (event, plane)'s sums once; a resample weighs its events
        for name, p in self.p.items():
            keys, sse, sst = group_r2(np.concatenate(p), y, grp)
            terms[name] = (sse, sst, np.searchsorted(evs, group_event(keys)), (keys % 16) % 3)

        def r2(w, sse, sst, s=slice(None)):
            d = (w * sst)[s].sum()
            return float(1 - (w * sse)[s].sum() / d) if d else float("nan")

        def stat(m):
            r = {}
            for a in self.ctx.arms:
                sse, sst, ge, gv = terms[a]
                w, w_ev = m[ge], m[ge] / n_g
                r[a], r[f"{a}_ev"] = r2(w, sse, sst), r2(w_ev, sse, sst)
                for v in range(3):
                    r[f"{a}_{VIEWS[v]}"] = r2(w, sse, sst, gv == v)
                    r[f"{a}_ev_{VIEWS[v]}"] = r2(w_ev, sse, sst, gv == v)
            for ref in self.ctx.refs:
                r[f"d_over_{ref}"] = r["trained"] - r[ref]
                r[f"d_over_{ref}_ev"] = r["trained_ev"] - r[f"{ref}_ev"]
            return r

        b = bootstrap(stat, len(evs), c.n_boot, c.seed)
        out = dict(n_train_events=c.n_train, n_fit_rows=self.n_fit, n_patch=self.n_patch,
                   fit_seconds=getattr(self, "fit_seconds", None))

        def rename(a, key):                       # the stat's key of arm a -> the reported name
            return "r2" + key[len(a):]
        for a in self.ctx.arms:
            ks = [k for k in b if k == a or k.startswith(a + "_")]
            out[a] = dict({rename(a, k): b[k] for k in ks}, val_r2=round(self.probes[a].val_score, 4))
        for k in b:
            if k.startswith("d_over_"):
                out[k] = b[k]
        return out
