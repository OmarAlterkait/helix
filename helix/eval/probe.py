"""The frozen-feature probes: an MLP fitted in memory on FROZEN encoder features, ONE
implementation, used by four metrics -- ``uprobe`` (the along-wire coordinate per patch,
:class:`UProbe`), ``motif`` and ``pid`` (a particle class per signal cell, :class:`Labels`) and
``presence`` (charge per covered cell, :class:`Presence`) -- run together on one pass over the
events (:class:`Suite`: each encoder encodes an event once, every probe reads it).

They stand beside the fine-tune (:mod:`helix.eval.denoise`), which cannot see what pretraining
recipes differ in: all four masking arms of STATUS 11c fine-tuned to 0.555-0.561 while the frozen
along-wire probe separated them, 0.525-0.573.

Nonlinear on purpose: a linear (ridge) readout of the same features measured within-group R^2
0.30 vs 0.53 along the wire (0.01 vs 0.48 on the Y view). Its known weakness is the converse:
thousands of columns that carry nothing drown a weak signal, so the trained arm is compared with
references that are not a fit of another encoder.

Arms, the same in every metric (:data:`ARMS`):

  geo        the metric's own layout columns alone (``extra``: geometry for ``uprobe``; for the
             cell metrics the covering tokens' presence bits and the cell's offsets inside them,
             :func:`helix.model.cells_join.cell_inputs` -- no charge at all)
  trained    the FM run's encoder features (+ the same columns)
  untrained  the SAME architecture with random weights (:func:`untrained_model`, drawn under the
             evaluation's seed), the same tokenizer: what architecture + probe give for free
  raw        the covering tokens' raw tokenizer inputs (``inp``, ``occ``): what the input carries

``d_over_<ref>`` is trained minus each reference, bootstrapped paired.

Protocol, the same for every arm:

* rows are split by EVENT, never by row (rows of one event are not independent): the first
  :func:`split_events` events are fitted on, the rest scored. They come in that order, so the
  metric fits once the training events are in and scores each later event as it arrives,
  holding only its predictions;
* the fit sees at most :data:`FIT_ROWS` rows, an equal seeded sample of each training event
  (:func:`fit_rows`), so its memory and time do not grow with the split; every scored row is
  scored;
* inside the training events the last ~10% are held out for early stopping on the metric the
  caller reports: for a regression with ``group`` the pooled within-group R^2
  (:func:`group_r2`; selection by MSE halts a head that has only learned which (event, plane) a
  row belongs to, and almost all of ``u``'s variance is between groups); for a classifier
  (``n_classes``) the balanced accuracy (mean per-class recall), its loss cross-entropy weighted
  by inverse class frequency, so the argmax is the balanced decision and a rare class (a Michel
  electron: 0.4% of signal cells) is not traded away for the common ones;
* every input column -- features and ``extra`` (presence bits, geometry) alike -- is
  STANDARDISED from the training rows: one massive-activation channel (measured: 4836 against a
  next-largest 462) otherwise sets the input scale, and ``extra`` left in its own units next to
  thousands of unit-variance features is ignored (the random arm scored 0.005 with geometry
  columns that alone score 0.121). A column constant over the training rows is centred, not
  scaled, and no column is scaled by more than 1e3;
* the budget is in EPOCHS (at least :data:`MIN_STEPS` steps), so a larger split does not train
  the head less; seeded;
* every arm is fitted ``probe_seeds`` times on the same rows, seeds ``seed + k``. The numbers
  with their bootstrap interval are seed ``seed``'s; beside them ``seed_mean`` /
  ``seed_half_range``, (max - min) / 2 over the fits -- the probe's own variance, which an event
  bootstrap of one fitted probe leaves out.

Memory: the fit rows of every probe and feature arm are held (float16, CPU) until the first
scored event: up to :data:`FIT_ROWS` x n_bands x d per (probe, encoder arm) -- ~6 GB at 4 x 768,
so ~36 GB for the three probes' (uprobe, the labels' shared rows, presence) two encoder arms, and
~2 GB per probe of raw inputs (n_slot 128). Each arm's rows then move to the GPU for its fit
(:func:`to_device`).
"""

from __future__ import annotations

from dataclasses import dataclass

import time

import numpy as np

from helix.data.cells import MOTIF_NAMES, PID_NAMES, cell_class, grid_of, unkey
from helix.model.cells_join import cell_inputs
from helix.eval.events import HEADLINE, SECONDARY, VIEWS, Scored, amplitude, bootstrap, window_stat

#: The arms of every metric (module docstring), the references trained is compared with, and the
#: arms that read per-token features.
ARMS = ("geo", "trained", "untrained", "raw")
REFS = ("geo", "untrained", "raw")
FEATURE_ARMS = ("trained", "untrained", "raw")
#: The metrics :class:`Suite` runs, in the order of the JSON.
METRICS = ("uprobe", "motif", "pid", "presence")
#: Fraction of the evaluated events the probe is fitted on; the rest are scored.
TRAIN_FRAC = 2 / 3
#: Rows one probe is fitted on, at most. A row holds n_bands x d float16 features (6 KB at
#: 4 x 768), so ~6 GB per probe; an event has ~9k patch rows (SBND campaign), so the budget binds
#: from ~110 training events on.
FIT_ROWS = 1_000_000
EPOCHS, MIN_STEPS, BATCH, LR = 6, 300, 4096, 1e-3
CHUNK = 16384                       # rows per inference / statistics chunk


@dataclass
class ProbeContext:
    """What the probes are built from: the run, the encoder it probes and the same architecture
    untrained (:func:`untrained_model`), how many leading events they fit on, the seeds, how many
    fits per arm, and the presence label and sampling (:func:`helix.eval.denoise.natural_cells`)."""
    run: object
    model: object
    untrained: object
    n_train: int
    seed: int = 0
    n_boot: int = 200
    probe_seeds: int = 2
    presence_q: float = 25.0
    empty_frac: float = 0.05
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
        model = build_model(run.config)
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


def gather(feats, idx, one=False):
    """Per row, the features of its covering token in each band, concatenated -> (n, nb * d), or
    with ``one`` (merged-band tokens, where all band columns name the same token) that token's (n, d)
    float16 on the features' device; zeros where a band has no token (``idx == -1``; the caller
    carries the absence as presence bits)."""
    import torch
    idx = torch.as_tensor(np.asarray(idx, np.int64), device=feats.device)
    if one:
        idx = idx[:, :1]       # merged-band tokens: every band column names the same token -- read it once
    X = feats.half()[idx.clamp(min=0)] * (idx >= 0)[..., None]
    return X.reshape(idx.shape[0], idx.shape[1] * feats.shape[1])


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


def seed_spread(points):
    """Over the probe seeds: ``{"seed_mean": {k: mean}, "seed_half_range": {k: (max - min) / 2}}``
    of each key's point value, one dict per seed -- the fit's own variance, which the event
    bootstrap (one fitted probe, resampled events) does not contain."""
    out = {"seed_mean": {}, "seed_half_range": {}}
    for k in points[0]:
        v = np.array([p[k] for p in points], np.float64)
        ok = v[np.isfinite(v)]
        out["seed_mean"][k] = round(float(ok.mean()), 4) if len(ok) else float("nan")
        out["seed_half_range"][k] = round(float(ok.max() - ok.min()) / 2, 4) if len(ok) else float("nan")
    return out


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

    def logodds(self, X, extra):
        """A two-class probe's log-odds of class 1, the presence score: the probability of a
        confident probe saturates to 1.0 in float32, and no window exceeds a threshold of 1.0."""
        return self._out(X, extra, lambda o: o[:, 1] - o[:, 0]).astype(np.float32)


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


def fit_seeds(ctx, X, extra, y, event, **kw):
    """The probe fitted ``ctx.probe_seeds`` times on the same rows, seeds ``ctx.seed + k``; the
    first is the fit every number with an interval comes from."""
    return [fit_probe(X, extra, y, event, seed=ctx.seed + k, **kw) for k in range(max(1, int(ctx.probe_seeds)))]


def arm_rows(ev, ctx, arm, idx):
    """What arm ``arm`` reads for rows of covering tokens ``idx`` (n, n_bands): the trained or
    untrained encoder's features of each, or their raw tokenizer inputs, :func:`gather`-ed; zero
    columns for ``geo``. Each encoder encodes the event once (:meth:`helix.eval.events.Event.
    features` caches per model) however many probes read it."""
    import torch
    if arm == "geo":
        return torch.zeros((len(idx), 0))
    feats = ev.raw_inputs() if arm == "raw" else ev.features(ctx.model if arm == "trained" else ctx.untrained)
    return gather(feats, idx, one=getattr(ctx.run.tokenizer, "tt", None) is not None)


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


def seed_name(arm, k):
    """The key of seed ``k``'s predictions of ``arm``: the arm itself for the first seed."""
    return arm if k == 0 else f"{arm}.s{k}"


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
        self.p = {}                                                       # the scored events', per seed name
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
            preds = score_rows(ev, c, a, pr["tok"], pr["geo"], [probe.predict for probe in self.probes[a]])
            for k, pd in enumerate(preds):
                self.p.setdefault(seed_name(a, k), []).append(pd)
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
            self.probes[a] = fit_seeds(self.ctx, X, geo, y, e, group=grp)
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

        def stat_for(k):
            def stat(m):
                r = {}
                for a in self.ctx.arms:
                    sse, sst, ge, gv = terms[seed_name(a, k)]
                    w, w_ev = m[ge], m[ge] / n_g
                    r[a], r[f"{a}_ev"] = r2(w, sse, sst), r2(w_ev, sse, sst)
                    for v in range(3):
                        r[f"{a}_{VIEWS[v]}"] = r2(w, sse, sst, gv == v)
                        r[f"{a}_ev_{VIEWS[v]}"] = r2(w_ev, sse, sst, gv == v)
                for ref in self.ctx.refs:
                    r[f"d_over_{ref}"] = r["trained"] - r[ref]
                    r[f"d_over_{ref}_ev"] = r["trained_ev"] - r[f"{ref}_ev"]
                return r
            return stat

        b = bootstrap(stat_for(0), len(evs), c.n_boot, c.seed)
        n_seeds = len(self.probes["trained"])
        spread = seed_spread([stat_for(k)(np.ones(len(evs), np.int64)) for k in range(n_seeds)])
        out = dict(n_train_events=c.n_train, n_fit_rows=self.n_fit, n_patch=self.n_patch, probe_seeds=n_seeds,
                   fit_seconds=getattr(self, "fit_seconds", None))

        def rename(a, key):                       # the stat's key of arm a -> the reported name
            return "r2" + key[len(a):]
        for a in self.ctx.arms:
            ks = [k for k in b if k == a or k.startswith(a + "_")]
            out[a] = dict({rename(a, k): b[k] for k in ks}, val_r2=round(self.probes[a][0].val_score, 4),
                          val_r2_seeds=[round(p.val_score, 4) for p in self.probes[a]],
                          **{s: {rename(a, k): spread[s][k] for k in ks} for s in spread})
        for k in b:
            if k.startswith("d_over_"):
                out[k] = b[k]
        out.update({s: {k: v for k, v in spread[s].items() if k.startswith("d_over_")} for s in spread})
        return out


# ---- cell probes: motif, pid, presence --------------------------------------------------------

class CellProbe:
    """What :class:`Labels` and :class:`Presence` share: rows are fine cells, each read as its
    covering tokens per band (features, :func:`arm_rows`) plus ``aux`` -- presence bits and the
    cell's offsets inside them (:func:`helix.model.cells_join.cell_inputs`), the ``geo`` arm's
    only columns -- and one classifier per task and arm (``tasks``: name -> number of classes;
    a row's class -1 is out of that task). A training event gives at most ``FIT_ROWS //
    n_train`` rows, drawn with ``[seed, event, stream]``."""
    stream = None

    def __init__(self, ctx, tasks):
        self.ctx, self.tasks = ctx, dict(tasks)
        self.fit = dict(X={a: [] for a in self.ctx.feature_arms}, A=[], e=[], y={t: [] for t in self.tasks})
        self.probes, self.n_fit = None, None

    def cells(self, ev, keys):
        """``(idx, aux)`` of cell keys on the event's grid."""
        return cell_inputs(np.asarray(keys, np.int64), ev.cell_key, ev.band_lengths, self.ctx.run.tokenizer, ev.grid)

    def scored(self, ev):
        """Whether ``ev`` is scored (fitting the probes at the first one that is)."""
        scored = ev.index >= self.ctx.n_train
        if scored and self.probes is None:
            self._fit()
        return scored

    def add_fit(self, ev, idx, aux, ys):
        """A training event's rows: ``idx``/``aux`` and ``{task: class}``."""
        c, f = self.ctx, self.fit
        keep = fit_rows(len(idx), c.n_train, np.random.default_rng([c.seed, ev.index, self.stream]))
        for a in self.ctx.feature_arms:
            f["X"][a].append(arm_rows(ev, c, a, idx[keep]).cpu())
        f["A"].append(aux[keep])
        f["e"].append(np.full(len(keep), ev.index))
        for t in self.tasks:
            f["y"][t].append(ys[t][keep])

    def _fit(self):
        import torch
        f, self.fit = self.fit, None
        if not f["e"]:
            raise ValueError(f"{self.name}: no row in any training event")
        t0 = time.time()
        A, e = np.concatenate(f["A"]), np.concatenate(f["e"])
        self.probes, self.n_fit = {}, len(e)
        for a in self.ctx.arms:
            X = None if a == "geo" else to_device(f["X"].pop(a), self.ctx)
            for t, K in self.tasks.items():
                y = np.concatenate(f["y"][t])
                ok = y >= 0
                Xa = (torch.zeros((int(ok.sum()), 0)) if X is None else X if ok.all()
                      else X[torch.from_numpy(ok).to(X.device)])
                self.probes[(t, a)] = fit_seeds(self.ctx, Xa, A[ok], y[ok], e[ok], n_classes=K)
                del Xa
            del X
        self.fit_seconds = round(time.time() - t0, 1)

    def n_seeds(self):
        return len(self.probes[(next(iter(self.tasks)), "trained")])


#: The particle-class tasks: the cells record's track column and its class names.
TASKS = {"motif": ("trk_motif", MOTIF_NAMES), "pid": ("trk_pid", PID_NAMES)}


class Labels(CellProbe):
    """The ``motif`` and ``pid`` metrics: which particle made a cell's charge, from frozen
    encoder features.

    Per signal cell (truth charge > 0, covered by a token), the class of the track carrying most of
    its charge (:func:`helix.data.cells.cell_class`), in pimm-data's PILArNet vocabulary:
    ``motif`` (shower, track, michel, delta, le) and ``pid`` (photon, electron, muon, pion,
    proton, le). Unlike the charge, the class is not in a cell's own amplitude: it is a property of
    the particle, so reading it needs context -- the shape and neighbourhood of the deposit, which
    is what a representation is for. Both tasks fit on the same rows.

    Scored with the balanced accuracy (``macro_recall``, the mean per-class recall: the classes
    run from ~53% of cells (le) to ~0.4% (michel) on d1m; on format 3 (helix-cells-4,
    20 probe events) le 44%, michel 0.8%) with its event-bootstrap interval, and each
    class's recall; ``macro_recall_ev`` the same with every scored event's rows weighing equally;
    ``prior`` the classes' shares of the scored cells. Every covered signal cell of a scored event
    is scored. (Before 8946ba3 these were the ``labels`` metric, on at most 3,000 signal cells per
    event: on fm_cooldown, layout / raw / trained, motif 0.29 / 0.50 / 0.80, pid 0.24 / 0.43 /
    0.65.)
    """
    name, stream = "labels", 3

    def __init__(self, ctx, tasks=tuple(TASKS)):
        super().__init__(ctx, {t: len(TASKS[t][1]) for t in tasks})
        self.p = {}                                          # (task, seed name) -> the scored events' classes
        self.y, self.e = {t: [] for t in self.tasks}, []

    def add(self, ev):
        c = self.ctx
        scored = self.scored(ev)
        keys = np.asarray(ev.cells["key"], np.int64)
        sig = np.asarray(ev.cells["q"], np.float64) > 0
        cls = {t: cell_class(ev.cells, TASKS[t][0])[sig] for t in self.tasks}
        idx, aux = self.cells(ev, keys[sig])
        ok = (idx >= 0).any(1) & np.logical_or.reduce([y >= 0 for y in cls.values()])
        idx, aux, cls = idx[ok], aux[ok], {t: y[ok] for t, y in cls.items()}
        if not len(idx):
            return
        if not scored:
            return self.add_fit(ev, idx, aux, cls)
        for a in self.ctx.arms:
            keys = [(t, k) for t in self.tasks for k in range(len(self.probes[(t, a)]))]
            preds = score_rows(ev, c, a, idx, aux, [self.probes[(t, a)][k].predict for t, k in keys])
            for (t, k), pd in zip(keys, preds):
                self.p.setdefault((t, seed_name(a, k)), []).append(pd)
        for t in self.tasks:
            self.y[t].append(cls[t])
        self.e.append(np.full(len(idx), ev.index))

    def result(self):
        """``{task: numbers}``."""
        c = self.ctx
        if not self.e:
            raise ValueError("labels: no labelled signal cell in any scored event")
        e = np.concatenate(self.e)
        evs, we = np.unique(e, return_inverse=True)
        n_seeds = self.n_seeds()
        out = {}
        for t, K in self.tasks.items():
            names = TASKS[t][1]
            y = np.concatenate(self.y[t])
            ok = y >= 0
            p = {nm: np.concatenate(v)[ok] for (tt, nm), v in self.p.items() if tt == t}
            yk, wk = y[ok], we[ok]
            inv_n = 1.0 / np.bincount(wk, minlength=len(evs))[wk]         # every event's rows weigh 1 in all

            def stat_for(k, p=p, yk=yk, wk=wk, inv_n=inv_n, K=K):
                def stat(m):
                    w = m[wk]
                    r = {}
                    for a in self.ctx.arms:
                        pa = p[seed_name(a, k)]
                        r[a], r[f"{a}_ev"] = balanced_accuracy(pa, yk, K, w), balanced_accuracy(pa, yk, K, w * inv_n)
                    for ref in self.ctx.refs:
                        r[f"d_over_{ref}"] = r["trained"] - r[ref]
                        r[f"d_over_{ref}_ev"] = r["trained_ev"] - r[f"{ref}_ev"]
                    return r
                return stat

            b = bootstrap(stat_for(0), len(evs), c.n_boot, c.seed)
            spread = seed_spread([stat_for(k)(np.ones(len(evs), np.int64)) for k in range(n_seeds)])
            res = dict(n_train_events=c.n_train, n_fit_rows=self.n_fit, n_scored=int(len(yk)), probe_seeds=n_seeds,
                       fit_seconds=getattr(self, "fit_seconds", None),
                       prior={nm: round(float((yk == i).mean()), 4) for i, nm in enumerate(names)})
            for a in self.ctx.arms:
                pr = self.probes[(t, a)]
                res[a] = dict(macro_recall=b[a], macro_recall_ev=b[f"{a}_ev"],
                              val_macro_recall=round(pr[0].val_score, 4),
                              val_macro_recall_seeds=[round(q.val_score, 4) for q in pr],
                              recall={nm: round(float((p[a][yk == i] == i).mean()), 4)
                                      for i, nm in enumerate(names) if (yk == i).any()},
                              **{s: {"macro_recall": spread[s][a], "macro_recall_ev": spread[s][f"{a}_ev"]}
                                 for s in spread})
            for k in b:
                if k.startswith("d_over_"):
                    res[k] = b[k]
            res.update({s: {k: v for k, v in spread[s].items() if k.startswith("d_over_")} for s in spread})
            out[t] = res
        return out


class Presence(CellProbe):
    """The ``presence`` metric: is there charge in a covered cell (``q > presence_q``, the truth's
    own cut, 25 e-), from frozen encoder features -- the fine-tuned denoiser's detection question,
    asked of a probe on frozen features.

    The rows are the denoiser's NATURAL COVERED CELLS (:func:`helix.eval.denoise.natural_cells`:
    every covered charged cell, and a uniform ``empty_frac`` sample of the uncharged covered ones,
    weighted by its inverse in every number), the same cells and draw as the denoiser's per-cell
    numbers. A two-class probe (class-balanced, so its log-odds are not calibrated: only rank
    numbers are reported) scores each cell's log-odds of charge; a cell no token covers scores
    :data:`helix.eval.denoise.UNCOVERED_LOGIT`. Per arm:

      ap...      the per-cell average precision of the log-odds, against every uncharged cell and
                 each distance stratum, pooled and per view (:func:`helix.eval.denoise.
                 detection_ap`; ``prevalence`` the AP of an uninformative score)
      lauc/floor_eff1pct...  the window numbers of :data:`helix.eval.events.HEADLINE` and
                 :data:`~helix.eval.events.SECONDARY` (:func:`helix.eval.events.window_stat`: a
                 window's score is its largest cell log-odds), on the same windows as the
                 denoiser's evaluation of these events with this seed; ``amplitude`` (fit-free,
                 the largest kept coefficient / sigma) beside them

    Every number of every arm and ``d_over_<ref>`` come from ONE event bootstrap, so the
    differences are paired.
    """
    name, stream = "presence", 4

    def __init__(self, ctx):
        super().__init__(ctx, {"presence": 2})
        self.windows = Scored()
        self.hist = {}               # seed name -> per scored event (seed 0) or summed (others)

    def add(self, ev):
        from helix.eval.denoise import UNCOVERED_LOGIT, detection_hist, natural_cells, view_of
        c = self.ctx
        scored = self.scored(ev)
        _, ck, _, cov, sk, scls = natural_cells(ev, c.run.tokenizer, c.seed, c.presence_q, c.empty_frac)
        if not scored:
            idx, aux = self.cells(ev, np.concatenate([ck[cov], sk]))
            ok = (idx >= 0).any(1)                     # every natural covered cell is; the check is cheap
            y = np.r_[np.ones(int(cov.sum()), np.int64), np.zeros(len(sk), np.int64)][ok]
            if ok.any():
                self.add_fit(ev, idx[ok], aux[ok], {"presence": y})
            return
        tr = ev.truth(c.seed)
        n_c, n_s, n_w = int(cov.sum()), len(sk), len(tr["meta"])
        keys = np.concatenate([ck[cov], sk, tr["wkey"]])
        idx, aux = self.cells(ev, keys)
        ok = (idx >= 0).any(1)

        def wmax(x):                   # a window's score is its largest cell's: keep only that
            return np.asarray(x, np.float32).reshape(n_w, -1).max(1) if n_w else np.zeros(0, np.float32)
        scores = {"amplitude": wmax(amplitude(ev, tr["wkey"]))}
        for a in self.ctx.arms:
            lgs = score_rows(ev, c, a, idx[ok], aux[ok], [probe.logodds for probe in self.probes[("presence", a)]])
            for k, probe in enumerate(self.probes[("presence", a)]):
                lg = np.full(len(keys), UNCOVERED_LOGIT, np.float32)
                lg[ok] = lgs[k]
                name = seed_name(a, k)
                h = detection_hist(view_of(ck[cov]), lg[:n_c], view_of(sk), scls, lg[n_c:n_c + n_s], c.empty_frac)
                if k == 0:                     # the bootstrap's: per event
                    self.hist.setdefault(name, []).append(h)
                else:                          # the seed spread's: summed
                    self.hist[name] = self.hist.get(name, 0) + h.astype(np.float64)
                scores[name] = wmax(lg[n_c + n_s:])
        self.windows.add(ev, tr, scores)

    def result(self):
        from helix.eval.denoise import detection_ap, prevalence
        c = self.ctx
        if not self.windows.events:
            raise ValueError("presence: no scored event")
        # (events, 3, 1 + strata, bins) per arm, float32 (resampled by a float32 product: four
        # arms in float64 would hold ~7 GB at 1,371 scored events)
        H = {a: np.stack(self.hist[a]) for a in self.ctx.arms}
        meta = self.windows.meta
        win = {k: window_stat(np.concatenate(v), meta, self.windows.events)[0] for k, v in self.windows.s.items()}
        keys = HEADLINE + SECONDARY

        def numbers(h, w):
            return dict(detection_ap(h), **{k: w[k] for k in keys})

        def stat(m):
            m32 = np.asarray(m, np.float32)
            r = {a: numbers(np.tensordot(m32, H[a], 1).astype(np.float64), win[a](m)) for a in self.ctx.arms}
            out = {f"{a}/{k}": v for a in self.ctx.arms for k, v in r[a].items()}
            out.update({f"amplitude/{k}": v for k, v in win["amplitude"](m).items() if k in keys})
            out.update({f"d_over_{ref}/{k}": r["trained"][k] - r[ref][k] for ref in self.ctx.refs for k in r["trained"]})
            return out

        b = bootstrap(stat, len(self.windows.events), c.n_boot, c.seed)
        n_seeds, ones = self.n_seeds(), np.ones(len(self.windows.events))
        points = [{f"{a}/{k}": v for a in self.ctx.arms
                   for k, v in numbers(H[a].sum(0, dtype=np.float64) if j == 0 else self.hist[seed_name(a, j)],
                                       win[seed_name(a, j)](ones)).items()} for j in range(n_seeds)]
        points = [dict(p, **{f"d_over_{ref}/{k[len('trained/'):]}": p[k] - p[f"{ref}/{k[len('trained/'):]}"]
                             for ref in self.ctx.refs for k in list(p) if k.startswith("trained/")}) for p in points]
        spread = seed_spread(points)

        def block(name):
            pre = name + "/"
            return {k[len(pre):]: v for k, v in b.items() if k.startswith(pre)}
        out = dict(n_train_events=c.n_train, n_fit_rows=self.n_fit, probe_seeds=n_seeds,
                   fit_seconds=getattr(self, "fit_seconds", None), n_scored_events=len(self.windows.events), presence_q=c.presence_q, empty_frac=c.empty_frac,
                   prevalence=prevalence(H["trained"].sum(0, dtype=np.float64)), amplitude=block("amplitude"))
        for a in self.ctx.arms:
            pr = self.probes[("presence", a)]
            out[a] = dict(block(a), val_bal_acc=round(pr[0].val_score, 4),
                          val_bal_acc_seeds=[round(q.val_score, 4) for q in pr],
                          **{s: {k[len(a) + 1:]: v for k, v in spread[s].items() if k.startswith(a + "/")}
                             for s in spread})
        for ref in self.ctx.refs:
            out[f"d_over_{ref}"] = dict(block(f"d_over_{ref}"),
                                        **{s: {k[len(ref) + 8:]: v for k, v in spread[s].items()
                                               if k.startswith(f"d_over_{ref}/")} for s in spread})
        return out


class Suite:
    """The probe metrics ``names`` (:data:`METRICS`) on one pass over the events: each event is
    read and tokenized once, each encoder encodes it once (:meth:`helix.eval.events.Event.
    features`), and every metric reads them. ``result()`` is ``{metric: numbers}``."""

    def __init__(self, ctx, names=METRICS):
        names = tuple(names)
        bad = set(names) - set(METRICS)
        if bad or not names:
            raise ValueError(f"probe metrics {sorted(bad) or names}: choose from {METRICS}")
        self.names = names
        self.metrics = []
        if "uprobe" in names:
            self.metrics.append(UProbe(ctx))
        tasks = tuple(t for t in TASKS if t in names)
        if tasks:
            self.metrics.append(Labels(ctx, tasks))
        if "presence" in names:
            self.metrics.append(Presence(ctx))

    def add(self, ev):
        for m in self.metrics:
            m.add(ev)

    def result(self):
        out = {}
        for m in self.metrics:
            r = m.result()
            out.update(r if isinstance(m, Labels) else {m.name: r})
        return {k: out[k] for k in self.names}
