"""helix.eval: reading a run, the evaluated events and their windows, the fine-tune's metric, the
along-wire probe, compare and the CLI."""
import pytest

torch = pytest.importorskip("torch")

import json
import os

import numpy as np

from helix.data import cells as C                                   # noqa: E402
from helix.model.checkpoint import load_run, run_dir, tokenizer_config  # noqa: E402
from helix.model.tokenize import PatchConfig, patch_config, tau_of_tick  # noqa: E402
from helix.model import cells_join as J
from helix.data.denoise import near_windows
from helix.eval import events as W


# ---- reading a run and the metrics -------------------------------------------------------

# helix.model.checkpoint.load_run and the helix.eval metrics, on CPU.
#
# The loader reads a run directory laid out the way pimm and helix's hooks write one (pimm's own
# split-checkpoint writer when pimm is importable); the metrics run on synthetic events whose
# truth is a cells record and whose tokens come from the training tokenizer. Pinned: the loader
# returns exactly the saved weights, the tokenizer of the train split and the step of the weight
# set it read, and refuses what it cannot read; the along-wire probe is seeded and learns what a
# feature carries (an informative "trained" arm beats geometry alone); a perfect denoiser scores
# perfectly, every probe event is scored, and an uncovered charged cell is a miss.

SMALL = dict(n_slot=8, n_band=4, n_plane=6, d=32, blocks=2, dec_blocks=1, heads=2, n_bins=16, gp=64, gd=128)
TOK = dict(cell_t="grid_center", pw=4, pt=2)
BL = np.array([216, 216, 432, 864, 1728])
GRID = C.Grid(2, 16)                 # the synthetic truth's cell grid (the d1m truth's)


def _config(data_root="/nowhere"):
    """What pimm's resolved_config.json holds for a helix run (the parts helix reads)."""
    return {"model": {"type": "Coeff-FM", "bins": "/archive/bins.pt", **SMALL},
            "save_path": "/somewhere",
            "data": {"train": {"type": "CoeffTPCDataset", "data_root": data_root, "split": ["run_x"],
                               "dataset_name": "sim_wire", "holdout": {"seed": 0, "fractions": {"train": 0.9, "probe": 0.1}},
                               "split_role": "train",
                               "transform": [{"type": "CoeffTokenize", "part": "coeff", "cfg": TOK},
                                             {"type": "CoeffCollect", "part": "coeff"}]}}}


def _model(seed):
    from helix.model import build_fm
    torch.manual_seed(seed)
    m = build_fm(dict(SMALL))
    m.set_bins(torch.linspace(-6, 6, SMALL["n_bins"] + 1).repeat(SMALL["n_band"], 1))
    return m


def _write_run(d, *, ema_step=5, last_step=7, prefix=""):
    """A run directory: resolved_config.json, provenance.json, an old run's EMA sidecar (the retired
    WeightEMA's layout), pimm's split checkpoint model/last (weights.pth + trainer.dcp) and an iter
    snapshot."""
    import torch.distributed.checkpoint as dcp
    d = str(d)
    os.makedirs(os.path.join(d, "model"), exist_ok=True)
    json.dump(_config(), open(os.path.join(d, "resolved_config.json"), "w"), default=str)
    json.dump([{"step": 0, "corpus": {"basis_digest": "abc"}, "helix": {"commit": "c0ffee", "dirty": False}}],
              open(os.path.join(d, "provenance.json"), "w"))
    raw, ema = _model(1), _model(2)
    sd = {prefix + k: v for k, v in raw.state_dict().items()}
    torch.save({"state_dict": {k: v.float() for k, v in ema.state_dict().items()}, "decay": 0.9999,
                "step": ema_step}, os.path.join(d, "model", "model_ema.pth"))
    last = os.path.join(d, "model", "last")
    try:
        from pimm.utils.checkpoints import save_split_checkpoint
        save_split_checkpoint({"model": {"state_dict": sd}, "trainer": {"global_step": last_step}}, last)
    except ImportError:
        os.makedirs(last)
        torch.save({"state_dict": sd}, os.path.join(last, "weights.pth"))
        dcp.save({"trainer": {"global_step": last_step, "epoch": 0}}, checkpoint_id=os.path.join(last, "trainer.dcp"))
    torch.save({"state_dict": sd}, os.path.join(d, "model", "iter_3.pth"))
    return raw, ema


def _same(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k].float(), sb[k].float()) for k in sa)


# ---------------------------------------------------------------------------------------- loader
def test_load_run_reads_the_last_checkpoint_and_an_old_runs_ema(tmp_path):
    raw, ema = _write_run(tmp_path)
    r = load_run(tmp_path, device="cpu")
    assert _same(r.model, raw) and not r.model.training
    assert not any(p.requires_grad for p in r.model.parameters())
    assert torch.isfinite(r.model.bin_edges).all()
    assert r.tokenizer == patch_config(TOK)
    p = r.provenance
    assert (p["weights"], p["step"], p["run"], p["bins"]) == ("last", 7, str(tmp_path), "/archive/bins.pt")
    assert p["corpus"]["identity"] == {"basis_digest": "abc"} and p["code"]["helix"]["commit"] == "c0ffee"
    r = load_run(tmp_path, "ema", device="cpu")                     # a run from before WeightEMA went
    assert _same(r.model, ema) and (r.provenance["weights"], r.provenance["step"]) == ("ema", 5)


def test_a_run_recording_retired_options_still_reads():
    """``cell_t`` (in TOK) and the training-only ``dec_frac`` / ``n_masks`` are in the resolved
    configs of runs made before they were removed: reading such a run ignores them."""
    from helix.model.checkpoint import model_config
    cfg = _config()
    cfg["model"].update(dec_frac=0.5, n_masks=2)
    assert not {"dec_frac", "n_masks", "type", "bins"} & set(model_config(cfg))
    assert "cell_t" in TOK and tokenizer_config(cfg) == PatchConfig(pw=4, pt=2)


def test_load_run_takes_one_checkpoint_and_finds_its_run(tmp_path):
    raw, _ = _write_run(tmp_path, prefix="module.")                  # a DDP-saved state_dict
    f = tmp_path / "model" / "iter_3.pth"
    assert run_dir(f) == str(tmp_path)
    r = load_run(f, device="cpu")
    assert _same(r.model, raw) and r.provenance["step"] == 3 and r.provenance["weights"] == "iter_3.pth"
    assert _same(load_run(tmp_path / "model" / "last", device="cpu").model, raw)


def test_load_run_refuses_what_it_cannot_read(tmp_path):
    _write_run(tmp_path)
    os.remove(tmp_path / "model" / "model_ema.pth")
    with pytest.raises(FileNotFoundError, match="model_ema.pth"):
        load_run(tmp_path, "ema", device="cpu")                      # no silent fallback to raw weights
    with pytest.raises(ValueError, match="weights="):
        load_run(tmp_path, "raw", device="cpu")
    deep = tmp_path / "a" / "b" / "c" / "d"                          # four levels below the run: not inside it
    deep.mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="resolved_config.json"):
        run_dir(deep)
    sd = _model(0).state_dict()
    sd["bin_edges"] = torch.full_like(sd["bin_edges"], float("nan"))
    torch.save({"state_dict": sd}, tmp_path / "model" / "iter_9.pth")
    with pytest.raises(ValueError, match="bin_edges"):
        load_run(tmp_path / "model" / "iter_9.pth", device="cpu")


# ------------------------------------------------------------------------------ synthetic events
def _sample(rng, i, n_trk=60, grid=GRID):
    """One event: compact particles on all six planes, each with a 3D point, its truth on
    ``grid``; coefficients under the charge in every tokenized band plus noise coefficients
    (placed on the 2 x 16 grid whatever the truth's, so the coefficients do not depend on it)."""
    G, W, T, Q, TRK, YZ = [], [], [], [], [], []
    yz = rng.uniform(-2000, 2000, (n_trk, 2))
    for k in range(n_trk):
        for g in range(6):
            cw, ct = rng.integers(20, 900), rng.integers(100, 3000)
            ww, tt = np.meshgrid(np.arange(cw, cw + 6), np.arange(ct, ct + 40), indexing="ij")
            G.append(np.full(ww.size, g)); W.append(ww.ravel()); T.append(tt.ravel())
            Q.append(rng.uniform(10, 300, ww.size)); TRK.append(np.full(ww.size, k)); YZ.append(np.tile(yz[k], (ww.size, 1)))
    G, W, T, Q, TRK, YZ = (np.concatenate(x) for x in (G, W, T, Q, TRK, YZ))
    rec = C.cell_truth(G, W, T, Q, TRK, TRK, YZ, grid)
    rec.update(trk_volume=(np.arange(n_trk) % 2).astype(np.int16), trk_id=np.arange(n_trk), trk_fragment=np.arange(n_trk),
               trk_energy=rng.uniform(0.01, 2.0, n_trk), trk_motif=np.arange(n_trk) % 5, trk_pid=np.arange(n_trk) % 6)
    rec = C.as_stored(rec)
    cfg = patch_config(TOK)
    g, fw, ft = C.unkey(np.unique(C.fkey(G, W // GRID.fw, T // GRID.ft)))
    n = 3000                                       # noise: coefficients in every band, like charge
    g, fw, ft = (np.concatenate([a, b]) for a, b in zip((g, fw, ft), (rng.integers(0, 6, n), rng.integers(0, 480, n),
                                                                     rng.integers(5, 190, n))))
    rows = [(np.full(len(g), b), g, fw * GRID.fw, tau_of_tick(ft * GRID.ft + 8, g, np.full(len(g), b), BL, cfg))
            for b in range(4)]
    band, pg, wire, tau = (np.concatenate([r[j] for r in rows]) for j in range(4))
    key = np.unique(np.stack([band, pg, wire, tau], 1), axis=0)
    coeff = dict(band=key[:, 0].astype(np.uint8), plane_gid=key[:, 1].astype(np.int32), wire=key[:, 2].astype(np.int32),
                 tau=key[:, 3].astype(np.int32), value=rng.standard_normal((len(key), 1)).astype(np.float32) * 3,
                 _meta=dict(gids=np.arange(6), n_wires=np.full(6, 1000), band_lengths=BL,
                            norm_sigma=np.ones((6, 5), np.float32), sigma_norm=2.6))
    return dict(coeff=coeff, cells=rec, ident=dict(run="run_x", source_file="s.h5", event=i), name=f"e{i}")


class _DS(list):
    def get_data(self, i):
        return self[i]


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    d = tmp_path_factory.mktemp("run")
    _write_run(d)
    rng = np.random.default_rng(0)
    return d, _DS(_sample(rng, i) for i in range(9))


def _events(run, ds):
    from helix.eval.events import events
    return list(events(ds, run.tokenizer, torch.device("cpu")))


def _pctx(run, n, n_boot=20, probe_seeds=2):
    from helix.eval.probe import ProbeContext, split_events, untrained_model
    return ProbeContext(run, run.model, untrained_model(run, 0), split_events(n), 0, n_boot, probe_seeds)


def _dctx(run, denoiser, n_boot=20):
    from helix.eval import Context
    return Context(run, denoiser, 0, n_boot)


def _token_feature(ev, values, d=SMALL["d"], seed=0):
    """Per-token features whose column 0 is the mean of ``values`` over the cells a token covers
    in band 0 (the rest noise): what a representation that knows ``values`` would carry."""
    idx, _ = J.cell_inputs(ev.cells["key"], ev.cell_key, ev.band_lengths, patch_config(TOK), ev.grid)
    n = len(ev.cell_key)
    s, c = np.zeros(n), np.zeros(n)
    ok = idx[:, 0] >= 0
    np.add.at(s, idx[ok, 0], values[ok]); np.add.at(c, idx[ok, 0], 1)
    F = np.random.default_rng(seed).standard_normal((n, d)).astype(np.float32)
    F[:, 0] = s / np.maximum(c, 1) * 3
    return torch.from_numpy(F)


def test_events_are_the_training_tokens_with_their_cells(synth):
    d, ds = synth
    run = load_run(d, device="cpu")
    evs = _events(run, ds)
    assert [e.index for e in evs] == list(range(len(ds)))
    e = evs[0]
    assert e.batch["inp"].shape == (len(e.cell_key), SMALL["n_slot"]) and e.batch["n_cells"] == len(e.cell_key)
    assert (np.diff(e.cell_key) > 0).all() and e.cells is ds[0]["cells"]
    f1 = e.features(run.model)
    assert f1 is e.features(run.model) and f1.shape == (len(e.cell_key), SMALL["d"])
    other = _model(5)                                   # another encoder: its own features, not the first's
    f2 = e.features(other)
    assert not torch.equal(f1, f2) and torch.equal(f2, other.encode(e.batch).float())
    assert e.features(run.model) is f1 and e.features(other) is f2     # each encodes the event once
    keys, amp = e.coeff_amp                          # norm_sigma 1: |value| itself, the largest per cell
    assert np.array_equal(keys, e.coeff_cells) and (amp > 0).all()
    k0 = J.coeff_cells(*(ds[0]["coeff"][x][:1] for x in ("band", "plane_gid", "wire", "tau")), run.tokenizer, GRID)
    assert amp[np.searchsorted(keys, k0[0])] >= abs(ds[0]["coeff"]["value"][0, 0]) - 1e-6


def test_the_raw_arm_on_raw_features_is_the_trained_arm(synth):
    """Fed the raw inputs as its 'encoder features', the trained arm IS the raw arm: same rows,
    same probe, same seed -- so trained - raw is what the features add over the input, exactly."""
    from helix.eval.probe import UProbe
    d, ds = synth
    run = load_run(d, device="cpu")
    m = UProbe(_pctx(run, len(ds), probe_seeds=1))
    for e in _events(run, ds):
        e._feats[run.model] = e.raw_inputs()                   # the encoder's cached 'features'
        assert e.features(run.model).shape == (len(e.cell_key), 2 * SMALL["n_slot"])
        m.add(e)
    up = m.result()
    assert up["trained"]["r2"] == up["raw"]["r2"] and up["d_over_raw"] == [0.0, 0.0, 0.0]
    assert up["trained"]["seed_half_range"]["r2"] == 0.0                         # one seed: no spread


def test_uprobe_learns_u_and_geometry_alone_does_not(synth):
    from helix.eval.probe import UProbe, u_of
    d, ds = synth
    run = load_run(d, device="cpu")
    m = UProbe(_pctx(run, len(ds)))
    for e in _events(run, ds):
        g = C.unkey(e.cells["key"])[0]
        e._feats[run.model] = _token_feature(e, u_of(g, e.cells["dom_y"], e.cells["dom_z"]))   # cached for the probed encoder
        m.add(e)
    out = m.result()
    assert out["trained"]["r2"][0] > 0.5 > out["geo"]["r2"][0]
    assert all(out["trained"][f"r2_{v}"][0] > 0.3 for v in "UVY")
    d, lo, hi = out["d_over_geo"]
    assert d == pytest.approx(out["trained"]["r2"][0] - out["geo"]["r2"][0], abs=1e-3) and lo <= d <= hi


def test_balanced_accuracy_weighs_every_class_the_same():
    from helix.eval.probe import balanced_accuracy
    y = np.array([0] * 98 + [1, 1])
    assert balanced_accuracy(np.zeros(100, np.int64), y, 2) == 0.5          # 98% right, half the classes
    p = y.copy()
    p[0] = 1
    assert balanced_accuracy(p, y, 2) == pytest.approx((97 / 98 + 1) / 2)
    assert balanced_accuracy(y, y, 5) == 1.0                                 # an absent class does not count
    p = y.copy()
    p[-1] = 0
    w = np.r_[np.ones(98), [3.0, 1.0]]                                       # rows weighted (the bootstrap's)
    assert balanced_accuracy(p, y, 2, w) == pytest.approx((1 + 3 / 4) / 2)


def test_a_classifier_probe_does_not_trade_a_rare_class_away():
    """Class-balanced cross-entropy: a 2% class 3 sigma off is recalled at the balanced threshold
    (~93%; unweighted, the threshold moves to ~2.8 sigma and recall to ~58%), the probe selects on
    the balanced accuracy, and its log-odds order the cells as its argmax does."""
    from helix.eval.probe import balanced_accuracy, fit_probe
    rng = np.random.default_rng(0)
    n = 12000
    e = np.repeat(np.arange(12), n // 12)
    y = (rng.random(n) < 0.02).astype(np.int64)
    X = rng.standard_normal((n, 8)).astype(np.float32)
    X[:, 0] += 3.0 * y
    Xt, none = torch.from_numpy(X).half(), np.zeros((n, 0), np.float32)
    pr = fit_probe(Xt, none, y, e, n_classes=2, seed=0, device="cpu")
    p = pr.predict(Xt, none)
    assert p.dtype == np.int64 and (p[y == 1] == 1).mean() > 0.8
    assert balanced_accuracy(p, y, 2) > 0.85 and 0.5 < pr.val_score <= 1
    assert np.array_equal(pr.logodds(Xt, none) > 0, p == 1)


def test_the_untrained_arm_is_the_architecture_at_random_init_drawn_under_its_seed(synth):
    from helix.eval.probe import untrained_model
    d, _ = synth
    run = load_run(d, device="cpu")
    torch.manual_seed(123)
    before = torch.rand(3)
    torch.manual_seed(123)
    a = untrained_model(run, 0)
    assert torch.equal(torch.rand(3), before)                                  # the global RNG untouched
    def same(x, y):                     # the parameters (the unset bin buffers are NaN, never equal)
        px, py = dict(x.named_parameters()), dict(y.named_parameters())
        return px.keys() == py.keys() and all(torch.equal(px[k], py[k]) for k in px)
    assert same(a, untrained_model(run, 0)) and not same(a, untrained_model(run, 1))
    sa, st = a.state_dict(), run.model.state_dict()
    assert sa.keys() == st.keys() and all(sa[k].shape == st[k].shape for k in sa)   # the same architecture
    w = [k for k, v in sa.items() if v.dim() == 2 and v.abs().sum() > 0]          # every drawn weight matrix
    assert len(w) > 10 and all(not torch.equal(sa[k], st[k].to(sa[k].dtype)) for k in w)
    assert not torch.isfinite(a.bin_edges).any()                               # nothing loaded, not even bins
    assert not a.training and not any(q.requires_grad for q in a.parameters())


def _class_feature(e, task="trk_motif"):
    return _token_feature(e, np.maximum(C.cell_class(e.cells, task), 0).astype(np.float64))


def test_labels_read_the_class_a_feature_carries_and_the_layout_does_not(synth):
    from helix.eval.probe import ARMS, REFS, Labels
    d, ds = synth
    run = load_run(d, device="cpu")
    m = Labels(_pctx(run, len(ds), probe_seeds=2), ("motif",))
    for e in _events(run, ds):
        e._feats[run.model] = _class_feature(e)
        m.add(e)
    out = m.result()
    assert set(out) == {"motif"}
    r = out["motif"]
    assert r["trained"]["macro_recall"][0] > 0.7 > 0.45 > r["geo"]["macro_recall"][0]
    assert set(r["trained"]["recall"]) == set(C.MOTIF_NAMES) and sum(r["prior"].values()) == pytest.approx(1, abs=1e-3)
    assert set(ARMS) <= set(r) and all(f"d_over_{x}" in r for x in REFS)
    dd, lo, hi = r["d_over_geo"]
    assert dd == pytest.approx(r["trained"]["macro_recall"][0] - r["geo"]["macro_recall"][0], abs=1e-3) and lo <= dd <= hi
    assert len(r["trained"]["val_macro_recall_seeds"]) == 2 and "macro_recall" in r["trained"]["seed_half_range"]
    assert "d_over_raw" in r["seed_half_range"]


def test_frozen_presence_scores_the_denoisers_cells_and_windows(synth):
    """A feature that carries charge finds the charged cells far from any other charge, the layout
    alone does not; the windows are the denoiser's (same seed, same events)."""
    from helix.eval.denoise import Denoise
    from helix.eval.probe import ARMS, REFS, Presence
    d, ds = synth
    run = load_run(d, device="cpu")
    ctx = _pctx(run, len(ds), probe_seeds=2)
    m, den = Presence(ctx), Denoise(_dctx(run, _oracle()))
    for e in _events(run, ds):
        e._feats[run.model] = _token_feature(e, (np.asarray(e.cells["q"]) > 25).astype(np.float64))
        m.add(e)
        if e.index >= ctx.n_train:
            den.add(e)
    out = m.result()
    assert set(ARMS) <= set(out) and all(f"d_over_{x}" in out for x in REFS)
    t, g = out["trained"], out["geo"]
    assert t["ap_far"][0] > 0.8 and out["d_over_geo"]["ap_far"][0] > 0.1
    assert t["ap"][0] > out["prevalence"]["prevalence"]
    assert set(W.HEADLINE + W.SECONDARY) <= set(t) and set(W.HEADLINE) <= set(out["amplitude"])
    assert set(t["seed_half_range"]) == {k for k in t if k.startswith(("ap", "lauc", "floor"))}
    assert set(out["d_over_raw"]["seed_half_range"]) == set(t["seed_half_range"])
    ref = den.result()                                             # the denoiser on the scored events
    np.testing.assert_equal(ref["headline"]["amplitude"], {h: out["amplitude"][h] for h in W.HEADLINE + W.SECONDARY})
    assert ref["cells"]["detection"]["prevalence"] == out["prevalence"]["prevalence"]


def test_patch_rows_label_is_the_dominant_cells_charge_weighted_u():
    from helix.eval.probe import patch_rows, u_of
    cells = dict(key=C.fkey([0, 0, 0, 1], [1, 2, 3, 1], [5, 5, 5, 5]), q=np.array([1.0, 3.0, 5.0, 2.0]),
                 dom_frac=np.array([0.9, 0.8, 0.2, 1.0]), dom_y=np.array([0.0, 1000.0, 50.0, 0.0]),
                 dom_z=np.zeros(4), grid=GRID)
    tok = np.array([[0, 1, -1, -1], [0, 1, -1, -1], [0, 1, -1, -1], [-1, -1, -1, -1]])   # one patch; one uncovered
    pr = patch_rows(cells, tok, 6)
    u = u_of([0, 0], [0.0, 1000.0], [0.0, 0.0])
    assert len(pr["y"]) == 1 and pr["plane"].tolist() == [0]
    assert pr["y"][0] == pytest.approx((1 * u[0] + 3 * u[1]) / 4)            # the non-dominant cell is out
    assert pr["geo"][0, :6].tolist() == [1, 0, 0, 0, 0, 0] and pr["geo"][0, -4:].tolist() == [1, 1, 0, 0]


def _oracle(scale=1.0, q_present=25.0, covered_only=True):
    """A denoiser that knows the truth: ``scale`` x each cell's charge (each covered cell's, with
    ``covered_only``), presence log-odds +20 above ``q_present`` e- and -20 below, the uncovered
    floor where no token covers the cell."""
    from helix.eval.denoise import UNCOVERED_LOGIT

    def predict(ev, keys):
        q = dict(zip(ev.cells["key"].tolist(), ev.cells["q"].tolist()))
        idx, _ = J.cell_inputs(keys, ev.cell_key, ev.band_lengths, patch_config(TOK), ev.grid)
        ok = (idx >= 0).any(1)
        t = np.array([q.get(k, 0.0) for k in keys.tolist()]) * (ok if covered_only else 1)
        logit = np.where(ok, np.where(t > q_present, 20.0, -20.0), UNCOVERED_LOGIT)
        return np.log1p(scale * t / C.Q0).astype(np.float32), logit.astype(np.float32)
    return predict


def test_a_perfect_denoiser_scores_perfectly_on_every_probe_event(synth):
    """No fit split: every event is scored, and a denoiser that knows the truth finds every clear
    and crowded window, its presence on identical windows with the amplitude's."""
    from helix.eval.denoise import Denoise
    d, ds = synth
    run = load_run(d, device="cpu")
    m = Denoise(_dctx(run, _oracle()))
    for e in _events(run, ds):
        m.add(e)
    out = m.result()
    win = out.pop("_windows")
    assert set(np.unique(win["meta/ev"]).tolist()) == set(range(len(ds)))       # all 9 events scored
    assert {"score/presence", "score/amplitude"} <= set(win) and len(win["score/presence"]) == len(win["meta/ev"])
    effs = [v[0] for k, v in out["presence"].items() if k.startswith("floor_eff1pct_") and v[0] == v[0]]
    assert effs and min(effs) == 1.0
    assert set(out) == {"presence", "amplitude", "cells", "headline"}
    assert set(out["headline"]["presence"]) == set(W.HEADLINE + W.SECONDARY)
    det = out["cells"]["detection"]
    assert all(det[k][0] == 1.0 for k in det if k.startswith("ap"))                 # every stratum separated


def test_a_rejected_event_is_skipped_not_replaced_by_the_next(synth):
    """A position the dataset rejects (``_get_data`` gives None) is skipped and recorded, not filled
    by the next event, which ``get_data`` would return and the evaluation would score twice."""
    from helix.eval.events import events
    d, ds = synth
    run = load_run(d, device="cpu")

    class Rejecting(_DS):
        def _get_data(self, i):
            return None if i == 2 else self[i]

        def get_data(self, i):                          # the DataLoader contract: the next one instead
            return self[i + 1] if i == 2 else self[i]
    rej = []
    evs = list(events(Rejecting(ds), run.tokenizer, torch.device("cpu"), rejected=rej))
    assert [e.index for e in evs] == [0, 1] + list(range(3, len(ds))) and rej == [2]
    assert evs[2].cells is ds[3]["cells"] and sum(e.cells is ds[3]["cells"] for e in evs) == 1


class _Fit:                                       # a fitted probe, as far as result() reads one
    val_score = 0.5


def _scored(cls, n_seeds=1, **state):
    """A probe metric in its scored state, set by hand (the rows a probe would have predicted)."""
    from helix.eval.probe import ProbeContext
    m = cls.__new__(cls)
    m.ctx = ProbeContext(None, None, None, 3, 0, 20, n_seeds)
    m.n_fit, m.n_patch = 10, 0
    for k, v in state.items():
        setattr(m, k, v)
    return m


def test_uprobe_ev_r2_weighs_every_group_equally():
    """One (event, plane) group of 200 rows predicted perfectly, three of 4 rows predicted
    backwards: the pooled R^2 follows the big group, the group-equal one the many small ones."""
    from helix.eval.probe import group_r2, plane_group
    from helix.eval.probe import ARMS, UProbe, seed_name
    rng = np.random.default_rng(0)
    sizes = [200, 4, 4, 4]
    grp = np.concatenate([np.full(s, plane_group(i, 0)) for i, s in enumerate(sizes)])
    y = rng.standard_normal(len(grp)).astype(np.float32)
    p = np.where(grp == plane_group(0, 0), y, -y)
    m = _scored(UProbe, probes={a: [_Fit()] for a in ARMS},
                p={seed_name(a, 0): [p] for a in ARMS}, y=[y], grp=[grp])
    out = m.result()["trained"]
    _, sse, sst = group_r2(p, y, grp)
    n = np.array(sizes)
    assert out["r2"][0] == pytest.approx(1 - sse.sum() / sst.sum(), abs=1e-4)
    assert out["r2_ev"][0] == pytest.approx(1 - (sse / n).sum() / (sst / n).sum(), abs=1e-4)
    assert out["r2"][0] > 0.5 > out["r2_ev"][0] and out["r2_ev_U"][0] == out["r2_ev"][0]


def test_the_denoise_charge_numbers_are_exact_for_the_truth_and_see_a_scale(synth):
    """An oracle (``scale`` x each covered cell's charge, presence log-odds +-20): the calls'
    log ratio is log(scale) with no spread in every predicted-charge bin, nothing called is empty,
    the truth-binned diagnostic and the mean linearity see the same scale, and the closure is the
    covered charged share of ALL the truth charge, times scale."""
    from helix.eval.denoise import Denoise, PRED_NAMES, TRUTH_NAMES, covered_cells
    d, ds = synth
    run = load_run(d, device="cpu")
    evs = _events(run, ds)
    num = den = 0.0
    for e in evs:
        k, q = np.asarray(e.cells["key"]), np.asarray(e.cells["q"], np.float64)
        cov = np.isin(k, covered_cells(e, run.tokenizer))
        num += q[(q > 25) & cov].sum()
        den += q.sum()
    for scale in (1.0, 1.1):
        m = Denoise(_dctx(run, _oracle(scale)))
        for e in evs:
            m.add(e)
        cl = m.result()["cells"]
        assert cl["n_charged"] > 0 and cl["presence_q"] == 25.0 == cl["q_floor"] and cl["level"] == 0.95
        for v in ("all", "U", "V", "Y"):
            ch = cl["charge"][v]
            assert [r["bin"] for r in ch["pred_bins"]] == list(PRED_NAMES)
            assert [r["bin"] for r in ch["truth_bins"]] == list(TRUTH_NAMES)
            pred = [r for r in ch["pred_bins"] if r["n"]]
            assert len(pred) >= 2
            for r in pred:
                assert r["bias"] == pytest.approx(np.log(scale), abs=1e-4) and r["resolution"] == pytest.approx(0, abs=1e-4)
                assert r["frac_empty"] == 0 and r["mean_true_over_mean_pred"] == pytest.approx(1 / scale, rel=1e-4)
            for r in ch["truth_bins"]:
                if r["n"] and r["frac_uncovered"] == 0:
                    assert r["bias"] == pytest.approx(np.log(scale), abs=1e-4) and r["frac_detected"] == 1
                    assert r["mean_pred_over_true"] == pytest.approx(scale, rel=1e-4)
            cal = cl["calibration"]["raw"][v]                    # presence is right either way
            assert 0 < cal["frac_true"] < 1 and cal["ece"] < 1e-6 and cal["brier"] < 1e-6
        clo = cl["charge"]["all"]["closure"]
        assert clo["pooled"][0] == pytest.approx(scale * num / den, rel=1e-3)
        assert clo["on_empty"][0] == pytest.approx(0, abs=1e-6) and set(clo) == {"pooled", "on_empty"}


def test_an_uncovered_charged_cell_is_a_miss(synth):
    """With half of each event's tokens gone, the charged cells they covered are still scored --
    predicted 0, a miss -- even by a predictor that knows their charge: closure is the covered
    share of the charge, frac_uncovered the uncovered share of the cells. They used to be dropped,
    which scored a tokenizer that covers less as no worse."""
    from helix.eval.denoise import Denoise, covered_cells
    d, ds = synth
    run = load_run(d, device="cpu")
    evs = _events(run, ds)[:3]
    cov, q, tot = [], [], 0.0
    for e in evs:
        e.cell_key = e.cell_key[len(e.cell_key) // 2:]
        k, qq = np.asarray(e.cells["key"]), np.asarray(e.cells["q"], np.float64)
        tot += qq.sum()
        k, qq = k[qq > 25], qq[qq > 25]
        cov.append(np.isin(k, covered_cells(e, run.tokenizer))); q.append(qq)
    cov, q = np.concatenate(cov), np.concatenate(q)
    assert 0.05 < cov.mean() < 0.95
    m = Denoise(_dctx(run, _oracle(covered_only=False), n_boot=5))
    for e in evs:
        m.add(e)
    cl = m.result()["cells"]
    a = cl["charge"]["all"]
    assert cl["n_charged"] == len(q) and cl["frac_uncovered"] == pytest.approx(1 - cov.mean(), abs=1e-6)
    assert a["closure"]["pooled"][0] == pytest.approx(q[cov].sum() / tot, rel=1e-3)
    for r in a["truth_bins"]:
        if r["n"]:
            assert r["frac_detected"] == pytest.approx(1 - r["frac_uncovered"])   # the uncovered: missed, only they
    assert cl["calibration"]["raw"]["all"]["ece"] < 1e-6         # calibration: the covered cells


def test_the_per_cell_numbers_need_no_window_and_price_false_calls(synth):
    """A predictor that calls every covered cell within one cell of charge charged, at 700 e-:
    the adjacent stratum's AP falls, the far one's does not; the 500-1k bin of the call holds those
    false calls (``frac_empty``) at log(700 / 25) -- priced, not dropped -- and the closure's
    ``on_empty`` part is their charge."""
    from helix.eval.denoise import Denoise, activity_class, covered_cells
    d, ds = synth
    run = load_run(d, device="cpu")
    evs = _events(run, ds)[:4]
    base = _oracle()

    def hazy(ev, keys):
        y, lg = base(ev, keys)
        q = np.asarray(ev.cells["q"])
        adj = (activity_class(keys, np.asarray(ev.cells["key"])[q > 25], ev.grid) == 1) & (lg > -1e5)
        return np.where(adj, np.log1p(700 / C.Q0), y).astype(np.float32), np.where(adj, 20.0, lg).astype(np.float32)
    out = {}
    for name, pr in (("good", base), ("hazy", hazy)):
        m = Denoise(_dctx(run, pr, n_boot=5))
        m.empty_frac = 1.0                                   # every uncharged covered cell
        for e in evs:
            m.add(e)
        out[name] = m.result()["cells"]
    g, h = out["good"]["detection"], out["hazy"]["detection"]
    assert g["ap_adjacent"][0] == 1.0 and h["ap_adjacent"][0] < 0.9 and h["ap_far"][0] == 1.0
    pb = {r["bin"]: r for r in out["hazy"]["charge"]["all"]["pred_bins"]}["500-1k"]
    assert pb["frac_empty"] > 0.5 and pb["bias"] == pytest.approx(np.log(700 / 25), abs=1e-3)
    assert out["good"]["charge"]["all"]["closure"]["on_empty"][0] < 1e-6 < out["hazy"]["charge"]["all"]["closure"]["on_empty"][0]


def test_covered_cells_are_the_token_footprints_cell_inputs_covers(synth):
    """covered_cells == every cell cell_inputs covers, away from the tau range's ends (where
    tau_of_tick's clipping would attach cells beyond the readout to an edge token)."""
    from helix.eval.denoise import covered_cells
    from helix.model.tokenize import tick_of_tau
    d, ds = synth
    run = load_run(d, device="cpu")
    cfg = run.tokenizer
    e = _events(run, ds)[0]
    K = covered_cells(e, cfg)
    FW, FT = e.grid.fw, e.grid.ft
    G, FWc, FTc = np.meshgrid(np.arange(6), np.arange(0, 1000 // FW), np.arange(-4, 4321 // FT + 4), indexing="ij")
    allk = C.fkey(G.ravel(), FWc.ravel(), FTc.ravel())
    cov = (J.cell_inputs(allk, e.cell_key, e.band_lengths, cfg, e.grid)[0] >= 0).any(1)
    assert np.isin(K, allk[cov]).all() and (np.diff(K) > 0).all()
    g, _, ft = C.unkey(allk)
    t = ft * FT + FT // 2
    inner = np.ones(len(allk), bool)
    for b in range(cfg.n_bands):
        lo = tick_of_tau(np.full(len(g), 1.0), g, np.full(len(g), b), cfg)
        hi = tick_of_tau(np.full(len(g), BL[b] - 2.0), g, np.full(len(g), b), cfg)
        inner &= (t >= lo) & (t <= hi)
    assert inner.sum() > 1000
    assert np.array_equal(np.sort(allk[cov & inner]), K[np.isin(K, allk[inner])])


def test_activity_class_is_the_chebyshev_distance_stratum():
    from helix.eval.denoise import activity_class
    pos = C.fkey([0, 0], [10, 50], [10, 10])
    q = C.fkey(np.array([0, 0, 0, 0, 0, 0, 1]), np.array([10, 11, 12, 18, 19, 30, 10]),
               np.array([10, 11, 8, 10, 10, 10, 10]))
    assert activity_class(q, pos, C.Grid(2, 16)).tolist() == [0, 1, 2, 2, 3, 3, 3]     # plane 1 has no charge: far
    # the near box is physical (16 wires x 128 ticks): on a 1 x 4 grid it is 16 x 32 cells
    q4 = C.fkey(np.array([0, 0, 0]), np.array([10 + 16, 10 + 17, 10]), np.array([10, 10, 10 + 32]))
    assert activity_class(q4, C.fkey([0], [10], [10]), C.Grid(1, 4)).tolist() == [2, 3, 2]


def test_average_precision():
    """AP from histograms equals the brute-force step sum (ties one threshold); a separable score
    is 1, an uninformative one its prevalence."""
    from helix.eval.denoise import LOGIT_CENTERS, LOGIT_EDGES, average_precision
    rng = np.random.default_rng(0)
    h = lambda x, w=None: np.bincount(np.searchsorted(LOGIT_EDGES, x, side="right"), w, len(LOGIT_CENTERS))  # noqa: E731
    s_pos, s_neg = rng.normal(1, 1, 500).round(1), rng.normal(0, 1, 3000).round(1)
    ap = average_precision(h(s_pos), h(s_neg))
    th = np.unique(np.r_[s_pos, s_neg])[::-1]                  # brute force over distinct scores
    tp = np.array([(s_pos >= t).sum() for t in th]); fp = np.array([(s_neg >= t).sum() for t in th])
    brute = (np.diff(np.r_[0, tp]) / len(s_pos) * tp / (tp + fp)).sum()
    assert ap == pytest.approx(brute, rel=1e-9)
    assert average_precision(h(s_pos + 100), h(s_neg - 100)) == 1.0
    assert average_precision(h(np.zeros(500)), h(np.zeros(3000))) == pytest.approx(500 / 3500)


def test_the_cat_mean_charge_is_the_bins_mean_not_expm1_of_the_mean():
    """A wide cat distribution: q_mean from the bins exceeds Q0 expm1(E[y]) (Jensen); one bin
    alone: the mean of Q0 expm1(y) over it."""
    from types import SimpleNamespace
    from helix.eval.denoise import head_charge
    from helix.model.denoise import cat_edges, cat_mean
    e = cat_edges(25.0, 7.5, 64)
    head = SimpleNamespace(edges=e, centers=0.5 * (e[1:] + e[:-1]))
    lg = torch.full((2, 65), -50.0)
    lg[0, 1:] = 0.0                                          # flat over every charged bin
    lg[1, 30] = 10.0                                         # one bin
    out = (cat_mean(lg, head.centers), lg[:, 1:].logsumexp(-1) - lg[:, 0], lg)
    qm, sd = head_charge(head, out)
    a, b = float(e[29]), float(e[30])                        # logits column 30 = charged bin 29
    assert float(qm[1]) == pytest.approx(C.Q0 * ((np.exp(b) - np.exp(a)) / (b - a) - 1), rel=1e-6)
    assert float(qm[0]) > 3 * C.Q0 * np.expm1(float(out[0][0])) and float(sd[0]) > 10 * float(sd[1])


def test_binary_calibration():
    from helix.eval.denoise import binary_calibration
    rng = np.random.default_rng(0)
    y = np.arange(1000) < 700                                           # 70% true
    c = binary_calibration(np.full(1000, 0.7), y)
    assert c["ece"] == pytest.approx(0, abs=1e-9) and c["brier"] == pytest.approx(0.21) and c["frac_true"] == 0.7
    c = binary_calibration(np.full(1000, 0.9), y)                       # over-confident by 0.2
    assert c["ece"] == pytest.approx(0.2)
    assert c["log_loss"] == pytest.approx(-(0.7 * np.log(0.9) + 0.3 * np.log(0.1)), rel=1e-5)
    p = rng.random(200000)                                              # calibrated by construction
    assert binary_calibration(p, rng.random(200000) < p)["ece"] < 0.01


def test_identity_reads_the_digest_and_the_truth_cut(tmp_path):
    import h5py
    from types import SimpleNamespace
    from helix.eval.events import D1M_TRUTH_Q_CUT, identity
    paths = []
    for i, label in enumerate(({"hits_threshold": 25.0, "source": "hits"}, {"source": "hits"})):
        p = tmp_path / f"c{i}.h5"
        with h5py.File(p, "w") as f:
            f.create_group("config").attrs["label_json"] = json.dumps(label)
        paths.append(str(p))
    meta = {"a": {"basis_digest": b"d1g"}, "b": {"basis_digest": "d1g"}}        # bytes or str, as h5py gives
    ds = SimpleNamespace(coeff_reader=SimpleNamespace(_sig_by_path=meta),
                         cells_reader=SimpleNamespace(h5_files=paths[:1]))
    assert identity(ds) == dict(basis_digest="d1g", truth_q_cut=25.0,
                                truth_q_cut_source="cells /config label_json hits_threshold")
    ds.cells_reader.h5_files = paths[1:]                # a shard that records no cut: the default, said so
    got = identity(ds)
    assert got["truth_q_cut"] == D1M_TRUTH_Q_CUT and "default" in got["truth_q_cut_source"]
    assert identity([]) == dict(basis_digest=None, truth_q_cut=None, truth_q_cut_source=None)


def test_fit_probe_is_seeded_and_selects_on_the_metric_it_reports():
    from helix.eval.probe import fit_probe
    from helix.eval.probe import group_r2

    def r(p, y, g):
        _, sse, sst = group_r2(p, y, g)
        return float(1 - sse.sum() / sst.sum())
    rng = np.random.default_rng(0)
    n = 6000
    e = np.repeat(np.arange(12), n // 12)
    X = rng.standard_normal((n, 8)).astype(np.float32)
    y = (X[:, 0] + 0.1 * rng.standard_normal(n) + 5 * (e % 3)).astype(np.float32)
    Xt, none = torch.from_numpy(X).half(), np.zeros((n, 0), np.float32)
    a = fit_probe(Xt, none, y, e, group=e, seed=1, device="cpu")
    b = fit_probe(Xt, none, y, e, group=e, seed=1, device="cpu")
    pa = a.predict(Xt, none)
    np.testing.assert_array_equal(pa, b.predict(Xt, none))
    assert r(pa, y, e) > 0.8 and a.val_score > 0.8          # R^2: charged for scale, not only rank
    # geometry alone: an unrelated column fits the between-event offsets, not the within-event signal
    geo = rng.standard_normal((n, 1)).astype(np.float32)
    g = fit_probe(torch.zeros((n, 0)), geo, y, e, group=e, device="cpu")
    assert r(g.predict(torch.zeros((n, 0)), geo), y, e) < 0.1
    # a prediction constant within every group explains nothing within them: R^2 0, not a NaN
    c = fit_probe(torch.zeros((n, 0)), (e % 3)[:, None].astype(np.float32), y, e, group=e, device="cpu")
    assert c.val_score == pytest.approx(0, abs=1e-6)


def test_fit_probe_uses_extra_columns_in_any_units_beside_many_features():
    """The geometry columns are standardised with the features: in their own units beside
    hundreds of unit-variance channels they were ignored (the along-wire random arm scored 0.005
    with columns that alone score 0.121)."""
    from helix.eval.probe import fit_probe
    rng = np.random.default_rng(0)
    n = 6000
    e = np.repeat(np.arange(12), n // 12)
    s = rng.standard_normal(n).astype(np.float32)
    X = torch.from_numpy(rng.standard_normal((n, 512)).astype(np.float32)).half()      # noise
    A = np.stack([1e-3 * s, np.ones(n, np.float32)], 1)               # the signal, tiny units; a constant
    p = fit_probe(X, A, s, e, seed=0, device="cpu").predict(X, A)
    assert np.corrcoef(p, s)[0, 1] > 0.9


def test_the_probe_fits_on_a_budget_and_keeps_no_features_of_a_scored_event(synth, monkeypatch):
    import helix.eval.probe as P
    rng = lambda: np.random.default_rng(3)                                             # noqa: E731
    assert np.array_equal(P.fit_rows(5, 4, rng()), np.arange(5))
    monkeypatch.setattr(P, "FIT_ROWS", 3000)         # 500 rows per training event: binds
    k = P.fit_rows(1000, 7, rng())
    assert len(k) == 428 and np.array_equal(k, np.unique(k)) and np.array_equal(k, P.fit_rows(1000, 7, rng()))
    d, ds = synth
    run = load_run(d, device="cpu")
    ctx = _pctx(run, len(ds), n_boot=5)
    m = P.UProbe(ctx)
    for e in _events(run, ds):
        m.add(e)
        assert (m.fit is None) == (e.index >= ctx.n_train)      # fitted at the first scored event
    assert P.gather(torch.zeros((5, 3)), np.zeros((0, 4), np.int64)).shape == (0, 12)   # an event without rows
    held = list(m.p["trained"])
    assert held and all(isinstance(x, np.ndarray) and x.ndim == 1 for x in held)    # predictions, no features
    assert 0 < m.result()["n_fit_rows"] <= 3000


def _fake_corpus(ds, seen=None):
    """``helix.eval._corpus`` on synthetic events: the dataset and what resolution would record."""
    def corpus(run, override):
        if seen is not None:
            seen["override"] = override
        return ds, dict(recorded="/nowhere", resolved=override or "/nowhere", check="corpus identity NOT "
                        "RECORDED by this run (predates the stamp); reading basis_digest=... unchecked")
    return corpus


def test_the_cli_scores_a_fine_tuned_denoiser_run(synth, tmp_path, monkeypatch):
    """``python -m helix.eval DENOISER_RUN``: the run's ``last`` weights, its FM run where recorded,
    the corpus as resolved, one JSON and the two window scores beside it -- which compare pairs
    within the run (presence against amplitude)."""
    pytest.importorskip("pimm_data", reason="the result records provenance, which names pimm-data")
    import helix.eval as E
    from helix.eval.__main__ import main
    from test_denoise import _write_denoise_run
    d, ds = synth
    den = tmp_path / "den"
    den.mkdir()
    _write_denoise_run(str(den), d)
    seen = {}
    monkeypatch.setattr(E, "_corpus", _fake_corpus(ds, seen))
    out = tmp_path / "e.json"
    assert main([str(den), "--out", str(out), "--max-events", "3", "--boot", "5", "--corpus", "/here"]) == 0
    res = json.load(open(out))
    assert res["n_events"] == 3 and set(res["metrics"]) == {"denoise"} and seen["override"] == "/here"
    assert res["run"]["weights"] == "last" and res["run"]["checkpoint"].endswith(os.path.join("last", "weights.pth"))
    assert res["fm"] == dict(recorded=str(d), resolved=str(d), note="as recorded")
    assert res["corpus"]["resolved"] == "/here" and "unchecked" in res["corpus"]["check"]
    assert set(res["truth"]) == {"q_cut", "q_cut_source"} and "_windows" not in res["metrics"]["denoise"]
    assert set(res["metrics"]["denoise"]) == {"presence", "amplitude", "cells", "headline"} and res["rejected"] == []
    z = np.load(tmp_path / "e.windows.npz")
    assert {f"meta/{k}" for k in W.WINDOW_META} | {"score/presence", "score/amplitude"} == set(z.files)
    assert set(np.unique(z["meta/ev"]).tolist()) == {0, 1, 2}
    pa = tmp_path / "pa.json"
    assert main(["compare", "--a", str(tmp_path / "e.windows.npz"), "--arm", "presence", "--arm-b", "amplitude",
                 "--boot", "5", "--out", str(pa)]) == 0
    r = json.load(open(pa))
    assert r["arm_b"] == "amplitude" and "floor_eff1pct_clear_0.1-0.2_mean" in r["a_minus_b"]


def test_the_cli_runs_the_along_wire_probe_on_an_fm_run(synth, tmp_path, monkeypatch):
    pytest.importorskip("pimm_data", reason="the result records provenance, which names pimm-data")
    import helix.eval as E
    from helix.eval.__main__ import main
    d, ds = synth
    monkeypatch.setattr(E, "_corpus", _fake_corpus(ds))
    out = tmp_path / "u.json"
    assert main(["--uprobe", str(d), "--out", str(out), "--probe-seeds", "1", "--boot", "5"]) == 0
    res = json.load(open(out))
    assert set(res["metrics"]) == {"uprobe"} and res["run"]["weights"] == "last" and res["probe_seeds"] == 1
    assert res["n_events"] == len(ds) and res["metrics"]["uprobe"]["n_train_events"] == 6
    assert "r2" in res["metrics"]["uprobe"]["trained"] and not (tmp_path / "u.windows.npz").exists()
    assert {"untrained", "d_over_untrained"} <= set(res["metrics"]["uprobe"]) and res["untrained"]["seed"] == 0
    with pytest.raises(SystemExit, match="--fm"):
        main(["--uprobe", str(d), "--fm", str(d), "--out", str(out)])


def test_the_cli_runs_the_probe_suite_on_an_fm_run(synth, tmp_path, monkeypatch):
    """``--probe``: the four metrics on one pass, every arm and paired difference in each; the
    uprobe numbers are the ones ``--uprobe`` gives alone (same rows, seeds and resamples)."""
    pytest.importorskip("pimm_data", reason="the result records provenance, which names pimm-data")
    import helix.eval as E
    from helix.eval.__main__ import main
    from helix.eval.probe import ARMS, METRICS, REFS
    d, ds = synth
    monkeypatch.setattr(E, "_corpus", _fake_corpus(ds))
    out, up = tmp_path / "p.json", tmp_path / "u.json"
    assert main(["--probe", str(d), "--out", str(out), "--probe-seeds", "1", "--boot", "5"]) == 0
    res = json.load(open(out))["metrics"]
    assert set(res) == set(METRICS)
    for name, r in res.items():
        assert set(ARMS) <= set(r) and all(f"d_over_{x}" in r for x in REFS), name
    assert set(res["motif"]["trained"]["recall"]) <= set(C.MOTIF_NAMES) and "ap" in res["presence"]["trained"]
    assert main(["--uprobe", str(d), "--out", str(up), "--probe-seeds", "1", "--boot", "5"]) == 0
    np.testing.assert_equal(json.load(open(up))["metrics"]["uprobe"], res["uprobe"])
    assert main(["--probe", str(d), "--metrics", "pid,motif", "--out", str(out), "--probe-seeds", "1", "--boot", "5"]) == 0
    assert set(json.load(open(out))["metrics"]) == {"pid", "motif"}
    with pytest.raises(ValueError, match="choose from"):
        main(["--probe", str(d), "--metrics", "floor", "--out", str(out)])
    with pytest.raises(SystemExit, match="--probe"):
        main([str(d), "--metrics", "pid", "--out", str(out)])


def test_resolve_exp_relocates_another_sites_run(tmp_path, monkeypatch):
    """A denoiser trained at S3DF names its FM run by an S3DF path; here it is the same path under
    this site's HELIX_EXP, or what ``--fm`` says. Neither: refused, naming the cure."""
    from helix.eval import resolve_exp
    rec = "/sdf/data/neutrino/omara/exp/helix/fm_cooldown/model/last"   # helix/sites/s3df.yaml's HELIX_EXP
    if os.path.exists(rec):
        pytest.skip("at S3DF: the recorded path exists")
    monkeypatch.setenv("HELIX_EXP", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="--fm"):
        resolve_exp(rec)
    (tmp_path / "fm_cooldown" / "model" / "last").mkdir(parents=True)
    path, note = resolve_exp(rec)
    assert path == str(tmp_path / "fm_cooldown" / "model" / "last") and "s3df" in note
    assert resolve_exp(str(tmp_path), override=str(tmp_path / "fm_cooldown")) == (str(tmp_path / "fm_cooldown"), "given")
    assert resolve_exp(str(tmp_path))[1] == "as recorded"
    with pytest.raises(FileNotFoundError, match="--fm"):
        resolve_exp(rec, override=str(tmp_path / "nope"))


def test_the_ft_eval_config_is_the_protocol_and_needs_four_ranks(monkeypatch):
    """configs/pimm/ft_eval.py: 1,024 labelled events for 16 epochs at one event per rank is 4,096
    steps only on 4 ranks, so any other world size is refused rather than run at another length."""
    import importlib.util
    if importlib.util.find_spec("pimm") is None:
        pytest.skip("pimm not importable in this env")
    from pimm.utils.config import Config
    from helix.paths import SiteError
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "pimm", "ft_eval.py")
    try:
        cfg = Config.fromfile(path)
    except (SiteError, FileNotFoundError, SystemExit) as exc:
        pytest.skip(f"config needs a root this site does not configure: {exc}")
    t, m = cfg.data["train"], cfg.model
    assert (t["n_events"], t["subset_seed"], cfg.epoch) == (1024, 0, 16) and cfg.required_world_size == 4
    assert m["type"] == "Coeff-Denoise" and m["lin_amp_scale"] == 0.0 and "dist" not in m
    assert m["pretrained"] and not m["freeze_encoder"]                  # the frozen diagnostic is an override
    from helix.integrations.pimm.trainer import check_world
    check_world(dict_cfg(batch_size=4, required_world_size=4), 4)
    for ws in (2, 16):
        with pytest.raises(ValueError, match="required_world_size"):
            check_world(dict_cfg(batch_size=ws, required_world_size=4), ws)
    with pytest.raises(ValueError, match="events per GPU"):
        check_world(dict_cfg(batch_size=8), 4)


def dict_cfg(**kw):
    """A config-like object (attribute access), as pimm's Config gives the trainer."""
    import types
    return types.SimpleNamespace(**kw)


# ---- the windows and the fine-grid join --------------------------------------------------

# The evaluation windows (helix.eval.events) and the fine-grid join in helix.data.cells.
#
# Synthetic events, CPU, numpy only. Each test pins one property the metrics must have for a
# patch-size comparison to mean anything: keys round-trip, a perfect prediction finds every
# isolated particle, the false-positive rate is set per view, windows are not centred on the
# particle they score, the within-group R^2 ignores offsets and charges scale, and a cell finds
# the tokens covering it with the tokenizer's own arithmetic.

def test_keys_round_trip_including_negative_ticks():
    g, fw, ft = np.array([0, 5, 3]), np.array([0, 17, 984]), np.array([-30, 0, 270])
    assert all((a == b).all() for a, b in zip(C.unkey(C.fkey(g, fw, ft)), (g, fw, ft)))


def _event(rng, n_part=40, grid=GRID):
    """Compact particles (a few wires x a few ticks) scattered over one plane, as a cells record
    on ``grid``, and kept-coefficient cells (placed on the 2 x 16 grid whatever ``grid``)."""
    g, w, t, q, trk = [], [], [], [], []
    for i in range(n_part):
        cw, ct = rng.integers(40, 900), rng.integers(200, 3000)
        ww, tt = np.meshgrid(np.arange(cw, cw + 3), np.arange(ct, ct + 20), indexing="ij")
        g.append(np.zeros(ww.size, int)); w.append(ww.ravel()); t.append(tt.ravel())
        q.append(np.full(ww.size, 100.0)); trk.append(np.full(ww.size, i))
    g, w, t, q, trk = map(np.concatenate, (g, w, t, q, trk))
    rec = C.cell_truth(g, w, t, q, trk, trk, np.zeros((len(q), 2)), grid)
    rec["trk_energy"] = 0.05 * (np.arange(n_part) + 1)
    cells = C.fkey(g, w // grid.fw, t // grid.ft)
    nw, nt = rng.integers(0, 500, 500) * GRID.fw, rng.integers(0, 250, 500) * GRID.ft      # pixel origins
    noise = C.fkey(np.zeros(500, int), nw // grid.fw, nt // grid.ft)
    return rec, np.concatenate([cells, noise])


N_CELL = (W.WW // GRID.fw) * (W.WT // GRID.ft)


def _charge(rec, keys):
    k, q = np.asarray(rec["key"]), np.asarray(rec["q"], np.float64)
    p = np.clip(np.searchsorted(k, keys), 0, len(k) - 1)
    return np.where(k[p] == keys, q[p], 0.0)


def _haze(rec, keys, value, r=8):
    """``value`` on every cell of ``keys`` with truth charge within ``r`` cells (wire and tick, its
    plane), else 0: what a prediction that blurs charge into the surroundings of tracks adds."""
    g, fw, ft = C.unkey(np.asarray(rec["key"])[np.asarray(rec["q"]) > 0])
    kg, kw, kt = C.unkey(keys)
    out = np.zeros(len(keys))
    for p in np.unique(kg):
        on = g == p
        occ = np.zeros((int(max(fw.max(initial=0), kw.max())) + 2 * r + 2,
                        int(max(ft.max(initial=0), kt.max())) + 2 * r + 2))
        occ[fw[on] + r, ft[on] + r] = 1
        S = np.pad(occ.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        m = kg == p
        i0, i1, j0, j1 = kw[m], kw[m] + 2 * r + 1, kt[m], kt[m] + 2 * r + 1        # grid offset r
        out[m] = np.where(S[i1, j1] - S[i0, j1] - S[i1, j0] + S[i0, j0] > 0, value, 0.0)
    return out


def test_truth_has_both_window_kinds_and_valid_keys():
    rec, ck = _event(np.random.default_rng(0))
    tr = W.event_truth(rec, ck, np.random.default_rng(1))
    kinds = [m["kind"] for m in tr["meta"]]
    assert {"iso", "bg", "near"} <= set(kinds) <= {"iso", "bg", "near", "isox"}
    assert kinds.count("bg") <= W.N_BG_PLANE * 1 and kinds.count("near") <= W.N_BG_PLANE    # one plane here
    assert len(tr["wkey"]) == len(tr["meta"]) * N_CELL
    q = _charge(rec, tr["wkey"])
    near_charge = _haze(rec, tr["wkey"], 1.0) > 0                 # charge within 8 cells
    for i, m in enumerate(tr["meta"]):
        cells = slice(i * N_CELL, (i + 1) * N_CELL)
        assert np.array_equal(tr["wkey"][cells], W.window_cells(m["g"], m["w0"], m["t0"], GRID))
        if m["kind"] == "bg":
            assert q[cells].sum() == 0 and np.isnan(m["E"]) and not near_charge[cells].any()
            assert np.isin(tr["wkey"][cells], ck).any()
        elif m["kind"] == "near":                                  # empty, a kept coefficient, charge beside
            assert q[cells].sum() == 0 and np.isnan(m["E"]) and near_charge[cells].any()
            assert np.isin(tr["wkey"][cells], ck).any()
        else:
            assert m["E"] > 0 and q[cells].sum() > 0
            if m["kind"] == "isox":                                # the extra draws are clear ones
                assert m["ctx"] == "clear"
    # near, then the extra clear windows, are drawn last: iso and bg are what they were without them
    from helix.eval import events as EV
    import unittest.mock as um
    with um.patch("helix.data.denoise.near_windows", lambda *a, **k: []):
        old = EV.event_truth(rec, ck, np.random.default_rng(1))
    keep = lambda meta: [m for m in meta if m["kind"] in ("iso", "bg")]          # noqa: E731
    assert keep(old["meta"]) == keep(tr["meta"])


def test_a_window_is_the_same_box_on_any_grid():
    """window_cells takes its box in wires and ticks: the same window holds the same charge on a
    1 x 4 truth as on the 2 x 16 one of the same pixels, in 8x as many cells."""
    rec2, _ = _event(np.random.default_rng(0))
    rec4, _ = _event(np.random.default_rng(0), grid=C.Grid(1, 4))
    rng = np.random.default_rng(5)
    held = 0
    for _ in range(300):
        w0, t0 = int(rng.integers(0, 470)) * 2, int(rng.integers(0, 200)) * 16
        k2, k4 = W.window_cells(0, w0, t0, GRID), W.window_cells(0, w0, t0, C.Grid(1, 4))
        assert len(k4) == 8 * len(k2) == 8 * N_CELL
        q2, q4 = _charge(rec2, k2).sum(), _charge(rec4, k4).sum()
        assert q4 == pytest.approx(q2, rel=1e-12, abs=1e-9)
        held += q2 > 0
    assert held > 10
    with pytest.raises(ValueError, match="whole number"):
        W.window_cells(0, 0, 0, C.Grid(3, 16))                     # 32 wires are not whole 3-wire cells


def test_the_windows_of_a_1x4_truth_keep_their_physical_rules():
    """event_truth on a 1 x 4 truth: every window is 32 wires x 128 ticks; a far window has no
    charge within PAD of it, a near one none within MARGIN but some within PAD -- checked on the
    pixels, so the rules are the same boxes as on the 2 x 16 truth."""
    grid = C.Grid(1, 4)
    rec, ck = _event(np.random.default_rng(0), grid=grid)
    tr = W.event_truth(rec, ck, np.random.default_rng(1))
    assert {"iso", "bg", "near"} <= {m["kind"] for m in tr["meta"]}
    n = (W.WW // grid.fw) * (W.WT // grid.ft)
    assert len(tr["wkey"]) == len(tr["meta"]) * n
    g, cw, ct = C.unkey(rec["key"][np.asarray(rec["q"]) > 0])
    pw, pt = cw * grid.fw, ct * grid.ft                            # each charged cell's first pixel

    def charge_near(m, box):
        return ((g == m["g"]) & (pw >= m["w0"] - box[0]) & (pw < m["w0"] + W.WW + box[0])
                & (pt >= m["t0"] - box[1]) & (pt < m["t0"] + W.WT + box[1])).any()
    for i, m in enumerate(tr["meta"]):
        wk = tr["wkey"][i * n:(i + 1) * n]
        assert np.array_equal(wk, W.window_cells(m["g"], m["w0"], m["t0"], grid))
        assert m["w0"] % grid.fw == 0 and m["t0"] % grid.ft == 0
        if m["kind"] == "bg":
            assert not charge_near(m, W.PAD)
        elif m["kind"] == "near":
            assert not charge_near(m, W.MARGIN) and charge_near(m, W.PAD)


def test_every_plane_gets_its_own_background():
    rec, ck = _event(np.random.default_rng(0))
    g, fw, ft = C.unkey(ck)
    ck = np.concatenate([ck, C.fkey(np.full(len(ck), 2), fw, ft)])      # a second plane: noise only
    tr = W.event_truth(rec, ck, np.random.default_rng(1))
    bg = [m["g"] for m in tr["meta"] if m["kind"] == "bg"]
    assert bg.count(0) == W.N_BG_PLANE and bg.count(2) == W.N_BG_PLANE


def test_far_background_is_uniform_in_area_not_in_kept_count():
    """A noise-only plane with one window-sized patch fully kept (128 cells) and one kept cell per
    window-sized block elsewhere (100): a far window lands on the patch at about its share of the
    AREA (a few %), not its share of the kept cells (128/228, which centring on a kept cell gave)."""
    rec, ck = _event(np.random.default_rng(0))
    nw, nt = W.WW // GRID.fw, W.WT // GRID.ft
    bw, bt = np.meshgrid(np.arange(10) * nw, np.arange(10) * nt, indexing="ij")
    sparse = C.fkey(np.full(100, 3), bw.ravel() + 3, bt.ravel() + 2)
    pw, pt = np.meshgrid(np.arange(nw), np.arange(nt), indexing="ij")
    patch = C.fkey(np.full(nw * nt, 3), pw.ravel() + 5 * nw, pt.ravel() + 5 * nt)
    ck3 = np.unique(np.concatenate([ck, sparse, patch]))
    on = 0
    n = 0
    for s in range(20):
        tr = W.event_truth(rec, ck3, np.random.default_rng(s))
        for i, m in enumerate(tr["meta"]):
            if m["kind"] == "bg" and m["g"] == 3:
                n += 1
                on += np.isin(tr["wkey"][i * N_CELL:(i + 1) * N_CELL], patch).any()
    assert n == 20 * W.N_BG_PLANE and on / n < 0.15


def test_windows_are_not_centred_on_the_particle():
    rec, ck = _event(np.random.default_rng(0))
    tr = W.event_truth(rec, ck, np.random.default_rng(1))
    q = _charge(rec, tr["wkey"]).reshape(len(tr["meta"]), W.WW // GRID.fw, W.WT // GRID.ft)
    wire = np.arange(W.WW // GRID.fw)[:, None]
    off = [(qi * wire).sum() / qi.sum() - (W.WW // GRID.fw - 1) / 2 for qi, m in zip(q, tr["meta"]) if m["kind"] == "iso"]
    assert np.std(off) > 0.5


def test_a_perfect_prediction_scores_perfectly():
    rec, ck = _event(np.random.default_rng(0))
    tr = W.event_truth(rec, ck, np.random.default_rng(1))
    out = W.score_windows(_charge(rec, tr["wkey"]), [dict(m, ev=0) for m in tr["meta"]], n_boot=5)
    effs = [v[0] for k, v in out.items() if k.startswith("floor_eff1pct_") and v[0] == v[0]]
    assert effs and all(v == 1.0 for v in effs)        # every isolated particle beats empty windows
    assert out["n_windows"]["bg_U"] > 0 and out["n_windows"]["bg_V"] == 0
    assert out["near_fpr_at_far_U"][0] == 0.0 and out["n_windows"]["near_U"] > 0
    assert np.isnan(out["floor_eff1pct_clear_0.1-0.2_V"][0])            # no V window: not a 0
    assert np.isnan(out["floor_eff1pct_clear_0.1-0.2_mean"][0])         # nor is the view mean
    assert not any(k.startswith("auc") or k.endswith("_ev") for k in out)


def test_a_haze_around_tracks_is_free_on_the_far_background_and_priced_on_the_near():
    """A prediction that puts charge (above any particle's) on every cell within 8 cells of truth
    detects every clear particle against the far background, which keeps those surroundings
    empty by construction -- and no crowded one against the near background, on which the far
    threshold fires every time."""
    rec, ck = _event(np.random.default_rng(0), n_part=120)
    tr = W.event_truth(rec, ck, np.random.default_rng(1))
    meta = [dict(m, ev=0) for m in tr["meta"]]
    q = _charge(rec, tr["wkey"])
    hazy = np.maximum(q, _haze(rec, tr["wkey"], 1.5 * q.max()))
    good, bad = (W.score_windows(s, meta, n_boot=5) for s in (q, hazy))
    ok = lambda k: good[k][0] == good[k][0]                                       # noqa: E731
    clear = [nm for nm in W.ENERGY_NAMES if ok(f"floor_eff1pct_clear_{nm}")]
    crowded = [nm for nm in W.ENERGY_NAMES if ok(f"floor_eff1pct_crowded_near_{nm}")]
    assert clear and crowded
    for nm in clear:
        assert bad[f"floor_eff1pct_clear_{nm}"][0] == 1.0 == good[f"floor_eff1pct_clear_{nm}"][0]   # far: blind
        assert bad[f"floor_eff1pct_clear_{nm}_U"][0] == 1.0
    for nm in crowded:
        assert bad[f"floor_eff1pct_crowded_near_{nm}"][0] == 0.0 and good[f"floor_eff1pct_crowded_near_{nm}"][0] == 1.0
        assert bad[f"floor_eff1pct_crowded_near_{nm}_U"][0] == 0.0
    assert bad["near_fpr_at_far_U"][0] == 1.0 and good["near_fpr_at_far_U"][0] == 0.0


def test_the_matched_floor_compares_iso_and_background_at_the_same_distance_from_charge():
    """A predictor that hazes charge near activity: far windows score 0, near windows 3. Iso
    windows with clear padding score 5 and are all found at the far threshold; crowded iso
    windows score like the near windows (3, the haze alone), so the matched near threshold finds
    none of them. Mixed iso windows are in no number."""
    meta, score = [], []
    for e in range(10):
        meta += [dict(kind="bg", g=0, E=np.nan, ev=e)] * 20 + [dict(kind="near", g=0, E=np.nan, ev=e)] * 20
        score += [0.0] * 20 + [3.0] * 20
        meta += [dict(kind="iso", g=0, E=0.15, ev=e, ctx="clear")] * 3
        meta += [dict(kind="iso", g=0, E=0.15, ev=e, ctx="crowded")] * 3
        meta += [dict(kind="iso", g=0, E=0.15, ev=e, ctx="mixed")] * 3
        score += [5.0] * 3 + [3.0] * 3 + [9.0] * 3
    stat, _, counts = W.window_stat(np.repeat(np.asarray(score), N_CELL), meta)
    got = stat(np.ones(10, np.int64))
    assert got["floor_eff1pct_clear_0.1-0.2"] == 1.0 == got["floor_eff1pct_clear_0.1-0.2_U"]
    assert got["floor_eff1pct_crowded_near_0.1-0.2"] == 0.0 == got["floor_eff1pct_crowded_near_0.1-0.2_U"]
    assert np.isnan(got["floor_eff1pct_clear_0.1-0.2_mean"])           # V and Y have no windows
    assert counts["clear_0.1-0.2_U"] == 30 == counts["crowded_0.1-0.2_U"] and counts["iso_U"] == 90
    assert got["near_fpr_at_far_U"] == 1.0 and np.isnan(got["near_fpr_at_far_V"])
    sfx = ("", "_U", "_V", "_Y", "_mean")
    assert set(got) == ({f"{m}_{k}_{nm}{v}" for m in ["floor_eff1pct", "lauc"] + [f"eff{f:g}" for f in W.CURVE_FPRS]
                         for k in ("clear", "crowded_near") for nm in W.ENERGY_NAMES for v in sfx}
                        | {f"e50_{k}{v}" for k in ("clear", "crowded_near") for v in sfx}
                        | {f"near_fpr_at_far_{v}" for v in W.VIEWS})          # no kept recorded: no frac_kept
    assert got["lauc_clear_0.1-0.2"] == 1.0 and got["lauc_crowded_near_0.1-0.2"] == 0.0


def test_the_view_mean_is_the_mean_of_the_three_views():
    """Clear windows on all three views, found on U only: per view 1, 0, 0; their mean 1/3; the
    pooled value weighs the views by their window counts (U has 3 of the 5 per event)."""
    meta, score = [], []
    for e in range(10):
        for g, n_iso, s in ((0, 3, 5.0), (1, 1, 0.0), (2, 1, 0.0)):
            meta += [dict(kind="bg", g=g, E=np.nan, ev=e)] * 20 + [dict(kind="iso", g=g, E=0.05, ev=e, ctx="clear")] * n_iso
            score += [1.0] * 20 + [s] * n_iso
    got = W.window_stat(np.repeat(np.asarray(score), N_CELL), meta)[0](np.ones(10, np.int64))
    k = "floor_eff1pct_clear_0-0.1"
    assert [got[f"{k}_{v}"] for v in W.VIEWS] == [1.0, 0.0, 0.0]
    assert got[f"{k}_mean"] == pytest.approx(1 / 3) and got[k] == pytest.approx(3 / 5)


def test_the_extra_clear_windows_count_in_clear():
    """isox windows (extra clear draws) score in the clear efficiency; crowded ones are iso alone."""
    meta, score = [], []
    for e in range(10):
        meta += [dict(kind="bg", g=0, E=np.nan, ev=e)] * 20
        score += [0.0] * 20
        meta += [dict(kind="iso", g=0, E=0.15, ev=e, ctx="crowded"), dict(kind="isox", g=0, E=0.15, ev=e, ctx="clear")]
        score += [0.0, 5.0]
    stat, _, counts = W.window_stat(np.repeat(np.asarray(score), N_CELL), meta)
    got = stat(np.ones(10, np.int64))
    assert got["floor_eff1pct_clear_0.1-0.2"] == 1.0 and np.isnan(got["floor_eff1pct_crowded_near_0.1-0.2"])
    assert counts["isox_U"] == 10 and counts["clear_0.1-0.2_U"] == 10 and counts["iso_U"] == 10


def test_the_threshold_is_each_views_own():
    """A noisy view's background sets only that view's threshold: a quiet view's particles,
    above its own background but below the noisy one's, are all detected."""
    rng = np.random.default_rng(0)
    meta, score = [], []
    for g, scale in ((0, 1.0), (1, 1.0), (2, 10.0)):
        for _ in range(300):
            meta.append(dict(kind="bg", g=g, E=np.nan, ev=int(rng.integers(0, 30))))
            score.append(scale * rng.random())
        for _ in range(50):
            meta.append(dict(kind="iso", g=g, E=0.15, ev=int(rng.integers(0, 30)), ctx="clear"))
            score.append(scale * (1.5 + rng.random()))
    out = W.score_windows(np.repeat(score, N_CELL), meta, n_boot=5)
    assert out["floor_eff1pct_clear_0.1-0.2"][0] == 1.0
    pooled = np.quantile([s for s, m in zip(score, meta) if m["kind"] == "bg"], 0.99)
    assert np.mean([s > pooled for s, m in zip(score, meta) if m["kind"] == "iso"]) < 0.7   # what one pooled cut gives


def test_wquantile_is_numpys_quantile_of_the_repeated_values():
    rng = np.random.default_rng(0)
    x = np.sort(rng.normal(size=300).round(2))                  # ties included
    w = rng.integers(0, 4, 300)
    w[-1] = 1
    q = np.array([0.0, 0.001, 0.37, 0.5, 0.99, 0.999, 1.0])
    np.testing.assert_allclose(W.wquantile(x, np.cumsum(w), q), np.quantile(np.repeat(x, w), q), rtol=0, atol=1e-12)


def _curve_meta(n_ev=20, n_bg=500, n_iso=50, rng=None):
    """One view: far windows scored uniform on [0, 1), clear windows uniform on [0.9, 1) -- at
    false-positive rate f the efficiency is 10 f up to f = 0.1."""
    meta, score = [], []
    for e in range(n_ev):
        meta += [dict(kind="bg", g=0, E=np.nan, ev=e)] * n_bg
        score += list((np.arange(n_bg) + rng.random(n_bg)) / n_bg)
        meta += [dict(kind="iso", g=0, E=0.15, ev=e, ctx="clear")] * n_iso
        score += list(0.9 + 0.1 * (np.arange(n_iso) + rng.random(n_iso)) / n_iso)
    return meta, np.asarray(score)


def test_the_lauc_is_the_efficiency_averaged_over_log_fpr():
    """eff(f) = 10 f on [1e-3, 1e-1]: its average over log10 f is 0.99 / (2 ln 10); every curve
    point is 10 f; the old 1% key is the curve's 1% point."""
    meta, score = _curve_meta(rng=np.random.default_rng(0))
    got = W.window_stat(np.repeat(score, N_CELL), meta)[0](np.ones(20, np.int64))
    assert got["lauc_clear_0.1-0.2_U"] == pytest.approx(0.99 / (2 * np.log(10)), rel=5e-3)
    for f in W.CURVE_FPRS:
        assert got[f"eff{f:g}_clear_0.1-0.2_U"] == pytest.approx(10 * f, abs=0.02)
    assert got["floor_eff1pct_clear_0.1-0.2_U"] == got["eff0.01_clear_0.1-0.2_U"]
    assert got["lauc_clear_0.1-0.2_U"] == got["lauc_clear_0.1-0.2"]          # one view: pooled = U


def test_e50_is_where_the_turn_on_crosses_half():
    """Clear particles log-uniform over 0.01-10 MeV, found exactly above 0.3 MeV: E50 is 0.3 to
    within one fine bin; a turn-on already above half in its lowest bin has no crossing (NaN)."""
    rng = np.random.default_rng(1)
    meta, score = [], []
    for e in range(40):
        E = 10 ** rng.uniform(-2, 1, 60)
        meta += [dict(kind="bg", g=0, E=np.nan, ev=e)] * 100 + [dict(kind="iso", g=0, E=x, ev=e, ctx="clear") for x in E]
        score += list(rng.random(100)) + list(np.where(E > 0.3, 2.0, 0.0))
    got = W.window_stat(np.repeat(score, N_CELL), meta)[0](np.ones(40, np.int64))
    assert 0.3 / 1.6 < got["e50_clear_U"] < 0.3 * 1.6 and got["e50_clear"] == got["e50_clear_U"]
    assert np.isnan(W.e50(np.array([0.7, 0.9, 1.0]), np.array([1.0, 2.0, 3.0])))
    assert np.isnan(W.e50(np.array([0.1, 0.2, np.nan]), np.array([1.0, 2.0, 3.0])))
    assert W.e50(np.array([0.0, np.nan, 1.0]), np.array([1.0, 2.0, 4.0])) == pytest.approx(2.0)   # log midpoint


def test_frac_kept_is_the_share_of_positives_with_a_kept_coefficient():
    meta, score = [], []
    for e in range(10):
        meta += [dict(kind="bg", g=0, E=np.nan, ev=e, kept=True)] * 20
        meta += [dict(kind="iso", g=0, E=0.15, ev=e, ctx="clear", kept=k) for k in (True, True, True, False)]
        score += [0.0] * 20 + [1.0] * 4
    got = W.window_stat(np.repeat(score, N_CELL), meta)[0](np.ones(10, np.int64))
    assert got["frac_kept_clear_0.1-0.2_U"] == 0.75 == got["frac_kept_clear_0.1-0.2"]


def test_the_bootstrap_interval_is_95_percent_and_resamples_seeds_then_events():
    """Default coverage 95%: wider than the old 68%. With seeds, ``stat`` gets per-seed weights
    drawn before the events; two seeds that disagree widen the interval by their spread."""
    v = np.arange(20.0)
    stat = lambda m: {"m": float((m * v).sum() / m.sum())}                       # noqa: E731
    p95, p68 = W.bootstrap(stat, 20, n_boot=400)["m"], W.bootstrap(stat, 20, n_boot=400, level=0.68)["m"]
    assert p95[1] < p68[1] < p68[0] < p68[2] < p95[2]
    seen = []

    def two(m, s):
        seen.append(s)
        per = [float((m * v).sum() / m.sum()), float((m * v).sum() / m.sum()) + 10.0]   # seed 1 sits 10 higher
        return {"m": float(np.average(per, weights=s))}
    pt, lo, hi = W.bootstrap(two, 20, n_boot=400, n_seeds=2)["m"]
    assert pt == pytest.approx(14.5) and (seen[0] == 1).all() and all(s.sum() == 2 for s in seen)
    assert lo < 9.5 + 1 and hi > 19.5 - 1                       # the seed draws span both seeds


def test_group_r2_ignores_offsets_and_charges_scale():
    from helix.eval.probe import group_r2
    rng = np.random.default_rng(0)
    grp = np.repeat(np.arange(10), 50)
    y = rng.standard_normal(500) + 10 * grp                 # between-group variance dominates
    r2 = lambda p: (lambda k, sse, sst: 1 - sse.sum() / sst.sum())(*group_r2(p, y, grp))   # noqa: E731
    assert r2(y + 7 * rng.standard_normal(10)[grp]) == pytest.approx(1.0)      # a per-group offset is free
    assert r2(np.zeros(500)) == pytest.approx(0.0) and r2(10 * grp) == pytest.approx(0.0)
    assert r2(3 * y) < 0                                 # perfectly correlated, wrong scale
    keys, sse, sst = group_r2(y, y, grp)
    assert keys.tolist() == list(range(10)) and (sse == 0).all() and (sst > 0).all()


def test_bootstrap_weighs_an_event_by_how_often_it_was_drawn():
    v, seen = np.arange(20.0), []

    def stat(m):
        seen.append(m)
        return {"m": float((m * v).sum() / m.sum())}

    pt, lo, hi = W.bootstrap(stat, 20, n_boot=200)["m"]
    assert pt == pytest.approx(9.5) and lo < pt < hi
    assert (seen[0] == 1).all() and all(m.sum() == 20 for m in seen) and any(m.max() > 1 for m in seen)


def test_cell_inputs_matches_the_gather_arithmetic():
    """cell_inputs: the covering tokens and offset features of the tokenizer's own pixel_cells."""
    from helix.model.tokenize import PatchConfig, pixel_cells
    cfg = PatchConfig()
    rng = np.random.default_rng(0)
    bl = np.array([280, 280, 560, 1120])
    keys = C.fkey(rng.integers(0, 6, 400), rng.integers(0, 900, 400), rng.integers(0, 260, 400))
    g, fw, ft = C.unkey(keys)
    w, t = fw * GRID.fw, ft * GRID.ft + GRID.ft // 2
    pc = pixel_cells(g, w, t, bl, cfg)
    tok_keys = np.unique(pc[rng.random(pc.shape) < 0.5])        # a token set covering about half
    idx, aux = J.cell_inputs(keys, tok_keys, bl, cfg, GRID)
    order = np.argsort(tok_keys); cks = tok_keys[order]
    pos = np.clip(np.searchsorted(cks, pc), 0, len(cks) - 1)
    ref_idx = np.where(cks[pos] == pc, order[pos], -1)
    dec = (1 << np.asarray(cfg.lev)).astype(np.float64); toff = np.asarray(cfg.toff)[g % 3]
    offs = []
    for b in range(cfg.n_bands):
        tau = (t + toff) / dec[b] - cfg.delta[b]
        offs += [(w % cfg.pw + 0.5) / cfg.pw, (tau / cfg.pt) % 1.0]
    x = np.stack(offs, 1).astype(np.float32)
    ang = 2 * np.pi * x[..., None] * np.array([1, 2, 3], np.float32)
    ref_aux = np.concatenate([(ref_idx >= 0).astype(np.float32),
                              np.concatenate([np.sin(ang), np.cos(ang)], -1).reshape(len(keys), -1)], 1)
    np.testing.assert_array_equal(idx, ref_idx)
    np.testing.assert_allclose(aux, ref_aux)
    assert aux.shape == (len(keys), 13 * cfg.n_bands)


def test_coeff_cells_are_the_cells_under_the_kept_coefficients():
    from helix.model.tokenize import PatchConfig, tick_of_tau
    cfg = PatchConfig()
    band, g, wire, tau = np.array([0, 3, 4, 0]), np.array([1, 2, 2, 1]), np.array([10, 11, 12, 10]), np.array([5, 9, 9, 5])
    got = J.coeff_cells(band, g, wire, tau, cfg, GRID)
    k = band < cfg.n_bands                                              # D1 is not tokenized
    want = np.unique(C.fkey(g[k], wire[k] // GRID.fw, np.floor(tick_of_tau(tau[k], g[k], band[k], cfg) / GRID.ft)))
    np.testing.assert_array_equal(got, want)
    assert len(got) == 2


def test_near_windows_are_empty_but_beside_charge():
    rng = np.random.default_rng(3)
    keys, q = [], []
    for g in (0, 4):                                               # two planes, a few compact blobs each
        for _ in range(6):
            cw, ct = rng.integers(20, 400), rng.integers(20, 200)
            ww, tt = np.meshgrid(np.arange(cw, cw + 3), np.arange(ct, ct + 2), indexing="ij")
            keys.append(C.fkey(np.full(ww.size, g), ww.ravel(), tt.ravel())); q.append(np.full(ww.size, 500.0))
    keys, q = np.concatenate(keys), np.concatenate(q)
    order = np.argsort(keys); keys, q = keys[order], q[order]
    wins = near_windows(keys, q, np.random.default_rng(0), GRID, n=20)
    assert 0 < len(wins) <= 20 and {g for g, _, _ in wins} == {0, 4}
    G, CW, CT = C.unkey(keys)
    for g, w0, t0 in wins:
        assert w0 % GRID.fw == 0 and t0 % GRID.ft == 0
        fw, ft = w0 // GRID.fw, t0 // GRID.ft
        on = G == g
        inside = (CW >= fw - 1) & (CW < fw + W.WW // GRID.fw + 1) & (CT >= ft - 1) & (CT < ft + W.WT // GRID.ft + 1)
        near = (CW >= fw - 8) & (CW < fw + W.WW // GRID.fw + 8) & (CT >= ft - 8) & (CT < ft + W.WT // GRID.ft + 8)
        assert not (on & inside).any() and (on & near).any()
    assert wins == near_windows(keys, q, np.random.default_rng(0), GRID, n=20)


def test_cell_neighbors_centre_is_the_covering_token_and_shifts_by_one_patch():
    from helix.model.tokenize import PatchConfig, cell_key, pixel_cells, unpack_cell_key
    cfg = PatchConfig()
    bl = np.array([271, 271, 542, 1084, 2168])
    rng = np.random.default_rng(0)
    toks = []
    for b in range(cfg.n_bands):
        for wb in range(2, 8):
            for tb in range(2, 12):
                toks.append(cell_key(1, b, wb * cfg.pw, tb * cfg.pt, cfg))
    ck = np.array(rng.permutation(toks), np.int64)
    keys = C.fkey(np.full(40, 1), rng.integers(40, 100, 40), rng.integers(20, 60, 40))
    nbr = J.cell_neighbors(keys, ck, bl, cfg, GRID)
    idx, _ = J.cell_inputs(keys, ck, bl, cfg, GRID)
    assert nbr.shape == (40, cfg.n_bands, 9) and np.array_equal(nbr[:, :, 4], idx)
    g, fw, ft = C.unkey(keys)
    pc = pixel_cells(g, fw * GRID.fw, ft * GRID.ft + GRID.ft // 2, bl, cfg)
    for j, (dw, dt) in enumerate([(a, c) for a in (-1, 0, 1) for c in (-1, 0, 1)]):
        hit = nbr[:, :, j] >= 0
        _, _, wb, tb = unpack_cell_key(ck[nbr[:, :, j][hit]])
        _, _, wb0, tb0 = unpack_cell_key(pc[hit])
        assert np.array_equal(wb, wb0 + dw) and np.array_equal(tb, tb0 + dt)


def _dump(path, meta, **scores):
    """A windows dump as the CLI writes one: ``meta/<key>`` per window, ``score/<name>``."""
    arr = lambda k: np.array([m[k] for m in meta])                              # noqa: E731
    np.savez(path, **{f"meta/{k}": arr(k) for k in meta[0]}, **{f"score/{k}": v for k, v in scores.items()})


def _clear_meta(n_ev=20, views=(0,), n_bg=30, n_iso=5):
    meta = []
    for e in range(n_ev):
        for g in views:
            meta += [dict(ev=e, kind="bg", g=g, E=np.nan, ctx="", w0=0, t0=0)] * n_bg
            meta += [dict(ev=e, kind="iso", g=g, E=0.15, ctx="clear", w0=32, t0=0)] * n_iso
    return meta


def test_compare_is_paired_over_identical_windows(tmp_path):
    """Two runs scored on the same windows: A - B over shared resamples, zero for identical
    scores and exact for a known difference; different windows -- events, origins, a key only
    one dump has -- are refused."""
    from helix.eval.__main__ import main as cli
    rng = np.random.default_rng(0)
    meta = _clear_meta()
    s_bg = rng.random(len(meta))
    is_iso = np.array([m["kind"] == "iso" for m in meta])
    a = np.where(is_iso, 2.0, s_bg)                      # every iso window above every bg: found
    b = np.where(is_iso, np.where(np.arange(len(meta)) % 2 == 0, 2.0, 0.0), s_bg)   # half of them
    _dump(tmp_path / "a.npz", meta, presence=a)
    _dump(tmp_path / "b.npz", meta, presence=b)
    cli(["compare", "--a", str(tmp_path / "a.npz"), "--b", str(tmp_path / "a.npz"), "--out", str(tmp_path / "aa.json")])
    same = json.load(open(tmp_path / "aa.json"))
    assert same["a_minus_b"]["floor_eff1pct_clear_0.1-0.2"] == [0.0, 0.0, 0.0] and same["n_pairs"] == 1
    cli(["compare", "--a", str(tmp_path / "a.npz"), "--b", str(tmp_path / "b.npz"), "--out", str(tmp_path / "ab.json")])
    d = json.load(open(tmp_path / "ab.json"))["a_minus_b"]["floor_eff1pct_clear_0.1-0.2"]
    assert d[0] == pytest.approx(1.0 - (b[is_iso] > 1).mean()) and d[1] <= d[0] <= d[2]
    other = [dict(m, ev=19 - m["ev"]) for m in meta]
    _dump(tmp_path / "c.npz", other, presence=a)
    with pytest.raises(SystemExit, match="differ"):
        cli(["compare", "--a", str(tmp_path / "a.npz"), "--b", str(tmp_path / "c.npz"), "--out", str(tmp_path / "x.json")])
    moved = [dict(m, w0=64) if m["kind"] == "bg" else m for m in meta]        # far windows elsewhere
    _dump(tmp_path / "w.npz", moved, presence=a)
    with pytest.raises(SystemExit, match=r"differ \(w0\)"):
        cli(["compare", "--a", str(tmp_path / "a.npz"), "--b", str(tmp_path / "w.npz"), "--out", str(tmp_path / "x.json")])
    _dump(tmp_path / "f.npz", [dict(m, flag=True) for m in meta], presence=a)
    with pytest.raises(SystemExit, match="only some dumps record flag"):
        cli(["compare", "--a", str(tmp_path / "a.npz"), "--b", str(tmp_path / "f.npz"), "--out", str(tmp_path / "x.json")])
    with pytest.raises(SystemExit, match="no score"):
        cli(["compare", "--a", str(tmp_path / "a.npz"), "--arm-b", "amplitude", "--out", str(tmp_path / "x.json")])


def test_compare_averages_the_seed_files_of_each_arm(tmp_path):
    """Two seeds a side: the pairs' differences are averaged and their spread is the seed
    half-range; one file on a side pairs with every file on the other; a seed scored on other
    windows is refused."""
    from helix.eval.__main__ import main as cli
    rng = np.random.default_rng(2)
    meta = _clear_meta()
    s_bg = rng.random(len(meta))
    is_iso = np.array([m["kind"] == "iso" for m in meta])
    half = np.arange(len(meta)) % 2 == 0
    found = np.where(is_iso, 2.0, s_bg)                  # every clear window found
    some = np.where(is_iso, np.where(half, 2.0, 0.0), s_bg)
    _dump(tmp_path / "a0.npz", meta, presence=found)
    _dump(tmp_path / "a1.npz", meta, presence=found)
    _dump(tmp_path / "b0.npz", meta, presence=found)
    _dump(tmp_path / "b1.npz", meta, presence=some)
    cli(["compare", "--a", str(tmp_path / "a0.npz"), str(tmp_path / "a1.npz"),
         "--b", str(tmp_path / "b0.npz"), str(tmp_path / "b1.npz"), "--out", str(tmp_path / "s.json")])
    r = json.load(open(tmp_path / "s.json"))
    one = 1.0 - (some[is_iso] > 1).mean()                # seed 1's difference; seed 0's is 0
    k = "floor_eff1pct_clear_0.1-0.2"
    assert r["n_pairs"] == 2 and r["a_minus_b"][k][0] == pytest.approx(one / 2, abs=1e-3)
    assert r["seed_half_range"][k] == pytest.approx(one / 2, abs=1e-3)
    lo, hi = r["a_minus_b"][k][1:]                             # seeds resampled: the interval spans them
    assert lo < one / 4 and hi > 3 * one / 4 and r["resampled"].startswith("training-seed pairs")
    cli(["compare", "--a", str(tmp_path / "a0.npz"), "--b", str(tmp_path / "b0.npz"), str(tmp_path / "b1.npz"),
         "--out", str(tmp_path / "s1.json")])
    assert json.load(open(tmp_path / "s1.json"))["a_minus_b"][k][0] == pytest.approx(one / 2, abs=1e-3)
    _dump(tmp_path / "b2.npz", [dict(m, ev=(m["ev"] + 1) % 20) for m in meta], presence=found)
    with pytest.raises(SystemExit, match="differ"):
        cli(["compare", "--a", str(tmp_path / "a0.npz"), str(tmp_path / "a1.npz"),
             "--b", str(tmp_path / "b0.npz"), str(tmp_path / "b2.npz"), "--out", str(tmp_path / "x.json")])
    with pytest.raises(SystemExit, match="pair seed by seed"):
        cli(["compare", "--a", str(tmp_path / "a0.npz"), str(tmp_path / "a1.npz"), "--b", str(tmp_path / "b0.npz"),
             str(tmp_path / "b1.npz"), str(tmp_path / "b0.npz"), "--out", str(tmp_path / "x.json")])


def test_compare_shows_a_difference_carried_by_some_views(tmp_path):
    """B finds every clear window on U and none on V or Y: the pooled difference is positive, its
    views block shows U at 0 and V, Y above it, not of one sign."""
    from helix.eval.__main__ import main as cli
    rng = np.random.default_rng(1)
    meta = _clear_meta(n_ev=30, views=(0, 1, 2), n_bg=20, n_iso=4)
    s_bg = rng.random(len(meta))
    iso = np.array([m["kind"] == "iso" for m in meta])
    g = np.array([m["g"] for m in meta])
    _dump(tmp_path / "a.npz", meta, presence=np.where(iso, 2.0, s_bg))
    _dump(tmp_path / "b.npz", meta, presence=np.where(iso & (g == 0), 2.0, np.where(iso, 0.0, s_bg)))
    cli(["compare", "--a", str(tmp_path / "a.npz"), "--b", str(tmp_path / "b.npz"), "--out", str(tmp_path / "ab.json")])
    v = json.load(open(tmp_path / "ab.json"))["views"]["floor_eff1pct_clear_0.1-0.2"]
    assert v["U"] == 0 and v["V"] > 0.9 and v["Y"] > 0.9 and not v["same_sign"]
    assert v["mean"] == pytest.approx((v["U"] + v["V"] + v["Y"]) / 3, abs=1e-3)


def test_rescore_reads_a_dump_in_todays_definitions(tmp_path):
    """One dump: rescore's numbers are score_windows' on the same windows; two seed dumps: the
    mean of the seeds, its interval carrying their spread."""
    from helix.eval.__main__ import main as cli
    rng = np.random.default_rng(3)
    meta = _clear_meta()
    is_iso = np.array([m["kind"] == "iso" for m in meta])
    s_bg = rng.random(len(meta))
    a = np.where(is_iso, rng.random(len(meta)) + 0.5, s_bg)
    b = np.where(is_iso, rng.random(len(meta)) + 0.2, s_bg)
    _dump(tmp_path / "a.npz", meta, presence=a, amplitude=s_bg)
    _dump(tmp_path / "b.npz", meta, presence=b, amplitude=s_bg)
    assert cli(["rescore", str(tmp_path / "a.npz"), "--boot", "20", "--out", str(tmp_path / "r.json")]) == 0
    r = json.load(open(tmp_path / "r.json"))
    ref = W.score_windows(np.repeat(a, N_CELL), meta, n_boot=20)
    k = "lauc_clear_0.1-0.2"
    assert r["scores"]["presence"][k] == ref[k] and set(r["headline"]) == {"presence", "amplitude"}
    assert cli(["rescore", str(tmp_path / "a.npz"), str(tmp_path / "b.npz"), "--boot", "50",
                "--out", str(tmp_path / "r2.json")]) == 0
    r2 = json.load(open(tmp_path / "r2.json"))
    rb = W.score_windows(np.repeat(b, N_CELL), meta, n_boot=5)
    assert r2["scores"]["presence"][k][0] == pytest.approx((ref[k][0] + rb[k][0]) / 2, abs=1e-4)
    assert r2["n_seeds"] == 2


def test_the_cli_writes_the_window_scores_beside_the_json(tmp_path, monkeypatch):
    """A metric's ``_windows`` arrays leave the JSON for ``<out>.windows.npz``."""
    import helix.eval as E
    from helix.eval.__main__ import main
    fake = {"metrics": {"denoise": {"x": 1, "_windows": {"meta/ev": np.arange(3), "score/presence": np.ones(3)}}}}
    monkeypatch.setattr(E, "evaluate", lambda *a, **k: fake)
    out = tmp_path / "s.json"
    assert main(["run", "--out", str(out)]) == 0
    assert "_windows" not in json.load(open(out))["metrics"]["denoise"]
    z = np.load(tmp_path / "s.windows.npz")
    assert set(z.files) == {"meta/ev", "score/presence"}


def test_cell_charge_reads_the_truth_and_zeros_the_rest():
    cells = dict(key=np.array([5, 2, 9], np.int64), q=np.array([50.0, 20.0, 90.0]))
    assert W.cell_charge(cells, [2, 3, 9, 5]).tolist() == [20.0, 0.0, 90.0, 50.0]
    assert W.cell_charge(dict(key=np.zeros(0, np.int64), q=np.zeros(0)), [1]).tolist() == [0.0]


# ---- a fine-grid denoiser on a coarse truth ----------------------------------------------------

def _fake_fine(y, lg, qm):
    """A predictor on the 1 x 4 grid answering fixed per-sub-cell outputs, ``(n, 8)`` in
    :func:`sub_cells` order of the keys it was built for."""
    from helix.eval.denoise import sub_cells

    def predict(ev, keys, grid=None):
        assert C.Grid(*grid) == C.Grid(1, 4)
        want = sub_cells(predict.parents, GRID, (1, 4)).ravel()
        pos = {k: i for i, k in enumerate(want.tolist())}
        j = np.array([pos[k] for k in np.asarray(keys).tolist()], np.int64)
        return (y.ravel()[j].astype(np.float32), lg.ravel()[j].astype(np.float32), qm.ravel()[j],
                np.full(len(j), np.nan))
    return predict


def test_sub_cells_tile_their_parent():
    from helix.eval.denoise import sub_cells
    keys = C.fkey(np.array([0, 4, 5]), np.array([0, 7, 300]), np.array([-3, 0, 250]))
    sk = sub_cells(keys, GRID, (1, 4))
    assert sk.shape == (3, 8) and len(np.unique(sk)) == 24
    g, w, t = C.unkey(sk.ravel())
    pg, pw, pt = C.unkey(keys)
    assert (g == np.repeat(pg, 8)).all() and (w // 2 == np.repeat(pw, 8)).all() and (t // 4 == np.repeat(pt, 8)).all()
    assert (sub_cells(keys, GRID, GRID).ravel() == keys).all()
    with pytest.raises(ValueError, match="whole number"):
        sub_cells(keys, GRID, (3, 4))


def test_coarsen_is_the_noisy_or_and_keeps_the_expected_charge():
    """Presence is 1 - prod(1 - p_i) as log-odds, finite at saturated and uncovered sub-cells; the
    cell's expected charge P q_mean is the sub-cells' summed p_i q_mean_i; y is the same mean with
    the point charges; a cell with no covered sub-cell is uncovered; the fine grid is the identity."""
    from types import SimpleNamespace

    from helix.eval.denoise import UNCOVERED_LOGIT, coarsen, sigmoid
    rng = np.random.default_rng(0)
    n = 6
    parents = C.fkey(np.zeros(n, np.int64), np.arange(n) * 3, np.arange(n) * 5)
    y = rng.uniform(0, 3, (n, 8)); lg = rng.uniform(-4, 4, (n, 8)); qm = rng.uniform(100, 9000, (n, 8))
    lg[1, :] = UNCOVERED_LOGIT; y[1] = 0; qm[1] = 0                 # no covered sub-cell
    lg[2, 3:] = UNCOVERED_LOGIT; y[2, 3:] = 0; qm[2, 3:] = 0         # some
    lg[3, 0] = 60.0                                                  # one certain sub-cell
    lg[4, :] = -50.0                                                 # all near-certainly empty
    fine = _fake_fine(y, lg, qm)
    fine.parents = parents
    ev = SimpleNamespace(grid=GRID)
    co = coarsen(fine, (1, 4))
    Y, L, QM, SD = co(ev, parents)
    p = np.where(lg > UNCOVERED_LOGIT, sigmoid(lg), 0.0)
    P = 1 - np.prod(1 - p, 1)
    for i in (0, 2, 5):
        assert L[i] == pytest.approx(np.log(P[i] / (1 - P[i])), rel=1e-5)
        assert sigmoid(L[i]) * QM[i] == pytest.approx((p[i] * qm[i]).sum(), rel=1e-5)
        assert Y[i] == pytest.approx(np.log1p((p[i] * C.Q0 * np.expm1(y[i])).sum() / P[i] / C.Q0), rel=1e-5)
    assert L[1] == UNCOVERED_LOGIT and Y[1] == 0 and QM[1] == 0
    assert np.isfinite(L).all() and L[3] > 55
    assert L[4] == pytest.approx(-50 + np.log(8), abs=1e-4)          # P ~ sum p_i, not 0
    assert QM[4] == pytest.approx(qm[4].mean(), rel=1e-6)            # the equal-p_i weights
    assert np.isnan(SD).all()
    fine.parents = C.fkey(np.zeros(1, np.int64), np.zeros(1, np.int64), np.zeros(1, np.int64))
    k = C.fkey(np.zeros(2, np.int64), np.zeros(2, np.int64), np.array([0, 1]))   # two of its sub-cells
    out = co(ev, k, grid=(1, 4))
    np.testing.assert_array_equal(out[1], lg[0, :2].astype(np.float32))


def test_subcell_scores_the_fine_charge_against_the_even_spread():
    """On a 1 x 4 truth: a fine predictor at 1.1 x each sub-cell's charge errs by log 1.1 on every
    scored sub-cell; a coarse predictor at the TRUE parent charge, spread evenly, is the
    even-truth floor exactly; the scored sub-cells are the occupied ones of the covered bright
    parents."""
    from helix.eval.denoise import UNCOVERED_LOGIT, SubCell
    from helix.eval.events import events
    cfg = patch_config(TOK)
    s = _sample(np.random.default_rng(3), 0, grid=C.Grid(1, 4))
    ev = next(events(_DS([s]), cfg, torch.device("cpu")))
    fk, fq = np.asarray(ev.cells["key"], np.int64), np.asarray(ev.cells["q"], np.float64)
    coarse_rec = C.aggregate(ev.cells, GRID)

    def fine(e, keys, grid=None):
        assert C.Grid(*grid) == C.Grid(1, 4)
        q = W.cell_charge(e.cells, keys)
        return np.log1p(1.1 * q / C.Q0).astype(np.float32), np.full(len(keys), 20.0, np.float32)

    def coarse(e, keys, grid=None):
        assert C.Grid(*grid) == GRID
        ok = (J.cell_inputs(keys, e.cell_key, e.band_lengths, cfg, GRID)[0] >= 0).any(1)
        q = W.cell_charge(coarse_rec, keys)
        return np.where(ok, np.log1p(q / C.Q0), 0).astype(np.float32), np.where(ok, 20.0, UNCOVERED_LOGIT)

    m = SubCell(fine, coarse, GRID, bright_q=2000.0, n_boot=10)
    m.add(ev)
    out = m.result()
    ck, cq = np.asarray(coarse_rec["key"], np.int64), np.asarray(coarse_rec["q"], np.float64)
    cov = (J.cell_inputs(ck, ev.cell_key, ev.band_lengths, cfg, GRID)[0] >= 0).any(1)
    g, w, t = C.unkey(fk)
    par = C.fkey(g, w // 2, t // 4)
    want = (fq > 25) & np.isin(par, ck[(cq >= 2000) & cov])
    assert out["all"]["n"] == int(want.sum()) > 0 and out["n_events"] == 1
    assert sum(out[v]["n"] for v in ("U", "V", "Y")) == out["all"]["n"]
    e = out["all"]["median_abs_log_err"]
    assert e["fine"][0] == pytest.approx(np.log(1.1), abs=1e-4)
    assert e["even"][0] == pytest.approx(e["even_truth"][0], abs=1e-4) and e["even"][0] > 0.2
    assert out["all"]["even_over_fine"][0] == pytest.approx(e["even"][0] / e["fine"][0], rel=1e-3)
    assert out["all"]["frac_called"] == 1.0
