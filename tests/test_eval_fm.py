"""Scoring an FM checkpoint: held-out nats (helix.eval.heldout) and the probe card (helix.eval.card).

Synthetic events and runs, CPU: the masks are fixed per event, the nats are the model's own
objective, the card's heads are helix.eval.probe's fit, and two cards pair row by row."""
import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_eval import _write_run, synth  # noqa: E402,F401  (the fixture)


# ---- held-out nats ---------------------------------------------------------------------------

def test_the_held_out_masks_are_fixed_by_the_event(synth):
    from helix.eval.heldout import held_out_events
    from helix.model.checkpoint import load_run
    d, ds = synth
    run = load_run(d, device="cpu")
    a, b = held_out_events(ds, run.tokenizer, 4), held_out_events(ds, run.tokenizer, 4)
    assert [i for i, _, _ in a] == [0, 1, 2, 3]
    for (_, Ba, Ma), (_, Bb, Mb) in zip(a, b):
        assert set(Ma) == {"block75", "view"} and Ba["n_cells"] == Bb["n_cells"]
        for k in Ma:
            assert torch.equal(Ma[k], Mb[k]) and Ma[k].any() and not Ma[k].all()


def test_held_out_nats_are_the_objective_summed_over_events(synth):
    """The per-slot nats are the training loss's terms summed over the events before dividing:
    each event's ``occ + val`` weighted by its occupied hidden slots."""
    from helix.eval.heldout import held_out_events, nats
    from helix.model.checkpoint import load_run
    from helix.model.loss import cat_head_sparse
    d, ds = synth
    run = load_run(d, device="cpu")
    ev = held_out_events(ds, run.tokenizer, 3)
    r = nats(run.model, ev, torch.device("cpu"))
    occ = val = n = 0.0
    for _, B, M in ev:
        with torch.no_grad():
            feat, rows = run.model.forward_feat(B, M["view"], masked_only=True)
            o, v, k = cat_head_sparse(run.model, feat.float(), B, rows)
        occ, val, n = occ + float(o), val + float(v), n + float(k)
    assert r["view"]["n_occ"] == n and r["view"]["total"] == pytest.approx((occ + val) / n, rel=1e-5)
    assert r["view"]["total"] == pytest.approx(r["view"]["occ"] + r["view"]["val"])
    assert r == nats(run.model, ev, torch.device("cpu"))


def test_the_reducible_loss_is_reported_only_on_the_floors_events():
    from helix.eval.heldout import FLOOR_BASIS, NOISE_FLOOR, reducible
    r = {"block75": dict(total=5.2, occ=1.7, val=3.5, n_occ=10.0), "view": dict(total=4.4, occ=1.4, val=3.0, n_occ=5.0)}
    on = reducible(r, FLOOR_BASIS)
    assert on["block75"]["reducible"] == pytest.approx(5.2 - NOISE_FLOOR["block75"]["total"])
    assert on["view"]["floor"] == NOISE_FLOOR["view"]["total"]
    off = reducible(r, "another")
    assert off["block75"]["reducible"] is None and off["view"]["total"] == 4.4


def test_the_cli_scores_held_out_nats(synth, tmp_path, monkeypatch):
    pytest.importorskip("pimm_data", reason="the result records provenance, which names pimm-data")
    from helix.eval import heldout as H
    from helix.eval.__main__ import main
    d, ds = synth
    monkeypatch.setattr(H, "held_out_dataset", lambda run, corpus=None: (ds, dict(resolved="/here", check="given", basis_digest="x")))
    out = tmp_path / "h.json"
    assert main(["heldout", str(d), str(d / "model" / "iter_3.pth"), "--events", "3", "--out", str(out)]) == 0
    res = json.load(open(out))
    assert res["n_events"] == 3 and res["floor"] is None and len(res["results"]) == 2
    a, b = res["results"].values()
    assert a["block75"]["total"] == pytest.approx(b["block75"]["total"])           # the same weights
    assert a["block75"]["reducible"] is None and b["run"]["weights"] == "iter_3.pth"


# ---- the probe card --------------------------------------------------------------------------

def test_a_probe_on_a_subset_of_rows_is_the_probe_on_those_rows():
    """``fit_probe(rows=...)`` fits exactly what a copy of those rows fits: the same statistics,
    the same draws, the same early stop."""
    from helix.eval.probe import fit_probe
    rng = np.random.default_rng(0)
    n, d = 900, 8
    X = torch.from_numpy(rng.standard_normal((n, d)).astype(np.float32))
    y = (X[:, 0] > 0).long().numpy() + (X[:, 1] > 0).long().numpy()
    A = rng.standard_normal((n, 2)).astype(np.float32)
    e = np.repeat(np.arange(30), 30)
    rows = np.nonzero(rng.random(n) < 0.7)[0]
    for linear in (True, False):
        a = fit_probe(X, A, y, e, n_classes=3, seed=1, device="cpu", linear=linear, rows=rows)
        b = fit_probe(X[rows], A[rows], y[rows], e[rows], n_classes=3, seed=1, device="cpu", linear=linear)
        assert a.val_score == pytest.approx(b.val_score)
        assert (a.predict(X, A) == b.predict(X, A)).all()
        assert isinstance(a.net, torch.nn.Linear) == linear


def _fake_extract(work, rng, n_fit_ev=12, n_test_ev=6, per=40, d=12, noise=1.0):
    """What ``extract`` writes for one rank: features that carry the class (a column per class,
    so a linear head separates them in the probe's few hundred steps), labels, aux."""
    from helix.eval.card import OFF
    os.makedirs(f"{work}/feat", exist_ok=True)
    ev = np.concatenate([np.repeat(OFF + np.arange(n_fit_ev), per), np.repeat(np.arange(n_test_ev), per)]).astype(np.int32)
    n = len(ev)
    ym, yp = rng.integers(0, 5, n), rng.integers(0, 6, n)
    X = rng.standard_normal((n, d)) * noise
    X[np.arange(n), ym] += 4.0
    X[np.arange(n), 6 + yp] += 4.0
    np.save(f"{work}/feat/final_r0.npy", X.astype(np.float16))
    np.savez(f"{work}/feat/meta_r0.npz", n=n, blocks=np.array(["final"]), rejected=np.zeros(0, np.int64), ev=ev,
             y_motif=ym.astype(np.int8), y_pid=yp.astype(np.int8), aux=rng.standard_normal((n, 3)).astype(np.float16))


def test_the_card_fits_its_heads_and_pairs_two_cards(tmp_path):
    from helix.eval import card as C
    rng = np.random.default_rng(0)
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    _fake_extract(a, rng, noise=0.3)
    _fake_extract(b, np.random.default_rng(0), noise=3.0)          # the same rows, a worse encoder
    for w in (a, b):
        C.fit(w, n_boot=20, log=lambda *x: None)
    la = json.load(open(f"{a}/labels.json"))
    assert set(la["arms"]) == set(C.ARMS) and la["n_test_events"] == 6 and la["n_fit_events"] == 12
    m = la["arms"]["final_lin"]["motif"]
    assert m["bal_acc"] > 0.6 and m["boot"][1] <= m["bal_acc"] <= m["boot"][2] and m["seeds"] == [m["bal_acc"]]
    head = C.headline(la)
    assert head["motif/final_lin"] == m["bal_acc"]
    d = C.paired(a, b, n_boot=50)
    assert set(d) == {f"{t}/{arm}" for t in C.TASKS for arm in C.ARMS}
    assert d["motif/final_lin"][0] > 0 and d["motif/final_lin"][1] > 0          # A is better, and pairs say so
    assert C.paired(a, a, n_boot=10)["pid/final_mlp"] == [0.0, 0.0, 0.0]
    os.remove(f"{b}/pred_final_lin_motif_s0.npy")
    pr = np.load(f"{a}/pred_final_lin_motif_s0.npy")
    pr[2, 0] += 1                                                               # another event
    np.save(f"{b}/pred_final_lin_motif_s0.npy", pr)
    with pytest.raises(ValueError, match="do not pair"):
        C.paired(a, b, arms=("final_lin",))


def test_headroom_is_the_share_of_the_floor_to_ceiling_gap():
    from helix.eval.card import headroom
    floor, ceil = {"motif/final_lin": 0.4, "pid/final_lin": 0.5}, {"motif/final_lin": 0.9, "pid/final_lin": 0.5}
    assert headroom({"motif/final_lin": 0.65, "pid/final_lin": 0.7, "x": 1.0}, floor, ceil) == {"motif/final_lin": 0.5}
