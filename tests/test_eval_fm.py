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
        assert set(Ma) == {"block75", "view", "box75", "slab75"} and torch.equal(Ba["cell_key"], Bb["cell_key"])
        assert Ma["block75"].empty is None
        for k in Ma:
            sa, sb = Ma[k], Mb[k]
            assert torch.equal(sa.tokens, sb.tokens) and sa.tokens.any() and not sa.tokens.all()
            assert sa.w_empty == 1.0
            if k != "block75":
                assert all(torch.equal(x, y) for x, y in zip(sa.empty, sb.empty))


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
            feat, rows = run.model.forward_feat(B, M["view"].tokens, masked_only=True)
            o, v, k = cat_head_sparse(run.model, feat.float(), B, rows)
        occ, val, n = occ + float(o), val + float(v), n + float(k)
    assert r["view"]["n_occ"] == n and r["view"]["content"] == pytest.approx((occ + val) / n, rel=1e-5)
    assert r["view"]["content"] == pytest.approx(r["view"]["occ"] + r["view"]["val"])
    assert r == nats(run.model, ev, torch.device("cpu"))
    # a model without the existence head scores the content only
    assert all(r[k]["exist"] is None and r[k]["total"] == r[k]["content"] for k in r)


def test_held_out_existence_queries_every_empty_position(synth):
    """The existence term of view, box75 and slab75 is exact: every empty hidden position is
    queried with weight 1; ``total`` adds it to the content. block75 is drawn among the tokens and
    has none."""
    from helix.eval.heldout import held_out_events, nats
    from helix.model import build_fm
    from helix.model.checkpoint import load_run
    from test_eval import SMALL
    d, ds = synth
    run = load_run(d, device="cpu")
    torch.manual_seed(0)
    m = build_fm(dict(SMALL, existence=True)).eval()
    m.load_state_dict(run.model.state_dict(), strict=False)
    ev = held_out_events(ds, run.tokenizer, 3)
    res = nats(m, ev, torch.device("cpu"))
    assert res["block75"]["exist"] is None
    for key in ("view", "box75", "slab75"):
        r = res[key]
        ex = n = 0.0
        with torch.no_grad():
            for _, B, M in ev:
                sm = M[key]
                k = float((B["occ"].bool() & B["valid"])[sm.tokens].sum())           # occupied hidden slots
                ex, n = ex + float(m(B, mask=sm)["exist"]) * k, n + k
        assert r["exist"] == pytest.approx(ex / n, rel=1e-4)
        assert r["total"] == pytest.approx(r["exist"] + r["occ"] + r["val"])
        assert 0 < r["p_none"] < 1 and r["none"] > 0


def test_the_reducible_loss_is_reported_only_on_the_floors_events():
    from helix.eval.heldout import FLOOR_BASIS, NOISE_FLOOR, reducible
    r = {"block75": dict(total=5.2, content=5.2, exist=None, occ=1.7, val=3.5, n_occ=10.0),
         "view": dict(total=4.6, content=4.4, exist=0.2, occ=1.4, val=3.0, n_occ=5.0),
         "box75": dict(total=5.5, content=5.3, exist=0.2, occ=1.7, val=3.6, n_occ=9.0)}
    on = reducible(r, FLOOR_BASIS)
    assert on["block75"]["reducible"] == pytest.approx(5.2 - NOISE_FLOOR["block75"]["total"])
    assert on["block75"]["exist_reducible"] is None
    assert on["view"]["reducible"] == pytest.approx(4.4 - NOISE_FLOOR["view"]["total"])
    assert on["view"]["exist_reducible"] == pytest.approx(0.2 - NOISE_FLOOR["view"]["exist"])
    assert on["box75"]["reducible"] is None and on["box75"]["exist_reducible"] == pytest.approx(0.2 - NOISE_FLOOR["box75"]["exist"])
    assert on["view"]["floor"] == NOISE_FLOOR["view"]["total"]
    off = reducible(r, "another")
    assert off["block75"]["reducible"] is None and off["view"]["exist_reducible"] is None and off["view"]["total"] == 4.6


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


def test_the_held_out_dataset_is_the_probe_role_of_the_corpus_on_disk(synth, tmp_path):
    """held_out_dataset reads the run's corpus where it is (``corpus``), its probe role only, with
    the coefficient shards' basis digest; a recorded identity that disagrees is refused."""
    pytest.importorskip("pimm_data")
    from test_coeff_dataset import BAND_LENGTHS, BASIS_ATTRS, FIXTURE_PROV, GIDS, N_WIRES, _ev
    from _fixtures import write_coeff_shard
    from helix.data.verify import corpus_identity
    from helix.eval.heldout import held_out_dataset
    from helix.model.checkpoint import load_run
    d, _ = synth
    root = tmp_path / "corpus"
    (root / "run_x").mkdir(parents=True)
    rng = np.random.default_rng(0)
    write_coeff_shard(root / "run_x" / "sim_wire_coeff_0000.h5", [_ev(rng, e) for e in range(40)],
                      band_lengths=BAND_LENGTHS, gids=GIDS, n_wires=N_WIRES, basis_attrs=BASIS_ATTRS,
                      dataset_name="sim_wire", provenance=FIXTURE_PROV)
    run = load_run(d, device="cpu")
    ident = corpus_identity(str(root), "sim_wire", "run_x")
    run.provenance = dict(run.provenance, corpus=dict(identity=ident))
    ds, info = held_out_dataset(run, corpus=str(root))
    assert info["resolved"] == str(root) and info["basis_digest"] == ident["basis_digest"]
    assert "OK" in info["check"] and 0 < len(ds) < 40                       # the probe role (10 %)
    run.provenance["corpus"] = dict(identity=dict(ident, basis_digest="another"))
    with pytest.raises(ValueError, match="corpus mismatch"):
        held_out_dataset(run, corpus=str(root))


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


def test_the_card_extracts_fits_and_assembles_on_a_run(synth, tmp_path, monkeypatch):
    """The card's stages end to end on a run and its events (the card's event lists shrunk to the
    synthetic corpus): extract writes one row per sampled label cell per block, fit scores every
    arm, assemble writes the headline with its headroom, and ``pairs`` of a card with itself is 0."""
    from helix.eval import card as C
    from helix.eval.__main__ import main
    d, ds = synth
    monkeypatch.setattr(C, "card_datasets", lambda run, corpus: (_ListDS(ds[6:]), _ListDS(ds[:6]), {}))
    monkeypatch.setattr(C, "S_FIT", 6)
    monkeypatch.setattr(C, "S_TEST", (0, 3))
    monkeypatch.setattr(C, "CAP_FIT", 300)
    monkeypatch.setattr(C, "CAP_TEST", 300)
    work, quiet = str(tmp_path / "w"), (lambda *a: None)
    for r in range(2):
        C.extract(str(d), work, r, 2, baselines=True, corpus="/given", log=quiet)
    meta = [np.load(f"{work}/feat/meta_r{r}.npz") for r in range(2)]
    assert sorted(set(meta[0]["blocks"])) == ["final", "raw", "unt"]
    ev = np.concatenate([m["ev"][:int(m["n"])] for m in meta])
    assert set(ev[ev >= C.OFF] - C.OFF) == set(range(6)) and set(ev[ev < C.OFF]) == {0, 1, 2}
    assert np.bincount(np.unique(ev, return_inverse=True)[1]).max() <= 300
    C.fit(work, baselines=True, n_boot=10, log=quiet)
    lab = json.load(open(f"{work}/labels.json"))
    assert set(lab["arms"]) == set(C.ARMS) | set(C.BASELINE_ARMS) and lab["n_fit_events"] == 6
    card = C.assemble(str(d), work, str(tmp_path / "card.json"), corpus="/given", log=quiet)
    assert card["headline"]["motif/final_lin"] == lab["arms"]["final_lin"]["motif"]["bal_acc"]
    assert card["floor"] is None and card["headroom"] == {}                 # no floor at this width
    monkeypatch.setitem(C.FLOOR, card["d"], C.FLOOR[768])                     # the run's width's floor
    card = C.assemble(str(d), work, str(tmp_path / "card.json"), corpus="/given", log=quiet)
    assert card["floor"] == C.FLOOR[768] and set(card["headroom"]) == {k for k in card["headline"] if k in C.FLOOR[768]}
    out = tmp_path / "pairs.json"
    assert main(["pairs", work, work, "--boot", "10", "--out", str(out)]) == 0
    diff = json.load(open(out))["diff"]
    assert set(diff) == {f"{t}/{a}" for t in C.TASKS for a in C.ARMS}
    assert all(v == [0.0, 0.0, 0.0] for v in diff.values())


class _ListDS:
    """A dataset of a list of events (hashable, as a real one is: the card keys its events by it)."""
    def __init__(self, items):
        self.items = list(items)

    def __len__(self):
        return len(self.items)

    def _get_data(self, i):
        return self.items[i]


def test_headroom_is_the_share_of_the_floor_to_ceiling_gap():
    from helix.eval.card import headroom
    floor, ceil = {"motif/final_lin": 0.4, "pid/final_lin": 0.5}, {"motif/final_lin": 0.9, "pid/final_lin": 0.5}
    assert headroom({"motif/final_lin": 0.65, "pid/final_lin": 0.7, "x": 1.0}, floor, ceil) == {"motif/final_lin": 0.5}
