"""The denoiser: its labels (helix.data.denoise.DenoiseRows), its model (helix.model.denoise) and
reading its run back (helix.model.checkpoint.load_run, helix.eval.denoise.load_denoiser).

Synthetic events (tests/test_eval.py's: cells truth + coefficients under it) and an FM run laid
out as pimm writes one. Pinned: the transform's query cells are covered by a token, carry their
full truth charge and a presence label at the support threshold, include every charged cell, and
are fixed by a seed; the model builds from an FM run with its architecture, tokenizer and (when
pretrained) weights; ``freeze_encoder`` leaves only the head trainable; the param groups cover
exactly the trainable parameters with the head at its own LR; ``cond_charge`` regresses charged
cells only; a denoiser run reads back with its FM run's tokenizer. The charge heads (``dist``):
the gauss likelihood and the cat targets, presence, point estimates and loss are what their
docstrings say; every head trains through the model and reads back through load_denoiser
(``model/last`` by default, presence as log-odds); a pretrained FM loads into an encoder with
the linear-amplitude channel.
"""
import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from helix.data import cells as C                                   # noqa: E402
from helix.model import cells_join as J                             # noqa: E402
from helix.data.denoise import KEYS, DenoiseBlocks, DenoiseRows, kept_coefficients  # noqa: E402
from helix.model.denoise import (ENCODER_PREFIXES, CellDecoder, build_denoise, calibration_stats,  # noqa: E402
                                 cat_cdf, cat_edges, cat_loss, cat_mean, cat_median, cat_presence_logit,
                                 cat_targets, gauss_nll_loss)
from helix.model.tokenize import CoeffTokenize, PatchConfig, _name_hash, patch_config  # noqa: E402
from test_eval import GRID, SMALL, TOK, _DS, _sample, _same, _write_run  # noqa: E402

CFG = patch_config(TOK)


@pytest.fixture(scope="module")
def fm_run(tmp_path_factory):
    d = tmp_path_factory.mktemp("fm")
    last, _ = _write_run(d)
    return d, last


@pytest.fixture(scope="module")
def sample():
    return _sample(np.random.default_rng(3), 0)


@pytest.fixture(scope="module")
def sample_1x4():
    """The same event with its truth on a 1 x 4 grid (the coefficients are the same)."""
    return _sample(np.random.default_rng(3), 0, grid=C.Grid(1, 4))


def _rows(s, **kw):
    s = CoeffTokenize(part="coeff", cfg=CFG)(dict(s))
    return DenoiseRows(part="coeff", **kw)(s)


def _batch(s):
    """CoeffCollect's batch: the token part's arrays as tensors."""
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in s["coeff"].items() if isinstance(v, np.ndarray)}


# ------------------------------------------------------------------------------------ transform
def test_the_tokens_hold_the_kept_coefficients(sample):
    c = sample["coeff"]
    tok = CoeffTokenize(part="coeff", cfg=CFG)(dict(sample))["coeff"]
    got = np.stack(kept_coefficients(tok, CFG), 1)
    k = c["band"] < CFG.n_bands
    want = np.stack([c["band"][k], c["plane_gid"][k], c["wire"][k], c["tau"][k]], 1).astype(np.int64)
    np.testing.assert_array_equal(got, want)                       # same rows, same order


@pytest.mark.parametrize("which", ["sample", "sample_1x4"])
def test_query_cells_shapes_and_labels(request, which):
    """On the truth's own grid, whichever it is: the 2 x 16 truth and a 1 x 4 one of the same event."""
    sample = request.getfixturevalue(which)
    s = _rows(sample, seed=0, sig_cap=10**6)                      # every charged cell (1 x 4: > 20,000)
    t, rec = s["coeff"], sample["cells"]
    grid = rec["grid"]
    n, nb = len(t["q_y"]), CFG.n_bands
    assert n > 0 and t["q_idx"].shape == (n, nb) and t["q_aux"].shape == (n, 13 * nb)
    assert t["q_nbr"].shape == (n, nb, 9)
    assert (t["q_idx"] >= 0).any(1).all()                         # every query cell is covered
    np.testing.assert_array_equal(t["q_nbr"][:, :, 4], t["q_idx"])  # slot 4 is the covering token
    # the labels are the cells' truth: recover each row's key from the transform's own draw
    rng = np.random.default_rng([0, _name_hash(sample["name"])])
    keys, q = DenoiseRows(seed=0, sig_cap=10**6).rows(kept_coefficients(t, CFG), rec, CFG, rng)
    idx, _ = J.cell_inputs(keys, t["cell_key"], t["_meta"]["band_lengths"], CFG, grid)
    ok = (idx >= 0).any(1)
    np.testing.assert_array_equal(idx[ok], t["q_idx"])
    np.testing.assert_allclose(t["q_y"], np.log1p(q[ok] / C.Q0).astype(np.float32))
    truth = dict(zip(rec["key"].tolist(), rec["q"].tolist()))
    np.testing.assert_allclose(q, [truth.get(k, 0.0) for k in keys.tolist()])
    np.testing.assert_array_equal(t["q_present"], (t["q_y"] > np.log1p(25.0 / C.Q0)).astype(np.float32))
    covered = (J.cell_inputs(rec["key"], t["cell_key"], t["_meta"]["band_lengths"], CFG, grid)[0] >= 0).any(1)
    assert set(rec["key"][covered & (rec["q"] > 25.0)].tolist()) <= set(keys[ok].tolist())  # every charged cell
    assert (t["q_present"] == 0).sum() > (t["q_present"] == 1).sum()  # and more empty ones beside them


def test_a_seed_fixes_the_draw_and_none_draws_afresh(sample):
    a, b = _rows(sample, seed=0)["coeff"], _rows(sample, seed=0)["coeff"]
    for k in KEYS:
        np.testing.assert_array_equal(a[k], b[k])
    c, d = _rows(sample)["coeff"], _rows(sample)["coeff"]
    assert len(c["q_y"]) != len(d["q_y"]) or not np.array_equal(c["q_aux"], d["q_aux"])


def test_a_1x4_truth_gives_1x4_labels(sample, sample_1x4):
    """The labels follow the truth's grid: a 1 x 4 truth of the same event gives 1 x 4 query
    cells carrying their 1 x 4 charge, placed by their own wire and tick (cell_inputs on 1 x 4,
    which differs from reading the same keys as 2 x 16), every charged covered cell among them;
    and the 1 x 4 truth sums to the 2 x 16 one."""
    s4, s2 = _rows(sample_1x4, seed=0, sig_cap=10**6)["coeff"], _rows(sample, seed=0, sig_cap=10**6)["coeff"]
    rec4, rec2 = sample_1x4["cells"], sample["cells"]
    assert rec4["grid"] == (1, 4) and rec2["grid"] == GRID
    rng = np.random.default_rng([0, _name_hash(sample_1x4["name"])])
    keys, q = DenoiseRows(seed=0, sig_cap=10**6).rows(kept_coefficients(s4, CFG), rec4, CFG, rng)
    truth = dict(zip(rec4["key"].tolist(), rec4["q"].tolist()))
    np.testing.assert_allclose(q, [truth.get(k, 0.0) for k in keys.tolist()])
    bl = s4["_meta"]["band_lengths"]
    idx4, aux4 = J.cell_inputs(keys, s4["cell_key"], bl, CFG, (1, 4))
    ok = (idx4 >= 0).any(1)
    np.testing.assert_array_equal(s4["q_idx"], idx4[ok])
    np.testing.assert_array_equal(s4["q_aux"], aux4[ok])
    np.testing.assert_allclose(s4["q_y"], np.log1p(q[ok] / C.Q0).astype(np.float32))
    assert not np.array_equal(J.cell_inputs(keys, s4["cell_key"], bl, CFG, GRID)[1], aux4)
    sup = rec4["q"] > 25.0
    cov = (J.cell_inputs(rec4["key"], s4["cell_key"], bl, CFG, (1, 4))[0] >= 0).any(1)
    assert set(rec4["key"][cov & sup].tolist()) <= set(keys[ok].tolist())
    summed = C.aggregate(rec4, GRID)
    np.testing.assert_array_equal(summed["key"], rec2["key"])
    np.testing.assert_allclose(summed["q"], rec2["q"], rtol=1e-6)
    assert len(s4["q_y"]) > len(s2["q_y"])                          # finer cells, more of them


def test_support_threshold_decides_charged_not_the_target():
    """Sampling and presence count a cell as charged only above ``support_min_q``; the
    regression target stays its full charge."""
    tkeys = C.fkey(np.zeros(3, np.int64), np.array([10, 20, 30]), np.array([5, 5, 5]))
    cells = dict(key=tkeys, q=np.array([0.5, 30.0, 4000.0]), grid=GRID)   # a tail, a faint cell, a bright cell
    coeffs = tuple(np.zeros(1, np.int64) for _ in range(4))
    kw = dict(cov_per_sig=0, win_per_event=0, near_any_per_sig=0, win_near_per_event=0)
    rng = np.random.default_rng
    k0, _ = DenoiseRows(support_min_q=0.0, **kw).rows(coeffs, cells, CFG, rng(0))
    k25, q25 = DenoiseRows(support_min_q=25.0, **kw).rows(coeffs, cells, CFG, rng(0))
    assert set(tkeys.tolist()) <= set(k0.tolist())
    assert tkeys[0] not in k25 and {tkeys[1], tkeys[2]} <= set(k25.tolist())
    np.testing.assert_allclose(q25[np.isin(k25, tkeys)], [30.0, 4000.0])
    from helix.eval.denoise import PRESENCE_Q
    assert DenoiseRows().support_min_q == PRESENCE_Q == 25.0            # the cells-3 truth's cut, the eval's label


def test_the_transform_needs_tokens_and_cells(sample):
    with pytest.raises(KeyError, match="CoeffTokenize"):
        DenoiseRows()(dict(sample))
    s = CoeffTokenize(part="coeff", cfg=CFG)(dict(sample))
    s.pop("cells")
    with pytest.raises(KeyError, match="cells"):
        DenoiseRows()(s)


# ---------------------------------------------------------------------------------------- model
def test_the_model_is_the_fm_runs_encoder(fm_run):
    d, last = fm_run
    m = build_denoise(str(d), compile_blocks=False)
    assert m.tokenizer == CFG and m.fm.d == SMALL["d"]
    enc = {k: v for k, v in m.fm.state_dict().items()}
    assert all(torch.equal(enc[k].float(), v.float()) for k, v in last.state_dict().items())  # its last
    s = build_denoise(str(d), pretrained=False, compile_blocks=False)
    assert not _same(s.fm, last) and s.tokenizer == CFG
    assert not torch.isfinite(s.fm.bin_edges).any()                 # from scratch: nothing of the run


def test_param_groups_and_freeze_encoder(fm_run):
    d, _ = fm_run
    for freeze in (False, True):
        m = build_denoise(str(d), freeze_encoder=freeze, lr_head=7e-3, compile_blocks=False)
        groups = m.param_groups(1e-3, weight_decay=0.05)
        seen = [p for g in groups for p in g["params"]]
        train = [p for p in m.parameters() if p.requires_grad]
        assert len(seen) == len(train) and {id(p) for p in seen} == {id(p) for p in train}
        assert {id(p) for p in groups[-1]["params"]} == {id(p) for p in m.head.parameters()}
        assert groups[-1]["lr"] == 7e-3 and groups[-1]["weight_decay"] == 0.05
        enc = [n for n, p in m.fm.named_parameters() if p.requires_grad]
        if freeze:
            assert not enc and len(groups) == 1
        else:
            assert enc and all(n.startswith(ENCODER_PREFIXES) for n in enc)
            assert any(g["lr"] == 1e-3 / m.fm.m for g in groups[:-1])          # muP's hidden group


@pytest.mark.parametrize("freeze", [False, True])
def test_forward_backward_trains_what_it_should(fm_run, sample, freeze):
    d, _ = fm_run
    torch.manual_seed(0)
    m = build_denoise(str(d), freeze_encoder=freeze, compile_blocks=False).train()
    out = m(_batch(_rows(sample, seed=0)))
    assert set(out) == {"loss", "mse", "bce"} and torch.isfinite(out["loss"])
    out["loss"].backward()
    assert m.head.kv.weight.grad.abs().sum() > 0
    g = m.fm.enc[0].qkv.weight.grad
    assert (g is None) if freeze else (g.abs().sum() > 0)
    assert all(p.grad is None for n, p in m.fm.named_parameters() if n.startswith(("dec", "occ_head", "val_head")))


# ------------------------------------------------------------------------------------ input-only cells
def _blocks(s, **kw):
    s = CoeffTokenize(part="coeff", cfg=CFG)(dict(s))
    return DenoiseBlocks(part="coeff", **kw)(s)


@pytest.mark.parametrize("which", ["sample", "sample_1x4"])
def test_blocks_are_the_natural_covered_cells(request, which):
    """Every block drawn: exactly the event's covered cells, with their truth. Some drawn: a subset,
    whole blocks of it, fixed by the seed."""
    from helix.eval.denoise import footprint_cells
    s = request.getfixturevalue(which)
    grid = s["cells"]["grid"]
    t = _blocks(s, seed=0, n_blocks=10**9)["coeff"]
    bl = np.asarray(s["coeff"]["_meta"]["band_lengths"])
    full = footprint_cells(np.asarray(t["cell_key"]), bl, CFG, grid)
    np.testing.assert_array_equal(t["q_key"], full)
    truth = dict(zip(s["cells"]["key"].tolist(), s["cells"]["q"].tolist()))
    q = np.array([truth.get(k, 0.0) for k in full.tolist()])
    np.testing.assert_allclose(t["q_y"], np.log1p(q / C.Q0).astype(np.float32))
    np.testing.assert_array_equal(t["q_present"], (t["q_y"] > np.log1p(25.0 / C.Q0)).astype(np.float32))
    a, b = (_blocks(s, seed=0, n_blocks=5)["coeff"]["q_key"] for _ in range(2))
    np.testing.assert_array_equal(a, b)
    assert 0 < len(a) < len(full) and np.isin(a, full).all()
    nw, nt = grid.cells(16, 128)
    bid = lambda k: np.stack([x // n for x, n in zip(C.unkey(k), (1, nw, nt))], 1)      # noqa: E731
    in_drawn = (bid(full)[:, None] == np.unique(bid(a), axis=0)[None]).all(2).any(1)
    np.testing.assert_array_equal(full[in_drawn], a)                            # whole blocks


def test_blocks_do_not_see_the_truth(sample):
    """The same cells are asked whatever the truth is: the label never decides."""
    k = _blocks(sample, seed=0, n_blocks=5)["coeff"]["q_key"]
    empty = {**sample, "cells": {**sample["cells"], "key": sample["cells"]["key"][:0], "q": sample["cells"]["q"][:0]}}
    t = _blocks(empty, seed=0, n_blocks=5)["coeff"]
    np.testing.assert_array_equal(t["q_key"], k)
    assert not t["q_present"].any()


def test_extra_charged_cells_are_for_the_charge_term_alone(sample):
    """They are charged cells outside the blocks, drawn whatever their charge; the presence rows are
    the same blocks; and they do not move the presence term."""
    from helix.model.denoise import cat_nll_per_charged
    a = _blocks(sample, seed=0, n_blocks=5)["coeff"]
    b = _blocks(sample, seed=0, n_blocks=5, n_charged=200)["coeff"]
    np.testing.assert_array_equal(b["q_key"][b["q_block"]], a["q_key"])
    assert (~b["q_block"]).sum() > 0 and b["q_present"][~b["q_block"]].all() and (np.diff(b["q_key"]) > 0).all()
    edges = cat_edges(25.0, 7.5, 16)
    y, pres, blk = (torch.from_numpy(b[k]).float() for k in ("q_y", "q_present", "q_block"))
    lg = torch.randn(len(y), 17, generator=torch.Generator().manual_seed(0))
    occ, _ = cat_nll_per_charged(lg, y, pres, blk, edges, 0.3)
    lg2 = torch.where(blk.bool()[:, None], lg, lg + 3 * torch.randn_like(lg))
    occ2, _ = cat_nll_per_charged(lg2, y, pres, blk, edges, 0.3)
    torch.testing.assert_close(occ, occ2)


def test_per_charged_on_blocks_alone_is_the_joint_cross_entropy():
    """The chain rule: with every row a block row, the two terms sum to cat_loss over every row,
    counted per charged row instead of per row."""
    from helix.model.denoise import cat_nll_per_charged
    g = torch.Generator().manual_seed(0)
    edges = cat_edges(25.0, 7.5, 16)
    present = (torch.rand(400, generator=g) < 0.1).float()
    y = present * (0.5 + 6 * torch.rand(400, generator=g))
    lg = torch.randn(400, 17, generator=g)
    occ, val = cat_nll_per_charged(lg, y, present, torch.ones(400), edges, 0.3)
    torch.testing.assert_close(occ + val, cat_loss(lg, y, present, edges, 0.3) * 400 / present.sum())


def test_blocks_train_through_the_grouped_head(fm_run, sample_1x4):
    """The join on the model's device gives per-cell inputs' own outputs; gradients reach encoder and head."""
    d, _ = fm_run
    B = _batch(_blocks(sample_1x4, seed=0, n_blocks=6))
    torch.manual_seed(0)
    m = build_denoise(str(d), cond_charge=True, dist="cat", compile_blocks=False).train()
    out = m(B)
    out["loss"].backward()
    assert torch.isfinite(out["loss"]) and m.fm.enc[0].qkv.weight.grad.abs().sum() > 0
    bl, grid, keys = B["q_bl"].numpy(), C.Grid(*B["q_grid"].tolist()), B["q_key"].numpy()
    ck = B["cell_key"].numpy()
    idx, aux = J.cell_inputs(keys, ck, bl, CFG, grid)
    nbr = J.cell_neighbors(keys, ck, bl, CFG, grid)
    with torch.no_grad():
        y, lg = m.predict(B, *(torch.from_numpy(a) for a in (idx, aux, nbr)))
        yg, lgg = m.outputs(B, *m.join(B))[:2]
    torch.testing.assert_close(y, yg, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(lg, lgg, atol=1e-4, rtol=1e-4)


def test_cond_charge_regresses_charged_cells_only(fm_run, sample):
    d, _ = fm_run
    B = _batch(_rows(sample, seed=0))
    torch.manual_seed(0)
    m = build_denoise(str(d), cond_charge=True, compile_blocks=False).eval()
    with torch.no_grad():
        y, _ = m.predict(B, B["q_idx"], B["q_aux"], B["q_nbr"])
        out = m(B)
        pos = B["q_present"] > 0
        torch.testing.assert_close(out["mse"], ((y[pos] - B["q_y"][pos]) ** 2).mean())
        m.cond_charge = False
        torch.testing.assert_close(m(B)["mse"], ((y - B["q_y"]) ** 2).mean())


def test_cell_decoder_survives_cells_with_no_tokens_and_is_unbounded():
    """No normalisation between the residual stream and the readout: a LayerNorm there capped the
    charge logit (M5d / M5dc saturated near 0.8M e- per cell)."""
    torch.manual_seed(0)
    head = CellDecoder(SMALL["d"], n_bands=4, n_slot=SMALL["n_slot"], proj=16, heads=4, layers=1, hidden=32)
    n_tok = 50
    B = dict(inp=torch.randn(n_tok, SMALL["n_slot"]), occ=(torch.rand(n_tok, SMALL["n_slot"]) > 0.5).float())
    idx = torch.randint(-1, n_tok, (20, 4)); nbr = torch.randint(-1, n_tok, (20, 4, 9))
    idx[:3] = -1; nbr[:3] = -1                                      # no token anywhere near
    aux, feats = torch.randn(20, 52), torch.randn(n_tok, SMALL["d"])
    with torch.no_grad():
        y1, p1 = head(feats, idx, aux, nbr, B)
        assert torch.isfinite(y1).all() and torch.isfinite(p1).all()
        head.q0[-1].bias += 1000.0                                  # a large residual stream...
        y2, _ = head(feats, idx, aux, nbr, B)
    assert (y2 - y1).abs().max() > 10                               # ...must reach the output


def test_a_checkpointed_decoder_computes_and_trains_exactly_as_the_plain_one():
    """``checkpoint`` recomputes each block in the backward pass: the same outputs and the same
    gradients, for the head's own parameters and for the token features it reads."""
    torch.manual_seed(0)
    plain = CellDecoder(SMALL["d"], n_bands=4, n_slot=SMALL["n_slot"], proj=16, heads=4, layers=2, hidden=32, dist="cat",
                        n_bins=8)
    ckpt = CellDecoder(SMALL["d"], n_bands=4, n_slot=SMALL["n_slot"], proj=16, heads=4, layers=2, hidden=32, dist="cat",
                       n_bins=8, checkpoint=True)
    ckpt.load_state_dict(plain.state_dict())
    n_tok = 50
    B = dict(inp=torch.randn(n_tok, SMALL["n_slot"]), occ=(torch.rand(n_tok, SMALL["n_slot"]) > 0.5).float())
    idx = torch.randint(-1, n_tok, (30, 4)); nbr = torch.randint(-1, n_tok, (30, 4, 9)); aux = torch.randn(30, 52)
    feats = torch.randn(n_tok, SMALL["d"])
    grads = []
    for head in (plain, ckpt):
        f = feats.clone().requires_grad_(True)
        out = head(f, idx, aux, nbr, B)
        (out[0].sum() + out[1].sum() + out[2].square().mean()).backward()
        grads.append((out, f.grad, {k: p.grad.clone() for k, p in head.named_parameters()}))
    (o1, f1, g1), (o2, f2, g2) = grads
    for a, b in zip(o1, o2):
        torch.testing.assert_close(a, b)
    torch.testing.assert_close(f1, f2)
    assert g1.keys() == g2.keys() and all(torch.allclose(g1[k], g2[k], atol=1e-6) for k in g1)
    with torch.no_grad():                                           # no grad: no checkpoint, same numbers
        torch.testing.assert_close(ckpt(feats, idx, aux, nbr, B)[1], o1[1].detach())


@pytest.mark.parametrize("checkpoint", [False, True])
def test_a_grouped_head_computes_and_trains_as_the_per_cell_one(checkpoint):
    """Cells given grouped by neighbourhood (``group``: one ``nbr`` row per group) get the outputs,
    the cat loss and the gradients -- of the head's parameters and of the token features -- of
    the same cells given one ``nbr`` row each (the training path), to float32 rounding. Groups
    larger than a tile, an empty group and one with no token near are among them."""
    from helix.model.denoise import GROUP_TILE
    torch.manual_seed(0)
    kw = dict(n_bands=4, n_slot=SMALL["n_slot"], proj=16, heads=4, layers=2, hidden=32, dist="cat", n_bins=8)
    plain, grouped = CellDecoder(SMALL["d"], **kw), CellDecoder(SMALL["d"], **kw, checkpoint=checkpoint)
    grouped.load_state_dict(plain.state_dict())
    n_tok, n, G = 50, 150, 9
    B = dict(inp=torch.randn(n_tok, SMALL["n_slot"]), occ=(torch.rand(n_tok, SMALL["n_slot"]) > 0.5).float())
    nbr_g = torch.randint(-1, n_tok, (G, 4, 9))
    nbr_g[1] = -1                                                   # no token anywhere near
    group = torch.randint(0, G - 1, (n,))                           # group G - 1 has no cell
    group[:2 * GROUP_TILE + 5] = 3                                  # one spans three tiles
    group = group[torch.randperm(n)]
    idx, aux, feats = nbr_g[group][:, :, 4], torch.randn(n, 52), torch.randn(n_tok, SMALL["d"])
    y, present = torch.rand(n) * 5, (torch.rand(n) > 0.5).float()
    res = []
    for head, nb, gr in ((plain, nbr_g[group], None), (grouped, nbr_g, group)):
        f = feats.clone().requires_grad_(True)
        out = head(f, idx, aux, nb, B, group=gr)
        loss = cat_loss(out[2], y, present, head.edges, head.hl_sigma)
        loss.backward()
        res.append((out, loss, f.grad, {k: p.grad.clone() for k, p in head.named_parameters()}))
    (o1, l1, f1, g1), (o2, l2, f2, g2) = res
    for a, b in zip(o1, o2):
        torch.testing.assert_close(a, b)
    torch.testing.assert_close(l1, l2)
    torch.testing.assert_close(f1, f2)
    assert g1.keys() == g2.keys()
    for k in g1:
        torch.testing.assert_close(g1[k], g2[k], rtol=1e-4, atol=1e-6, msg=k)


def test_group_tiles_lay_each_group_out_in_its_own_tiles():
    from helix.model.denoise import group_tiles
    group = torch.tensor([2, 0, 2, 2, 0, 2, 2])                     # group 1 empty
    pos, tiles = group_tiles(group, 3, 2)
    assert tiles.tolist() == [0, 2, 2, 2]                            # 2 cells -> 1 tile, 5 -> 3, 0 -> 0
    assert pos.tolist() == [2, 0, 3, 4, 1, 5, 6]                     # in cell order within a group
    assert (tiles[pos // 2] == group).all() and len(set(pos.tolist())) == len(group)


def test_build_denoise_loads_a_pretrained_fm_into_the_amplitude_channel(fm_run, sample):
    d, last = fm_run
    m = build_denoise(str(d), lin_amp_scale=30.0, compile_blocks=False).eval()
    n = SMALL["n_slot"]
    w, w0 = m.fm.embed.weight, last.embed.weight
    assert w.shape == (w0.shape[0], 3 * n) and m.fm.lin_amp_scale == 30.0
    assert torch.equal(w[:, :2 * n], w0.float()) and (w[:, 2 * n:] == 0).all()
    B = _batch(_rows(sample, seed=0))
    with torch.no_grad():
        torch.testing.assert_close(m.fm.encode(B), last.eval().encode(B), atol=1e-5, rtol=0)   # starts as the FM


# ----------------------------------------------------------------------------- distributional heads
def _toy_head(dist, seed=0, **kw):
    torch.manual_seed(seed)
    head = CellDecoder(SMALL["d"], n_bands=4, n_slot=SMALL["n_slot"], proj=16, heads=4, layers=1, hidden=32,
                       dist=dist, **kw)
    n_tok, n = 50, 64
    g = torch.Generator().manual_seed(1)
    B = dict(inp=torch.randn(n_tok, SMALL["n_slot"], generator=g),
             occ=(torch.rand(n_tok, SMALL["n_slot"], generator=g) > 0.5).float())
    args = (torch.randn(n_tok, SMALL["d"], generator=g), torch.randint(0, n_tok, (n, 4), generator=g),
            torch.randn(n, 52, generator=g), torch.randint(-1, n_tok, (n, 4, 9), generator=g), B)
    return head, args


def test_gauss_nll_is_the_gaussian_likelihood_on_the_weighted_rows():
    mu, ls = torch.zeros(2), torch.tensor([np.log(2.0), 0.0])
    y = torch.tensor([1.0, 5.0])
    assert gauss_nll_loss(mu, ls, y, torch.tensor([1.0, 0.0])).item() == pytest.approx(0.5 / 4 + np.log(2.0))
    assert gauss_nll_loss(mu, ls, y, torch.ones(2)).item() == pytest.approx((0.5 / 4 + np.log(2.0) + 12.5) / 2)


def test_a_point_heads_weights_start_a_gauss_head_at_the_point_head():
    point, args = _toy_head("point")
    gauss, _ = _toy_head("gauss", seed=9)
    missing, unexpected = gauss.load_state_dict(point.state_dict(), strict=False)
    assert set(missing) == {"dist_out.weight", "dist_out.bias"} and not unexpected
    with torch.no_grad():
        y, logit = point(*args)
        mu, glogit, ls = gauss(*args)
    assert torch.equal(mu, y) and torch.equal(glogit, logit) and (ls == 0).all()


def test_cat_targets_are_bin_zero_when_empty_and_a_smoothed_unit_mass_when_charged():
    e = cat_edges(25.0, 7.5, 16)
    assert e[0].item() == pytest.approx(np.log1p(25.0 / C.Q0)) and e[-1].item() == pytest.approx(7.5) and len(e) == 17
    w = float(e[1] - e[0])
    y = torch.tensor([0.0, 1.0, 3.0, 9.0])
    t = cat_targets(y, torch.tensor([0.0, 1.0, 1.0, 1.0]), e, 0.75 * w)
    assert t.shape == (4, 17)
    assert torch.equal(t[0], torch.eye(17)[0])                                 # empty: all bin 0
    assert (t[1:, 0] == 0).all()
    torch.testing.assert_close(t[1:, 1:].sum(-1), torch.ones(3))
    k = int(torch.searchsorted(e, torch.tensor(1.0))) - 1                     # the bin holding y = 1
    assert int(t[1, 1:].argmax()) == k and 0 < t[1, 1 + k] < 1               # smoothed, not one-hot
    assert int(t[3, 1:].argmax()) == 15                                        # above y_hi: clamped to the top bin
    with pytest.raises(ValueError, match="y_hi"):
        cat_edges(25.0, 0.001, 16)


def test_cat_presence_is_one_minus_p0_and_its_loss_is_the_hurdles():
    g = torch.Generator().manual_seed(0)
    lg = torch.randn(200, 17, generator=g) * 3
    p = lg.softmax(-1)
    torch.testing.assert_close(torch.sigmoid(cat_presence_logit(lg)), 1 - p[:, 0])
    e = cat_edges(25.0, 7.5, 16)
    y, pres = torch.rand(200, generator=g) * 6, (torch.rand(200, generator=g) > 0.4).float()
    sigma = 0.75 * float(e[1] - e[0])
    bce = torch.nn.functional.binary_cross_entropy_with_logits(cat_presence_logit(lg), pres)
    cond = -(cat_targets(y, torch.ones(200), e, sigma)[:, 1:] * lg[:, 1:].log_softmax(-1)).sum(-1)
    torch.testing.assert_close(cat_loss(lg, y, pres, e, sigma), bce + (pres * cond).mean())


def test_cat_point_estimates_are_exact_for_a_delta():
    e = cat_edges(25.0, 7.5, 16)
    c = 0.5 * (e[1:] + e[:-1])
    j = torch.tensor([0, 3, 15])
    lg = torch.full((3, 17), -1e4)
    lg[torch.arange(3), 1 + j] = 0.0
    lg[1, 0] = 20.0                                                  # bin 0 does not move the charge given charge
    torch.testing.assert_close(cat_mean(lg, c), c[j])
    torch.testing.assert_close(cat_median(lg, e), c[j])
    torch.testing.assert_close(cat_cdf(lg, e, c[j]), torch.full((3,), 0.5))
    torch.testing.assert_close(cat_cdf(lg, e, e[j]), torch.zeros(3))
    torch.testing.assert_close(cat_cdf(lg, e, e[j + 1]), torch.ones(3))


def test_the_cat_head_learns_a_toy_fit():
    head, args = _toy_head("cat", n_bins=32)
    aux = args[2]
    y = 1.0 + 3.0 * aux[:, 0].sigmoid()                             # charge set by the cell's input
    pres = (aux[:, 1] > 0).float()
    opt = torch.optim.Adam(head.parameters(), lr=3e-3)
    losses = []
    for _ in range(80):
        loss = cat_loss(head(*args)[2], y, pres, head.edges, head.hl_sigma)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0]


def test_unknown_or_unpaired_heads_are_refused(fm_run):
    d, _ = fm_run
    with pytest.raises(ValueError, match="dist"):
        CellDecoder(SMALL["d"], dist="hlgauss")
    with pytest.raises(ValueError, match="cond_charge"):
        build_denoise(str(d), dist="cat", compile_blocks=False)    # cat is the hurdle: cond_charge=False is refused
    with pytest.raises(ValueError, match="cond_charge"):
        build_denoise(str(d), dist="gauss", compile_blocks=False)  # a Gaussian on the empty rows' zeros


def test_a_calibrated_distribution_covers_its_nominal_intervals():
    """Draw y_true from each cell's own predicted distribution: z and the PIT then cover
    0.683 / 0.954 and 0.68 / 0.95."""
    g = torch.Generator().manual_seed(0)
    n = 40000
    mu, sig = torch.rand(n, generator=g) * 4 + 1, torch.rand(n, generator=g) * 0.2 + 0.05
    yt = mu + sig * torch.randn(n, generator=g)
    head = CellDecoder(SMALL["d"], dist="gauss")
    z, w = calibration_stats(head, (mu, torch.zeros(n), sig.log()), yt)
    torch.testing.assert_close(w, sig)
    assert (z.abs() < 1).float().mean().item() == pytest.approx(0.683, abs=0.01)
    assert (z.abs() < 2).float().mean().item() == pytest.approx(0.954, abs=0.01)
    cat = CellDecoder(SMALL["d"], dist="cat", n_bins=256)
    e = cat.edges
    mu, sig = torch.rand(n, generator=g) * 3 + 1.5, torch.full((n,), 0.3)
    cdf = 0.5 * (1 + torch.erf((e[None, :] - mu[:, None]) / (sig[:, None] * 2 ** 0.5)))
    lg = torch.cat([torch.full((n, 1), -30.0), (cdf[:, 1:] - cdf[:, :-1]).clamp(min=1e-30).log()], 1)
    pit, std = calibration_stats(cat, (None, None, lg), mu + sig * torch.randn(n, generator=g))
    assert ((pit > 0.16) & (pit < 0.84)).float().mean().item() == pytest.approx(0.68, abs=0.015)
    assert ((pit > 0.025) & (pit < 0.975)).float().mean().item() == pytest.approx(0.95, abs=0.01)
    assert std.median().item() == pytest.approx(0.3, rel=0.02)


def _coeff_denoise(fm, **kw):
    """``Coeff-Denoise`` from pimm's registry when pimm is importable, else its factory's call."""
    try:
        from pimm.models.builder import MODELS
        import helix.integrations.pimm  # noqa: F401
    except ImportError:
        return build_denoise(fm, **kw)
    return MODELS.build(dict(type="Coeff-Denoise", fm=fm, **kw))


@pytest.mark.parametrize("dist,cond", [("point", False), ("point", True), ("gauss", True), ("cat", True)])
def test_every_head_trains_through_coeff_denoise(fm_run, sample, dist, cond):
    d, _ = fm_run
    torch.manual_seed(0)
    m = _coeff_denoise(str(d), dist=dist, cond_charge=cond, compile_blocks=False).train()
    assert m.head.dist == dist
    B = _batch(_rows(sample, seed=0))
    out = m(B)
    assert {"loss", "mse", "bce"} <= set(out) and all(torch.isfinite(v) for v in out.values())
    assert {"gauss": {"nll"}, "cat": {"ce"}}.get(dist, set()) <= set(out)
    out["loss"].backward()
    assert m.head.kv.weight.grad.abs().sum() > 0 and m.fm.enc[0].qkv.weight.grad.abs().sum() > 0
    if dist == "gauss":
        assert m.head.dist_out.weight.grad.abs().sum() > 0
    with torch.no_grad():
        got = m.predict(B, B["q_idx"], B["q_aux"], B["q_nbr"])
    assert len(got) == 2 and got[0].shape == got[1].shape == B["q_y"].shape


# ------------------------------------------------------------------------------- reading it back
def _write_denoise_run(d, fm_dir, **model):
    """A denoiser run as pimm writes one: its config names the FM run and a tokenizer by
    reference; model/last/weights.pth holds its weights. ``model``: further model-section keys."""
    os.makedirs(os.path.join(d, "model", "last"), exist_ok=True)
    cfg = {"model": {"type": "Coeff-Denoise", "fm": str(fm_dir), "pretrained": True, "freeze_encoder": False,
                     "cond_charge": False, "lr_head": 1e-2, "compile_blocks": True, **model},
           "data": {"train": {"type": "CoeffTPCDataset", "data_root": "/nowhere", "split": ["run_x"],
                              "transform": [{"type": "CoeffTokenize", "part": "coeff", "cfg": "model"},
                                            {"type": "DenoiseRows", "part": "coeff"},
                                            {"type": "CoeffCollect", "part": "coeff"}]}}}
    json.dump(cfg, open(os.path.join(d, "resolved_config.json"), "w"))
    torch.manual_seed(5)
    m = build_denoise(str(fm_dir), **{"cond_charge": False, **model}, compile_blocks=False)
    torch.save({"state_dict": {"module." + k: v for k, v in m.state_dict().items()}},
               os.path.join(d, "model", "last", "weights.pth"))
    return m


def _model_logits(model, ev, keys, ok):
    """The presence logits of ``model`` on the covered ``keys``, straight from the model."""
    idx, aux = J.cell_inputs(keys[ok], ev.cell_key, ev.band_lengths, CFG, ev.grid)
    nbr = J.cell_neighbors(keys[ok], ev.cell_key, ev.band_lengths, CFG, ev.grid)
    with torch.no_grad():
        return model.predict(ev.batch, *(torch.as_tensor(a) for a in (idx, aux, nbr)))[1].numpy()


def test_a_denoiser_run_reads_back_with_its_fm_runs_tokenizer(fm_run, sample, tmp_path):
    from helix.eval.denoise import UNCOVERED_LOGIT, load_denoiser
    from helix.eval.events import events
    from helix.model.checkpoint import load_run

    d, _ = fm_run
    m = _write_denoise_run(str(tmp_path), d)
    r = load_run(tmp_path, "last", device="cpu")
    assert _same(r.model, m) and r.tokenizer == CFG and r.provenance["weights"] == "last"
    with pytest.raises(FileNotFoundError, match="model_ema"):
        load_run(tmp_path, "ema", device="cpu")                    # a denoiser has no EMA
    predict, cfg = load_denoiser(str(tmp_path), "cpu")
    assert cfg == CFG and predict.dist == "point" and predict.run.tokenizer == CFG
    ev = next(events(_DS([sample]), CFG, torch.device("cpu")))
    keys = sample["cells"]["key"]
    y, pr, qm, sd = predict(ev, keys)
    ok = (J.cell_inputs(keys, ev.cell_key, ev.band_lengths, CFG, ev.grid)[0] >= 0).any(1)
    assert y.shape == pr.shape == qm.shape == sd.shape == (len(keys),) and ok.any()
    assert (y[~ok] == 0).all() and (pr[~ok] == UNCOVERED_LOGIT).all() and (qm[~ok] == 0).all()
    from helix.data.cells import Q0                              # a point head: its mean charge is the point
    np.testing.assert_allclose(qm[ok], Q0 * np.expm1(np.maximum(y[ok].astype(np.float64), 0)), rtol=1e-5)
    assert np.isnan(sd).all() and predict.conditional == bool(m.cond_charge)
    np.testing.assert_allclose(pr[ok], _model_logits(m, ev, keys, ok), rtol=1e-5, atol=1e-5)   # log-odds, as is
    with pytest.raises(ValueError, match="not a denoiser"):
        load_denoiser(os.path.join(d, "model", "iter_3.pth"), "cpu")


def test_a_run_that_recorded_per_charged_still_builds(fm_run):
    """The input-only pilots recorded ``per_charged=True``: what input-only cells now mean, so it is dropped."""
    from helix.model.checkpoint import build_model
    d, _ = fm_run
    m = build_model({"model": {"type": "Coeff-Denoise", "fm": str(d), "cond_charge": True, "dist": "cat",
                               "per_charged": True, "charge_weight": 2.0}})
    assert m.charge_weight == 2.0 and not hasattr(m, "per_charged")


def test_load_denoiser_reads_last_and_scores_presence_as_a_logit(fm_run, sample, tmp_path):
    """The default weight set is ``model/last`` (the end of the fixed budget), ``best`` on request.
    A head confident everywhere (presence logit ~40) is exactly 1.0 as a float32 probability on
    every cell -- all tied at the top, so a 1% threshold cannot separate them -- and still ordered
    as log-odds, which is what the window score is."""
    from helix.eval.denoise import load_denoiser
    from helix.eval.events import events

    d, _ = fm_run
    best = _write_denoise_run(str(tmp_path), d)
    torch.save({"state_dict": best.state_dict()}, os.path.join(tmp_path, "model", "model_best.pth"))  # an older run's
    torch.manual_seed(9)
    last = build_denoise(str(d), cond_charge=False, compile_blocks=False)
    with torch.no_grad():
        last.head.out.bias[1] += 40.0
    torch.save({"state_dict": last.state_dict()}, os.path.join(tmp_path, "model", "last", "weights.pth"))
    predict, _ = load_denoiser(str(tmp_path), "cpu")
    assert predict.provenance["weights"] == "last" and _same(predict.run.model, last)
    pb, _ = load_denoiser(str(tmp_path), "cpu", weights="best")
    assert pb.provenance["weights"] == "best" and _same(pb.run.model, best)
    ev = next(events(_DS([sample]), CFG, torch.device("cpu")))
    keys = sample["cells"]["key"]
    ok = (J.cell_inputs(keys, ev.cell_key, ev.band_lengths, CFG, ev.grid)[0] >= 0).any(1)
    top = predict(ev, keys)[1][ok]
    p = torch.sigmoid(torch.from_numpy(top)).numpy()
    assert (p == 1.0).all() and top.min() > 20 and not (p > np.quantile(p, 0.99)).any()   # tied: nothing above
    assert len(np.unique(top)) > 1 and (top > np.quantile(top, 0.99)).any()             # log-odds: still ordered


@pytest.mark.parametrize("dist,lin", [("gauss", 0.0), ("cat", 30.0)])
def test_a_distributional_run_reads_back_and_predicts(fm_run, sample, tmp_path, dist, lin):
    from helix.eval.denoise import load_denoiser
    from helix.eval.events import events
    from helix.model.checkpoint import load_run

    d, _ = fm_run
    m = _write_denoise_run(str(tmp_path), d, dist=dist, cond_charge=True, lin_amp_scale=lin)
    assert _same(load_run(tmp_path, "last", device="cpu").model, m)
    predict, _ = load_denoiser(str(tmp_path), "cpu")
    ev = next(events(_DS([sample]), CFG, torch.device("cpu")))
    keys = sample["cells"]["key"]
    y, pr, qm, sd = predict(ev, keys)
    ok = (J.cell_inputs(keys, ev.cell_key, ev.band_lengths, CFG, ev.grid)[0] >= 0).any(1)
    assert predict.dist == dist and ok.any() and np.isfinite(y).all() and np.isfinite(pr).all()
    np.testing.assert_allclose(pr[ok], _model_logits(m, ev, keys, ok), rtol=1e-5, atol=1e-5)
    # the mean charge comes from the distribution: at least the point's (Jensen: E[expm1 y] >= expm1 E[y])
    from helix.data.cells import Q0
    assert np.isfinite(qm[ok]).all() and (sd[ok] > 0).all() and predict.conditional
    assert (qm[ok] >= Q0 * np.expm1(y[ok].astype(np.float64)) * (1 - 1e-4) - 1e-3).all()


def test_the_fm_run_is_required_to_be_an_fm(tmp_path, fm_run):
    d, _ = fm_run
    _write_denoise_run(str(tmp_path), d)
    with pytest.raises(ValueError, match="not an FM run"):
        build_denoise(str(tmp_path))


# --------------------------------------------------------------------------------------- config
def _need_pimm():
    import importlib.util
    if importlib.util.find_spec("pimm") is None:
        pytest.skip("pimm not importable in this env")


def test_config_is_the_recipe_and_resolves_its_tokenizer(fm_run):
    """configs/pimm/denoise.py loads, states the recipe (cat head, linear amplitude, conditional
    charge), and its tokenizer reference is filled
    from the model built on the FM run (FMTrainer's resolve_tokenizer)."""
    _need_pimm()
    from pimm.utils.config import Config
    from helix.paths import SiteError
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        cfg = Config.fromfile(os.path.join(root, "configs", "pimm", "denoise.py"))
    except (SiteError, FileNotFoundError) as exc:
        pytest.skip(f"config needs a root this site does not configure: {exc}")
    m = cfg.model
    assert m["type"] == "Coeff-Denoise" and "bins" not in m and m["pretrained"] and not m["freeze_encoder"]
    assert m["cond_charge"] and m["lr_head"] == 1e-2 and cfg.optimizer["lr"] == 3e-3
    assert m["dist"] == "cat" and m["lin_amp_scale"] == 30.0                 # the full-length d1m comparison
    assert cfg.scheduler["type"] == "WarmupCosineLR" and cfg.scheduler["warmup"] == "auto"
    assert cfg.train["type"] == "FMTrainer" and not cfg.evaluate and set(cfg.data) == {"train"}
    dd = cfg.data["train"]
    assert tuple(dd["modalities"]) == ("coeff", "cells") and dd["holdout"] == cfg.HOLDOUT
    assert [t["type"] for t in dd["transform"]] == ["CoeffTokenize", "DenoiseBlocks", "CoeffCollect"]
    assert (dd["transform"][1]["n_blocks"], dd["transform"][1]["n_charged"], m["charge_weight"]) == (2000, 20000, 2.0)
    # presence = q > 25 e-, the cells-3 truth's cut: the labels, the model (cat's bin 0), the
    # transform's own default and the evaluation agree
    from helix.eval.denoise import PRESENCE_Q
    assert dd["transform"][1]["support_min_q"] == m["support_min_q"] == DenoiseBlocks().support_min_q == PRESENCE_Q
    assert "seed" not in dd["transform"][1]
    hooks = [h["type"] for h in cfg.hooks]
    assert [h for h in hooks if "Saver" in h] == ["CheckpointSaverIteration"] and "FiniteGuard" in hooks
    assert not any(h.endswith("Evaluator") for h in hooks) and "WeightEMA" not in hooks

    from helix.integrations.pimm.trainer import resolve_tokenizer
    from pimm.models.builder import MODELS
    import helix.integrations.pimm  # noqa: F401
    d, _ = fm_run
    model = MODELS.build(dict(m, fm=str(d), compile_blocks=False))
    assert resolve_tokenizer(cfg.data, model.tokenizer)
    assert PatchConfig(**cfg.data["train"]["transform"][0]["cfg"]) == CFG
    assert not resolve_tokenizer(cfg.data, model.tokenizer)        # nothing left to resolve
    with pytest.raises(ValueError, match="tokenizer"):
        resolve_tokenizer({"train": {"transform": [{"type": "CoeffTokenize", "cfg": "model"}]}}, None)


def test_warmup_cosine_schedule():
    _need_pimm()
    from helix.integrations.pimm.trainer import WarmupCosineLR
    opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1.0)
    f = WarmupCosineLR(opt, total_steps=110, warmup=10, floor=0.02).lr_lambdas[0]
    assert f(0) == pytest.approx(0.1) and f(9) == pytest.approx(1.0) and f(10) == pytest.approx(1.0)
    assert f(60) == pytest.approx(0.51) and f(110) == pytest.approx(0.02) and f(500) == pytest.approx(0.02)


@pytest.mark.parametrize("dist", ["point", "gauss"])
def test_the_readout_is_fp32_under_bf16_autocast(fm_run, sample, dist):
    """Under bf16 autocast the predicted charge is still fp32-resolved: values off bf16's grid
    (whose step is 0.031 in y above y = 4, ~3% in charge)."""
    d, _ = fm_run
    torch.manual_seed(0)
    m = build_denoise(str(d), dist=dist, cond_charge=True, compile_blocks=False).eval()
    with torch.no_grad():
        m.head.out.bias[0] = 5.0                                  # the charge readout near y = 5
    B = _batch(_rows(sample, seed=0))
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        y, _ = m.predict(B, B["q_idx"], B["q_aux"], B["q_nbr"])
    assert y.dtype == torch.float32
    assert (y - y.bfloat16().float()).abs().max() > 1e-4

