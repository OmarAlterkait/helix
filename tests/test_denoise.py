"""The denoiser: its labels (helix.data.denoise.DenoiseBlocks), its model (helix.model.denoise) and
reading its run back (helix.model.checkpoint.load_run, helix.eval.denoise.load_denoiser).

Synthetic events (tests/test_eval.py's: cells truth + coefficients under it), with their truth on
the production 1 x 4 grid, and an FM run laid out as pimm writes one. Pinned: a cell joins ONE
token -- band 0's covering token, whose span holds the cell's centre tick -- and its
neighbourhood tiles as the tokenizer tiles; the transform's cells are the natural covered cells of whole
blocks, carry their full truth charge and a presence label at the support threshold, never depend
on the truth, and are fixed by a seed; the
model builds from an FM run with its architecture, tokenizer and (when pretrained) weights;
the param groups cover exactly the trainable
parameters with the head at its own LR; the categorical head's targets, presence, point
estimate and loss (the joint cross-entropy, reported as the chain rule's two factors) are what
their docstrings say; a denoiser run
reads back with its FM run's tokenizer (``model/last`` by default, presence as log-odds), and a
run of a removed head is refused; a pretrained FM loads into an encoder with the
linear-amplitude channel.
"""
import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from helix.data import cells as C                                   # noqa: E402
from helix.model import cells_join as J                             # noqa: E402
from helix.data.denoise import DenoiseBlocks                        # noqa: E402
from helix.model.denoise import (ENCODER_PREFIXES, CellDecoder, build_denoise, cat_edges,  # noqa: E402
                                 cat_mean, cat_nll, cat_presence_logit, cat_targets)
from helix.model.tokenize import (CoeffTokenize, PatchConfig, cell_key, patch_config,  # noqa: E402
                                  pixel_cells, tick_of_tau, unpack_cell_key)
from test_eval import GRID, SMALL, TOK, _DS, _sample, _same, _write_run  # noqa: E402

CFG = patch_config(TOK)


@pytest.fixture(scope="module")
def fm_run(tmp_path_factory):
    d = tmp_path_factory.mktemp("fm")
    last = _write_run(d)
    return d, last


@pytest.fixture(scope="module")
def sample():
    """One event, its truth on the production 1 x 4 grid."""
    return _sample(np.random.default_rng(3), 0, grid=C.Grid(1, 4))


def _blocks(s, **kw):
    s = CoeffTokenize(part="coeff", cfg=CFG)(dict(s))
    return DenoiseBlocks(part="coeff", **kw)(s)


def _joint_ce(logits, y, present, edges, sigma):
    """The reference: the mean cross-entropy of the K + 1 logits against cat_targets, every row."""
    return -(cat_targets(y, present, edges, sigma) * logits.float().log_softmax(-1)).sum(-1).mean()


def _inputs(B):
    """Per-cell ``(idx, aux, nbr)`` of the batch's cells ``q_key`` (cells_join, one row each)."""
    keys, ck = B["q_key"].numpy(), B["cell_key"].numpy()
    bl, grid = B["q_bl"].numpy(), C.Grid(*B["q_grid"].tolist())
    idx, aux = J.cell_inputs(keys, ck, bl, CFG, grid, one=True)
    return tuple(torch.from_numpy(a) for a in (idx, aux, J.cell_neighbors(keys, ck, bl, CFG, grid, one=True)))


def _batch(s):
    """CoeffCollect's batch: the token part's arrays as tensors."""
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in s["coeff"].items() if isinstance(v, np.ndarray)}


def _cells(s):
    """The event's tokens and every natural covered cell of them on its truth's grid."""
    t = CoeffTokenize(part="coeff", cfg=CFG)(dict(s))["coeff"]
    ck, bl, grid = np.asarray(t["cell_key"]), np.asarray(t["_meta"]["band_lengths"]), s["cells"]["grid"]
    return ck, bl, grid, J.footprint_cells(ck, bl, CFG, grid)


# ------------------------------------------------------------------------------------ the join
def test_a_cell_joins_the_token_whose_band0_span_holds_it(sample):
    ck, bl, grid, keys = _cells(sample)
    idx, aux = J.cell_inputs(keys, ck, bl, CFG, grid, one=True)
    full, faux = J.cell_inputs(keys, ck, bl, CFG, grid)
    assert idx.shape == (len(keys), 1) and aux.shape == (len(keys), 13)
    np.testing.assert_array_equal(idx[:, 0], full[:, 0])                       # band 0's column
    np.testing.assert_array_equal(aux, faux[:, [0] + list(range(4, 16))])      # its presence and offsets
    np.testing.assert_array_equal(J.covering_tokens(keys, ck, bl, CFG, grid, one=True), idx)
    # the token holds the cell: its plane, its wire block and, in band 0, the cell's centre tick
    hit = idx[:, 0] >= 0
    assert hit.mean() > 0.5
    g, fw, ft = C.unkey(keys[hit])
    w, t = fw * grid.fw, ft * grid.ft + grid.ft // 2
    tg, wb, tb = unpack_cell_key(ck[idx[hit, 0]])
    assert (tg == g).all() and (wb == w // CFG.pw).all()
    tau0 = tb * CFG.n_tau[0] - CFG.shift[0]
    lo = tick_of_tau(tau0 - 0.5, g, np.zeros_like(g), CFG)
    hi = tick_of_tau(tau0 + CFG.n_tau[0] - 0.5, g, np.zeros_like(g), CFG)
    assert (lo <= t + 1e-3).all() and (t < hi + 1e-3).all() and np.allclose(hi - lo, CFG.tt)
    # the bands' spans differ near a token's edge: there D3 / D2 name the next token
    pc = pixel_cells(g, w, t, bl, CFG)
    assert ((pc[:, 2:] != pc[:, :1]).any(1)).mean() > 0.1


def test_the_neighbourhood_tiles_by_the_token_geometry(sample):
    """The neighbours are the (wire, tick) blocks around the covering one, tiled as the tokenizer
    tiles (``tb * n_tau - shift``); a group's neighbourhood is each of its cells'."""
    ck, bl, grid, keys = _cells(sample)
    idx, _ = J.cell_inputs(keys, ck, bl, CFG, grid, one=True)
    nbr = J.cell_neighbors(keys, ck, bl, CFG, grid, one=True)
    assert nbr.shape == (len(keys), 1, 9) and np.array_equal(nbr[:, :, 4], idx)
    g, fw, ft = C.unkey(keys)
    pc = pixel_cells(g, fw * grid.fw, ft * grid.ft + grid.ft // 2, bl, CFG)[:, :1]
    n_off = 0
    for j, (dw, dt) in enumerate([(a, c) for a in (-1, 0, 1) for c in (-1, 0, 1)]):
        hit = nbr[:, :, j] >= 0
        _, wb, tb = unpack_cell_key(ck[nbr[:, :, j][hit]])
        _, wb0, tb0 = unpack_cell_key(pc[hit])
        assert np.array_equal(wb, wb0 + dw) and np.array_equal(tb, tb0 + dt)
        n_off += int(hit.sum()) * (j != 4)
    assert n_off > 0
    for b in range(CFG.n_bands):          # block (wb, tb)'s key is its first coefficient's, in every band
        tb = np.arange(1, 40)
        k = cell_key(np.zeros_like(tb), np.full_like(tb, b), np.zeros_like(tb), tb * CFG.n_tau[b] - CFG.shift[b], CFG)
        assert (unpack_cell_key(k)[2] == tb).all()
    rep, group = J.cell_groups(keys, bl, CFG, grid, one=True)
    np.testing.assert_array_equal(J.cell_neighbors(keys[rep], ck, bl, CFG, grid, one=True)[group], nbr)


def test_the_torch_join_agrees_with_numpy(sample):
    ck, bl, grid, keys = _cells(sample)
    tk, tck = torch.from_numpy(keys), torch.from_numpy(ck)
    for f in (lambda k, c: J.cell_inputs(k, c, bl, CFG, grid, one=True)[0],
              lambda k, c: J.cell_neighbors(k, c, bl, CFG, grid, one=True)):
        np.testing.assert_array_equal(f(tk, tck).numpy(), f(keys, ck))


# ------------------------------------------------------------------------------------ transform
def test_a_seed_fixes_the_draw_and_none_draws_afresh(sample):
    a, b = _blocks(sample, seed=0, n_blocks=5)["coeff"], _blocks(sample, seed=0, n_blocks=5)["coeff"]
    for k in ("q_key", "q_y"):
        np.testing.assert_array_equal(a[k], b[k])
    c, d = _blocks(sample, n_blocks=5)["coeff"], _blocks(sample, n_blocks=5)["coeff"]
    assert not np.array_equal(c["q_key"], d["q_key"])


def test_the_head_s_threshold_decides_presence_not_the_target(fm_run, sample):
    """The label is the cell's full charge; presence (cat's bin 0) is the head's ``support_min_q``,
    the one threshold, which the loss and the evaluation both read."""
    from helix.model.denoise import cat_nll
    cells = dict(sample["cells"])
    q = np.asarray(cells["q"], np.float64).copy()
    q[::3] = 10.0                                                      # a third of the charged cells below the cut
    cells["q"] = q
    t = _blocks({**sample, "cells": cells}, seed=0, n_blocks=10**9)["coeff"]
    truth = dict(zip(cells["key"].tolist(), q.tolist()))
    tq = np.array([truth.get(k, 0.0) for k in t["q_key"].tolist()])
    assert ((tq > 0) & (tq <= 25.0)).any() and "q_present" not in t
    np.testing.assert_allclose(t["q_y"], np.log1p(tq / C.Q0).astype(np.float32))      # the full charge
    d, _ = fm_run
    m = build_denoise(str(d), compile_blocks=False)
    assert m.head.support_min_q == 25.0
    B = _batch({"coeff": t})
    seen = {}

    def spy(logits, y, present, *rest):
        seen["present"] = present
        return cat_nll(logits, y, present, *rest)
    import helix.model.denoise as MD
    orig, MD.cat_nll = MD.cat_nll, spy
    try:
        m(B)
    finally:
        MD.cat_nll = orig
    np.testing.assert_array_equal(seen["present"].numpy(), (tq > 25.0).astype(np.float32))


def test_the_transform_needs_tokens_and_cells(sample):
    with pytest.raises(KeyError, match="CoeffTokenize"):
        DenoiseBlocks()(dict(sample))
    s = CoeffTokenize(part="coeff", cfg=CFG)(dict(sample))
    s.pop("cells")
    with pytest.raises(KeyError, match="cells"):
        DenoiseBlocks()(s)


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


def test_param_groups(fm_run):
    d, _ = fm_run
    m = build_denoise(str(d), lr_head=7e-3, compile_blocks=False)
    groups = m.param_groups(1e-3, weight_decay=0.05)
    seen = [p for g in groups for p in g["params"]]
    train = [p for p in m.parameters() if p.requires_grad]
    assert len(seen) == len(train) and {id(p) for p in seen} == {id(p) for p in train}
    assert {id(p) for p in groups[-1]["params"]} == {id(p) for p in m.head.parameters()}
    assert groups[-1]["lr"] == 7e-3 and groups[-1]["weight_decay"] == 0.05
    enc = [n for n, p in m.fm.named_parameters() if p.requires_grad]
    assert enc and all(n.startswith(ENCODER_PREFIXES) for n in enc)
    assert any(g["lr"] == 1e-3 / m.fm.m for g in groups[:-1])          # muP's hidden group


def test_forward_backward_trains_what_it_should(fm_run, sample):
    d, _ = fm_run
    torch.manual_seed(0)
    m = build_denoise(str(d), compile_blocks=False).train()
    out = m(_batch(_blocks(sample, seed=0, n_blocks=6)))
    assert set(out) == {"loss", "bce", "ce", "mse"} and torch.isfinite(out["loss"])
    out["loss"].backward()
    assert m.head.kv.weight.grad.abs().sum() > 0
    assert m.fm.enc[0].qkv.weight.grad.abs().sum() > 0
    assert all(p.grad is None for n, p in m.fm.named_parameters() if n.startswith(("dec", "occ_head", "val_head")))


# ------------------------------------------------------------------------------------ input-only cells
def test_blocks_are_the_natural_covered_cells(sample):
    """Every block drawn: exactly the event's covered cells, with their truth. Some drawn: a subset,
    whole blocks of it, fixed by the seed."""
    from helix.model.cells_join import footprint_cells
    s = sample
    grid = s["cells"]["grid"]
    t = _blocks(s, seed=0, n_blocks=10**9)["coeff"]
    bl = np.asarray(s["coeff"]["_meta"]["band_lengths"])
    full = footprint_cells(np.asarray(t["cell_key"]), bl, CFG, grid)
    np.testing.assert_array_equal(t["q_key"], full)
    truth = dict(zip(s["cells"]["key"].tolist(), s["cells"]["q"].tolist()))
    q = np.array([truth.get(k, 0.0) for k in full.tolist()])
    np.testing.assert_allclose(t["q_y"], np.log1p(q / C.Q0).astype(np.float32))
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
    assert not t["q_y"].any()


def test_the_loss_is_the_joint_cross_entropy():
    """The chain rule: the two terms sum to the joint cross-entropy, averaged over every row."""
    g = torch.Generator().manual_seed(0)
    edges = cat_edges(25.0, 7.5, 16)
    present = (torch.rand(400, generator=g) < 0.1).float()
    y = present * (0.5 + 6 * torch.rand(400, generator=g))
    lg = torch.randn(400, 17, generator=g)
    occ, val = cat_nll(lg, y, present, edges, 0.3)
    torch.testing.assert_close(occ + val, _joint_ce(lg, y, present, edges, 0.3))


def test_blocks_train_through_the_grouped_head(fm_run, sample):
    """The head reads one column (and its 3 x 3 neighbourhood); the join on the model's device gives
    per-cell inputs' own outputs; gradients reach encoder and head."""
    d, _ = fm_run
    B = _batch(_blocks(sample, seed=0, n_blocks=6))
    torch.manual_seed(0)
    m = build_denoise(str(d), compile_blocks=False, checkpoint_decoder=True).train()
    assert m.head.pos.shape[0] == 9 + 1 and m.head.q0[0].in_features == 13 + 2 * CFG.n_slot
    idx, aux, nbr, group = m.join(B)
    assert idx.shape == (len(B["q_key"]), 1) and aux.shape[1] == 13 and nbr.shape[1:] == (1, 9)
    out = m(B)
    out["loss"].backward()
    assert torch.isfinite(out["loss"]) and m.fm.enc[0].qkv.weight.grad.abs().sum() > 0
    assert m.head.q0[0].weight.grad.abs().sum() > 0
    bl, grid, keys = B["q_bl"].numpy(), C.Grid(*B["q_grid"].tolist()), B["q_key"].numpy()
    ck = B["cell_key"].numpy()
    idx, aux = J.cell_inputs(keys, ck, bl, CFG, grid, one=True)
    nbr = J.cell_neighbors(keys, ck, bl, CFG, grid, one=True)
    with torch.no_grad():
        y, lg = m.outputs(B, *(torch.from_numpy(a) for a in (idx, aux, nbr)))[:2]
        yg, lgg = m.outputs(B, *m.join(B))[:2]
    torch.testing.assert_close(y, yg, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(lg, lgg, atol=1e-4, rtol=1e-4)


def test_cell_decoder_survives_cells_with_no_tokens_and_is_unbounded():
    """No normalisation between the residual stream and the readout: a LayerNorm there capped the
    charge logit (M5d / M5dc saturated near 0.8M e- per cell)."""
    torch.manual_seed(0)
    head = CellDecoder(SMALL["d"], n_slot=SMALL["n_slot"], proj=16, heads=4, layers=1, hidden=32)
    n_tok = 50
    B = dict(inp=torch.randn(n_tok, SMALL["n_slot"]), occ=(torch.rand(n_tok, SMALL["n_slot"]) > 0.5).float())
    idx = torch.randint(-1, n_tok, (20, 1)); nbr = torch.randint(-1, n_tok, (20, 1, 9))
    idx[:3] = -1; nbr[:3] = -1                                      # no token anywhere near
    aux, feats = torch.randn(20, 13), torch.randn(n_tok, SMALL["d"])
    with torch.no_grad():
        y1, p1, l1 = head(feats, idx, aux, nbr, B)
        assert torch.isfinite(y1).all() and torch.isfinite(p1).all()
        head.q0[-1].bias += 1000.0                                  # a large residual stream...
        _, _, l2 = head(feats, idx, aux, nbr, B)
    assert (l2 - l1).abs().max() > 10                               # ...must reach the logits


def test_a_checkpointed_decoder_computes_and_trains_exactly_as_the_plain_one():
    """``checkpoint`` recomputes each block in the backward pass: the same outputs and the same
    gradients, for the head's own parameters and for the token features it reads."""
    torch.manual_seed(0)
    plain = CellDecoder(SMALL["d"], n_slot=SMALL["n_slot"], proj=16, heads=4, layers=2, hidden=32, n_bins=8)
    ckpt = CellDecoder(SMALL["d"], n_slot=SMALL["n_slot"], proj=16, heads=4, layers=2, hidden=32, n_bins=8,
                       checkpoint=True)
    ckpt.load_state_dict(plain.state_dict())
    n_tok = 50
    B = dict(inp=torch.randn(n_tok, SMALL["n_slot"]), occ=(torch.rand(n_tok, SMALL["n_slot"]) > 0.5).float())
    idx = torch.randint(-1, n_tok, (30, 1)); nbr = torch.randint(-1, n_tok, (30, 1, 9)); aux = torch.randn(30, 13)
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
    kw = dict(n_slot=SMALL["n_slot"], proj=16, heads=4, layers=2, hidden=32, n_bins=8)
    plain, grouped = CellDecoder(SMALL["d"], **kw), CellDecoder(SMALL["d"], **kw, checkpoint=checkpoint)
    grouped.load_state_dict(plain.state_dict())
    n_tok, n, G = 50, 150, 9
    B = dict(inp=torch.randn(n_tok, SMALL["n_slot"]), occ=(torch.rand(n_tok, SMALL["n_slot"]) > 0.5).float())
    nbr_g = torch.randint(-1, n_tok, (G, 1, 9))
    nbr_g[1] = -1                                                   # no token anywhere near
    group = torch.randint(0, G - 1, (n,))                           # group G - 1 has no cell
    group[:2 * GROUP_TILE + 5] = 3                                  # one spans three tiles
    group = group[torch.randperm(n)]
    idx, aux, feats = nbr_g[group][:, :, 4], torch.randn(n, 13), torch.randn(n_tok, SMALL["d"])
    y, present = torch.rand(n) * 5, (torch.rand(n) > 0.5).float()
    res = []
    for head, nb, gr in ((plain, nbr_g[group], None), (grouped, nbr_g, group)):
        f = feats.clone().requires_grad_(True)
        out = head(f, idx, aux, nb, B, group=gr)
        loss = _joint_ce(out[2], y, present, head.edges, head.hl_sigma)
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
    B = _batch(_blocks(sample, seed=0, n_blocks=5))
    with torch.no_grad():
        torch.testing.assert_close(m.fm.encode(B), last.eval().encode(B), atol=1e-5, rtol=0)   # starts as the FM


# ----------------------------------------------------------------------------- the categorical head
def _toy_head(seed=0, **kw):
    torch.manual_seed(seed)
    head = CellDecoder(SMALL["d"], n_slot=SMALL["n_slot"], proj=16, heads=4, layers=1, hidden=32, **kw)
    n_tok, n = 50, 64
    g = torch.Generator().manual_seed(1)
    B = dict(inp=torch.randn(n_tok, SMALL["n_slot"], generator=g),
             occ=(torch.rand(n_tok, SMALL["n_slot"], generator=g) > 0.5).float())
    args = (torch.randn(n_tok, SMALL["d"], generator=g), torch.randint(0, n_tok, (n, 1), generator=g),
            torch.randn(n, 13, generator=g), torch.randint(-1, n_tok, (n, 1, 9), generator=g), B)
    return head, args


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
    """Presence is 1 - p0; the loss's two factors are the presence BCE and the conditional
    cross-entropy on the charged rows, each averaged over every row."""
    g = torch.Generator().manual_seed(0)
    lg = torch.randn(200, 17, generator=g) * 3
    p = lg.softmax(-1)
    torch.testing.assert_close(torch.sigmoid(cat_presence_logit(lg)), 1 - p[:, 0])
    e = cat_edges(25.0, 7.5, 16)
    y, pres = torch.rand(200, generator=g) * 6, (torch.rand(200, generator=g) > 0.4).float()
    sigma = 0.75 * float(e[1] - e[0])
    bce = torch.nn.functional.binary_cross_entropy_with_logits(cat_presence_logit(lg), pres, reduction="none")
    cond = -(cat_targets(y, torch.ones(200), e, sigma)[:, 1:] * lg[:, 1:].log_softmax(-1)).sum(-1)
    occ, val = cat_nll(lg, y, pres, e, sigma)
    torch.testing.assert_close(occ, bce.mean())
    torch.testing.assert_close(val, (pres * cond).mean())


def test_the_cat_point_estimate_is_exact_for_a_delta():
    e = cat_edges(25.0, 7.5, 16)
    c = 0.5 * (e[1:] + e[:-1])
    j = torch.tensor([0, 3, 15])
    lg = torch.full((3, 17), -1e4)
    lg[torch.arange(3), 1 + j] = 0.0
    lg[1, 0] = 20.0                                                  # bin 0 does not move the charge given charge
    torch.testing.assert_close(cat_mean(lg, c), c[j])


def test_the_cat_head_learns_a_toy_fit():
    head, args = _toy_head(n_bins=32)
    aux = args[2]
    y = 1.0 + 3.0 * aux[:, 0].sigmoid()                             # charge set by the cell's input
    pres = (aux[:, 1] > 0).float()
    opt = torch.optim.Adam(head.parameters(), lr=3e-3)
    losses = []
    for _ in range(80):
        loss = sum(cat_nll(head(*args)[2], y, pres, head.edges, head.hl_sigma))
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0]


def _coeff_denoise(fm, **kw):
    """``Coeff-Denoise`` from pimm's registry when pimm is importable, else its factory's call."""
    try:
        from pimm.models.builder import MODELS
        import helix.integrations.pimm  # noqa: F401
    except ImportError:
        return build_denoise(fm, **kw)
    return MODELS.build(dict(type="Coeff-Denoise", fm=fm, **kw))


def test_the_registered_model_trains(fm_run, sample):
    d, _ = fm_run
    torch.manual_seed(0)
    m = _coeff_denoise(str(d), compile_blocks=False).train()
    B = _batch(_blocks(sample, seed=0, n_blocks=6))
    out = m(B)
    assert set(out) == {"loss", "bce", "ce", "mse"} and all(torch.isfinite(v) for v in out.values())
    torch.testing.assert_close(out["loss"], out["bce"] + out["ce"])
    out["loss"].backward()
    assert m.head.kv.weight.grad.abs().sum() > 0 and m.fm.enc[0].qkv.weight.grad.abs().sum() > 0
    with torch.no_grad():
        got = m.outputs(B, *_inputs(B))
    assert len(got) == 3 and got[0].shape == got[1].shape == B["q_y"].shape


# ------------------------------------------------------------------------------- reading it back
def _write_denoise_run(d, fm_dir, **model):
    """A denoiser run as pimm writes one: its config names the FM run and a tokenizer by
    reference; model/last/weights.pth holds its weights. ``model``: further model-section keys."""
    os.makedirs(os.path.join(d, "model", "last"), exist_ok=True)
    cfg = {"model": {"type": "Coeff-Denoise", "fm": str(fm_dir), "pretrained": True,
                     "lr_head": 1e-2, "compile_blocks": True, **model},
           "data": {"train": {"type": "CoeffTPCDataset", "data_root": "/nowhere", "split": ["run_x"],
                              "transform": [{"type": "CoeffTokenize", "part": "coeff", "cfg": "model"},
                                            {"type": "DenoiseBlocks", "part": "coeff"},
                                            {"type": "CoeffCollect", "part": "coeff"}]}}}
    json.dump(cfg, open(os.path.join(d, "resolved_config.json"), "w"))
    torch.manual_seed(5)
    m = build_denoise(str(fm_dir), **model, compile_blocks=False)
    torch.save({"state_dict": {"module." + k: v for k, v in m.state_dict().items()}},
               os.path.join(d, "model", "last", "weights.pth"))
    return m


def _model_logits(model, ev, keys, ok):
    """The presence logits of ``model`` on the covered ``keys``, straight from the model."""
    idx, aux = J.cell_inputs(keys[ok], ev.cell_key, ev.band_lengths, CFG, ev.grid, one=True)
    nbr = J.cell_neighbors(keys[ok], ev.cell_key, ev.band_lengths, CFG, ev.grid, one=True)
    with torch.no_grad():
        return model.outputs(ev.batch, *(torch.as_tensor(a) for a in (idx, aux, nbr)))[1].numpy()


def test_a_denoiser_run_reads_back_with_its_fm_runs_tokenizer(fm_run, sample, tmp_path):
    from helix.eval.denoise import UNCOVERED_LOGIT, load_denoiser
    from helix.eval.events import events
    from helix.model.checkpoint import load_run

    d, _ = fm_run
    m = _write_denoise_run(str(tmp_path), d)
    r = load_run(tmp_path, device="cpu")
    assert _same(r.model, m) and r.tokenizer == CFG and r.provenance["weights"] == "last"
    predict, cfg = load_denoiser(str(tmp_path), "cpu")
    assert cfg == CFG and predict.run.tokenizer == CFG
    ev = next(events(_DS([sample]), CFG, torch.device("cpu")))
    keys = sample["cells"]["key"]
    y, pr, qm, sd = predict(ev, keys)
    ok = (J.covering_tokens(keys, ev.cell_key, ev.band_lengths, CFG, ev.grid) >= 0).any(1)   # predict's rule
    assert y.shape == pr.shape == qm.shape == sd.shape == (len(keys),) and ok.any()
    assert (y[~ok] == 0).all() and (pr[~ok] == UNCOVERED_LOGIT).all() and (qm[~ok] == 0).all()
    # the mean charge comes from the distribution: at least the point's (Jensen: E[expm1 y] >= expm1 E[y])
    from helix.data.cells import Q0
    assert np.isfinite(qm[ok]).all() and (sd[ok] > 0).all() and np.isnan(sd[~ok]).all()
    assert (qm[ok] >= Q0 * np.expm1(y[ok].astype(np.float64)) * (1 - 1e-4) - 1e-3).all()
    np.testing.assert_allclose(pr[ok], _model_logits(m, ev, keys, ok), rtol=1e-5, atol=1e-5)   # log-odds, as is
    with pytest.raises(ValueError, match="not a denoiser"):
        load_denoiser(os.path.join(d, "model", "iter_3.pth"), "cpu")


def test_load_denoiser_reads_last_and_scores_presence_as_a_logit(fm_run, sample, tmp_path):
    """The weight set is ``model/last`` (the end of the fixed budget). A head confident everywhere (presence logit ~40) is exactly 1.0 as a float32 probability on
    every cell -- all tied at the top, so a 1% threshold cannot separate them -- and still ordered
    as log-odds, which is what the window score is."""
    from helix.eval.denoise import load_denoiser
    from helix.eval.events import events

    d, _ = fm_run
    _write_denoise_run(str(tmp_path), d)
    torch.manual_seed(9)
    last = build_denoise(str(d), compile_blocks=False)
    with torch.no_grad():
        last.head.out.bias[1] += 40.0
    torch.save({"state_dict": last.state_dict()}, os.path.join(tmp_path, "model", "last", "weights.pth"))
    predict, _ = load_denoiser(str(tmp_path), "cpu")
    assert predict.provenance["weights"] == "last" and _same(predict.run.model, last)
    ev = next(events(_DS([sample]), CFG, torch.device("cpu")))
    keys = sample["cells"]["key"]
    ok = (J.cell_inputs(keys, ev.cell_key, ev.band_lengths, CFG, ev.grid, one=True)[0] >= 0).any(1)
    top = predict(ev, keys)[1][ok]
    p = torch.sigmoid(torch.from_numpy(top)).numpy()
    assert (p == 1.0).all() and top.min() > 20 and not (p > np.quantile(p, 0.99)).any()   # tied: nothing above
    assert len(np.unique(top)) > 1 and (top > np.quantile(top, 0.99)).any()             # log-odds: still ordered


def test_a_denoiser_predicts_every_covered_cell(fm_run, sample, tmp_path):
    """Every cell under a token in some band is predicted, by the head on its band-0 join (a cell
    whose band 0 has no token, from its neighbourhood); a cell under no token gets the uncovered
    logit."""
    from helix.eval.denoise import UNCOVERED_LOGIT, covered_cells, load_denoiser
    from helix.eval.events import events
    d, _ = fm_run
    m = _write_denoise_run(str(tmp_path), d)
    predict, _ = load_denoiser(str(tmp_path), "cpu")
    ev = next(events(_DS([sample]), CFG, torch.device("cpu")))
    keys = np.concatenate([covered_cells(ev, CFG), sample["cells"]["key"]])
    y, lg, qm, sd = predict(ev, keys)
    cov = (J.covering_tokens(keys, ev.cell_key, ev.band_lengths, CFG, ev.grid) >= 0).any(1)
    assert (lg[cov] != UNCOVERED_LOGIT).all() and (lg[~cov] == UNCOVERED_LOGIT).all() and np.isfinite(qm).all()
    one = J.covering_tokens(keys, ev.cell_key, ev.band_lengths, CFG, ev.grid, one=True)[:, 0] >= 0
    assert (cov & ~one).any()
    k = keys[cov]
    idx, aux = J.cell_inputs(k, ev.cell_key, ev.band_lengths, CFG, ev.grid, one=True)
    nbr = J.cell_neighbors(k, ev.cell_key, ev.band_lengths, CFG, ev.grid, one=True)
    with torch.no_grad():
        ref = m.eval().outputs(ev.batch, *(torch.as_tensor(a) for a in (idx, aux, nbr)))[1].numpy()
    np.testing.assert_allclose(lg[cov], ref, rtol=1e-4, atol=1e-4)


def test_a_run_with_the_amplitude_channel_reads_back_and_predicts(fm_run, sample, tmp_path):
    from helix.eval.denoise import load_denoiser
    from helix.eval.events import events
    from helix.model.checkpoint import load_run

    d, _ = fm_run
    m = _write_denoise_run(str(tmp_path), d, lin_amp_scale=30.0)
    assert _same(load_run(tmp_path, device="cpu").model, m)
    predict, _ = load_denoiser(str(tmp_path), "cpu")
    ev = next(events(_DS([sample]), CFG, torch.device("cpu")))
    keys = sample["cells"]["key"]
    y, pr, qm, sd = predict(ev, keys)
    ok = (J.cell_inputs(keys, ev.cell_key, ev.band_lengths, CFG, ev.grid, one=True)[0] >= 0).any(1)
    assert ok.any() and np.isfinite(y).all() and np.isfinite(pr).all() and np.isfinite(qm[ok]).all()
    np.testing.assert_allclose(pr[ok], _model_logits(m, ev, keys, ok), rtol=1e-5, atol=1e-5)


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
    """configs/pimm/denoise.py loads, states the recipe (input-only cells, the plain loss, linear
    amplitude), and its tokenizer reference is filled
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
    assert m["type"] == "Coeff-Denoise" and "bins" not in m and m["pretrained"]
    assert m["lr_head"] == 1e-2 and cfg.optimizer["lr"] == 3e-3 and m["lin_amp_scale"] == 30.0
    assert "dist" not in m and "cond_charge" not in m                       # one head, a hurdle by construction
    assert cfg.scheduler["type"] == "WarmupCosineLR" and cfg.scheduler["warmup"] == "auto"
    assert cfg.train["type"] == "FMTrainer" and not cfg.evaluate and set(cfg.data) == {"train"}
    dd = cfg.data["train"]
    assert tuple(dd["modalities"]) == ("coeff", "cells") and dd["holdout"] == cfg.HOLDOUT
    assert [t["type"] for t in dd["transform"]] == ["CoeffTokenize", "DenoiseBlocks", "CoeffCollect"]
    assert dd["transform"][1]["n_blocks"] == 2000 and "n_charged" not in dd["transform"][1] and "charge_weight" not in m
    # presence = q > 25 e-: one threshold, the model's (cat's bin 0), which the evaluation reads
    assert m["support_min_q"] == 25.0 and "support_min_q" not in dd["transform"][1]
    assert "seed" not in dd["transform"][1]
    hooks = [h["type"] for h in cfg.hooks]
    assert [h for h in hooks if "Saver" in h] == ["CheckpointSaverIteration"] and "FiniteGuard" in hooks
    assert not any(h.endswith("Evaluator") for h in hooks) and "WeightEMA" not in hooks
    # on the cooled FM run and the corpus with the 1 x 4 truth (its run list the corpus's own)
    assert m["fm"].endswith("/fm_cooldown") and m["checkpoint_decoder"] is True
    assert dd["data_root"].endswith("/data_1x4_f3") and list(dd["split"]) == ["j000000"]
    assert cfg.save_path.endswith("/denoise")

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


def test_the_readout_is_fp32_under_bf16_autocast(fm_run, sample):
    """Under bf16 autocast the predicted charge is still fp32-resolved: values off bf16's grid
    (whose step is 0.031 in y above y = 4, ~3% in charge)."""
    d, _ = fm_run
    torch.manual_seed(0)
    m = build_denoise(str(d), compile_blocks=False).eval()
    B = _batch(_blocks(sample, seed=0, n_blocks=6))
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        y, _, _ = m.outputs(B, *_inputs(B))
    assert y.dtype == torch.float32
    assert (y - y.bfloat16().float()).abs().max() > 1e-4

