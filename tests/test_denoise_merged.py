"""The denoiser on merged-band tokens (``PatchConfig.tt``, the format-3 FM's): the cell join
(helix.model.cells_join, ``one``), its labels (helix.data.denoise.DenoiseBlocks), its head
(helix.model.denoise.CellDecoder, one column) and reading it back (load_denoiser).

A merged token holds every band of ``pw`` wires x ``tt`` ticks and its key names band 0, so the
head joins a cell to ONE token: band 0's covering token, the one whose span holds the cell's
centre tick. Pinned: that is the token's plane, wire block and band-0 span; the neighbourhood
tiles by the merged geometry (``tb * n_tau - shift``, never ``pt``, which is None); the blocks'
cells are the natural covered cells; the model builds with one column and trains; a run reads
back and predicts every covered cell. Band tokens are unchanged (tests/test_denoise.py,
tests/test_eval.py; ``one`` defaults off, and on band tokens the new tiling is ``tb * pt``).
"""
import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from helix.data import cells as C                                   # noqa: E402
from helix.data.denoise import DenoiseBlocks                        # noqa: E402
from helix.model import cells_join as J                             # noqa: E402
from helix.model.denoise import build_denoise                       # noqa: E402
from helix.model.tokenize import (CoeffTokenize, PatchConfig, cell_key, pixel_cells,  # noqa: E402
                                  tick_of_tau, unpack_cell_key)
from test_eval import SMALL, _DS, _config, _sample, _same           # noqa: E402

TOKM = dict(pw=4, tt=32)                     # n_tau (2, 2, 4, 8): 16 slots per wire, 64 per token
MCFG = PatchConfig(**TOKM)
SMALLM = dict(SMALL, n_slot=MCFG.n_slot, slot_band=list(MCFG.slot_band))


def _write_merged_run(d):
    """A merged-token FM run as pimm writes one (tests/test_eval.py's ``_write_run`` layout)."""
    from helix.model import build_fm
    os.makedirs(os.path.join(d, "model"), exist_ok=True)
    cfg = _config()
    cfg["model"].update(SMALLM)
    cfg["data"]["train"]["transform"][0]["cfg"] = dict(TOKM)
    json.dump(cfg, open(os.path.join(d, "resolved_config.json"), "w"), default=str)
    json.dump([{"step": 0, "corpus": {"basis_digest": "abc"}, "helix": {"commit": "c0ffee", "dirty": False}}],
              open(os.path.join(d, "provenance.json"), "w"))
    torch.manual_seed(1)
    m = build_fm(dict(SMALLM, slot_band=tuple(MCFG.slot_band)))
    m.set_bins(torch.linspace(-6, 6, SMALL["n_bins"] + 1).repeat(SMALL["n_band"], 1))
    last = os.path.join(d, "model", "last")
    try:
        from pimm.utils.checkpoints import save_split_checkpoint
        save_split_checkpoint({"model": {"state_dict": m.state_dict()}, "trainer": {"global_step": 7}}, last)
    except ImportError:
        import torch.distributed.checkpoint as dcp
        os.makedirs(last)
        torch.save({"state_dict": m.state_dict()}, os.path.join(last, "weights.pth"))
        dcp.save({"trainer": {"global_step": 7, "epoch": 0}}, checkpoint_id=os.path.join(last, "trainer.dcp"))
    return m


@pytest.fixture(scope="module")
def mrun(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("fm_merged"))
    return d, _write_merged_run(d)


@pytest.fixture(scope="module")
def sample_1x4():
    return _sample(np.random.default_rng(3), 0, grid=C.Grid(1, 4))


def _tok(s):
    return CoeffTokenize(part="coeff", cfg=MCFG)(dict(s))


def _blocks(s, **kw):
    return DenoiseBlocks(part="coeff", **kw)(_tok(s))


def _batch(s):
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in s["coeff"].items() if isinstance(v, np.ndarray)}


def _cells(s):
    """The event's tokens and every natural covered cell of them on its truth's grid."""
    from helix.eval.denoise import footprint_cells
    t = _tok(s)["coeff"]
    ck, bl, grid = np.asarray(t["cell_key"]), np.asarray(t["_meta"]["band_lengths"]), s["cells"]["grid"]
    return ck, bl, grid, footprint_cells(ck, bl, MCFG, grid)


# ------------------------------------------------------------------------------------ the join
def test_a_cell_joins_the_merged_token_whose_span_holds_it(sample_1x4):
    ck, bl, grid, keys = _cells(sample_1x4)
    assert J.merged(MCFG) and J.n_columns(MCFG) == 1 and J.n_columns(PatchConfig()) == 4
    idx, aux = J.cell_inputs(keys, ck, bl, MCFG, grid, one=True)
    full, faux = J.cell_inputs(keys, ck, bl, MCFG, grid)
    assert idx.shape == (len(keys), 1) and aux.shape == (len(keys), 13)
    np.testing.assert_array_equal(idx[:, 0], full[:, 0])                       # band 0's column
    np.testing.assert_array_equal(aux, faux[:, [0] + list(range(4, 16))])      # its presence and offsets
    np.testing.assert_array_equal(J.covering_tokens(keys, ck, bl, MCFG, grid, one=True), idx)
    # the token holds the cell: its plane, its wire block and, in band 0, the cell's centre tick
    hit = idx[:, 0] >= 0
    assert hit.mean() > 0.5
    g, fw, ft = C.unkey(keys[hit])
    w, t = fw * grid.fw, ft * grid.ft + grid.ft // 2
    tg, tb_band, wb, tb = unpack_cell_key(ck[idx[hit, 0]])
    assert (tg == g).all() and (tb_band == 0).all() and (wb == w // MCFG.pw).all()
    tau0 = tb * MCFG.n_tau[0] - MCFG.shift[0]
    lo = tick_of_tau(tau0 - 0.5, g, np.zeros_like(g), MCFG)
    hi = tick_of_tau(tau0 + MCFG.n_tau[0] - 0.5, g, np.zeros_like(g), MCFG)
    assert (lo <= t + 1e-3).all() and (t < hi + 1e-3).all() and np.allclose(hi - lo, MCFG.tt)
    # the bands' spans differ near a token's edge: there D3 / D2 name the next token
    pc = pixel_cells(g, w, t, bl, MCFG)
    assert ((pc[:, 2:] != pc[:, :1]).any(1)).mean() > 0.1


def test_the_neighbourhood_tiles_by_the_merged_geometry(sample_1x4):
    """``pt`` is None for merged tokens; the neighbours are the (wire, tick) blocks around the
    covering one, tiled as the tokenizer tiles (``tb * n_tau - shift``)."""
    ck, bl, grid, keys = _cells(sample_1x4)
    idx, _ = J.cell_inputs(keys, ck, bl, MCFG, grid, one=True)
    nbr = J.cell_neighbors(keys, ck, bl, MCFG, grid, one=True)
    assert nbr.shape == (len(keys), 1, 9) and np.array_equal(nbr[:, :, 4], idx)
    g, fw, ft = C.unkey(keys)
    pc = pixel_cells(g, fw * grid.fw, ft * grid.ft + grid.ft // 2, bl, MCFG)[:, :1]
    n_off = 0
    for j, (dw, dt) in enumerate([(a, c) for a in (-1, 0, 1) for c in (-1, 0, 1)]):
        hit = nbr[:, :, j] >= 0
        _, _, wb, tb = unpack_cell_key(ck[nbr[:, :, j][hit]])
        _, _, wb0, tb0 = unpack_cell_key(pc[hit])
        assert np.array_equal(wb, wb0 + dw) and np.array_equal(tb, tb0 + dt)
        n_off += int(hit.sum()) * (j != 4)
    assert n_off > 0
    # the key of block (wb, tb) is the one the tokenizer gives that block's first coefficient
    for b in range(MCFG.n_bands):
        tb = np.arange(1, 40)
        k = cell_key(np.zeros_like(tb), np.full_like(tb, b), np.zeros_like(tb), tb * MCFG.n_tau[b] - MCFG.shift[b], MCFG)
        assert (unpack_cell_key(k)[3] == tb).all()
    # grouped by band 0's patch: a group's neighbourhood is each of its cells'
    rep, group = J.cell_groups(keys, bl, MCFG, grid, one=True)
    np.testing.assert_array_equal(J.cell_neighbors(keys[rep], ck, bl, MCFG, grid, one=True)[group], nbr)


def test_torch_join_agrees_with_numpy_on_merged_tokens(sample_1x4):
    ck, bl, grid, keys = _cells(sample_1x4)
    tk, tck = torch.from_numpy(keys), torch.from_numpy(ck)
    for f in (lambda k, c: J.cell_inputs(k, c, bl, MCFG, grid, one=True)[0],
              lambda k, c: J.cell_neighbors(k, c, bl, MCFG, grid, one=True)):
        np.testing.assert_array_equal(f(tk, tck).numpy(), f(keys, ck))


# ------------------------------------------------------------------------------------ the labels
def test_blocks_on_merged_tokens_are_the_natural_covered_cells(sample_1x4):
    s = sample_1x4
    ck, bl, grid, full = _cells(s)
    t = _blocks(s, seed=0, n_blocks=10**9)["coeff"]
    np.testing.assert_array_equal(t["q_key"], full)
    truth = dict(zip(s["cells"]["key"].tolist(), s["cells"]["q"].tolist()))
    q = np.array([truth.get(k, 0.0) for k in full.tolist()])
    np.testing.assert_allclose(t["q_y"], np.log1p(q / C.Q0).astype(np.float32))
    a = _blocks(s, seed=0, n_blocks=5)["coeff"]["q_key"]
    assert 0 < len(a) < len(full) and np.isin(a, full).all()
    nw, nt = grid.cells(16, 128)
    bid = lambda k: np.stack([x // n for x, n in zip(C.unkey(k), (1, nw, nt))], 1)      # noqa: E731
    in_drawn = (bid(full)[:, None] == np.unique(bid(a), axis=0)[None]).all(2).any(1)
    np.testing.assert_array_equal(full[in_drawn], a)                                # whole blocks


# ------------------------------------------------------------------------------------ the model
def test_the_head_reads_one_column_and_trains(mrun, sample_1x4):
    d, fm = mrun
    torch.manual_seed(0)
    m = build_denoise(d, compile_blocks=False, checkpoint_decoder=True).train()
    assert m.tokenizer == MCFG and m.head.n_bands == 1 and m.head.pos.shape[0] == 9 + 1
    assert m.head.q0[0].in_features == 13 + 2 * MCFG.n_slot
    assert _same(m.fm, fm)
    B = _batch(_blocks(sample_1x4, seed=0, n_blocks=6))
    idx, aux, nbr, group = m.join(B)
    assert idx.shape == (len(B["q_key"]), 1) and aux.shape[1] == 13 and nbr.shape[1:] == (1, 9)
    out = m(B)
    assert all(torch.isfinite(v) for v in out.values())
    out["loss"].backward()
    assert m.head.q0[0].weight.grad.abs().sum() > 0 and m.fm.enc[0].qkv.weight.grad.abs().sum() > 0
    keys, ck = B["q_key"].numpy(), B["cell_key"].numpy()
    bl, grid = B["q_bl"].numpy(), C.Grid(*B["q_grid"].tolist())
    per_cell = (J.cell_inputs(keys, ck, bl, MCFG, grid, one=True)
                + (J.cell_neighbors(keys, ck, bl, MCFG, grid, one=True),))
    with torch.no_grad():
        y, lg = m.outputs(B, *(torch.from_numpy(a) for a in per_cell))[:2]
        yg, lgg = m.outputs(B, *m.join(B))[:2]
    torch.testing.assert_close(y, yg, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(lg, lgg, atol=1e-4, rtol=1e-4)


def test_a_merged_denoiser_reads_back_and_predicts_every_covered_cell(mrun, sample_1x4, tmp_path):
    from helix.eval.denoise import UNCOVERED_LOGIT, covered_cells, load_denoiser
    from helix.eval.events import events
    d, _ = mrun
    os.makedirs(tmp_path / "model" / "last")
    cfg = {"model": {"type": "Coeff-Denoise", "fm": d, "pretrained": True, "compile_blocks": True},
           "data": {"train": {"type": "CoeffTPCDataset", "data_root": "/nowhere", "split": ["run_x"],
                              "transform": [{"type": "CoeffTokenize", "part": "coeff", "cfg": "model"},
                                            {"type": "DenoiseBlocks", "part": "coeff"},
                                            {"type": "CoeffCollect", "part": "coeff"}]}}}
    json.dump(cfg, open(tmp_path / "resolved_config.json", "w"))
    torch.manual_seed(5)
    m = build_denoise(d, compile_blocks=False)
    torch.save({"state_dict": m.state_dict()}, tmp_path / "model" / "last" / "weights.pth")
    predict, tok = load_denoiser(str(tmp_path), "cpu")
    assert tok == MCFG and predict.run.model.head.n_bands == 1 and _same(predict.run.model, m)
    ev = next(events(_DS([sample_1x4]), MCFG, torch.device("cpu")))
    keys = np.concatenate([covered_cells(ev, MCFG), sample_1x4["cells"]["key"]])
    y, lg, qm, sd = predict(ev, keys)
    cov = (J.covering_tokens(keys, ev.cell_key, ev.band_lengths, MCFG, ev.grid) >= 0).any(1)
    assert (lg[cov] != UNCOVERED_LOGIT).all() and (lg[~cov] == UNCOVERED_LOGIT).all() and np.isfinite(qm).all()
    # covered in some band but not band 0's: predicted from the neighbourhood (and trained on: DenoiseBlocks)
    one = J.covering_tokens(keys, ev.cell_key, ev.band_lengths, MCFG, ev.grid, one=True)[:, 0] >= 0
    assert (cov & ~one).any()
    k = keys[cov]
    idx, aux = J.cell_inputs(k, ev.cell_key, ev.band_lengths, MCFG, ev.grid, one=True)
    nbr = J.cell_neighbors(k, ev.cell_key, ev.band_lengths, MCFG, ev.grid, one=True)
    with torch.no_grad():
        ref = m.eval().outputs(ev.batch, *(torch.as_tensor(a) for a in (idx, aux, nbr)))[1].numpy()
    np.testing.assert_allclose(lg[cov], ref, rtol=1e-4, atol=1e-4)


# ------------------------------------------------------------------------------------ the config
def test_the_f3_config_is_the_recipe_on_the_merged_fm_and_the_f3_data():
    """configs/pimm/denoise_f3.py: denoise.py's recipe, its FM the merged-token format-3 cooldown,
    its data the format-3 corpus with the 1 x 4 truth, the decoder checkpointed."""
    import importlib.util
    if importlib.util.find_spec("pimm") is None:
        pytest.skip("pimm not importable in this env")
    from pimm.utils.config import Config
    from helix.paths import SiteError
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        cfg = Config.fromfile(os.path.join(root, "configs", "pimm", "denoise_f3.py"))
        base = Config.fromfile(os.path.join(root, "configs", "pimm", "denoise.py"))
    except (SiteError, FileNotFoundError) as exc:
        pytest.skip(f"config needs a root this site does not configure: {exc}")
    m, dd = cfg.model, cfg.data["train"]
    assert m["fm"].endswith("/fm_f3_merged_loc_cooldown") and m["checkpoint_decoder"] is True
    assert dd["data_root"].endswith("/data_1x4_f3") and list(dd["split"]) == ["j000000"]
    assert cfg.save_path.endswith("/denoise_f3")
    for k in ("type", "pretrained", "freeze_encoder", "lr_head", "lin_amp_scale", "support_min_q"):
        assert m[k] == base.model[k], k
    assert m["support_min_q"] == 25.0
    assert dd["transform"] == base.data["train"]["transform"] and dd["holdout"] == base.data["train"]["holdout"]
    assert (cfg.epoch, cfg.optimizer, cfg.scheduler, cfg.hooks) == (base.epoch, base.optimizer, base.scheduler, base.hooks)
