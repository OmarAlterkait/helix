"""helix.model.blocks: grouped attention (the reference formulation and the carried layout) and
its execution paths (flash varlen, the fused QK-norm + RoPE kernel)."""
import pytest

torch = pytest.importorskip("torch")

from helix.model import build_fm                                   # noqa: E402
from helix.model.blocks import apply_rope_tables, rope_angles, rope_tables  # noqa: E402
from helix.model.loss import losses_cat                            # noqa: E402


# ---- grouped attention -------------------------------------------------------------------

# The model's forward must be the per-block formulation, bit for bit.
#
# ``FMModel`` carries the residual stream in layout order and permutes once per
# block; the plain formulation gathers q, k and v into groups and scatters the
# output back inside every block. That formulation is kept HERE, as the
# reference, because "the same model, faster" is only a claim while something can
# still compute the plain answer:
#
# * the trunk reorders memory, not arithmetic, so ``torch.equal`` is the criterion;
# * the masked-only categorical objective sums the same pairs in a different
#   order, so it is held to a stated relative tolerance.
#
# CPU, fp32: SDPA's backward is nondeterministic on GPU, so this is where equality
# can be asserted at all.

F = torch.nn.functional


SMALL = dict(n_slot=8, n_band=4, n_plane=6, d=64, blocks=4, dec_blocks=2,
             heads=4, n_bins=16, gp=16, gd=32)


def make_batch(n_cells=96, n_slot=8, n_band=4, n_plane=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.rand(*s, generator=g)
    return dict(
        band_id=torch.randint(0, n_band, (n_cells,), generator=g),
        plane_id=torch.randint(0, n_plane, (n_cells,), generator=g),
        t_phys=torch.randn(n_cells, generator=g) * 500,
        wire_pos=r(n_cells) * 1900,
        wirefeat=r(n_cells, 1),
        inp=torch.randn(n_cells, n_slot, generator=g),
        occ=(r(n_cells, n_slot) < 0.3).float(),
        valid=(r(n_cells, n_slot) < 0.9),
        tgt=torch.randn(n_cells, n_slot, generator=g),
        n_cells=n_cells,
    )


def _model(**kw):
    m = build_fm({**SMALL, **kw})
    edges = torch.linspace(-6, 6, SMALL["n_bins"] + 1).repeat(SMALL["n_band"], 1)
    m.set_bins(edges)
    return m.eval()


def _mask(n, every=4):
    m = torch.zeros(n, dtype=torch.bool); m[::every] = True
    return m


# ------------------------------------------------ the reference formulation

def _rope_ref(x, ang_t, ang_w):
    """RoPE written independently: strided halves, per-call cos/sin."""
    h2 = x.shape[-1] // 2

    def rot(v, ang):
        c = torch.cos(ang)[:, None, :].repeat_interleave(2, -1)
        s = torch.sin(ang)[:, None, :].repeat_interleave(2, -1)
        v2 = torch.stack([-v[..., 1::2], v[..., 0::2]], -1).reshape_as(v)
        return v * c + v2 * s
    xt = rot(x[..., :h2], ang_t)
    xw = rot(x[..., h2:], ang_w) if ang_w is not None else x[..., h2:]
    return torch.cat([xt, xw], -1)


def _attn_groups(q, k, v, qgroups, kgroups):
    """SDPA within each (query rows, key rows) group pair, in natural order."""
    out = torch.empty_like(q)
    for iq, ik in zip(qgroups, kgroups):
        out[iq] = F.scaled_dot_product_attention(
            q[iq].transpose(0, 1), k[ik].transpose(0, 1), v[ik].transpose(0, 1)).transpose(0, 1)
    return out


def _chunks(order, g):
    """Consecutive g-token groups along ``order``, the last one shorter."""
    return [order[i:i + g] for i in range(0, order.numel(), g)]


def _even(order, nb):
    T = order.numel()
    return [order[(i * T) // nb:((i + 1) * T) // nb] for i in range(nb)]


def _time_groups(qt, kt, oq, okv, nb):
    """The decoder's (query, key) groups, written per group: the keys' time order cut into nb
    equal counts; group j holds the queries from its first key's time up to (not including)
    the next group's, the first and last groups open-ended. Queries in time order."""
    kg = _even(okv, nb)
    lo = [float(kt[g].min()) for g in kg]
    qs = qt[oq]
    qg = [oq[((qs >= lo[j]) if j else torch.ones_like(qs, dtype=torch.bool))
             & ((qs < lo[j + 1]) if j + 1 < nb else torch.ones_like(qs, dtype=torch.bool))]
          for j in range(nb)]
    return qg, kg


def _qkn(blk, q, k):
    """QK-norm where the reference applies it: per head, before RoPE. The norm
    modules themselves are the block's -- what is under test is the placement."""
    if blk.qn is None:
        return q, k
    return blk.qn(q), blk.kn(k)


def _self_ref(blk, x, at, aw, order, g):
    T, d = x.shape
    q, k, v = blk.qkv(blk.n1(x)).chunk(3, -1)
    q, k = _qkn(blk, q.view(T, blk.h, blk.hd), k.view(T, blk.h, blk.hd))
    q, k = _rope_ref(q, at, aw), _rope_ref(k, at, aw)
    grp = _chunks(order, g)
    o = _attn_groups(q, k, v.view(T, blk.h, blk.hd), grp, grp)
    x = x + blk.proj(o.reshape(T, d))
    return x + blk.mlp(blk.n2(x))


def _cross_ref(blk, q, kv, qat, qaw, kat, kaw, qt, kt, oq, okv, g):
    Tq, Tk = q.shape[0], kv.shape[0]
    k, v = blk.kv(blk.nk(kv)).chunk(2, -1)
    qh, kh = _qkn(blk, blk.q(blk.nq(q)).view(Tq, blk.h, blk.hd), k.view(Tk, blk.h, blk.hd))
    qh, kh = _rope_ref(qh, qat, qaw), _rope_ref(kh, kat, kaw)
    nb = max(1, min((max(Tq, Tk) + g - 1) // g, Tk))
    o = _attn_groups(qh, kh, v.view(Tk, blk.h, blk.hd), *_time_groups(qt, kt, oq, okv, nb))
    q = q + blk.proj(o.reshape(Tq, blk.h * blk.hd))
    return q + blk.mlp(blk.n2(q))


def _sched(m, plane, t, wire):
    lay = m._layouts(plane, t, wire)
    return [lay[i % len(lay)] for i in range(len(m.enc))]


def _angles_ref(m, B, sel):
    hd = m.d // m.heads
    at = rope_angles(B["t_phys"][sel], hd, *m.lam_t)
    aw = rope_angles(B["wire_pos"][sel], hd, *m.lam_w) if m.wire_rope else None
    return at, aw


def _encode_ref(m, B, sel, layers=()):
    at, aw = _angles_ref(m, B, sel)
    x = m._emb(B, None if isinstance(sel, slice) else sel)
    out = {}
    for i, (blk, (o, g, uw)) in enumerate(
            zip(m.enc, _sched(m, B["plane_id"][sel], B["t_phys"][sel], B["wire_pos"][sel])), 1):
        x = _self_ref(blk, x, at, aw if uw else None, o, g)
        if i in layers:
            out[i] = x
    return x, out


def _forward_feat_ref(m, B, tok_mask):
    vis = ~tok_mask
    vis_idx, mask_idx = vis.nonzero(as_tuple=True)[0], tok_mask.nonzero(as_tuple=True)[0]
    at, aw = _angles_ref(m, B, slice(None))
    sel = lambda a, i: None if a is None else a[i]
    xv, _ = _encode_ref(m, B, vis_idx)
    g_, b_ = m.film(B["band_id"][tok_mask], B["plane_id"][tok_mask], B["wirefeat"][tok_mask])
    qm = g_ * m.mask_tok.expand(mask_idx.numel(), m.d) + b_
    qm = qm + m.band_emb(B["band_id"][tok_mask]) + m.plane_emb(B["plane_id"][tok_mask])
    qt, kt = B["t_phys"][tok_mask], B["t_phys"][vis]
    oq, okv = torch.argsort(qt.double()), torch.argsort(kt.double())
    for blk in m.dec:
        qm = _cross_ref(blk, qm, xv, at[tok_mask], sel(aw, tok_mask), at[vis], sel(aw, vis),
                        qt, kt, oq, okv, m.gd)
    x = torch.zeros(B["inp"].shape[0], m.d, dtype=xv.dtype)
    return m.dec_norm(x.index_copy(0, vis_idx, xv).index_copy(0, mask_idx, qm))


# ------------------------------------------------------------------ RoPE

@pytest.mark.parametrize("wire", [True, False])
def test_rope_tables_are_the_strided_formula_exactly(wire):
    g = torch.Generator().manual_seed(1)
    x = torch.randn(50, 4, 16, generator=g)
    at = rope_angles(torch.randn(50, generator=g) * 500, 16)
    aw = rope_angles(torch.rand(50, generator=g) * 1900, 16) if wire else None
    assert torch.equal(apply_rope_tables(x, *rope_tables(at, aw)), _rope_ref(x, at, aw))


# ----------------------------------------------------------------- trunk

CASES = {
    "default": {},
    "rope_split": dict(rope_split=True),
    "no_wire_rope": dict(wire_rope=False),
    "6_blocks_wrap": dict(blocks=6),       # layouts cycle: block 4 follows block 3
    "2_blocks": dict(blocks=2),            # fewer blocks than layouts
    "qk_norm": dict(qk_norm=True),
}


@pytest.mark.parametrize("kw", CASES.values(), ids=CASES.keys())
@pytest.mark.parametrize("n_cells", [96, 100])          # 100: groups of unequal size
def test_forward_feat_is_bit_exact(kw, n_cells):
    B, m = make_batch(n_cells=n_cells), _model(**kw)
    mask = _mask(B["n_cells"])
    with torch.no_grad():
        assert torch.equal(m.forward_feat(B, mask), _forward_feat_ref(m, B, mask))


@pytest.mark.parametrize("kw", CASES.values(), ids=CASES.keys())
@pytest.mark.parametrize("n_cells", [96, 100])
def test_encode_layers_is_bit_exact(kw, n_cells):
    """The probe reads these: every layer, every token, no masking."""
    B, m = make_batch(n_cells=n_cells), _model(**kw)
    layers = set(range(1, len(m.enc) + 1))
    with torch.no_grad():
        got = m.encode_layers(B, layers)
        x, ref = _encode_ref(m, B, slice(None), layers)
        assert set(got) == set(ref) == layers
        for k in layers:
            assert torch.equal(got[k], ref[k]), f"layer {k}"
        assert torch.equal(m.encode(B), x)


@pytest.mark.parametrize("kw", [{}, dict(qk_norm=True)], ids=["default", "qk_norm"])
def test_forward_feat_is_bit_exact_with_a_hidden_view(kw):
    """A hidden view later in time than the visible ones: uneven query groups, some empty."""
    B, m = _hidden_view_batch(), _model(**kw)
    mask = B["plane_id"] % 3 == 2
    with torch.no_grad():
        assert torch.equal(m.forward_feat(B, mask), _forward_feat_ref(m, B, mask))


def test_masked_only_is_the_masked_rows():
    B, m = make_batch(), _model()
    mask = _mask(B["n_cells"])
    with torch.no_grad():
        full = m.forward_feat(B, mask)
        rows_feat, rows = m.forward_feat(B, mask, masked_only=True)
    assert torch.equal(rows, mask.nonzero(as_tuple=True)[0])
    assert torch.equal(rows_feat, full[rows])


# ------------------------------------------------------------ decoder groups

def _hidden_view_batch(n_cells=600):
    """View Y (gid % 3 == 2) later in time and narrower than U and V, as a hidden view's
    tokens are not distributed in time like the views left visible."""
    B = make_batch(n_cells=n_cells)
    y = B["plane_id"] % 3 == 2
    B["t_phys"] = torch.where(y, 0.3 * B["t_phys"] + 400.0, B["t_phys"])
    return B


def _decoder_groups(monkeypatch, m, B, mask):
    """(sorted query times, sorted key times, cuq, cuk) of the decoder's first block."""
    from helix.model import blocks
    seen, cross = [], blocks.cross_block

    def spy(blk, q, kv, qcos, qsin, kcos, ksin, cuq, cuk, *a):
        seen.append((cuq.long(), cuk.long()))
        return cross(blk, q, kv, qcos, qsin, kcos, ksin, cuq, cuk, *a)
    monkeypatch.setattr(blocks, "cross_block", spy)
    with torch.no_grad():
        m.forward_feat(B, mask)
    t = B["t_phys"]
    return torch.sort(t[mask])[0], torch.sort(t[~mask])[0], *seen[0]


def test_every_query_is_in_its_key_groups_time_range_with_a_hidden_view(monkeypatch):
    """Group j covers [its first key, the next group's first key): every query of a hidden
    view inside it. Equal-count query groups -- the old split -- leave queries outside."""
    from helix.model.blocks import _cu_even
    B, m = _hidden_view_batch(), _model()
    mask = B["plane_id"] % 3 == 2
    qt, kt, cuq, cuk = _decoder_groups(monkeypatch, m, B, mask)
    nb = cuk.numel() - 1
    assert nb > 2 and cuq[-1] == qt.numel() and torch.equal(cuk, _cu_even(kt.numel(), nb, "cpu").long())
    lo = kt[cuk[:-1]]
    hi = torch.cat([lo[1:], lo.new_full((1,), float("inf"))])
    lo = torch.cat([lo.new_full((1,), -float("inf")), lo[1:]])

    def outside(cu):
        g = torch.repeat_interleave(torch.arange(nb), cu[1:] - cu[:-1])
        return int(((qt < lo[g]) | (qt >= hi[g])).sum())
    assert outside(cuq) == 0
    assert (cuq[1:] == cuq[:-1]).any()                      # an empty query group, carried
    assert outside(_cu_even(qt.numel(), nb, "cpu").long()) > 0.2 * qt.numel()


def test_random_masking_keeps_near_equal_groups(monkeypatch):
    """Random masking draws queries and keys from one time distribution, so the key-bounded
    groups are the old equal-count split up to sampling noise: the same key groups and
    nearly the same query groups."""
    from helix.model.blocks import _cu_even
    B, m = make_batch(n_cells=4000), _model(gd=512)
    mask = torch.rand(4000, generator=torch.Generator().manual_seed(3)) < 0.75
    qt, kt, cuq, cuk = _decoder_groups(monkeypatch, m, B, mask)
    nb, Tq = cuk.numel() - 1, qt.numel()
    assert nb == (Tq + 511) // 512 and torch.equal(cuk, _cu_even(kt.numel(), nb, "cpu").long())
    g_new = torch.repeat_interleave(torch.arange(nb), cuq[1:] - cuq[:-1])
    old = _cu_even(Tq, nb, "cpu").long()
    g_old = torch.repeat_interleave(torch.arange(nb), old[1:] - old[:-1])
    assert float((g_new != g_old).float().mean()) < 0.1


# ------------------------------------------------------------ objective

def _dense(m, B, mask):
    occ, val = m.raw_heads(B, mask)
    o, v, n = losses_cat(occ, val, B, mask, m.bin_edges)
    return (o + v) / n, o / n, v / n


def test_loss_matches_the_dense_objective_within_summation_order():
    """Same pairs, same sum, different accumulation order: a tolerance, and a
    tight one, because nothing else may differ."""
    B, m = make_batch(), _model()
    mask = _mask(B["n_cells"])
    with torch.no_grad():
        got = m(B, tok_mask=mask)
        ref = dict(zip(("loss", "occ", "val"), _dense(m, B, mask)))
    for k in ref:
        r, g = float(ref[k]), float(got[k])
        assert abs(g - r) <= 1e-5 * max(abs(r), 1.0), f"{k}: {r} vs {g}"


def test_gradients_match_the_dense_objective():
    """The gradient is what training consumes, so it is the thing to check."""
    B, m = make_batch(), _model()
    mask = _mask(B["n_cells"])

    def grads(loss_fn):
        m.zero_grad(set_to_none=True)
        loss_fn().backward()
        return {n: p.grad.detach().clone() for n, p in m.named_parameters()
                if p.grad is not None}

    a = grads(lambda: _dense(m, B, mask)[0])
    b = grads(lambda: m(B, tok_mask=mask)["loss"])
    assert set(a) == set(b)
    worst = max(float((a[k] - b[k]).abs().max() / a[k].abs().max().clamp(min=1e-12))
                for k in a)
    assert worst < 1e-4, f"max relative gradient difference {worst}"


# --------------------------------------------------------------- options

def test_fm_keys_names_every_option_build_fm_consumes():
    """The training entry point validates config keys against this set."""
    from helix.model.fm import fm_keys
    k = fm_keys()
    assert {"compile_blocks", "gp", "gd", "rope_split", "wire_rope", "d", "mask_ratio"} <= k
    assert not ({"self", "args", "kw", "fast_path"} & k)


def test_training_entry_point_refuses_an_unknown_model_key():
    """A key build_fm would ignore must fail the training build, not train the default."""
    pytest.importorskip("pimm")
    from helix.integrations.pimm import build_coeff_fm
    with pytest.raises(TypeError, match="fast_path"):
        build_coeff_fm(**SMALL, fast_path=True)


def test_compile_blocks_selects_the_compiled_blocks():
    """Creating the wrappers compiles nothing; this checks only the selection."""
    from helix.model import blocks as serial
    m = _model(compile_blocks=True)
    s, c = serial._blocks(m)
    assert s is not serial.self_block and c is not serial.cross_block
    m.compile_blocks = False
    assert serial._blocks(m) == (serial.self_block, serial.cross_block)
    # d768+ blocks exceed a DDP bucket; dynamo's DDP graph split then fails to
    # compile under dynamic shapes, so it must be off whenever we compile.
    import torch._dynamo
    assert torch._dynamo.config.optimize_ddp is False


def test_an_eval_rebuild_does_not_compile():
    """compile_blocks is how a run executed; a probe rebuilding it must not
    inherit minutes of compilation."""
    from helix.model.checkpoint import build_model
    assert build_model({"model": {**SMALL, "type": "Coeff-FM", "compile_blocks": True}}).compile_blocks is False


# ------------------------------------------------------------ execution

def test_activation_checkpointing_gives_the_same_gradients():
    B, m = make_batch(), _model()
    mask = _mask(B["n_cells"])

    def grads():
        m.zero_grad(set_to_none=True)
        m.train()(B, tok_mask=mask)["loss"].backward()
        return {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}

    a = grads()
    m.act_ckpt = True
    b = grads()
    m.act_ckpt = False
    assert set(a) == set(b)
    assert all(torch.allclose(a[k], b[k], atol=1e-6, rtol=1e-5) for k in a)


def test_qk_norm_is_off_by_default_and_bounds_the_logits():
    """Off: no norm parameters. On: each head's query and key have unit RMS
    before RoPE, whatever the projection bias -- which is the point, since the
    late qkv biases grew 7 -> 18 in 47k steps."""
    base = _model()
    assert all(blk.qn is None for blk in list(base.enc) + list(base.dec))
    assert not any("qn." in n or "kn." in n for n, _ in base.named_parameters())
    m = _model(qk_norm=True)
    assert all(blk.qn is not None for blk in list(m.enc) + list(m.dec))
    blk = m.enc[0]
    with torch.no_grad():
        blk.qkv.bias.fill_(50.0)
        q = blk.qkv(torch.randn(7, m.d)).chunk(3, -1)[0].view(7, blk.h, blk.hd)
        rms = blk.qn(q).pow(2).mean(-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-3)
    assert "qk_norm" in __import__("helix.model.fm", fromlist=["fm_keys"]).fm_keys()


def test_permute_backward_matches_autograd():
    """The cheap backward (gather by the inverse) is autograd's scatter-add for
    a permutation: the same gradient."""
    from helix.model.blocks import _permute
    g = torch.Generator().manual_seed(0)
    T = 37
    idx = torch.randperm(T, generator=g)
    x1 = torch.randn(T, 8, generator=g, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    w = torch.randn(T, 8, generator=g)
    (x1[idx] * w).sum().backward()
    (_permute(x2, idx) * w).sum().backward()
    assert torch.equal(x1[idx], _permute(x2.detach(), idx))
    assert torch.equal(x1.grad, x2.grad)


# ---- execution paths ---------------------------------------------------------------------

# The attention groups' execution paths.
#
# CPU: the fused-QK switch's checks and its CPU fallback. GPU tests
# (skipped on CPU): flash varlen vs the CPU per-group reference, and the fused
# QK-norm + RoPE kernel vs the unfused path.

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _vl_model(seed=0, **kw):
    torch.manual_seed(seed)
    m = build_fm({**SMALL, **kw})
    m.set_bins(torch.linspace(-6, 6, SMALL["n_bins"] + 1).repeat(SMALL["n_band"], 1))
    return m.eval()


# 288 cells, every third visible: 96 visible (6 x gp=16, 3 x gd=32) and 192
# masked; the decoder makes 6 groups of 16 keys, each with the queries in its time range.
EXACT = dict(n_cells=288)


def _exact_mask(n):
    return torch.arange(n) % 3 != 0


def test_fused_qk_needs_qk_norm_and_hd64():
    m = _vl_model(qk_norm=True)                         # SMALL has head dim 16
    m.fused_qk = True
    B = make_batch(**EXACT)
    with pytest.raises(ValueError, match="fused_qk"):
        m.forward_feat(B, _exact_mask(EXACT["n_cells"]))


@cuda
def test_flash_varlen_matches_the_per_group_reference():
    from helix.model.blocks import _vl_attn
    g = torch.Generator(device="cuda").manual_seed(0)
    q, k, v = (torch.randn(300, 4, 64, device="cuda", generator=g, dtype=torch.bfloat16) for _ in range(3))
    cu = torch.tensor([0, 128, 256, 300], device="cuda", dtype=torch.int32)
    out = _vl_attn(q, k, v, cu, cu, 128, 128)
    ref = _vl_attn(q.float(), k.float(), v.float(), cu, cu, 128, 128)
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)


@cuda
def test_flash_varlen_handles_uneven_and_empty_query_groups():
    """The decoder's query groups: uneven, one empty; forward and backward vs fp32 per group."""
    from helix.model.blocks import _vl_attn
    g = torch.Generator(device="cuda").manual_seed(0)
    mk = lambda T: torch.randn(T, 4, 64, device="cuda", generator=g)
    q, k, v = mk(300), mk(120), mk(120)
    cuq = torch.tensor([0, 10, 10, 260, 300], device="cuda", dtype=torch.int32)
    cuk = torch.tensor([0, 30, 60, 90, 120], device="cuda", dtype=torch.int32)
    up = mk(300)
    res = []
    for dt in (torch.bfloat16, torch.float32):
        xs = [t.to(dt).requires_grad_() for t in (q, k, v)]
        out = _vl_attn(*xs, cuq, cuk, 250, 30)
        (out.float() * up).sum().backward()
        res.append([out.float()] + [x.grad.float() for x in xs])
    for a, b in zip(*res):
        torch.testing.assert_close(a, b, rtol=3e-2, atol=3e-2)


@cuda
def test_fused_qk_matches_the_unfused_path_on_gpu():
    kw = dict(d=256, heads=4, qk_norm=True)                  # head dim 64
    a = _vl_model(**kw).cuda().train()
    b = _vl_model(**kw).cuda().train()
    b.load_state_dict(a.state_dict()); b.fused_qk = True
    B = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in make_batch(n_cells=400).items()}
    m = (torch.arange(400) % 4 != 0).cuda()
    out = []
    for mod in (a, b):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = mod.forward_feat(B, m)
        f.float().square().mean().backward()
        out.append((f.float(), {n: p.grad.float() for n, p in mod.named_parameters() if p.grad is not None}))
    (fa, ga), (fb, gb) = out
    torch.testing.assert_close(fb, fa, rtol=2e-2, atol=2e-2)
    top = max(float(g.norm()) for g in ga.values())
    for n in ga:
        # At init this toy loss leaves some gradients ~1e-3 of the rest (QK-norm
        # weights ~1e-9: their per-row terms cancel), where bf16 noise decides the
        # direction -- even unfused bf16 vs fp32 agree only to cos 0.007 there.
        # Those are covered exactly by test_normrope_kernel_matches_the_reference.
        if ga[n].norm() < 1e-2 * top:
            continue
        cos = torch.nn.functional.cosine_similarity(ga[n].flatten(), gb[n].flatten(), 0)
        assert cos > 0.999, (n, float(cos))


@cuda
@pytest.mark.parametrize("mode,parts", [("qkv", 3), ("kv", 2), ("q", 1)])
def test_normrope_kernel_matches_the_reference(mode, parts):
    """The kernel vs the unfused path on random inputs AND random upstream
    gradients, so the QK-norm weight gradient cannot cancel to nothing."""
    from types import SimpleNamespace
    from helix.model.kernels import normrope
    from helix.model.blocks import _qk_rope
    from helix.model.blocks import rope_tables
    g = torch.Generator(device="cuda").manual_seed(0)
    T, d = 500, 256
    X = torch.randn(T, parts * d, device="cuda", generator=g, dtype=torch.bfloat16).requires_grad_()
    ang = torch.rand(T, 16, device="cuda", generator=g) * 6.28
    cos, sin = rope_tables(ang, ang * 0.5, torch.bfloat16)
    qn = torch.nn.RMSNorm(64, eps=1e-6).cuda(); kn = torch.nn.RMSNorm(64, eps=1e-6).cuda()
    with torch.no_grad():
        qn.weight.uniform_(0.5, 1.5); kn.weight.uniform_(0.5, 1.5)
    blk = SimpleNamespace(qn=qn, kn=kn, h=d // 64, hd=64)
    res = []
    for fused in (False, True):
        for t in (X, qn.weight, kn.weight):
            t.grad = None
        out = _qk_rope(blk, X, cos, sin, mode, fused)
        if not res:
            ups = [torch.randn(o.shape, device="cuda", generator=g, dtype=o.dtype) for o in out]
        torch.autograd.backward([o.float() for o in out], [u.float() for u in ups])
        res.append([o.float() for o in out] + [X.grad.float()] +
                   [w.grad.float() for w in (qn.weight, kn.weight) if w.grad is not None])
    for a, b in zip(*res):
        assert float((a - b).norm() / a.norm()) < 1e-2


def test_fused_qk_model_runs_on_cpu_through_the_reference_path():
    a = _vl_model(qk_norm=True, heads=1)          # hd 64: fused_qk is accepted
    b = _vl_model(qk_norm=True, heads=1)
    b.load_state_dict(a.state_dict()); b.fused_qk = True
    B = make_batch(**EXACT); m = _exact_mask(EXACT["n_cells"])
    with torch.no_grad():
        torch.testing.assert_close(b.forward_feat(B, m), a.forward_feat(B, m))
