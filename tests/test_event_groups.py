"""helix.model.fm ``groups="event"``: attention groups cut from the WHOLE event, so masking only
removes tokens from them.

The references here are written per group from the definition -- each layout's order over every
token, cut into chunks of its size; the decoder's chunks the times at which the drift order's
chunks start -- and never call the model's own grouping. CPU, fp32: the model's trunk reorders
memory, not arithmetic, so equality is exact (as in tests/test_attention.py)."""
import pytest

torch = pytest.importorskip("torch")

from helix.model import build_fm                               # noqa: E402
from helix.model.blocks import rope_angles                     # noqa: E402

F = torch.nn.functional
SMALL = dict(n_slot=8, n_band=4, n_plane=6, d=64, blocks=4, dec_blocks=2, heads=4, n_bins=16,
             gp=16, gd=32)
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def make_batch(n_cells=300, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.rand(*s, generator=g)
    return dict(band_id=torch.randint(0, 4, (n_cells,), generator=g),
                plane_id=torch.randint(0, 6, (n_cells,), generator=g),
                t_phys=torch.randn(n_cells, generator=g) * 500, wire_pos=r(n_cells) * 1900,
                wirefeat=r(n_cells, 1), inp=torch.randn(n_cells, 8, generator=g),
                occ=(r(n_cells, 8) < 0.3).float(), valid=(r(n_cells, 8) < 0.9),
                tgt=torch.randn(n_cells, 8, generator=g), n_cells=n_cells)


def model(groups="event", seed=0, **kw):
    torch.manual_seed(seed)
    m = build_fm({**SMALL, "groups": groups, **kw})
    m.set_bins(torch.linspace(-6, 6, SMALL["n_bins"] + 1).repeat(SMALL["n_band"], 1))
    return m.eval()


def random_mask(n, ratio, seed):
    return torch.rand(n, generator=torch.Generator().manual_seed(seed)) < ratio


MASKS = {"r0.75": lambda n: random_mask(n, 0.75, 1), "r0.05": lambda n: random_mask(n, 0.05, 2),
         "r0.95": lambda n: random_mask(n, 0.95, 3)}


# ---- the references ------------------------------------------------------------------------

def event_chunks(m, B):
    """Per encoder layout: (the event's order cut into chunks, as lists of token indices,
    wire RoPE on) -- the definition, from the full token set."""
    out = []
    for o, g, uw in m._layouts(B["plane_id"], B["t_phys"], B["wire_pos"]):
        out.append(([o[i:i + g] for i in range(0, o.numel(), g)], uw))
    return out


def self_ref(blk, x, at, aw, groups):
    """A self-attention block, SDPA within each group of (local) rows."""
    T, d = x.shape
    q, k, v = blk.qkv(blk.n1(x)).chunk(3, -1)
    q, k, v = (t.reshape(T, blk.h, blk.hd) for t in (q, k, v))
    if blk.qn is not None:
        q, k = blk.qn(q), blk.kn(k)
    from helix.model.blocks import apply_rope_tables, rope_tables
    cos, sin = rope_tables(at, aw, x.dtype)
    q, k = apply_rope_tables(q, cos, sin), apply_rope_tables(k, cos, sin)
    o = torch.empty_like(q)
    for g in groups:
        if g.numel():
            o[g] = F.scaled_dot_product_attention(q[g].transpose(0, 1), k[g].transpose(0, 1),
                                                  v[g].transpose(0, 1)).transpose(0, 1)
    x = x + blk.proj(o.reshape(T, d))
    return x + blk.mlp(blk.n2(x))


def encode_ref(m, B, vis):
    """The encoder over the visible rows ``vis`` (sorted token indices) with each layer's groups
    the event's chunks restricted to them."""
    hd = m.d // m.heads
    at = rope_angles(B["t_phys"][vis], hd, *m.lam_t)
    aw = rope_angles(B["wire_pos"][vis], hd, *m.lam_w) if m.wire_rope else None
    local = torch.full((B["plane_id"].shape[0],), -1, dtype=torch.long)
    local[vis] = torch.arange(vis.numel())
    lays = event_chunks(m, B)
    x = m._emb(B, vis).to(m.embed.weight.dtype)
    for i, blk in enumerate(m.enc):
        chunks, uw = lays[i % len(lays)]
        groups = [local[c][local[c] >= 0] for c in chunks]          # visible members, in order
        x = self_ref(blk, x, at, aw if uw else None, groups)
    return x


def decoder_groups_ref(m, B, vis_t, q_t):
    """(query index lists, key index lists) of the event decoder, from the definition: chunk j
    holds the times from the j-th chunk start of the event's drift order (``gd`` tokens) to the
    next; a chunk with queries and no keys joins the nearest earlier chunk with keys (the first
    keyed chunk if none is earlier)."""
    ta = torch.sort(B["t_phys"].double()).values
    starts = [float(ta[j]) for j in range(0, ta.numel(), m.gd)]
    def chunk_of(t):
        return max(j for j, s in enumerate(starts) if j == 0 or t >= s)
    kc = [chunk_of(float(t)) for t in vis_t]
    qc = [chunk_of(float(t)) for t in q_t]
    keyed = sorted(set(kc))
    target = {j: max([k for k in keyed if k <= j], default=keyed[0]) for j in range(len(starts))}
    ko, qo = torch.argsort(vis_t.double()).tolist(), torch.argsort(q_t.double()).tolist()
    # members in time order (the model's; the softmax sums its keys in that order)
    qg = [torch.tensor([i for i in qo if target[qc[i]] == j], dtype=torch.long) for j in keyed]
    kg = [torch.tensor([i for i in ko if kc[i] == j], dtype=torch.long) for j in keyed]
    return qg, kg


def forward_feat_ref(m, B, mask):
    vis, msk = (~mask).nonzero().squeeze(1), mask.nonzero().squeeze(1)
    xv = encode_ref(m, B, vis)
    hd = m.d // m.heads
    ang = lambda i: (rope_angles(B["t_phys"][i], hd, *m.lam_t),
                     rope_angles(B["wire_pos"][i], hd, *m.lam_w) if m.wire_rope else None)
    (qat, qaw), (kat, kaw) = ang(msk), ang(vis)
    band, plane = B["band_id"][msk], B["plane_id"][msk]
    g, b = m.film(band, plane, B["wirefeat"][msk])
    qm = g * m.mask_tok.expand(msk.numel(), m.d) + b + m.band_emb(band) + m.plane_emb(plane)
    qg, kg = decoder_groups_ref(m, B, B["t_phys"][vis], B["t_phys"][msk])
    from helix.model.blocks import apply_rope_tables, rope_tables
    qcos, qsin = rope_tables(qat, qaw, qm.dtype); kcos, ksin = rope_tables(kat, kaw, xv.dtype)
    for blk in m.dec:
        Tq, Tk = qm.shape[0], xv.shape[0]
        k, v = blk.kv(blk.nk(xv)).chunk(2, -1)
        qh, kh = blk.q(blk.nq(qm)).reshape(Tq, blk.h, blk.hd), k.reshape(Tk, blk.h, blk.hd)
        if blk.qn is not None:
            qh, kh = blk.qn(qh), blk.kn(kh)
        qh, kh, vh = apply_rope_tables(qh, qcos, qsin), apply_rope_tables(kh, kcos, ksin), v.reshape(Tk, blk.h, blk.hd)
        o = torch.empty_like(qh)
        for iq, ik in zip(qg, kg):
            if iq.numel():
                o[iq] = F.scaled_dot_product_attention(qh[iq].transpose(0, 1), kh[ik].transpose(0, 1),
                                                       vh[ik].transpose(0, 1)).transpose(0, 1)
        qm = qm + blk.proj(o.reshape(Tq, blk.h * blk.hd))
        qm = qm + blk.mlp(blk.n2(qm))
    return m.dec_norm(qm), msk


def group_ids(m, B, idx):
    """Per layout, the model's group of each row of ``idx`` (from ``_groups``' order and cu)."""
    out = []
    for o, cu, mx, _ in m._groups(B, idx):
        gid = torch.empty(o.numel(), dtype=torch.long)
        gid[o] = torch.repeat_interleave(torch.arange(cu.numel() - 1), (cu[1:] - cu[:-1]).long())
        out.append(gid)
    return out


# ---- the encoder ---------------------------------------------------------------------------

def test_with_every_token_visible_event_and_visible_groups_are_the_same_computation():
    B = make_batch()
    a, b = model("event"), model("visible")
    assert torch.equal(a.encode(B), b.encode(B))


@pytest.mark.parametrize("which", MASKS)
def test_the_encoder_attends_within_the_events_chunks_restricted_to_the_visible(which):
    m, B = model(), make_batch()
    vis = (~MASKS[which](B["n_cells"])).nonzero().squeeze(1)
    at, aw = m._angles(B)
    x, _ = m._encode(B, vis, at[vis], None if aw is None else aw[vis])
    assert torch.equal(x, encode_ref(m, B, vis))


def test_a_masked_view_leaves_the_other_views_their_full_visibility_groups():
    """Whole-plane masking: the visible planes' tokens are grouped exactly as with every token
    visible, by the definition."""
    m, B = model(), make_batch(600)
    hidden = torch.isin(B["plane_id"], torch.tensor([2, 4]))
    vis = (~hidden).nonzero().squeeze(1)
    at, aw = m._angles(B)
    x, _ = m._encode(B, vis, at[vis], None if aw is None else aw[vis])
    assert torch.equal(x, encode_ref(m, B, vis))


def test_which_visible_tokens_share_a_group_does_not_depend_on_the_mask():
    """Two different masks: for tokens visible under both, the same-group relation in every
    layout is the one every token visible gives. Visible-count groups fail this."""
    B = make_batch(600)
    for groups, same in (("event", True), ("visible", False)):
        m = model(groups)
        full = group_ids(m, B, torch.arange(B["n_cells"]))
        a, b = (~random_mask(600, 0.75, 11)), (~random_mask(600, 0.5, 12))
        both = (a & b).nonzero().squeeze(1)
        ok = True
        for vis in (a.nonzero().squeeze(1), b.nonzero().squeeze(1)):
            ids = group_ids(m, B, vis)
            pos = torch.full((600,), -1, dtype=torch.long); pos[vis] = torch.arange(vis.numel())
            for gl, gf in zip(ids, full):
                g_m, g_f = gl[pos[both]], gf[both]
                ok &= bool(torch.equal(g_m[:, None] == g_m[None], g_f[:, None] == g_f[None]))
        assert ok is same, groups


def test_no_group_holds_more_than_its_size_and_the_bound_covers_it():
    m, B = model(), make_batch(900)
    for ratio in (0.0, 0.5, 0.75, 0.95):
        vis = (~random_mask(900, ratio, 5)).nonzero().squeeze(1)
        for (o, cu, mx, _), g in zip(m._groups(B, vis), (m.gp, m.gd, m.gp, m.gd)):
            L = cu[1:] - cu[:-1]
            assert int(L.max()) <= min(mx, g) and int(L.sum()) == vis.numel()
            assert torch.equal(torch.sort(o).values, torch.arange(vis.numel()))


# ---- the decoder ---------------------------------------------------------------------------

@pytest.mark.parametrize("which", MASKS)
def test_masked_only_features_are_the_reference(which):
    m, B = model(), make_batch()
    mask = MASKS[which](B["n_cells"])
    f, rows = m.forward_feat(B, mask, masked_only=True)
    fr, rr = forward_feat_ref(m, B, mask)
    assert torch.equal(rows, rr) and torch.equal(f, fr)


def test_a_chunk_with_queries_and_no_keys_joins_the_previous_keyed_chunk():
    m, B = model(), make_batch(300)
    ta = torch.sort(B["t_phys"]).values
    lo, hi = ta[m.gd], ta[2 * m.gd]                     # the event's second drift chunk
    mask = random_mask(300, 0.5, 4) | ((B["t_phys"] >= lo) & (B["t_phys"] < hi))
    f, rows = m.forward_feat(B, mask, masked_only=True)
    fr, rr = forward_feat_ref(m, B, mask)
    assert torch.isfinite(f).all() and torch.equal(f, fr)


def test_a_query_sees_only_its_chunks_keys():
    """Changing the encoder output of keys in other chunks leaves a chunk's queries unchanged."""
    m, B = model(), make_batch(400)
    mask = random_mask(400, 0.75, 6)
    vis, msk = (~mask).nonzero().squeeze(1), mask.nonzero().squeeze(1)
    at, aw = m._angles(B)
    q = torch.randn(msk.numel(), m.d); xv = torch.randn(vis.numel(), m.d)
    pos = lambda i: (B["t_phys"][i], at[i], None if aw is None else aw[i])
    out = lambda xv: m._decode(q, xv, pos(msk), pos(vis), msk.numel(), t_all=B["t_phys"])
    ta = torch.sort(B["t_phys"]).values
    first = B["t_phys"] < ta[m.gd]                       # the event's first drift chunk
    x2 = xv.clone(); x2[~first[vis]] += 1.0
    assert torch.equal(out(xv)[first[msk]], out(x2)[first[msk]])
    x3 = xv.clone(); x3[first[vis]] += 1.0
    assert not torch.equal(out(xv)[first[msk]], out(x3)[first[msk]])


def test_the_objective_trains_through_event_groups():
    m, B = model(), make_batch()
    m.train()
    feat, rows = m.forward_feat(B, random_mask(B["n_cells"], 0.75, 9), masked_only=True)
    from helix.model.loss import cat_head_sparse
    o, v, n = cat_head_sparse(m, feat, B, rows)
    ((o + v) / n).backward()
    grads = [p.grad for p in m.enc.parameters()]
    assert all(g is not None and torch.isfinite(g).all() and float(g.abs().sum()) > 0 for g in grads)


# ---- what a run records ----------------------------------------------------------------------

def test_a_run_that_records_no_groups_reads_back_as_visible():
    from helix.model.checkpoint import model_config
    arch = model_config({"model": {"type": "Coeff-FM", **SMALL}})
    assert "groups" not in arch and build_fm(arch).groups == "visible"


def test_an_unknown_grouping_is_refused():
    with pytest.raises(ValueError, match="groups"):
        build_fm({**SMALL, "groups": "physical"})


def test_the_pretraining_config_groups_by_event_and_queries_no_empties():
    pimm = pytest.importorskip("pimm")                   # noqa: F841
    import os
    from pimm.utils.config import Config
    from helix.paths import SiteError
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        cfg = Config.fromfile(os.path.join(root, "configs", "pimm", "fm.py"))
    except (SiteError, FileNotFoundError) as exc:
        pytest.skip(f"config needs a root this site does not configure: {exc}")
    assert (cfg.model["groups"], cfg.model["gp"], cfg.model["gd"]) == ("event", 4096, 8192)
    tok = [t for t in cfg.data["train"]["transform"] if t["type"] == "CoeffTokenize"]
    assert tok and not tok[0].get("n_empty")


# ---- the kernel ----------------------------------------------------------------------------

@cuda
def test_flash_varlen_takes_zero_length_groups():
    """Event chunks with no visible token are zero-length segments, kept to avoid a host sync."""
    from helix.model.blocks import _vl_attn
    g = torch.Generator(device="cuda").manual_seed(0)
    x = [torch.randn(200, 4, 64, device="cuda", generator=g) for _ in range(3)]
    cu = torch.tensor([0, 0, 64, 64, 64, 150, 200, 200], device="cuda", dtype=torch.int32)
    out = _vl_attn(*(t.bfloat16() for t in x), cu, cu, 128, 128)
    ref = _vl_attn(*x, cu, cu, 128, 128)
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)


@cuda
def test_event_groups_on_the_gpu_match_the_cpu():
    m, B = model(qk_norm=True), make_batch(600)
    mask = random_mask(600, 0.75, 8)
    ref, _ = m.forward_feat(B, mask, masked_only=True)
    mc = m.cuda(); Bc = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in B.items()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        f, _ = mc.forward_feat(Bc, mask.cuda(), masked_only=True)
    torch.testing.assert_close(f.float().cpu(), ref, rtol=5e-2, atol=5e-2)
