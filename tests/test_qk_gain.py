"""``qk_gain``: how the optimizer treats the QK-norm gains (helix.model.fm, _TRAIN_OPTS).

"train" is every run before the option existed and must stay exactly that; "mup" moves the gains
into their own group at base_lr / m; "fixed" leaves them out of training at their init. The
checkpoint layout is the same in all three.
"""
import pytest

torch = pytest.importorskip("torch")

from helix.model import build_fm                                  # noqa: E402
from helix.model.fm import QK_GAIN_MODES                           # noqa: E402
from test_model import SMALL, make_batch, binned                  # noqa: E402

QK = dict(SMALL, d=128, heads=4, qk_norm=True, mup=True, d_base=32)     # m = 4


def gains(model):
    return [p for n, p in model.named_parameters() if n.endswith((".qn.weight", ".kn.weight"))]


def group_of(groups, p):
    hit = [g for g in groups if any(q is p for q in g["params"])]
    assert len(hit) <= 1
    return hit[0] if hit else None


def test_default_is_train_and_the_groups_are_as_before():
    """The default keeps every gain in the no-decay group at the base LR, as every earlier run."""
    m = build_fm(QK)
    assert m.qk_gain == "train"
    groups = m.param_groups(1e-3, weight_decay=0.05)
    assert len(groups) == 3                                          # nodecay, decay, hidden
    for p in gains(m):
        g = group_of(groups, p)
        assert g["lr"] == 1e-3 and g["weight_decay"] == 0.0
        assert p.requires_grad


def test_mup_puts_the_gains_at_base_lr_over_m_without_decay():
    m = build_fm(dict(QK, qk_gain="mup"))
    groups = m.param_groups(1e-3, weight_decay=0.05)
    gs = gains(m)
    assert gs
    for p in gs:
        g = group_of(groups, p)
        assert g["lr"] == pytest.approx(1e-3 / m.m) and g["weight_decay"] == 0.0
        assert all(any(q is p for p in gs) for q in g["params"]), "the gain group holds only gains"
    # every other parameter where "train" puts it
    base = build_fm(QK)
    ref = base.param_groups(1e-3, weight_decay=0.05)
    for (n, p), (_, q) in zip(m.named_parameters(), base.named_parameters()):
        if n.endswith((".qn.weight", ".kn.weight")):
            continue
        a, b = group_of(groups, p), group_of(ref, q)
        assert (a["lr"], a.get("weight_decay")) == (b["lr"], b.get("weight_decay")), n


@pytest.mark.parametrize("mode", QK_GAIN_MODES)
def test_every_trainable_parameter_lands_in_exactly_one_group(mode):
    m = build_fm(dict(QK, qk_gain=mode))
    seen = [id(p) for g in m.param_groups(1e-3, weight_decay=0.05) for p in g["params"]]
    assert len(seen) == len(set(seen))
    assert set(seen) == {id(p) for p in m.parameters() if p.requires_grad}


def test_fixed_gains_take_no_gradient_and_stay_at_one_through_a_step():
    torch.manual_seed(0)
    m = binned(build_fm(dict(QK, qk_gain="fixed")))
    gs = gains(m)
    assert gs and not any(p.requires_grad for p in gs)
    opt = torch.optim.AdamW(m.param_groups(1e-2, weight_decay=0.05), lr=1e-2)
    out = m(make_batch(n_slot=QK["n_slot"]))
    out["loss"].backward()
    opt.step()
    for p in gs:
        assert p.grad is None and torch.equal(p, torch.ones_like(p))
    assert any(not torch.equal(p, q) for p, q in zip(m.enc[0].qkv.parameters(),
                                                     build_fm(QK).enc[0].qkv.parameters()))


@pytest.mark.parametrize("mode", QK_GAIN_MODES)
def test_the_mode_changes_no_parameter_and_no_output_at_init(mode):
    """An optimizer policy, not an architecture: the same seed draws the same weights, the same
    state-dict keys, and (gains at 1 in every mode) the same forward."""
    torch.manual_seed(0)
    a = binned(build_fm(QK))
    torch.manual_seed(0)
    b = binned(build_fm(dict(QK, qk_gain=mode)))
    assert list(a.state_dict()) == list(b.state_dict())
    for (n, p), q in zip(a.named_parameters(), b.parameters()):
        assert torch.equal(p, q), n
    B = make_batch(n_slot=QK["n_slot"])
    mask = torch.zeros(B["n_cells"], dtype=torch.bool); mask[::3] = True
    with torch.no_grad():
        assert torch.equal(a(B, tok_mask=mask)["loss"], b(B, tok_mask=mask)["loss"])
    b.load_state_dict(a.state_dict(), strict=True)                  # a "train" checkpoint loads


def test_an_unknown_mode_is_refused():
    with pytest.raises(ValueError, match="qk_gain"):
        build_fm(dict(QK, qk_gain="frozen"))
    m = build_fm(QK)
    m.qk_gain = "nope"
    with pytest.raises(ValueError, match="qk_gain"):
        m.param_groups(1e-3, weight_decay=0.05)
