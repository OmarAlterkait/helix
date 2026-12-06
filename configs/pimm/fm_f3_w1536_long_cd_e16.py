"""pimm config: 20% 1-sqrt cooldown of fm_f3_w1536_long from its epoch-16 checkpoint (iter_94944.pth, weights only):
303820 events (4 x 75955) from its peak LR 3.11e-3. One point of the data axis at d=1536.

    scripts/submit.sh fm_f3_w1536_long_cd_e16 --resources.nnodes 4
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm_f3_merged_ms_cooldown.py"]

data = dict(train=dict(max_len=75955))
model = dict(d=1536, heads=24, act_ckpt=True, init=str(_root("HELIX_EXP") / "fm_f3_w1536_long" / "model" / "iter_94944.pth"))
optimizer = dict(lr=3.11e-3)
epoch = 4
save_every_minutes = 20

del _root
