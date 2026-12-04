"""pimm config: 20% 1-sqrt cooldown of fm_f3_w1536 from its epoch-2 checkpoint (iter_11868.pth, weights only):
37977 events (1 x 37977), WSDCooldownLR as fm_f3_merged_ms_cooldown. One point of the width sweep's
loss-vs-compute curve.

    scripts/submit.sh fm_f3_w1536_cd_e2 --resources.nnodes 4
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm_f3_merged_ms_cooldown.py"]

data = dict(train=dict(max_len=37977))
model = dict(d=1536, heads=24, act_ckpt=True, init=str(_root("HELIX_EXP") / "fm_f3_w1536" / "model" / "iter_11868.pth"))
epoch = 1
save_every_minutes = 20

del _root
