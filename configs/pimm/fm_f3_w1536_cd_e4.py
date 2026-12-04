"""pimm config: 20% 1-sqrt cooldown of fm_f3_w1536 from its epoch-4 checkpoint (iter_23736.pth, weights only):
75955 events (1 x 75955), WSDCooldownLR as fm_f3_merged_ms_cooldown. One point of the width sweep's
loss-vs-compute curve.

    scripts/submit.sh fm_f3_w1536_cd_e4 --resources.nnodes 4
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm_f3_merged_ms_cooldown.py"]

data = dict(train=dict(max_len=75955))
model = dict(d=1536, heads=24, act_ckpt=True, init=str(_root("HELIX_EXP") / "fm_f3_w1536" / "model" / "iter_23736.pth"))
epoch = 1
save_every_minutes = 20

del _root
