"""pimm config: 20% 1-sqrt cooldown of fm_f3_w1024 from its epoch-8 checkpoint (iter_47472.pth, weights only):
151910 events (2 x 75955), WSDCooldownLR as fm_f3_merged_ms_cooldown. One point of the width sweep's
loss-vs-compute curve.

    scripts/submit.sh fm_f3_w1024_cd_e8 --resources.nnodes 4
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm_f3_merged_ms_cooldown.py"]

data = dict(train=dict(max_len=75955))
model = dict(d=1024, heads=16, init=str(_root("HELIX_EXP") / "fm_f3_w1024" / "model" / "iter_47472.pth"))
epoch = 2
save_every_minutes = 20

del _root
