"""pimm config: 20% 1-sqrt cooldown of fm_f3_u11k from iter_47424.pth (the full-data epoch-8 step count, 64 passes
over 11,868 events): 13 more passes (154,284 events) over the same events from 3.11e-3.

    scripts/submit.sh fm_f3_u11k_cd_e8 --resources.nnodes 4
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm_f3_merged_ms_cooldown.py"]

data = dict(train=dict(max_len=11868))
model = dict(init=str(_root("HELIX_EXP") / "fm_f3_u11k" / "model" / "iter_47424.pth"))
optimizer = dict(lr=3.11e-3)
epoch = 13
save_every_minutes = 20

del _root
