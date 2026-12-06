"""pimm config: 20% 1-sqrt cooldown of fm_f3_u11k from iter_11856.pth (the full-data epoch-2 step count, 16 passes
over 11,868 events): 3 more passes (35,604 events) over the same events from 3.11e-3.

    scripts/submit.sh fm_f3_u11k_cd_e2 --resources.nnodes 4
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm_f3_merged_ms_cooldown.py"]

data = dict(train=dict(max_len=11868))
model = dict(init=str(_root("HELIX_EXP") / "fm_f3_u11k" / "model" / "iter_11856.pth"))
optimizer = dict(lr=3.11e-3)
epoch = 3
save_every_minutes = 20

del _root
