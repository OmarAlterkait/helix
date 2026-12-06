"""pimm config: 20% 1-sqrt cooldown of fm_f3_u47k from iter_11868.pth (the full-data epoch-2 step count, 4 passes
over 47,472 events): 1 more passes (47,472 events) over the same events from 3.11e-3.

    scripts/submit.sh fm_f3_u47k_cd_e2 --resources.nnodes 4
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm_f3_merged_ms_cooldown.py"]

data = dict(train=dict(max_len=47472))
model = dict(init=str(_root("HELIX_EXP") / "fm_f3_u47k" / "model" / "iter_11868.pth"))
optimizer = dict(lr=3.11e-3)
epoch = 1
save_every_minutes = 20

del _root
