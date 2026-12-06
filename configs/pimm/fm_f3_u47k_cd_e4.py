"""pimm config: 20% 1-sqrt cooldown of fm_f3_u47k from iter_23736.pth (the full-data epoch-4 step count, 8 passes
over 47,472 events): 2 more passes (94,944 events) over the same events from 3.11e-3.

    scripts/submit.sh fm_f3_u47k_cd_e4 --resources.nnodes 4
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm_f3_merged_ms_cooldown.py"]

data = dict(train=dict(max_len=47472))
model = dict(init=str(_root("HELIX_EXP") / "fm_f3_u47k" / "model" / "iter_23736.pth"))
optimizer = dict(lr=3.11e-3)
epoch = 2
save_every_minutes = 20

del _root
