"""pimm config: 20% 1-sqrt cooldown of fm_f3_u47k from iter_47472.pth (the full-data epoch-8 step count, 16 passes
over 47,472 events): 3 more passes (142,416 events) over the same events from 3.11e-3.

    scripts/submit.sh fm_f3_u47k_cd_e8 --resources.nnodes 4
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm_f3_merged_ms_cooldown.py"]

data = dict(train=dict(max_len=47472))
model = dict(init=str(_root("HELIX_EXP") / "fm_f3_u47k" / "model" / "iter_47472.pth"))
optimizer = dict(lr=3.11e-3)
epoch = 3
save_every_minutes = 20

del _root
