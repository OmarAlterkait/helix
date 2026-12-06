"""pimm config: 20% 1-sqrt cooldown of fm_f3_u23k from iter_47456.pth (the full-data epoch-8 step count, 32 passes
over 23,736 events): 6 more passes (142,416 events) over the same events from 3.11e-3.

    scripts/submit.sh fm_f3_u23k_cd_e8 --resources.nnodes 4
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm_f3_merged_ms_cooldown.py"]

data = dict(train=dict(max_len=23736))
model = dict(init=str(_root("HELIX_EXP") / "fm_f3_u23k" / "model" / "iter_47456.pth"))
optimizer = dict(lr=3.11e-3)
epoch = 6
save_every_minutes = 20

del _root
