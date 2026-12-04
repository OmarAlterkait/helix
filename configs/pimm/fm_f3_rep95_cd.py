"""pimm config: the 95k-event point of the repetition test -- arm B's epoch-4 checkpoint (4 passes over
94,944 events = 23,736 steps at 16 GPUs) cooled over 47,472 events (WSDCooldownLR, as the 48k / 24k arms'
decay). Against fm_f3_rep48 / fm_f3_rep24: the same steps and cooldown, half / a quarter of the data.

    scripts/submit.sh fm_f3_rep95_cd --resources.nnodes 4
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm_f3_merged_ms_cooldown.py"]

data = dict(train=dict(max_len=47472))
model = dict(init=str(_root("HELIX_EXP") / "fm_f3_merged_ms" / "model" / "iter_23736.pth"))
epoch = 1
save_every_minutes = 20

del _root
