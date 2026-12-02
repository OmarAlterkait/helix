"""pimm config: format-3 pretraining, arm B (multi-scale blocks), band tokens -- ``fm_f3_loc.py``
with blocks of 1x to 8x a location per step (``block_scales=3``); everything else, the per-step
mask ratio U[0.5, 0.95] and whole views on 10% of steps included, is arm A's. Its cooldown is
``fm_f3_ms_cooldown.py``.

    scripts/submit.sh fm_f3_ms --resources.nnodes 4
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm_f3_loc.py"]

model = dict(block_scales=3)
save_path = str(_root("HELIX_EXP") / "fm_f3_ms")

del _root
