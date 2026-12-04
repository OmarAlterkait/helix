"""pimm config: a cooldown BRANCH of ``fm_f3_merged_ms`` (arm B) for the compute curve -- the same
cooldown as ``fm_f3_merged_ms_cooldown.py`` (WSDCooldownLR, 1-sqrt, no warmup), but warm-started from
the stable run's kept checkpoint ``model/iter_29670.pth`` and run for 1 x 47472 training events
(e5: 10% of the stable phase up to that checkpoint, the reference's rule).
Batch 16 (4 nodes), as the reference, so the points are comparable.

    scripts/submit.sh fm_f3_merged_ms_cd_e5 --chain.jobs 1 --resources.nnodes 4
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm_f3_merged_ms_cooldown.py"]

data = dict(train=dict(max_len=47472))
model = dict(init=str(_root("HELIX_EXP") / "fm_f3_merged_ms" / "model" / "iter_29670.pth"))
epoch = 1
save_path = str(_root("HELIX_EXP") / "fm_f3_merged_ms_cd_e5")

del _root
