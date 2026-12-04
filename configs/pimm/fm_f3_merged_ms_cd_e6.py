"""pimm config: a cooldown BRANCH of ``fm_f3_merged_ms`` (arm B) for the compute curve -- the same
cooldown as ``fm_f3_merged_ms_cooldown.py`` (WSDCooldownLR, 1-sqrt, no warmup), but warm-started from
the stable run's kept checkpoint ``model/iter_35604.pth`` and run for 1 x 56966 training events
(e6: 10% of the stable phase up to that checkpoint, the reference's rule).
Batch 16 (4 nodes), as the reference, so the points are comparable.

    scripts/submit.sh fm_f3_merged_ms_cd_e6 --chain.jobs 1 --resources.nnodes 4
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm_f3_merged_ms_cooldown.py"]

data = dict(train=dict(max_len=56966))
model = dict(init=str(_root("HELIX_EXP") / "fm_f3_merged_ms" / "model" / "iter_35604.pth"))
epoch = 1
save_path = str(_root("HELIX_EXP") / "fm_f3_merged_ms_cd_e6")

del _root
