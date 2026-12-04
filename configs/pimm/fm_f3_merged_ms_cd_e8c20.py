"""pimm config: a cooldown BRANCH of ``fm_f3_merged_ms`` (arm B) for the compute curve -- the same
cooldown as ``fm_f3_merged_ms_cooldown.py`` (WSDCooldownLR, 1-sqrt, no warmup), but warm-started from
the stable run's kept checkpoint ``model/iter_47472.pth`` and run for 2 x 75955 training events
(e8c20: 20% of the 8-epoch stable phase, against the reference's 10%).
Batch 16 (4 nodes), as the reference, so the points are comparable.

    scripts/submit.sh fm_f3_merged_ms_cd_e8c20 --chain.jobs 1 --resources.nnodes 4
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm_f3_merged_ms_cooldown.py"]

data = dict(train=dict(max_len=75955))
model = dict(init=str(_root("HELIX_EXP") / "fm_f3_merged_ms" / "model" / "iter_47472.pth"))
epoch = 2
save_path = str(_root("HELIX_EXP") / "fm_f3_merged_ms_cd_e8c20")

del _root
