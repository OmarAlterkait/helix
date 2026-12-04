"""pimm config: the batch-size A/B of the format-3 FM (arm B recipe). From the stable run's epoch-5
checkpoint (weights only, as every cooldown starts), one pass over the 94,944 training events of an
epoch: warmup ("auto", in events), the LR flat for 80% of the run, then the 1-sqrt decay over the last
20% (WSDCooldownLR, one job). ``batch_scaling="sde"``: the optimizer follows the GPU count (lr x sqrt k,
beta2 ** k, wd x sqrt k, warmup in events), so the SAME file is the batch-16 arm at 4 nodes and the
batch-4 arm at 1 node -- submit it twice under two run names:

    scripts/submit.sh fm_f3_ab_batch --run.name fm_f3_ab_b16 --resources.nnodes 4
    scripts/submit.sh fm_f3_ab_batch --run.name fm_f3_ab_b4  --resources.nnodes 1
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm_f3_merged_ms.py"]

data = dict(train=dict(max_len=94944))
model = dict(init=str(_root("HELIX_EXP") / "fm_f3_merged_ms" / "model" / "iter_29670.pth"))
epoch = 1
scheduler = dict(type="WSDCooldownLR", warmup="auto", floor=1e-3, stable_frac=0.8)
batch_scaling = "sde"
save_every_minutes = 20

del _root
