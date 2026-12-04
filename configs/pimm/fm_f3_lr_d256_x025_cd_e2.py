"""pimm config: 20% 1-sqrt cooldown of fm_f3_lr_d256_x025 from its epoch-2 checkpoint (iter_47472.pth at
4 ranks, weights only): 37977 events (1 x 37977), batch 4 (1 node), the same LR and batch_scaling.

    scripts/submit.sh fm_f3_lr_d256_x025_cd_e2 --resources.nnodes 1
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm_f3_lr_d256_x025.py"]

data = dict(train=dict(max_len=37977))
model = dict(init=str(_root("HELIX_EXP") / "fm_f3_lr_d256_x025" / "model" / "iter_47472.pth"))
epoch = 1
scheduler = dict(type="WSDCooldownLR", warmup=0, floor=1e-3)

del _root
