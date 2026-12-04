"""pimm config: 20% 1-sqrt cooldown of fm_f3_lr_d256_x025 from its epoch-8 checkpoint (iter_189888.pth at
4 ranks, weights only): 151910 events (2 x 75955), batch 4 (1 node), the same LR and batch_scaling.

    scripts/submit.sh fm_f3_lr_d256_x025_cd_e8 --resources.nnodes 1
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm_f3_lr_d256_x025.py"]

data = dict(train=dict(max_len=75955))
model = dict(init=str(_root("HELIX_EXP") / "fm_f3_lr_d256_x025" / "model" / "iter_189888.pth"))
epoch = 2
scheduler = dict(type="WSDCooldownLR", warmup=0, floor=1e-3)

del _root
