"""pimm config: the LR grid on a d=256 proxy (muP transfers the LR across width), at batch 4 (1 node):
peak LR 0.25 x 4.4e-3 = 0.0011 at lr_ref_world=16 ranks (x sqrt(4/16) at 4 GPUs under batch_scaling="sde",
with beta2, wd and warmup following the batch). 8 epochs at constant LR, a kept iter_<N>.pth per epoch;
20% 1-sqrt cooldowns are branched from epochs 2, 4 and 8, giving the best LR per run length.

    scripts/submit.sh fm_f3_lr_d256_x025 --resources.nnodes 1 --chain.jobs 2
"""
_base_ = ["./fm_f3_merged_ms.py"]

model = dict(d=256, heads=4)
optimizer = dict(lr=0.0011)
batch_scaling = "sde"
save_every_minutes = 20
