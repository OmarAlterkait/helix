"""pimm config: the latent-objective pilot's CONTROL -- today's objective (``fm_f3_merged_ms``: merged
8x32 tokens, multi-scale blocks, U[0.5, 0.95] hidden, whole views on 10% of steps) at d=256 on ONE
GPU (one event per step) for ``max_len`` steps, from scratch, constant LR. The latent arms
(``fm_f3_jepa_{proto,hyb,l2}.py``) change only the objective; compare them at equal steps with the
probe card. The step count and the LR are the pilot's, not a recipe.

    sbatch .../jepa/pilot.sh fm_f3_jepa_pix <run_dir> [key=value ...]
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm_f3_merged_ms.py"]

model = dict(d=256, heads=4)
optimizer = dict(lr=3.11e-3)                 # at lr_ref_world=16 ranks; x sqrt(1/16) on one GPU
epoch = 1
data = dict(train=dict(max_len=12000))       # = the run's steps on one GPU
save_every_minutes = 20
save_path = str(_root("HELIX_EXP") / "jepa_pix_d256")

del _root
