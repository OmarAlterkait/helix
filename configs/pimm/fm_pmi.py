"""pimm config: the PMI pilot (helix.model.pmi). Continues the cooled whole-location run r1_loc_cool
for one pass over 24,000 training events, with or without the PMI term:

* PMI arm: ``model.pmi_dim=64 model.pmi_weight=W`` (the default below is the PMI arm at W = 0.1);
* control: ``model.pmi_dim=0 model.pmi_weight=0`` -- the same start, data, schedule and steps.

The teacher is the start itself, frozen (``pmi_teacher``): it supplies the chained PMI of a hidden
location given random contexts, and the student's encoder features are trained to factorise it.
compile_blocks is off in every arm: the PMI term runs the encoder on extra subsets of each event,
and the control must execute the same way.

    scripts/submit.sh configs/pimm/fm_pmi.py --run.name pmi_w0.1 --chain.jobs 1 -- model.pmi_weight=0.1
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm.py"]

_START = str(_root("HELIX_EXP") / "r1_loc_cool")
model = dict(init=_START, mask_mode="loc", plane_frac=0.1, compile_blocks=False,
             pmi_dim=64, pmi_weight=0.1, pmi_every=4, pmi_units=64, pmi_teacher=_START)
data = dict(train=dict(max_len=24000))
epoch = 1
# a continuation of a cooled run: short warmup, cosine to 2% (at 16 ranks; FMTrainer scales by
# sqrt(world / 16), so 5e-4 at the pilot's 4)
optimizer = dict(type="AdamW", lr=1e-3, weight_decay=0.05, betas=(0.9, 0.95), fused=True)
scheduler = dict(type="WarmupCosineLR", warmup=200, floor=0.02)
save_path = str(_root("HELIX_EXP") / "fm_pmi")

del _root
