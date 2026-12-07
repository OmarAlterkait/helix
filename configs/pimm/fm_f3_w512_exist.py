"""pimm config: the unified-masking pilot -- the d512 control ``fm_f3_w512_lr07`` with only the
masking changed, scored against the control's epoch-4 checkpoint.

The control trained 5 epochs at d512 with an in-job cooldown over the last 20 %
(``WSDCooldownLR``, ``stable_frac`` 0.8, since removed): through step 23,736 -- the end of epoch 4
at 16 ranks -- it ran ``fm.py``'s stable phase (auto warmup, then 3.11e-3 flat), and
``model/iter_23736.pth`` is that point. This pilot is the same stable phase for those 4 epochs, so
its last checkpoint pairs with the control's ``iter_23736.pth`` step for step.

The one difference is ``fm.py``'s masking (helix.model.mask): boxes, slabs and views placed over
the whole detector without looking at the tokens (p_view 0.1, p_slab 0.3, max_scale 3, ratio_lo
0.5, ratio_hi 0.95), and the existence term on every step, against the control's single-view
blocks drawn among the tokens (block_scales 3, plane_frac 0.1, mask_ratio (0.5, 0.95)).

    scripts/submit.sh fm_f3_w512_exist --run.name fm_f3_w512_exist --resources.nnodes 4
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm.py"]

model = dict(d=512)
epoch = 4
save_path = str(_root("HELIX_EXP") / "fm_f3_w512_exist")

del _root
