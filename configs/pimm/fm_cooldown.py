"""pimm config: a cooldown branch of the stable phase (warmup-stable-decay).

The stable phase (``fm.py``) runs at a constant LR and commits to no length; a horizon is scored
after its own cooldown, a separate short run from one of its per-epoch checkpoints that decays the
LR as ``max(floor, 1 - sqrt(p))`` over its own steps (``WSDCooldownLR``; pimm injects
``total_steps``). Cadence and hooks are the base's.

``model.init`` is required, and has no default: ``<run>@epoch<k>`` or ``<run>@last``
(:func:`helix.model.checkpoint.init_point`). Everything else follows from it (FMTrainer):

* the architecture is the init run's (``Coeff-FM``'s ``init``);
* the optimizer is the init run's: its LR (the peak the decay starts from), betas, weight decay
  and ``lr_ref_world``; AdamW's moments start at zero (a weight-only branch: the per-epoch
  checkpoints hold no optimizer state);
* the length is ``cooldown_frac`` of the events the init run had trained on at the branch point,
  as whole passes over a nested subset of the training split: from the end of 16 epochs of 94,944
  events, 0.2 x 1,519,104 = 303,821 events = 4 passes over 75,955.

    scripts/submit.sh fm_cooldown -- model.init=fm@last
    scripts/submit.sh fm_cooldown --run.name fm_cd_e4 -- model.init=fm@epoch4
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm.py"]

cooldown_frac = 0.2
scheduler = dict(type="WSDCooldownLR", warmup=0, floor=1e-3)
save_path = str(_root("HELIX_EXP") / "fm_cooldown")

del _root
