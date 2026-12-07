"""pimm config: a cooldown branch of the stable phase (warmup-stable-decay).

The stable phase (``fm.py``) runs at a constant LR and commits to no length; a horizon is scored
after its own cooldown, a separate short run from that checkpoint that decays the LR as
``max(floor, 1 - sqrt(p))`` over its own steps (``WSDCooldownLR``; pimm injects ``total_steps``).
Cadence and hooks are the base's; its weight is ``model/last``.

Length: 20 % of the events the stable phase saw up to the branch point. This file is the branch
from the end of the 16 epochs (``model/last``): 0.2 x 16 x 94,944 = 303,820 events, 4 passes over
the first 75,955 training events. A branch from epoch k is ``model.init=$HELIX_EXP/fm/model/
iter_<N>.pth`` with ``data.train.max_len`` x ``epoch`` = 0.2 x k x 94,944 (e.g. k = 4: ``epoch=1``,
``data.train.max_len=75955``).

    scripts/submit.sh fm_cooldown --resources.nnodes 4
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm.py"]

data = dict(train=dict(max_len=75955))

# The warm start: the stable run's model/last (or one iter_<N>.pth) loaded into the fresh model
# (Coeff-FM's ``init``). Not pimm's weight=, which train.sh sets on every resumed link to the run's
# OWN checkpoint.
model = dict(init=str(_root("HELIX_EXP") / "fm"))
epoch = 4
scheduler = dict(type="WSDCooldownLR", warmup=0, floor=1e-3)
save_path = str(_root("HELIX_EXP") / "fm_cooldown")

del _root
