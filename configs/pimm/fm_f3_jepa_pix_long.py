"""pimm config: the latent-objective pilot's LONG control -- ``fm_f3_jepa_pix.py`` for 36,000 one-event steps (3x)
with the recipe's 4+1 shape (WSDCooldownLR: constant LR for 80% of the steps, then a 1-sqrt decay), so every arm
is probed after its own cooldown. Latent arms: ``fm_f3_jepa_long.py`` + their objective on the command line.
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm_f3_jepa_pix.py"]

data = dict(train=dict(max_len=36000))
scheduler = dict(type="WSDCooldownLR", warmup="auto", floor=1e-3, stable_frac=0.8)
save_path = str(_root("HELIX_EXP") / "jepa_pix_long_d256")

del _root
