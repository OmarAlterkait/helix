"""pimm config: latent-objective pilot, diagnosis round -- ``fm_f3_jepa_l2.py`` with tgt_layers=4 (helix.model.fm
FMModel.latent_targets: tgt_center removes each (plane, 512-tick drift block)'s mean target, the positional part a
query predicts for free; tgt_layers=4 is data2vec's instance-normalised top-4-layer average).
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm_f3_jepa_l2.py"]

model = dict(tgt_layers=4)
save_path = str(_root("HELIX_EXP") / "jepa_d2v_d256")

del _root
