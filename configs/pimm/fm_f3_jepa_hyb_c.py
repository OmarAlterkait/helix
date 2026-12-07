"""pimm config: latent-objective pilot, diagnosis round -- ``fm_f3_jepa_capi.py`` with tgt_center=512, pix_weight=1.0 (helix.model.fm
FMModel.latent_targets: tgt_center removes each (plane, 512-tick drift block)'s mean target, the positional part a
query predicts for free; tgt_layers=4 is data2vec's instance-normalised top-4-layer average).
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm_f3_jepa_capi.py"]

model = dict(tgt_center=512, pix_weight=1.0)
save_path = str(_root("HELIX_EXP") / "jepa_hyb_c_d256")

del _root
