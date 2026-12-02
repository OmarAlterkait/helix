"""pimm config: the cooldown of ``fm_f3_merged_loc.py`` -- that config (its corpus, grid, tokenizer and
masking, the mask-ratio range included) from ``$HELIX_EXP/fm_f3_merged_loc``'s ``model/last``, decaying
the LR as ``fm_cooldown.py`` does. Coeff-FM's ``init`` refuses a stable run whose tokenizer is
not this one.

Length: a tenth of the stable phase, fm_cooldown.py's rule -- the stable phase is 8 epochs of
the ~95k training events, so one pass over the first 76,000 training events. Its one save is at
the end (``save_freq="epoch"``, kept as ``iter_<N>.pth`` and ``model/last``).

    scripts/submit.sh fm_f3_merged_loc_cooldown --chain.jobs 1
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm_f3_merged_loc.py"]

data = dict(train=dict(max_len=76000))
model = dict(init=str(_root("HELIX_EXP") / "fm_f3_merged_loc"))
epoch = 1
scheduler = dict(type="WSDCooldownLR", warmup=0, floor=1e-3)
save_path = str(_root("HELIX_EXP") / "fm_f3_merged_loc_cooldown")

del _root
