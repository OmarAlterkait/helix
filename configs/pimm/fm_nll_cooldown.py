"""pimm config: ``fm_cooldown.py`` with ``fm_nll.py``'s objective."""
_base_ = ["./fm_cooldown.py"]

data = dict(train=dict(transform=[dict(type="CoeffTokenize", part="coeff", cfg=dict(pw=16, pt=8), n_empty=8192),
                                  dict(type="CoeffCollect", part="coeff")]))
