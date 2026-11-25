"""pimm config: the denoiser on input-only cells (:class:`helix.data.denoise.DenoiseBlocks`).

``denoise.py`` with its labels drawn from the input alone -- every covered cell of 2,000 random
blocks of the event -- instead of ``DenoiseRows``' truth-dependent mix. Everything else, the loss
included, is ``denoise.py``'s. A pilot: not the default.
"""
_base_ = ["./denoise.py"]

data = dict(train=dict(transform=[dict(type="CoeffTokenize", part="coeff", cfg="model"),
                                  dict(type="DenoiseBlocks", part="coeff", n_blocks=2000, support_min_q=25.0),
                                  dict(type="CoeffCollect", part="coeff")]))
