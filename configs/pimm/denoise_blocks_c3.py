"""pimm config: pilot arm -- ``denoise_blocks_c1.py`` with the charge term weighted 2x, the
charge-to-presence ratio truth-drawn rows give (0.65 : 0.16 nats per row against c1's 2.8 : 1.3)."""
_base_ = ["./denoise_blocks_c1.py"]

model = dict(charge_weight=2.0)
