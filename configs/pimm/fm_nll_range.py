"""pimm config: ``fm_nll.py`` with the mask ratio drawn from 50-99% per step. A pilot arm."""
_base_ = ["./fm_nll.py"]

model = dict(mask_ratio=(0.5, 0.99))
