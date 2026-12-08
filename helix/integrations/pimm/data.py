"""The corpus and its terminal transform, as pimm registry entries.

``CoeffTokenize`` and ``DenoiseBlocks`` need no adapter (each is already a duck-typed
transform living in helix with no pimm import); only their NAMES reach pimm's registry.
``CoeffCollect`` and ``CoeffTPCDataset`` do adapt, so they are defined here.
"""

from __future__ import annotations

import torch
from torch.utils.data import Dataset

from pimm.datasets.builder import DATASETS
from pimm.datasets.transform import Compose
from pimm.datasets.transform.common import TRANSFORMS

from helix.data.denoise import DenoiseBlocks
from helix.model.tokenize import CoeffTokenize


# The tokenizer and the denoiser's label transform need no adapter — each is already
# a duck-typed transform (``scope`` + ``__call__(dict) -> dict``), which is why they
# can live in helix with no pimm import. Only the NAMES have to reach pimm's registry.
TRANSFORMS.register_module(module=CoeffTokenize, name="CoeffTokenize")
TRANSFORMS.register_module(module=DenoiseBlocks, name="DenoiseBlocks")


@TRANSFORMS.register_module()
class CoeffCollect:
    """Tokenised part -> the flat tensor dict ``FMModel.forward`` consumes.

    The terminal per-event transform, and it exists for three specific reasons
    that only show up when you run pimm's actual collate over a real sample:

    1. **Flatten.** ``CoeffTokenize`` leaves tokens nested under its part, but
       the model reads ``plane_id``/``inp``/... at the top level.

    2. **Tensorise.** pimm's ``collate_fn`` CONCATENATES tensor leaves
       (``torch.cat``) but sends anything else to ``default_collate``, which
       STACKS. Handing it numpy would produce ``inp`` of shape
       ``(1, n_cells, n_slot)`` — a spurious batch dimension the model cannot
       consume. Converting here puts us on the concatenating path.

    3. **Drop ``n_cells``.** It is an int, so collate turns it into
       ``tensor([30976])`` while ``make_mask`` does ``torch.rand(n)``.
       ``FMModel.forward`` derives it from ``plane_id.shape[0]`` anyway, which is
       also correct for a concatenated batch.

    Deliberately does NOT emit ``offset``. pimm's ``run_step`` does
    ``if "offset" in input_dict: input_dict["coord"].shape[0]`` — an offset
    without a ``coord`` raises KeyError *after* the forward. It emits
    ``ev_offset`` instead, ``tensor([n_tokens])``: pimm's collate turns every key
    containing ``offset`` into cumulative offsets, so a batch of several events
    reaches the model with each event's token end, which is how ``FMModel``
    keeps events apart (``helix.model.fm.events``). The per-coefficient rows
    (``band``, ``val``, ``cell``, ``slot``) are concatenated as they are: ``cell``
    indexes its own event's tokens, so it is not a batch index.

    Of the top level it carries ``name`` and ``ident`` (run, source_file, event): the event's
    identity, which pimm's collate keeps (str lists stay lists, the int becomes a tensor).
    """

    scope = "sample"

    #: int/scalar sample fields that must not reach the model as 0-d tensors
    DROP = ("n_cells",)
    KEEP = ("name", "ident")

    def __init__(self, part="coeff"):
        self.part = part

    def __call__(self, data):
        import numpy as np
        import torch

        sub = data.get(self.part)
        if sub is None:
            raise KeyError(
                f"CoeffCollect: no part {self.part!r} in the sample (have "
                f"{sorted(data)}) — it must run AFTER CoeffTokenize")
        out = {}
        for k, v in sub.items():
            if k.startswith("_") or k in self.DROP:
                continue
            if isinstance(v, np.ndarray):
                out[k] = torch.from_numpy(np.ascontiguousarray(v))
        if "plane_id" in out:
            out["ev_offset"] = torch.tensor([out["plane_id"].shape[0]])
        for k in self.KEEP:
            if k in data:
                out[k] = data[k]
        return out


@DATASETS.register_module()
class CoeffTPCDataset(Dataset):
    """The wavelet-coefficient corpus as a pimm dataset.

    Wraps ``helix.data.CoeffTPCDataset`` as a pure reader (``transform=None``) and
    runs pimm's own transform pipeline on the raw nested sample — the same shape
    pimm's ``lucid_event_ssl.py`` already uses to consume pimm-data, so a config
    author sees one transform registry.

    Each sample is per-coefficient ROWS, not tokens::

        {'coeff': {'band','plane_gid','wire','tau','value','_meta'}, 'name', 'split'}

    ``_meta`` carries the shard tables the tokenizer needs (``gids``,
    ``n_wires``, ``band_lengths``, ``norm_sigma``), so a DataLoader worker is
    self-sufficient.

    **Events per rank.** ``events_per_gpu`` (FMTrainer) events per step, kept apart by
    ``ev_offset`` (``CoeffCollect``); without it attention would run over whatever
    tokens it receives, across unrelated events. ``FMTrainer`` refuses a per-rank batch other
    than ``events_per_gpu``.
    """

    def __init__(self, transform=None, **kw):
        super().__init__()
        from helix.data import CoeffTPCDataset as _DS
        # Everything but the transform passes straight through to the inner dataset.
        if "modalities" in kw:
            kw["modalities"] = tuple(kw["modalities"])        # a config's list, the reader's tuple
        self._inner = _DS(transform=None, **kw)
        self.transform = Compose(transform)

    def __len__(self):
        return len(self._inner)

    def get_data(self, idx):
        """The raw nested sample, untransformed."""
        return self._inner.get_data(idx)

    def _subset(self, n, seed):
        """Keep a fixed nested ``n`` of the split (``helix.data.CoeffTPCDataset._subset``): how
        ``FMTrainer`` cuts the training set to a run's events budget."""
        self._inner._subset(n, seed)

    def __getitem__(self, idx):
        return self.transform(self.get_data(idx))
