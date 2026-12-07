"""helix's LArTPC forward model as pimm-data batch transforms: ``AddNoise`` and ``Digitize``.

The noise-free JAXTPC sensor files are loaded by pimm-data (``JAXTPCDataset``,
``modalities=('sensor',)``). After ``Collect`` the tail runs on the collated batch; placed after
``ToDevice`` it runs on the GPU::

    dict(type='Collect', part='sensor', keys=('wire', 'time', 'value', 'plane_gid')),
    dict(type='ToDevice', device='cuda'),              # from here on the GPU
    dict(type='Densify', geom=dataset.plane_geometry()),
    dict(type='AddNoise', out_key='noisy'),            # custom_imports=['helix.data.transforms']
    dict(type='Digitize', key='noisy'),

``batch['dense'] = {plane: (B, W, T)}`` stays the noise-free sensor; ``batch['noisy']`` is the
same with the detector noise and the ADC. (``out_key='dense'`` noises in place instead.)

The functions and defaults are the ones the simulation corpus is built with (``helix.tpc.noise``,
``python -m helix.build sim``): incoherent (shaped series + white, by wire length) plus coherent
(per group of ``group_size`` wires, ``coh_ratio`` x the intrinsic RMS, per-group log-normal
spread); 12-bit ADC, pedestal-subtracted. Wire lengths and pedestals come from helix's plane
registry. Everything is torch on the batch's device. Seeds are pimm-data's per-event content
seeds (``name``, ``base_seed``, and the ``_epoch`` / ``_rank`` the loader stamps): an event gets
the same noise wherever it lands in a batch, a new epoch a new realisation; reproducible on one
device type, not across devices.
"""
from __future__ import annotations

from pimm_data.batch_transforms import content_seed
from pimm_data.transform import TRANSFORMS

from helix.tpc import noise
from helix.tpc.readout import load_plane_registry

DEFAULT_GEOM = "cubic_wireplane_geometry.json"


def _registry(geom):
    return load_plane_registry(geom) if isinstance(geom, str) else geom


def _seeds(batch, base_seed, n):
    """pimm-data's per-event content seeds from ``name`` and the loader's ``_epoch`` / ``_rank``;
    by batch position (not shuffle-stable) when the batch carries no names."""
    names = batch.get('name') or [f"_idx{i}" for i in range(n)]
    names = [names] if isinstance(names, str) else names
    epoch, rank = (int(batch.get(k, 0)) for k in ('_epoch', '_rank'))
    return [content_seed(nm, base_seed, epoch, rank) for nm in names]


def _grids(batch, key, who):
    grids = batch.get(key)
    if not grids:
        raise KeyError(f"{who}: no {key!r} in the batch; put Densify (after ToDevice) before it")
    return grids


@TRANSFORMS.register_module()
class AddNoise:
    """Detector noise on the collated dense grids ``batch[key]``, written to ``batch[out_key]``."""

    scope = 'batch'

    def __init__(self, geom=DEFAULT_GEOM, key='dense', out_key='noisy', incoherent=True, coherent=True,
                 coh_ratio=noise.DEFAULT_COH_RATIO, coh_group_sigma=noise.DEFAULT_COH_GROUP_SIGMA,
                 group_size=noise.DEFAULT_GROUP_SIZE, enc=noise.DEFAULT_ENC,
                 series_spectrum=noise.DEFAULT_SERIES_SPECTRUM, base_seed=0):
        self.geom = _registry(geom)
        self.key, self.out_key, self.base_seed = key, out_key, int(base_seed)
        self.kw = dict(incoherent=bool(incoherent), coherent=bool(coherent), coh_ratio=float(coh_ratio),
                       coh_group_sigma=float(coh_group_sigma), group_size=int(group_size),
                       enc=tuple(enc), series_spectrum=noise.resolve_series_spectrum(series_spectrum))

    def __call__(self, batch):
        grids = _grids(batch, self.key, 'AddNoise')
        for gid, g in grids.items():
            e = self.geom.get(int(gid))
            if e is None or tuple(g.shape[1:]) != (e['n_wires'], e['n_ticks']):
                raise ValueError(f"AddNoise: plane {gid} is {tuple(g.shape[1:])}, the geometry's "
                                 f"{e and (e['n_wires'], e['n_ticks'])}")
        seeds = _seeds(batch, self.base_seed, next(iter(grids.values())).shape[0])
        inplace = self.out_key == self.key
        out = {int(g): (x if inplace else x.clone()).float() for g, x in grids.items()}
        batch[self.out_key] = noise.add_intrinsic_noise(out, self.geom, seeds=seeds, **self.kw)
        return batch


@TRANSFORMS.register_module()
class Digitize:
    """12-bit ADC on ``batch[key]`` in place: round(x + pedestal), clipped, minus the pedestal."""

    scope = 'batch'

    def __init__(self, geom=DEFAULT_GEOM, key='noisy', n_bits=12):
        self.geom, self.key, self.n_bits = _registry(geom), key, int(n_bits)

    def __call__(self, batch):
        grids = _grids(batch, self.key, 'Digitize')
        batch[self.key] = noise.digitize(grids, {int(g): self.geom[int(g)]['pedestal'] for g in grids},
                                         n_bits=self.n_bits)
        return batch
