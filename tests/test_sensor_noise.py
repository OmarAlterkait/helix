"""AddNoise / Digitize: helix's noise model on pimm-data's collated dense sensor batch."""
import numpy as np
import pytest
import torch

pytest.importorskip("pimm_data", reason="AddNoise / Digitize are pimm-data transforms")

from pimm_data.batch_transforms import content_seed  # noqa: E402

from helix.data.transforms import AddNoise, Digitize  # noqa: E402
from helix.tpc import noise  # noqa: E402

GEOM = {0: dict(n_wires=96, n_ticks=256, pedestal=1843, wire_lengths=np.linspace(0.4, 4.6, 96)),
        2: dict(n_wires=64, n_ticks=256, pedestal=410, wire_lengths=np.full(64, 2.33))}


def _batch(names, seed=0, device='cpu'):
    g = torch.Generator().manual_seed(seed)
    dense = {gid: ((torch.rand(len(names), e['n_wires'], e['n_ticks'], generator=g) > .98).float() * 30).to(device)
             for gid, e in GEOM.items()}
    return {'dense': dense, 'name': list(names)}


def _tail(batch):
    return Digitize(geom=GEOM)(AddNoise(geom=GEOM)(batch))


def test_noisy_is_the_build_noise_and_clean_is_untouched():
    b = _batch(['ev0', 'ev1'])
    clean = {g: x.clone() for g, x in b['dense'].items()}
    out = _tail(b)
    ref = {g: x.clone() for g, x in clean.items()}
    noise.add_intrinsic_noise(ref, GEOM, seeds=[content_seed(n) for n in ('ev0', 'ev1')],
                              incoherent=True, coherent=True)
    ref = noise.digitize(ref, {g: GEOM[g]['pedestal'] for g in ref})
    for g in ref:
        assert torch.equal(out['dense'][g], clean[g])
        assert torch.equal(out['noisy'][g], ref[g])
        assert torch.equal(out['noisy'][g], out['noisy'][g].round())        # ADC codes
        assert 1.0 < float((out['noisy'][g] - clean[g]).std()) < 4.0


def test_an_event_gets_its_noise_wherever_it_sits_in_the_batch():
    a = AddNoise(geom=GEOM)(_batch(['ev0', 'ev1'], seed=1))
    b = {'dense': {g: x.flip(0) for g, x in a['dense'].items()}, 'name': ['ev1', 'ev0']}
    b = AddNoise(geom=GEOM)(b)
    for g in GEOM:
        assert torch.equal(a['noisy'][g][0], b['noisy'][g][1])


def test_new_epoch_new_realisation_and_in_place():
    t = AddNoise(geom=GEOM, out_key='dense')
    a, b = _batch(['ev0']), _batch(['ev0'])
    clean = a['dense'][0].clone()
    b['_epoch'] = 1
    a, b = t(a), t(b)
    assert 'noisy' not in a and not torch.equal(a['dense'][0], clean)
    assert not torch.equal(a['dense'][0], b['dense'][0])


def test_refuses_a_wrong_geometry():
    bad = _batch(['ev0'])
    bad['dense'][0] = bad['dense'][0][:, :10]
    with pytest.raises(ValueError, match="plane 0"):
        AddNoise(geom=GEOM)(bad)


def test_registered_and_reads_the_packaged_geometry():
    from pimm_data.transform import TRANSFORMS
    assert TRANSFORMS.get('AddNoise') is AddNoise and TRANSFORMS.get('Digitize') is Digitize
    assert all('wire_lengths' in e and 'pedestal' in e for e in AddNoise().geom.values())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_runs_on_the_gpu():
    out = _tail(_batch(['ev0', 'ev1'], device='cuda'))
    assert all(x.is_cuda for x in out['noisy'].values())
