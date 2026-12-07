"""A synthetic FM batch with the key contract ``helix.model.tokenize.to_fm`` emits, tokens and
grid alike, in plain torch (no helix import, so a script under another commit's code can build the
same batch).

Its tokens occupy distinct positions of a small detector grid (``n_plane`` planes of 12, 12, 9 wire
blocks x at least 24 tick blocks, more if the tokens would fill over half of it), and their ``t_phys`` / ``wire_pos`` / ``wirefeat`` / ``cell_key`` are
those positions', as the tokenizer's are; slot contents are random."""
import torch

NWB = (12, 12, 9)
T_MIN = 24
TOFF = (-17.4, 2.6, 5.5)


def make_batch(n_cells=32, n_slot=8, n_plane=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.rand(*s, generator=g)
    nwb = torch.tensor([NWB[p % 3] for p in range(n_plane)])
    W = int(nwb.max())
    T = max(T_MIN, -(-2 * n_cells // int(nwb.sum())))
    pos = torch.stack(torch.meshgrid(torch.arange(n_plane), torch.arange(W), torch.arange(T), indexing="ij"), -1).reshape(-1, 3)
    pos = pos[pos[:, 1] < nwb[pos[:, 0]]]
    pick = pos[torch.randperm(pos.shape[0], generator=g)[:n_cells]]
    gid, wb, tb = pick.unbind(1)
    grid_t = (32.0 * torch.arange(T)[None, :] + 16.0 - torch.tensor([TOFF[p % 3] for p in range(n_plane)])[:, None]).float()
    grid_wire = (8.0 * torch.arange(W)).float()
    grid_wirefeat = (grid_wire / 1969.0)[:, None]
    return dict(
        plane_id=gid,
        t_phys=grid_t[gid, tb],
        wire_pos=grid_wire[wb],
        wirefeat=grid_wirefeat[wb],
        cell_key=(gid << 40) | (wb << 18) | tb,
        inp=torch.randn(n_cells, n_slot, generator=g),
        occ=(r(n_cells, n_slot) < 0.3).float(),
        valid=(r(n_cells, n_slot) < 0.9),
        tgt=torch.randn(n_cells, n_slot, generator=g),
        grid_gid=torch.arange(n_plane), grid_nwb=nwb, grid_t=grid_t, grid_wire=grid_wire,
        grid_wirefeat=grid_wirefeat,
        n_cells=n_cells,
    )
