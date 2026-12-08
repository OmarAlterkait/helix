"""The categorical objective, :func:`cat_head_sparse`, and its per-band binning.

``val_head`` is ``Linear(d, n_slot * n_bins)``. Only masked rows enter the objective, and the
value term weights only their occupied, valid slots, a few percent of the grid; the dense form
(``cross_entropy`` over the whole ``(n_cells, n_slot, n_bins)`` output, ``losses_cat`` in
tests/test_loss.py) computes the rest, upcasts it to fp32, saves it for backward and multiplies it
by zero -- GiBs at a production event. :func:`cat_head_sparse` computes the same sums over the
same pairs: group the active pairs by slot, pad each group to the largest, and do one ``baddbmm``
plus one ``cross_entropy``. Only the fp32 summation order differs (tests/test_attention.py).
"""
import torch
import torch.nn.functional as F


def bucketize_bins(tgt, band, edges, K):
    """True bin index of each value of ``tgt`` binned with the edges of its ``band`` (broadcast
    against ``tgt`` from the left), int64 of ``tgt``'s shape.

    The direct expression::

        binid = (tgt.unsqueeze(-1) >= edges[band][:, None, 1:-1]).sum(-1)

    materialises ``(n_cells, n_slot, K-1)`` — the comparison is bool but
    ``.sum(-1)`` accumulates in int64, so at 8 B/element that is 4.66 GiB for a
    37k-cell event at K=128, enough to OOM an 11 GB card.

    ``edges`` has only ``n_band`` distinct rows, so bucketizing per band gives
    the identical index with no intermediate at all. ``right=True`` is the
    ``>=`` tie-break: a ``tgt`` landing exactly ON an edge goes up.
    """
    # A band with no row in `edges` would leave its slots UNWRITTEN below, and
    # torch.empty returns whatever was in memory — a loss that silently varies
    # between identical calls. Fail loudly instead.
    n_band = edges.shape[0]
    msg = (f"band >= {n_band}: `edges` has only {n_band} rows — the bin table "
           f"does not cover every band present. Derive edges with the same n_bands "
           f"the tokenizer emits (PatchConfig.n_bands).")
    if band.numel():
        # On GPU an async device assert: `int(band.max())` would be a host sync every step.
        # On CPU the loud IndexError.
        if band.is_cuda:
            torch._assert_async(band.max() < n_band, msg)
        elif int(band.max()) >= n_band:
            raise IndexError(f"band up to {int(band.max())} but " + msg)
    # Bucketize the whole tensor per band and select with `where`: `binid[sel] = ...`
    # with a boolean `sel` is a nonzero(), i.e. another host sync per band.
    bb = band.reshape(band.shape + (1,) * (tgt.dim() - band.dim()))
    binid = torch.zeros(tgt.shape, dtype=torch.long, device=tgt.device)
    for b in range(n_band):
        binid = torch.where(bb == b, torch.bucketize(tgt, edges[b, 1:-1].contiguous(), right=True), binid)
    return binid.clamp(0, K - 1)


def cat_head_sparse(model, feat, B, rows, ev=None):
    """The negative log-likelihood of the masked rows ``rows`` of the batch, whose decoded features
    are ``feat``: ``(occ_nats, val_nats, n)``.

    A slot's outcome is "empty" or (occupied, bin k), so its likelihood is ``1 - p`` or ``p * q_k``
    and the event's NLL is a SUM over its masked valid slots: ``occ_nats`` the occupancy term, over
    all of them, ``val_nats`` the bin term, over the occupied ones -- both in nats, so they add.
    ``n`` is the number of occupied masked slots, the unit the objective divides the sum by.
    (Dividing each term by its own count -- all slots, occupied slots -- before adding is the
    likelihood of nothing: it weights occupancy by the occupancy rate, ~0.1.) A slot's value is
    binned with its own band's edges (``model.slot_band``).

    ``ev`` = ``(row_event, E)``, each row's event index and the event count: the three sums are
    then per event, each ``(E,)``."""
    NS, K = model.n_slot, model.n_bins
    valid, occ_t, tgt = B["valid"][rows], B["occ"][rows], B["tgt"][rows]

    occ = model.occ_head(feat) * model.readout_mult
    bce_e = F.binary_cross_entropy_with_logits(occ, occ_t, reduction="none")
    act = occ_t.bool() & valid
    if ev is None:
        bce, n = (bce_e * valid).sum(), act.sum()
    else:
        rev, E = ev
        bce = feat.new_zeros(E, dtype=bce_e.dtype).index_add_(0, rev, (bce_e * valid).sum(1))
        n = torch.zeros(E, dtype=torch.long, device=feat.device).index_add_(0, rev, act.sum(1))
    ci, si = act.nonzero(as_tuple=True)
    if ci.numel() == 0:
        return bce, feat.sum() * 0 + bce * 0, n

    band = model.slot_band[si]                                 # each pair's band
    binid = bucketize_bins(tgt[ci, si][:, None], band, model.bin_edges, K).squeeze(1)
    # Group by slot so one GEMM covers every pair sharing a val_head row block.
    o = torch.argsort(si)
    ci_s, bin_s = ci[o], binid[o]
    cnt = torch.zeros(NS, dtype=torch.long, device=si.device).scatter_add_(
        0, si, torch.ones_like(si))                         # bincount would sync for its size
    mx = int(cnt.max())
    starts = torch.cat([cnt.new_zeros(1), cnt.cumsum(0)[:-1]])
    col = torch.arange(mx, device=feat.device)[None, :]
    keep = col < cnt[:, None]                                  # (NS, mx)
    flat = (starts[:, None] + col).clamp(max=ci.numel() - 1)

    W = model.val_head.weight.view(NS, K, -1)
    bias = model.val_head.bias.view(NS, K)
    # index_select, not feat[idx]: the same rows, but its backward is index_add_ where advanced
    # indexing's is a sort-based scatter (indexing_backward_kernel, 17 ms of a ~300 ms step:
    # d768 merged tokens, 4 x A100, 2026-12-03). Same arithmetic.
    f = feat.index_select(0, ci_s[flat].reshape(-1)).view(NS, mx, -1)   # (NS, mx, d)
    lg = torch.baddbmm(bias[:, None, :].to(f.dtype), f,
                       W.transpose(1, 2).to(f.dtype)) * model.readout_mult
    ce = F.cross_entropy(lg.reshape(-1, K).float(), bin_s[flat].reshape(-1),
                         reduction="none")
    ce = ce.view(NS, mx) * keep
    if ev is None:
        return bce, ce.sum(), n
    pe = rev[ci_s[flat]]                                       # (NS, mx): each pair's event
    return bce, ce.new_zeros(E).index_add_(0, pe.reshape(-1), ce.reshape(-1)), n
