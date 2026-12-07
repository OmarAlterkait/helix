"""The coefficient foundation model.

A masked autoencoder over patch tokens of sparse wavelet coefficients: the
encoder runs on the visible tokens only, in grouped attention along four token
orders (:mod:`helix.model.blocks`); a CrossMAE decoder's masked queries
cross-attend the encoded visible tokens of their chunk of the event's drift
order; a categorical head predicts each slot's occupancy and its value's
bin. ``forward`` implements the
pimm Trainer contract (``model(batch) -> dict`` with a ``loss`` key).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from helix.model.blocks import (Block, CrossBlock, ResponseFiLM, _blocks, _ckpt, _inverse,
                                _permute, rope_angles, rope_tables)
from helix.model.loss import cat_head_sparse
from helix.model.mask import Mask, check_policy, draw_mask


# Training-policy options: how to mask, how a step executes. They carry no
# parameters, so they are NOT arguments of __init__: the constructor signature is
# the architecture, which keeps a checkpoint's architecture metadata and its
# parameter tree in exact correspondence. build_fm() sets them as attributes.
#
# The mask (helix.model.mask.draw_mask): a view step with probability p_view, a time-slab step
# with p_slab, a single-view box step otherwise; a box or slab step's scale is drawn from
# 0..max_scale and its hidden share uniformly from [ratio_lo, ratio_hi] (so the model does not
# learn to expect one share). The loss is per occupied hidden slot, so a varying share needs no
# reweighting. Every knob is a scalar: the launcher word-splits a list-valued override.
#
# act_ckpt recomputes each block's activations in the backward pass instead of
# storing them: ~1.3x the step for a fraction of the activation memory, which is
# what lets d > 1024 fit a 40 GB card. build_fm turns it on at d >= 1536 unless
# the config says otherwise.
#
# compile_blocks runs the block functions through torch.compile (dynamic
# shapes): ~1.2x steady-state for ~5 minutes' compilation per job, so the
# training config turns it on and everything else (tests, probes, smoke runs)
# leaves it off.
#
# fused_qk runs QK-norm + RoPE as one Triton kernel each way on CUDA
# (helix.model.kernels); the same arithmetic to ~1e-5, so it is an
# implementation choice, not an architecture one. Off the GPU the unfused path runs.
_TRAIN_OPTS = dict(p_view=0.1, p_slab=0.3, max_scale=3, ratio_lo=0.5, ratio_hi=0.95,
                   compile_blocks=False, act_ckpt=False, fused_qk=True)

#: Fixed architecture: attention head dim (heads = d / 64), the MLP's width multiple, the RoPE
#: wavelength bands per axis (time, wire) and muP's base width.
HEAD_DIM, FFN_MULT, LAM_T, LAM_W, D_BASE = 64, 4, (8.0, 4336.0), (32.0, 2048.0), 128


class FMModel(nn.Module):
    """Axial RoPE on (time, wire) in every layer, encoder and decoder.

    Attention groups are chunks of the WHOLE event: each layout's order is taken over every
    token, masked ones included, and cut into chunks of ``gp`` (plane orders) / ``gd`` (drift
    orders) tokens. Masking only removes tokens from their chunks, so which tokens may attend
    which is the same at any mask ratio and with every token visible (downstream), and a group
    never holds more than its size. The decoder's groups are the drift order's chunks of ``gdec``
    tokens (default ``gd``): a masked token attends the visible tokens of its own chunk.

    Fixed: heads of dim 64 (``heads = d / 64``), QK-norm, the MLP at 4 d, the RoPE wavelengths
    (:data:`LAM_T`, :data:`LAM_W`) and muP at base width 128 (:data:`D_BASE`).

    ``lin_amp_scale`` S > 0 adds a linear-amplitude channel: the embedding also reads each slot's
    ``sinh(inp) / S`` (``inp`` is ``asinh(v / sigma)``, so this is the coefficient in noise units,
    uncompressed) beside ``inp`` and ``occ``. Its ``n_slot`` input columns start at zero and every
    other weight is drawn as at S = 0, so a new model computes what the S = 0 model of the same
    seed does until training moves them. 0 (the default) is the model without it.

    ``slot_band`` (n_slot,): the tokenizer's :attr:`~helix.model.tokenize.PatchConfig.slot_band`,
    the band whose bin edges each slot's value is binned with (:func:`helix.model.loss.
    cat_head_sparse`). A model config states it, so a run reads back with it;
    :meth:`check_tokenizer` refuses a tokenizer it does not match.

    ``existence`` adds the existence head, ``Linear(d, 1)`` read out like ``occ_head`` and
    ``val_head``: the model scores which hidden positions hold a token beside their content
    (:meth:`forward`). False (the default) is the model without it, as every run before it was
    trained and records it."""

    def __init__(self, n_slot, n_band, n_plane, n_bins, slot_band, d=1024, blocks=12, dec_blocks=4,
                 gp=4096, gd=8192, gdec=None, lin_amp_scale=0.0, existence=False):
        super().__init__()
        if int(n_bins) <= 0:
            raise ValueError(f"n_bins={n_bins}: the value head is categorical and needs >= 1 bin")
        if d % HEAD_DIM or d < HEAD_DIM:
            raise ValueError(f"d={d}: a multiple of the head dim {HEAD_DIM}")
        self.d, self.n_slot, self.heads, self.n_bins = d, n_slot, d // HEAD_DIM, int(n_bins)
        self.lam_t, self.lam_w = LAM_T, LAM_W     # per-axis RoPE wavelength band (time / wire)
        self.gp, self.gd, self.gdec = gp, gd, gd if gdec is None else gdec
        # Not persistent: the model config states it.
        sb = torch.as_tensor(slot_band, dtype=torch.long)
        if sb.shape != (n_slot,) or int(sb.min()) < 0 or int(sb.max()) >= n_band:
            raise ValueError(f"slot_band {tuple(sb.shape)} must be (n_slot={n_slot},) bands in [0, {n_band})")
        self.register_buffer("slot_band", sb, persistent=False)
        # PERSISTENT. These are training-set statistics that inference is
        # WRONG without — the BatchNorm running_mean/running_var case, not
        # the causal-mask case. `persistent=False` is for tensors __init__
        # can regenerate from its own arguments (rotary inv_freq, attention
        # masks); bin edges cannot be regenerated from anything, and a
        # checkpoint must be usable away from its experiment directory.
        #
        # Allocated here so the shape exists before any load; set_bins fills
        # it, and a state_dict load overwrites it.
        # NaN, not zeros: "allocated but never set" must stay distinguishable
        # from real edges. All-zero edges are not valid (they must increase),
        # but zeros would still silently bucketise everything into one bin,
        # trading a loud failure for a wrong number. NaN cannot be mistaken
        # for data and `forward` checks it.
        self.register_buffer("bin_edges",
                             torch.full((n_band, n_bins + 1), float("nan")))
        # PERSISTENT, like the edges. `bin_cent_asinh` is the var_expl
        # estimator (token space); `bin_cent_ratio` is E[coeff/sigma | bin],
        # the charge read-back. `set_bins` DERIVES either one that is not
        # supplied, so neither is ever NaN.
        for _nm in ("bin_cent_asinh", "bin_cent_ratio"):
            self.register_buffer(_nm, torch.full((n_band, n_bins), float("nan")))
        # --- muP (Yang & Hu, Tensor Programs V, arXiv:2203.03466) ---
        # m = d/d_base is the width multiplier. Under muP the optimal Adam LR is
        # width-invariant: hidden init var ~ 1/fan_in (PyTorch's default init
        # already is, so it is left alone) and hidden Adam LR / m; readout
        # forward / m; input/embedding untouched.
        #
        # ATTENTION SCALE: muP replaces 1/sqrt(d_head) with 1/d_head ("8/d_head" in
        # the mup pkg, backward-compatible at d_head=64) ONLY when d_head GROWS with
        # width. HERE d_head is FIXED (=64; heads=d/64), so q.k over a fixed d_head is
        # already O(1) under the standard 1/sqrt(d_head) — that scaling is width-correct
        # and we keep it. So attention keeps SDPA's default 1/sqrt(head_dim).
        self.d_base = D_BASE
        self.m = d / D_BASE
        self.readout_mult = 1.0 / self.m         # output multiplier
        self.embed = nn.Linear(2 * n_slot, d)
        self.film = ResponseFiLM(d, n_band, n_plane)
        self.band_emb = nn.Embedding(n_band, d)              # learned identity (non-metric)
        self.plane_emb = nn.Embedding(n_plane, d)
        self.mask_tok = nn.Parameter(torch.zeros(d))
        self.enc = nn.ModuleList(Block(d, self.heads, FFN_MULT) for _ in range(blocks))
        self.dec = nn.ModuleList(CrossBlock(d, self.heads, FFN_MULT) for _ in range(dec_blocks))
        self.dec_norm = nn.LayerNorm(d)
        self.occ_head = nn.Linear(d, n_slot)
        self.val_head = nn.Linear(d, n_slot * n_bins)        # K logits per slot
        # Widened LAST, so every other parameter draws the same random numbers as at S = 0;
        # the old columns are the S = 0 embedding's, the amplitude columns zero.
        self.lin_amp_scale = float(lin_amp_scale)
        if self.lin_amp_scale > 0:
            old = self.embed
            self.embed = nn.Linear(old.in_features + n_slot, d)
            with torch.no_grad():
                self.embed.weight.zero_()
                self.embed.weight[:, :old.in_features].copy_(old.weight)
                self.embed.bias.copy_(old.bias)
        # Built last, so every other parameter draws the random numbers it draws without it.
        self.existence = bool(existence)
        if self.existence:
            self.exist_head = nn.Linear(d, 1)

    # ---- muP machinery (Tensor Programs V, arXiv:2203.03466; mup pkg; EleutherAI guide) ----
    # Category map for THIS model. INPUT = fixed-fan_in maps into width-d space
    # (LR const). HIDDEN = fan_in,fan_out both O(d) (LR /m). OUTPUT = fixed-fan_out
    # readouts (forward mult 1/m, LR const). Every init is PyTorch's default, var
    # 1/(3 fan_in): muP's for input and hidden weights; for the readout, with the 1/m
    # multiplier, below muP's, which is allowed (zero-init readouts are the limit).
    # LayerNorm gains/biases and all biases: no width treatment (LR const).
    def _mup_categories(self):
        """-> dict name->('input'|'hidden'|'output') for WEIGHT params (2-D).
        Biases / LayerNorm / 1-D params are always 'input' (LR const, no scaling)."""
        hidden = set()
        for stack, blocks in (("enc", self.enc), ("dec", self.dec)):
            for i in range(len(blocks)):
                for nm in ("qkv", "proj", "mlp.0", "mlp.2", "q", "kv"):
                    hidden.add(f"{stack}.{i}.{nm}.weight")
        output = {"occ_head.weight", "val_head.weight", "exist_head.weight"}
        cats = {}
        for n, p in self.named_parameters():
            if n in hidden:       cats[n] = "hidden"
            elif n in output:     cats[n] = "output"
            else:                 cats[n] = "input"     # embed/emb/mask_tok/film/all biases/LN
        return cats

    def param_groups(self, base_lr, weight_decay=None):
        """AdamW param groups with muP per-category LR multipliers.
        HIDDEN: lr = base_lr / m. INPUT & OUTPUT (+ biases, LayerNorm): lr = base_lr.

        weight_decay: if given, DECOUPLE decay from the muP LR scaling. AdamW applies
        decoupled decay as lr*wd*p, so a hidden LR of base_lr/m would otherwise shrink
        effective decay by 1/m across width (a width-scaling confound -- up to ~6x weaker
        at d768). We set the hidden group's wd = weight_decay*m so effective decay
        (lr*wd = base_lr*weight_decay) is width-invariant. weight_decay=None leaves
        per-group wd unset (the optimizer's constructor value applies, LR-coupled)."""
        cats = self._mup_categories()
        # NO-DECAY group (nanoGPT/timm standard): decay only 2-D weight matrices; exclude
        # all 1-D params (biases, LayerNorm) and tokens from weight decay. The split
        # takes effect only when weight_decay is passed.
        buckets = {"hidden": [], "decay": [], "nodecay": []}
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if cats.get(n) == "hidden":
                buckets["hidden"].append(p)                                     # muP-scaled 2-D weights
            elif p.dim() >= 2:
                buckets["decay"].append(p)                                      # other 2-D weights (heads, embed, film)
            else:
                buckets["nodecay"].append(p)                                    # biases, LayerNorm, 1-D tokens
        groups = []
        if buckets["nodecay"]:
            g = {"params": buckets["nodecay"], "lr": base_lr}
            if weight_decay is not None:
                g["weight_decay"] = 0.0                                         # standard: no decay on 1-D params
            groups.append(g)
        if buckets["decay"]:
            g = {"params": buckets["decay"], "lr": base_lr}
            if weight_decay is not None:
                g["weight_decay"] = weight_decay
            groups.append(g)
        if buckets["hidden"]:
            g = {"params": buckets["hidden"], "lr": base_lr / self.m}           # hidden /= m
            if weight_decay is not None:
                g["weight_decay"] = weight_decay * self.m                       # decouple: lr*wd = base_lr*weight_decay
            groups.append(g)
        return groups

    # ---- encoder / decoder -------------------------------------------------

    def _layouts(self, plane, t, wire):
        """The encoder's distinct (order, group size) layouts; block i uses ``layouts[i % 4]``."""
        bp = plane.double()
        o_pt = torch.argsort(bp * 1e9 + t.double())
        o_pw = torch.argsort(bp * 1e13 + wire.double() * 1e6 + t.double())
        o_t = torch.argsort(t.double()); o_ts = torch.roll(o_t, self.gd // 2)
        cell = [(o_pt, self.gp), (o_t, self.gd), (o_pw, self.gp), (o_ts, self.gd)]
        return cell[:len(self.enc)]

    def _groups(self, B, idx):
        """The encoder's layouts over rows ``idx`` of B (None = all): per layout, (the rows'
        order, varlen ``cu``, a bound on a group's length).

        Each order is taken over EVERY token of B and cut into chunks of the layout's size; the
        rows keep their places in it, and a chunk none of them is in is a zero-length group (no
        host sync to drop it)."""
        N = B["plane_id"].shape[0]
        T, out = (N if idx is None else idx.numel()), []
        for o, g in self._layouts(B["plane_id"], B["t_phys"], B["wire_pos"]):
            r = _inverse(o) if idx is None else _inverse(o)[idx]   # each row's place in the event's order
            cnt = torch.bincount(r // g, minlength=(N + g - 1) // g)
            cu = torch.cat([cnt.new_zeros(1), torch.cumsum(cnt, 0)]).to(torch.int32)
            out.append((o if idx is None else torch.argsort(r), cu, min(g, T)))
        return out

    def _emb(self, B, idx=None):
        """Embedded tokens (rows ``idx`` of B, None = all), FiLM-conditioned on (band, plane, wire)
        plus the additive band and plane identities. A token holds every band: its band is 0 (the
        band embeddings' row 0)."""
        sel = slice(None) if idx is None else idx
        plane = B["plane_id"][sel]
        band = torch.zeros_like(plane)
        parts = [B["inp"][sel], B["occ"][sel]]
        if self.lin_amp_scale > 0:                     # the amplitude, linear in the coefficient
            parts.append(torch.sinh(B["inp"][sel].float()).to(B["inp"].dtype) / self.lin_amp_scale)
        x = self.embed(torch.cat(parts, -1))
        g, b = self.film(band, plane, B["wirefeat"][sel])
        return g * x + b + self.band_emb(band) + self.plane_emb(plane)

    def _angles(self, B):
        """RoPE angles (time, wire) per token."""
        hd = self.d // self.heads
        return rope_angles(B["t_phys"], hd, *self.lam_t), rope_angles(B["wire_pos"], hd, *self.lam_w)

    def _encode(self, B, idx, at, aw, taps=None):
        """The encoder over rows ``idx`` of B (None = all), in natural order. ``at``/``aw`` are
        already those rows'. The residual stream is fp32 (the weights' dtype), whatever autocast
        made of the embedding. ``taps``: a dict keyed by 1-based block index, filled with the
        stream after each of those blocks (natural order)."""
        x = self._emb(B, idx).to(self.embed.weight.dtype)
        lay = []
        for o, cu, mx in self._groups(B, idx):
            cos, sin = rope_tables(at[o], aw[o], x.dtype)
            lay.append((o, _inverse(o), cu, mx, cos, sin))
        if not lay:
            return x
        # layout j's rows, gathered from layout j-1's stream
        step = [lay[j - 1][1][lay[j][0]] for j in range(len(lay))]
        self_blk = _ckpt(_blocks(self)[0], self)
        xp = _permute(x, lay[0][0])
        for i, blk in enumerate(self.enc):
            j = i % len(lay)
            if i:
                xp = _permute(xp, step[j])
            _, inv, cu, mx, cos, sin = lay[j]
            xp = self_blk(blk, xp, cos, sin, cu, mx, self.fused_qk)
            if taps is not None and i + 1 in taps:
                taps[i + 1] = _permute(xp, inv)
        return _permute(xp, inv)

    def _decode(self, qm, xv, qpos, kpos, t_all):
        """The grouped-cross decoder. ``qpos`` / ``kpos`` are (t_phys, ang_t, ang_w)
        of the queries / keys; ``t_all`` is every token's time.

        The groups are the event's: the drift order of ALL tokens cut into chunks of ``gdec``,
        i.e. the times at which chunk 1, 2, ... start. Keys and queries join the chunk their
        time falls in, so a hidden view's queries meet the keys of their own time whatever is
        hidden. A chunk with queries and no keys (only at extreme masking) is merged into the
        nearest earlier chunk that has keys (the first one, if none is earlier); a chunk with keys
        and no queries is dropped, with its keys (nothing reads them). So every group has queries
        and keys -- a group with neither would be a zero-length varlen sequence, and a step whose
        largest group is empty is a launch flash-attention refuses -- provided the event has a
        visible token and a query at all, which :meth:`forward_feat` requires."""
        (qt, qat, qaw), (kt, kat, kaw) = qpos, kpos
        qts, oq = torch.sort(qt.double()); kts, okv = torch.sort(kt.double())
        ta = torch.sort(t_all.double()).values
        nb = (ta.numel() + self.gdec - 1) // self.gdec
        start = ta[self.gdec::self.gdec].contiguous()    # chunk j >= 1 starts at its first token's time
        gk = torch.searchsorted(start, kts, right=True)
        gq = torch.searchsorted(start, qts, right=True)
        keyed = (torch.cumsum(torch.bincount(gk, minlength=nb) > 0, 0) - 1).clamp_(min=0)
        gk, gq = keyed[gk], keyed[gq]
        ck, cq = torch.bincount(gk, minlength=nb), torch.bincount(gq, minlength=nb)
        keep = cq > 0                                    # every keyed group up to here has keys
        okv = okv[keep[gk]]                              # the keys of the groups kept, in order
        ck, cq = ck[keep], cq[keep]
        cuk = torch.cat([ck.new_zeros(1), torch.cumsum(ck, 0)]).to(torch.int32)
        cuq = torch.cat([cq.new_zeros(1), torch.cumsum(cq, 0)]).to(torch.int32)
        mq, mk = torch.stack([cq.max(), ck.max()]).tolist()
        qcos, qsin = rope_tables(qat[oq], qaw[oq], qm.dtype)
        kcos, ksin = rope_tables(kat[okv], kaw[okv], xv.dtype)
        cross_blk = _ckpt(_blocks(self)[1], self)
        qp, kvp = _permute(qm, oq), xv[okv]
        for blk in self.dec:
            qp = cross_blk(blk, qp, kvp, qcos, qsin, kcos, ksin, cuq, cuk, mq, mk, self.fused_qk)
        return _permute(qp, _inverse(oq))

    def encode(self, B):
        """Per-token encoder representation with ALL tokens visible (no masking): the frozen
        features the probe card reads and the denoiser fine-tunes."""
        at, aw = self._angles(B)
        return self._encode(B, None, at, aw)

    def encode_layers(self, B, layers):
        """``{k: (N, d)}``: the per-token stream after each requested encoder block (1-based), all
        tokens visible -- for asking WHICH block carries a property (layer-wise probes)."""
        bad = [k for k in layers if not 1 <= k <= len(self.enc)]
        if bad:
            raise ValueError(f"layers {bad}: the encoder has blocks 1..{len(self.enc)}")
        taps = dict.fromkeys(layers)
        at, aw = self._angles(B)
        self._encode(B, None, at, aw, taps)
        return taps

    def forward_feat(self, B, tok_mask, masked_only=False, empty=None):
        """(N, d) decoded features: visible rows are the encoder's output, masked
        rows the decoder's. ``masked_only`` -> (decoded rows, their indices), for
        an objective that reads nothing else.

        ``empty`` (with ``masked_only``): positions holding no token, as :meth:`empty_queries`
        gives them, decoded as further queries after the masked rows. A query is built from its
        position alone, so an empty position's query is built exactly as a hidden token's; the
        decoder's queries attend only the visible tokens, never each other, so adding them changes
        no masked row's feature."""
        if empty is not None and not masked_only:
            raise ValueError("empty positions have no row in the token grid: pass masked_only=True")
        at, aw = self._angles(B)
        # ONE host sync (the visible count) instead of one per boolean-mask index
        # below: a stable argsort of the mask lists visible rows then masked rows,
        # each ascending -- the same rows, in the same order, as nonzero().
        n_vis = int((~tok_mask).sum())
        n_q = tok_mask.numel() - n_vis + (0 if empty is None else empty["t_phys"].numel())
        if n_vis == 0 or n_q == 0:
            raise ValueError(f"{n_vis} visible tokens and {n_q} queries: the decoder needs both "
                             "(a step with neither has no objective; see FMModel._forward_one)")
        order = torch.argsort(tok_mask.to(torch.uint8), stable=True)
        vis_idx, mask_idx = order[:n_vis], order[n_vis:]
        atv, awv = at[vis_idx], aw[vis_idx]
        xv = self._encode(B, vis_idx, atv, awv)

        # the mask queries carry the (known) position and response conditioning
        q = {k: B[k][mask_idx] for k in ("plane_id", "wirefeat", "t_phys")}
        qat, qaw = at[mask_idx], aw[mask_idx]
        if empty is not None:
            eat, eaw = self._angles(empty)
            q = {k: torch.cat([v, empty[k].to(v.dtype)]) for k, v in q.items()}
            qat, qaw = torch.cat([qat, eat]), torch.cat([qaw, eaw])
        plane = q["plane_id"]
        band = torch.zeros_like(plane)
        g, b = self.film(band, plane, q["wirefeat"])
        qm = g * self.mask_tok.expand(plane.numel(), self.d) + b
        qm = (qm + self.band_emb(band) + self.plane_emb(plane)).to(xv.dtype)
        qm = self._decode(qm, xv, (q["t_phys"], qat, qaw),
                          (B["t_phys"][vis_idx], atv, awv), B["t_phys"])
        if masked_only:
            return self.dec_norm(qm), mask_idx
        x = torch.zeros(B["inp"].shape[0], self.d, dtype=xv.dtype, device=xv.device)
        return self.dec_norm(x.index_copy(0, vis_idx, xv).index_copy(0, mask_idx, qm))

    @staticmethod
    def empty_queries(B, empty):
        """The positions ``empty`` (``(row, wire block, tick block)`` into the batch's ``grid_*``
        tables, a :class:`~helix.model.mask.Mask`'s) as query attributes: their plane,
        ``wirefeat``, ``t_phys`` and ``wire_pos`` -- the tokenizer's own values for those positions
        (:func:`helix.model.tokenize.token_grid`)."""
        r, w, t = empty
        dev = B["plane_id"].device
        return dict(plane_id=B["grid_gid"].to(dev)[r].to(B["plane_id"].dtype),
                    wirefeat=B["grid_wirefeat"].to(dev)[w], t_phys=B["grid_t"].to(dev)[r, t],
                    wire_pos=B["grid_wire"].to(dev)[w])

    def exist_nats(self, feat_tok, feat_empty, w_empty):
        """The existence term in nats: binary cross-entropy of the existence head, target 1 at the
        hidden tokens (``feat_tok``), 0 at the sampled empty positions (``feat_empty``), each of
        those weighted ``w_empty`` (1 / their sampling rate), so its expectation over the sampling
        is the sum over every hidden position."""
        lt = (self.exist_head(feat_tok) * self.readout_mult).float()[:, 0]
        le = (self.exist_head(feat_empty) * self.readout_mult).float()[:, 0]
        return F.softplus(-lt).sum() + float(w_empty) * F.softplus(le).sum()

    # ---- objective -----------------------------------------------------------

    def set_bins(self, edges, *, cent_asinh=None, cent_ratio=None):
        """Register the categorical head's bin edges and centroid tables.

        Required before ``forward``: the objective needs the edges. They are
        training-set statistics the model cannot invent, so they are PERSISTENT
        buffers and travel inside the state_dict.

        Centroids are DERIVED from the edges when not supplied, so no centroid
        buffer is ever NaN and no consumer has to ask whether they are present.
        A measured table (from ``helix.data.bins``) is strictly better, but its
        absence cannot disable anything.

        The centroid arguments are KEYWORD-ONLY, so a table passed positionally
        cannot silently bind to the wrong slot.
        """
        self._bins_checked = False
        from helix.model.tokenize import bin_centroids_asinh, bin_centroids_ratio

        edges = torch.as_tensor(edges, dtype=self.bin_edges.dtype)
        assert edges.shape[1] == self.n_bins + 1, \
            f"edges {tuple(edges.shape)} inconsistent with n_bins={self.n_bins}"
        assert edges.shape[0] == self.bin_edges.shape[0], \
            f"edges has {edges.shape[0]} bands, model has {self.bin_edges.shape[0]}"
        self.bin_edges.copy_(edges.to(self.bin_edges.device))

        e_np = edges.detach().cpu().numpy()
        for nm, given, derive in (("bin_cent_asinh", cent_asinh, bin_centroids_asinh),
                                  ("bin_cent_ratio", cent_ratio, bin_centroids_ratio)):
            v = torch.as_tensor(given if given is not None else derive(e_np),
                                dtype=self.bin_edges.dtype)
            assert v.shape == (self.bin_edges.shape[0], self.n_bins), \
                f"{nm} {tuple(v.shape)} != {(self.bin_edges.shape[0], self.n_bins)}"
            getattr(self, nm).copy_(v.to(self.bin_edges.device))
        return self

    def check_tokenizer(self, cfg):
        """Refuse a tokenizer (a ``PatchConfig``) whose tokens this model does not read: another
        slot count, or another band per slot. The second would not fail by itself -- every value
        would be binned with another band's edges."""
        if self.n_slot != cfg.n_slot or self.slot_band.tolist() != list(cfg.slot_band):
            raise ValueError(f"the tokenizer {cfg} does not match this model (n_slot {self.n_slot}, "
                             f"slot_band {self.slot_band.tolist()[:16]}...): build the model with "
                             f"n_slot=cfg.n_slot, slot_band=cfg.slot_band")
        return self

    def make_mask(self, B, gen=None):
        """This step's :class:`~helix.model.mask.Mask` under the model's policy (``p_view``,
        ``p_slab``, ``max_scale``, ``ratio_lo`` / ``ratio_hi``; :func:`helix.model.mask.draw_mask`).
        A view step makes the model reconstruct a view it cannot see, which nothing else forces
        (the frozen probe fell 0.527 -> 0.330 without them); a slab step hides the same drift
        times in every view of a volume."""
        return draw_mask(B, p_view=self.p_view, p_slab=self.p_slab, max_scale=self.max_scale,
                         ratio_lo=self.ratio_lo, ratio_hi=self.ratio_hi, gen=gen)

    def forward(self, batch, mask=None):
        """pimm Trainer contract: ``model(batch) -> dict`` carrying ``loss``: the hidden region's
        negative log-likelihood in nats per occupied hidden slot, and its parts.

        Hiding a region hides which positions hold a token, which slots of those are occupied,
        and the values: ``-log p(region) = exist + occ + val`` by the chain rule. ``mask`` is a
        :class:`~helix.model.mask.Mask` (drawn by :meth:`make_mask` if None) or a bool tensor over
        the tokens (a region drawn among the tokens: its content only). The hidden tokens and the
        mask's empty positions are decoded; ``exist`` (a model with ``existence``, a mask with
        empty positions) scores them all, ``occ`` and ``val`` the hidden tokens' slots."""
        B = dict(batch)
        m = self.make_mask(B) if mask is None else mask
        return self._forward_one(B, m if isinstance(m, Mask) else Mask(m))

    def _forward_one(self, B, m):
        if not getattr(self, "_bins_checked", False):
            # once per model, not per step: `.all()` into `assert` is a host sync
            self._bins_checked = True
            assert torch.isfinite(self.bin_edges).all(), \
                ("forward() requires set_bins(edges) first — the edges buffer is "
                 "still unset (NaN). They are training-set statistics the model "
                 "cannot invent.")
        # Only hidden rows (and positions) enter the objective, so only they are decoded, and the
        # value head is evaluated only on the slots it weights.
        ex = self.existence and m.empty is not None
        n_hid = int(m.tokens.sum())
        if n_hid == m.tokens.numel() or n_hid + (m.empty[0].numel() if ex else 0) == 0:
            # Nothing visible, or nothing to predict: no objective. The loss is still a function
            # of every parameter (all gradients zero), so DDP's reduction sees each one.
            z = sum(p.sum() for p in self.parameters()) * 0.0
            out = {"occ": z.detach(), "val": z.detach(), "loss": z}
            if ex:
                out["exist"] = z.detach()
            return out
        feat, rows = self.forward_feat(B, m.tokens, masked_only=True,
                                       empty=self.empty_queries(B, m.empty) if ex else None)
        nr = rows.numel()
        occ, val, n = cat_head_sparse(self, feat[:nr], B, rows)
        n = n.clamp(min=1)
        out = {"occ": (occ / n).detach(), "val": (val / n).detach()}
        loss = occ + val
        if ex:
            e = self.exist_nats(feat[:nr], feat[nr:], m.w_empty)
            loss = loss + e
            out["exist"] = (e / n).detach()
        out["loss"] = loss / n
        return out


for _k, _v in _TRAIN_OPTS.items():       # class defaults; build_fm overrides per instance
    setattr(FMModel, _k, _v)


def fm_keys():
    """Every model-config key build_fm accepts: the FMModel constructor's
    parameters and the train options."""
    import inspect
    return (set(inspect.signature(FMModel.__init__).parameters) | set(_TRAIN_OPTS)) - {"self"}


def build_fm(cfg=None, **kw):
    """Construct an FM from a plain config dict (``kw`` overrides it). Every key
    must be an FMModel parameter or a train option: one that is neither would
    otherwise do nothing, silently."""
    opts = dict(cfg or {})
    opts.update(kw)
    unknown = sorted(set(opts) - fm_keys())
    if unknown:
        raise TypeError(f"unknown FM config key(s) {unknown}; known: {sorted(fm_keys())}")
    train = {k: opts.pop(k) for k in list(opts) if k in _TRAIN_OPTS}
    model = FMModel(**opts)
    train.setdefault("act_ckpt", model.d >= 1536)       # what lets d1536 fit a 40 GB card
    for k, v in train.items():
        setattr(model, k, v)
    check_policy(model.p_view, model.p_slab, model.max_scale, model.ratio_lo, model.ratio_hi)
    return model
