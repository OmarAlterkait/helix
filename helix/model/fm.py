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
from helix.model.blocks import (Block, CrossBlock, ResponseFiLM, _blocks, _ckpt, _inverse,
                                _permute, rope_angles, rope_tables)
from helix.model.loss import cat_head_sparse


# Training-policy options: how to mask, how a step executes. They carry no
# parameters, so they are NOT arguments of __init__: the constructor signature is
# the architecture, which keeps a checkpoint's architecture metadata and its
# parameter tree in exact correspondence. build_fm() sets them as attributes.
#
# plane_frac mixes the masking modes PER STEP: whole-view masking with that
# probability, mask_mode otherwise (it is NOT mask_mode="plane", which masks that
# way every step). block_scales is the largest block of mask_mode="block", in
# doublings of a location (make_mask).
#
# mask_ratio is a number (every block step hides that share) or a pair (lo, hi): each
# block step draws its share uniformly from [lo, hi] (make_mask), so the model does not
# learn to expect one hidden share. Plane steps ignore it. The loss is per occupied hidden slot,
# so a varying share needs no reweighting.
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
_TRAIN_OPTS = dict(mask_mode="block", mask_ratio=0.75, n_planes=1,
                   plane_frac=0.0, block_scales=0,
                   compile_blocks=False, act_ckpt=False, fused_qk=True)

#: Fixed architecture: attention head dim (heads = d / 64), the MLP's width multiple, the RoPE
#: wavelength bands per axis (time, wire) and muP's base width.
HEAD_DIM, FFN_MULT, LAM_T, LAM_W, D_BASE = 64, 4, (8.0, 4336.0), (32.0, 2048.0), 128


# ---- MAE token masking ----------------------------------------------------------------------
# Model-owned: the mask is part of the objective, and the one-argument ``model(batch)`` contract
# leaves nowhere to pass one in.

#: Views (U, V, Y) per TPC volume. `plane_id` is the global plane gid, so
#: ``gid // VIEWS_PER_VOLUME`` is the volume and ``gid % VIEWS_PER_VOLUME`` the
#: view — the same decomposition tokenize and probe/designs already assume.
VIEWS_PER_VOLUME = 3


#: A location: a token's 16 wires (``wire_pos``, which every band shares) by the coarsest band's
#: patch in time (8 coefficients at level 4 = 128 ticks). The smallest block.
LOCATION = (16, 128)


def block_ids(B, scale, offset):
    """``(inv, counts)``: each token's block -- a view's :data:`LOCATION` x 2**``scale`` region --
    and the tokens per block, on a grid shifted by ``offset`` (2,) in [0, 1) of a block. Only
    blocks holding tokens exist."""
    bw, bt = LOCATION[0] << int(scale), LOCATION[1] << int(scale)
    off = offset.to(device=B["plane_id"].device, dtype=torch.float64)
    w = torch.div(B["wire_pos"].double() + off[0] * bw, bw, rounding_mode="floor").long()
    t = torch.div(B["t_phys"].double() + off[1] * bt, bt, rounding_mode="floor").long()
    _, inv, cnt = torch.unique(torch.stack([B["plane_id"].long(), w, t], 1), dim=0,
                               return_inverse=True, return_counts=True)
    return inv, cnt


def block_mask(B, ratio, scale, offset, gen=None):
    """``ratio`` of the tokens hidden in whole blocks (:func:`block_ids`), drawn in a random order
    until that share of the tokens is hidden: the block crossing it is hidden if its midpoint is
    below it, so the hidden share is ``ratio`` within half a block's tokens."""
    inv, cnt = block_ids(B, scale, offset)
    order = torch.randperm(cnt.numel(), generator=gen, device=cnt.device)
    c = cnt[order].cumsum(0)
    hide = torch.zeros(cnt.numel(), dtype=torch.bool, device=cnt.device)
    hide[order] = (c - cnt[order] / 2) < ratio * B["n_cells"]
    return hide[inv]


def mask_ratio_spec(ratio):
    """``ratio`` as :func:`make_mask` takes it: a float in [0, 1], or a ``(lo, hi)`` pair with
    ``0 <= lo <= hi <= 1`` (a list, as a config read back from JSON holds it, becomes a tuple)."""
    if isinstance(ratio, (list, tuple)):
        if len(ratio) != 2:
            raise ValueError(f"mask_ratio {ratio!r}: a number or a pair (lo, hi)")
        lo, hi = float(ratio[0]), float(ratio[1])
        if not 0.0 <= lo <= hi <= 1.0:
            raise ValueError(f"mask_ratio {ratio!r}: needs 0 <= lo <= hi <= 1")
        return lo, hi
    r = float(ratio)
    if not 0.0 <= r <= 1.0:
        raise ValueError(f"mask_ratio {ratio!r}: needs 0 <= ratio <= 1")
    return r


def draw_ratio(ratio, rnd):
    """One step's hidden share: ``ratio`` itself if a number, else ``lo + (hi - lo) * u`` with
    ``u`` one draw of ``rnd`` (make_mask's, which honours its generator). A number draws nothing,
    so a fixed-ratio mask is the same draw sequence as before ranges existed."""
    r = mask_ratio_spec(ratio)
    if isinstance(r, float):
        return r
    lo, hi = r
    return lo + (hi - lo) * float(rnd(1)[0])


def make_mask(B, mode, ratio, n_planes, gen=None, block_scales=0):
    """mode: block | plane.

    ``ratio`` is a number or a ``(lo, hi)`` pair, drawn uniformly once per call for the block
    mode (:func:`draw_ratio`).

    * ``block``  -- ``ratio`` of the tokens, hidden in whole BLOCKS: a view's wire x time region,
      every band's tokens in it together. A block is a :data:`LOCATION` times 2**s on both axes,
      s drawn per call uniformly from 0..``block_scales`` (0: locations only), on a grid at a
      random offset. Only blocks holding tokens exist, so a block over empty detector hides
      nothing and is never drawn; blocks are hidden in a random order until ``ratio`` of the
      tokens are (the block that crosses it by its midpoint), so every step hides the same
      share of the event's data whatever its blocks hold.
    * ``plane``  -- ``n_planes`` whole views PER VOLUME; every volume punctured (``ratio`` unused).

    Hiding single tokens instead (random masking, removed) left 57% of hidden tokens overlapping,
    in ticks, a visible token of another band -- the same signal at another scale; whole
    locations leave 18%, at their edges.
    """
    n = B["n_cells"]; dev = B["plane_id"].device
    own = gen is not None and gen.device.type == dev.type
    rnd = (lambda *s: torch.rand(*s, generator=gen, device=dev)) if own else (lambda *s: torch.rand(*s, device=dev))
    if mode == "block":
        r = draw_ratio(ratio, rnd)
        sc = int(torch.randint(0, int(block_scales) + 1, (), generator=gen if own else None,
                               device=dev if own else "cpu"))
        return block_mask(B, r, sc, rnd(2).double(), gen if own else None)
    if mode != "plane":
        raise ValueError(f"mask mode must be 'block' or 'plane', got {mode!r}")
    # Cross-plane: hide whole planes. Puncturing EVERY volume, measured on a real
    # R1 event (gids 0..5 = 2 volumes x 3 views):
    #
    #   n=1   32.9% of cells   every volume down to 2/3 views
    #   n=2   66.1% of cells   every volume down to 1/3 views
    #
    # Difficulty is set by the views left in a punctured volume. Scored on a
    # cooldown checkpoint, 388-event probe split:
    #
    #   random, 0.75   masked   var_expl 0.703
    #   plane,  n=1    0.333    var_expl 0.506
    #   plane,  n=2    0.665    var_expl 0.015   <- one view left: collapse
    #
    # Hiding a third of the cells as whole planes is far harder than hiding 75%
    # at random: cross-plane is the hard axis, not the masked fraction.
    #
    # randperm takes the generator, so a fixed `gen` reproduces the mask (the
    # evaluator relies on that).
    gid = B["plane_id"]
    gids = torch.unique(gid)
    shuffle = lambda g: g[torch.randperm(len(g), generator=gen, device=dev)]
    # volume = gid // 3, view = gid % 3: the convention across the codebase
    # (`toff[plane_gid % 3]` in tokenize's tick transform, `vol, pl = plane // 3,
    # plane % 3` in probe/designs).
    vol = torch.div(gids, VIEWS_PER_VOLUME, rounding_mode="floor")
    pick = torch.cat([shuffle(gids[vol == v])[:n_planes]
                      for v in torch.unique(vol)])
    return torch.isin(gid, pick)


#: Added to a token's drift time per event index in the decoder's (event, time) key: larger than
#: any drift-time span (ticks; SBND 3400, format 3 4336), so each event's keys are their own range.
_EV_SPAN = 1.0e6


def events(B):
    """The batch's event structure, or None for one event: ``(ev, start, count, E)`` -- each
    token's event index (N,), each event's first token and token count (E,), and E.

    ``B["ev_offset"]`` holds each event's cumulative token END (pimm's collate turns a sample's
    ``tensor([n_tokens])`` under a key containing ``offset`` into cumulative offsets); the events'
    tokens are contiguous, in that order."""
    off = B.get("ev_offset")
    if off is None:
        return None
    end = off.to(device=B["plane_id"].device, dtype=torch.long).reshape(-1)
    count = torch.diff(end, prepend=end.new_zeros(1))
    E = int(end.numel())
    ev = torch.repeat_interleave(torch.arange(E, device=end.device), count,
                                 output_size=B["plane_id"].shape[0])
    return ev, end - count, count, E


def _ev_sort(key, ev):
    """argsort by (event, ``key``): ``key``'s order, then a stable sort by event."""
    o = torch.argsort(key)
    return o[torch.argsort(ev[o], stable=True)]


def _ev_chunks(r, e, start, count, g, N):
    """Chunk index of place ``r`` (in an (event, ...) order of N tokens) of a token of event ``e``:
    each event's places cut into chunks of ``g`` from its own first place, chunks numbered across
    events. -> (chunk, a bound on the chunk count, N // g + E, that needs no host sync)."""
    per = (count + g - 1) // g
    return (torch.cumsum(per, 0) - per)[e] + (r - start[e]) // g, N // g + int(start.numel())


def _with_events(B):
    """``B`` with its event structure (:func:`events`) under ``_events``, computed once."""
    if "_events" in B:
        return B
    B = dict(B)
    B["_events"] = events(B)
    return B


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
    :meth:`check_tokenizer` refuses a tokenizer it does not match."""

    def __init__(self, n_slot, n_band, n_plane, n_bins, slot_band, d=1024, blocks=12, dec_blocks=4,
                 gp=4096, gd=8192, gdec=None, lin_amp_scale=0.0):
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
        output = {"occ_head.weight", "val_head.weight"}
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

    def _layouts(self, plane, t, wire, evs=None):
        """The encoder's distinct (order, group size) layouts; block i uses ``layouts[i % 4]``.

        With several events (``evs``, :func:`events`) every order is by (event, the order's key),
        and the shifted drift order is rolled within each event."""
        bp = plane.double()
        k_pt, k_pw, k_t = bp * 1e9 + t.double(), bp * 1e13 + wire.double() * 1e6 + t.double(), t.double()
        if evs is None:
            o_pt, o_pw, o_t = torch.argsort(k_pt), torch.argsort(k_pw), torch.argsort(k_t)
            o_ts = torch.roll(o_t, self.gd // 2)
        else:
            ev, start, count, _ = evs
            o_pt, o_pw, o_t = _ev_sort(k_pt, ev), _ev_sort(k_pw, ev), _ev_sort(k_t, ev)
            e = ev[o_t]                                         # the event at each place (sorted)
            p = torch.arange(o_t.numel(), device=o_t.device) - start[e]
            o_ts = torch.empty_like(o_t)
            o_ts[start[e] + (p + self.gd // 2) % count[e]] = o_t    # torch.roll, per event
        cell = [(o_pt, self.gp), (o_t, self.gd), (o_pw, self.gp), (o_ts, self.gd)]
        return cell[:len(self.enc)]

    def _groups(self, B, idx):
        """The encoder's layouts over rows ``idx`` of B (None = all): per layout, (the rows'
        order, varlen ``cu``, a bound on a group's length).

        Each order is taken over EVERY token of B and cut into chunks of the layout's size; the
        rows keep their places in it, and a chunk none of them is in is a zero-length group (no
        host sync to drop it). With several events, each event's order is cut on its own."""
        N = B["plane_id"].shape[0]
        evs = B.get("_events")
        T, out = (N if idx is None else idx.numel()), []
        for o, g in self._layouts(B["plane_id"], B["t_phys"], B["wire_pos"], evs):
            r = _inverse(o) if idx is None else _inverse(o)[idx]   # each row's place in the event's order
            if evs is None:
                c, nb = r // g, (N + g - 1) // g
            else:
                ev, start, count, _ = evs
                c, nb = _ev_chunks(r, ev if idx is None else ev[idx], start, count, g, N)
            cnt = torch.bincount(c, minlength=nb)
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

    def _decode(self, qm, xv, qpos, kpos, t_all, evs=None):
        """The grouped-cross decoder. ``qpos`` / ``kpos`` are (t_phys, ang_t, ang_w)
        of the queries / keys; ``t_all`` is every token's time.

        The groups are the event's: the drift order of ALL tokens cut into chunks of ``gdec``,
        i.e. the times at which chunk 1, 2, ... start. Keys and queries join the chunk their
        time falls in, so a hidden view's queries meet the keys of their own time whatever is
        hidden. A chunk with queries and no keys (only at extreme masking) is merged into the
        nearest earlier chunk that has keys (the first one, if none is earlier). Query and key
        groups are uneven and may be empty; the varlen ``cu`` boundaries carry both.

        With several events (``evs``, :func:`events`), ``qpos`` / ``kpos`` carry a fourth entry,
        the rows' event index, and every chunk is one event's."""
        (qt, qat, qaw), (kt, kat, kaw) = qpos[:3], kpos[:3]
        if evs is None:
            qts, oq = torch.sort(qt.double()); kts, okv = torch.sort(kt.double())
            ta = torch.sort(t_all.double()).values
            nb = (ta.numel() + self.gdec - 1) // self.gdec
            start = ta[self.gdec::self.gdec].contiguous()    # chunk j >= 1 starts at its first token's time
            gk = torch.searchsorted(start, kts, right=True)
            gq = torch.searchsorted(start, qts, right=True)
            keyed = (torch.cumsum(torch.bincount(gk, minlength=nb) > 0, 0) - 1).clamp_(min=0)
        else:
            # The same, per event: keys are (event, time), each event's drift order is cut into
            # chunks from its own first token, and a keyless chunk merges within its event.
            ev, est, ecount, _ = evs
            qev, kev = qpos[3], kpos[3]
            qts, oq = torch.sort(qev.double() * _EV_SPAN + qt.double())
            kts, okv = torch.sort(kev.double() * _EV_SPAN + kt.double())
            ta, oa = torch.sort(ev.double() * _EV_SPAN + t_all.double())
            ea = ev[oa]
            ca, nb = _ev_chunks(torch.arange(ta.numel(), device=ta.device), ea, est, ecount,
                                self.gdec, ta.numel())
            first = torch.full((nb,), float("inf"), dtype=ta.dtype, device=ta.device)
            first.scatter_reduce_(0, ca, ta, "amin")            # each chunk's first key; inf: none
            start = first[1:].contiguous()                      # increasing; the unused tail inf
            gk = torch.searchsorted(start, kts, right=True)
            gq = torch.searchsorted(start, qts, right=True)
            has = torch.bincount(gk, minlength=nb) > 0
            ids = torch.arange(nb, device=ta.device)
            cev = torch.full((nb,), -1, dtype=torch.long, device=ta.device)
            cev.scatter_reduce_(0, ca, ea, "amax")              # each chunk's event; -1: unused
            cev0 = cev.clamp(min=0)
            last = torch.cummax(torch.where(has, ids, -1), 0).values      # last keyed chunk <= j
            per = (ecount + self.gdec - 1) // self.gdec
            ebase = torch.cumsum(per, 0) - per                  # each event's first chunk
            fk = ebase.clone()                                  # each event's first keyed chunk
            fk.scatter_reduce_(0, cev0, torch.where(has, ids, nb), "amin", include_self=False)
            fk = torch.where(fk >= nb, ebase, fk)
            keyed = torch.where(last >= ebase[cev0], last, fk[cev0])
            keyed = torch.where(cev >= 0, keyed, ids)
        ck, cq = torch.bincount(keyed[gk], minlength=nb), torch.bincount(keyed[gq], minlength=nb)
        cuk = torch.cat([ck.new_zeros(1), torch.cumsum(ck, 0)]).to(torch.int32)
        cuq = torch.cat([cq.new_zeros(1), torch.cumsum(cq, 0)]).to(torch.int32)
        mq, mk = torch.stack([cq.max(), ck.max()]).tolist()
        qcos, qsin = rope_tables(qat[oq], qaw[oq], qm.dtype)
        kcos, ksin = rope_tables(kat[okv], kaw[okv], xv.dtype)
        cross_blk = _ckpt(_blocks(self)[1], self)
        qp, kvp = _permute(qm, oq), _permute(xv, okv)
        for blk in self.dec:
            qp = cross_blk(blk, qp, kvp, qcos, qsin, kcos, ksin, cuq, cuk, mq, mk, self.fused_qk)
        return _permute(qp, _inverse(oq))

    def encode(self, B):
        """Per-token encoder representation with ALL tokens visible (no masking): the frozen
        features the probe card reads and the denoiser fine-tunes."""
        B = _with_events(B)
        at, aw = self._angles(B)
        return self._encode(B, None, at, aw)

    def encode_layers(self, B, layers):
        """``{k: (N, d)}``: the per-token stream after each requested encoder block (1-based), all
        tokens visible -- for asking WHICH block carries a property (layer-wise probes)."""
        bad = [k for k in layers if not 1 <= k <= len(self.enc)]
        if bad:
            raise ValueError(f"layers {bad}: the encoder has blocks 1..{len(self.enc)}")
        taps = dict.fromkeys(layers)
        B = _with_events(B)
        at, aw = self._angles(B)
        self._encode(B, None, at, aw, taps)
        return taps

    def forward_feat(self, B, tok_mask, masked_only=False):
        """(N, d) decoded features: visible rows are the encoder's output, masked
        rows the decoder's. ``masked_only`` -> (decoded rows, their indices), for
        an objective that reads nothing else."""
        B = _with_events(B)
        at, aw = self._angles(B)
        # ONE host sync (the visible count) instead of one per boolean-mask index
        # below: a stable argsort of the mask lists visible rows then masked rows,
        # each ascending -- the same rows, in the same order, as nonzero().
        n_vis = int((~tok_mask).sum())
        order = torch.argsort(tok_mask.to(torch.uint8), stable=True)
        vis_idx, mask_idx = order[:n_vis], order[n_vis:]
        atv, awv = at[vis_idx], aw[vis_idx]
        xv = self._encode(B, vis_idx, atv, awv)

        # the mask queries carry the (known) position and response conditioning
        plane = B["plane_id"][mask_idx]
        band = torch.zeros_like(plane)
        g, b = self.film(band, plane, B["wirefeat"][mask_idx])
        qm = g * self.mask_tok.expand(mask_idx.numel(), self.d) + b
        qm = (qm + self.band_emb(band) + self.plane_emb(plane)).to(xv.dtype)
        qpos = (B["t_phys"][mask_idx], at[mask_idx], aw[mask_idx])
        kpos = (B["t_phys"][vis_idx], atv, awv)
        evs = B.get("_events")
        if evs is not None:
            qpos, kpos = qpos + (evs[0][mask_idx],), kpos + (evs[0][vis_idx],)
        qm = self._decode(qm, xv, qpos, kpos, B["t_phys"], evs)
        if masked_only:
            return self.dec_norm(qm), mask_idx
        x = torch.zeros(B["inp"].shape[0], self.d, dtype=xv.dtype, device=xv.device)
        return self.dec_norm(x.index_copy(0, vis_idx, xv).index_copy(0, mask_idx, qm))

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

    def make_mask(self, B, ratio=None, mode=None, n_planes=None, gen=None):
        """Draw a token mask for this batch under the model's configured policy.

        ``plane_frac`` mixes the modes PER STEP: with that probability the step
        masks whole views (``"plane"``), otherwise it uses ``mask_mode``. That mix
        is the point -- a run that never masks a view never has to reconstruct one
        it cannot see, so nothing forces cross-view triangulation (the frozen
        probe falls 0.527 -> 0.330 without it), and a run that only ever masks
        views never learns the within-view task.

        An explicit ``mode=`` overrides the policy and skips the draw, so callers
        that want one specific mode (evaluation, tests) are unaffected.
        """
        m = self.mask_mode if mode is None else mode
        if mode is None and self.plane_frac > 0:
            # torch, not numpy's global RNG: the draw stays on the batch's device
            # and honours `gen`.
            dev = B["plane_id"].device
            r = float(torch.rand((), generator=gen, device=dev)
                      if (gen is not None and gen.device.type == dev.type)
                      else torch.rand((), device=dev))
            if r < self.plane_frac:
                m = "plane"
        return make_mask(B, m,
                         self.mask_ratio if ratio is None else ratio,
                         self.n_planes if n_planes is None else n_planes, gen=gen,
                         block_scales=self.block_scales)

    def forward(self, batch, tok_mask=None):
        """pimm Trainer contract: ``model(batch) -> dict`` carrying ``loss``: the masked tokens'
        negative log-likelihood in nats, per occupied masked slot (``occ + val``, its parts).

        Draws the mask (unless one is supplied), decodes the masked rows and applies the
        objective to them."""
        B = _with_events(batch)
        B.setdefault("n_cells", B["plane_id"].shape[0])
        if tok_mask is None:
            tok_mask = self.make_mask(B) if B["_events"] is None else self.make_mask_batch(B)
        return self._forward_one(B, tok_mask)

    def make_mask_batch(self, B, gen=None):
        """:meth:`make_mask` drawn for each event of a batch (``B["ev_offset"]``) on its own: its
        own mode, share and blocks, as one event per rank draws them."""
        evs = B.get("_events") or events(B)
        if evs is None:
            return self.make_mask(B, gen=gen)
        bounds = [0] + B["ev_offset"].reshape(-1).tolist()      # one host sync
        out = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            sub = {k: B[k][a:b] for k in ("plane_id", "wire_pos", "t_phys")}
            sub["n_cells"] = b - a
            out.append(self.make_mask(sub, gen=gen))
        return torch.cat(out)

    def _forward_one(self, B, m):
        if not getattr(self, "_bins_checked", False):
            # once per model, not per step: `.all()` into `assert` is a host sync
            self._bins_checked = True
            assert torch.isfinite(self.bin_edges).all(), \
                ("forward() requires set_bins(edges) first — the edges buffer is "
                 "still unset (NaN). They are training-set statistics the model "
                 "cannot invent.")
        # Only masked rows enter the objective, so only they are decoded, and the
        # value head is evaluated only on the slots it weights.
        feat, rows = self.forward_feat(B, m, masked_only=True)
        evs = B.get("_events")
        if evs is None:
            occ, val, n = cat_head_sparse(self, feat, B, rows)
            n = n.clamp(min=1)
            return {"loss": (occ + val) / n, "occ": (occ / n).detach(), "val": (val / n).detach(),
                    "masked_frac": m.float().mean().detach()}
        # Several events: each event's loss as one event per rank has it (per its own occupied
        # hidden slot), averaged over the events -- what DDP's gradient average over E ranks does.
        occ, val, n = cat_head_sparse(self, feat, B, rows, ev=(evs[0][rows], evs[3]))
        n = n.clamp(min=1)
        return {"loss": ((occ + val) / n).mean(), "occ": (occ / n).mean().detach(),
                "val": (val / n).mean().detach(), "masked_frac": m.float().mean().detach()}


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
    if "mask_ratio" in train:
        train["mask_ratio"] = mask_ratio_spec(train["mask_ratio"])
    model = FMModel(**opts)
    train.setdefault("act_ckpt", model.d >= 1536)       # what lets d1536 fit a 40 GB card
    for k, v in train.items():
        setattr(model, k, v)
    return model
