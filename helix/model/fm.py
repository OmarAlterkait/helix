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
from helix.model.latent import (LATENT_MODES, TEACHER_PARTS, ProtoHead, effective_rank, ema_momentum,
                                ema_update, make_teacher, perplexity, sinkhorn, sinkhorn_grouped)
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
# mask_ratio is a number (every random / block step hides that share) or a pair (lo, hi): each
# random / block step draws its share uniformly from [lo, hi] (make_mask), so the model does not
# learn to expect one hidden share. Plane steps ignore it. The loss is per occupied hidden slot,
# so a varying share needs no reweighting.
#
# act_ckpt recomputes each block's activations in the backward pass instead of
# storing them: ~1.3x the step for a fraction of the activation memory, which is
# what lets d > 1024 fit a 40 GB card.
#
# compile_blocks runs the block functions through torch.compile (dynamic
# shapes): ~1.2x steady-state for ~5 minutes' compilation per job, so the
# training config turns it on and everything else (tests, probes, smoke runs)
# leaves it off.
#
# fused_qk runs QK-norm + RoPE as one Triton kernel each way
# (helix.model.kernels); the same arithmetic to ~1e-5, so it is an
# implementation choice, not an architecture one. Needs qk_norm and head dim 64.
#
# shared_mask_draw draws a step's whole-view coin (plane_frac) and its hidden share (a
# mask_ratio range) from a generator seeded by the global step (``mask_step``, which FMTrainer
# sets before every step), so every rank masks the same mode at the same share in a step; which
# tokens are hidden still differs per rank. Off, each rank draws both itself, and a rank that
# drew 0.95 waits in the gradient all-reduce for one that drew 0.5 (the straggling measured at
# 4-8 ranks, 2026-12-03: -18 to -25 % step time with it on). It changes the gradient's
# statistics (a step's events share a mode and share), so it is opt-in until a quality A/B.
#
# qk_gain is how the optimizer treats the QK-norm gains (each block's ``qn`` / ``kn`` weight: one
# head-dim vector shared by every head): "train" (the default, and every run before it existed) in
# the no-decay group at the base LR; "mup", in their own group at base_lr / m like a hidden weight;
# "fixed", not trained (requires_grad off at build, so they stay at their init, 1). They are
# parameters in every mode, so a checkpoint loads into any of them. Why it exists: in fm_f3_w1024
# (d1024, muP-transferred LR) the gains of enc.11 and dec.0 / dec.1 grew without bound -- the
# attention logits' bound sum(gq * gk) / sqrt(hd) to 119 / 40, against d768's 37 / 22 -- while
# d768's saturated (lr_diag/REPORT.md, 2026-12-04).
#
# The latent objective's options (only read when the model is built with ``latent``; see
# :mod:`helix.model.latent` and ``FMModel._latent``): ``pix_weight`` scales the gradient the pixel
# likelihood sends into the trunk (1: today's objective plus the latent term; 0: the pixel heads
# still train, as readouts on detached features, and still report nats, but the encoder and
# decoder learn from the latent term alone), ``lat_weight`` the latent term; ``ema`` the teacher's
# momentum (a number, or (m0, m1) ramped over ``ema_steps`` global steps); ``tau_s`` / ``tau_t``
# the student / teacher temperatures and ``sk_iters`` the Sinkhorn iterations of ``proto``;
# ``tgt_layers`` K > 1 makes the target data2vec's (the mean of the teacher's top-K block outputs, each
# instance-normalised over the event's tokens), ``tgt_center`` T > 0 subtracts from every target the mean
# target of its (plane, T-tick drift block) over the event, so what the query's position predicts is gone
# (:meth:`FMModel.latent_targets`).
_TRAIN_OPTS = dict(mask_mode="random", mask_ratio=0.75, n_planes=1,
                   plane_frac=0.0, block_scales=0, shared_mask_draw=False,
                   compile_blocks=False, act_ckpt=False, fused_qk=False, qk_gain="train",
                   pix_weight=1.0, lat_weight=1.0, ema=0.996, ema_steps=0, tau_s=0.1, tau_t=0.05,
                   sk_iters=3, tgt_layers=1, tgt_center=0)

#: ``qk_gain`` modes (see above).
QK_GAIN_MODES = ("train", "mup", "fixed")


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
    """mode: random | block | plane.

    ``ratio`` is a number or a ``(lo, hi)`` pair, drawn uniformly once per call for the random
    and block modes (:func:`draw_ratio`).

    * ``random`` -- each token hidden with probability ``ratio``.
    * ``block``  -- ``ratio`` of the tokens, hidden in whole BLOCKS: a view's wire x time region,
      every band's tokens in it together. A block is a :data:`LOCATION` times 2**s on both axes,
      s drawn per call uniformly from 0..``block_scales`` (0: locations only), on a grid at a
      random offset. Only blocks holding tokens exist, so a block over empty detector hides
      nothing and is never drawn; blocks are hidden in a random order until ``ratio`` of the
      tokens are (the block that crosses it by its midpoint), so every step hides the same
      share of the event's data whatever its blocks hold.
    * ``plane``  -- ``n_planes`` whole views PER VOLUME; every volume punctured (``ratio`` unused).

    Random per-token masking leaves 57% of hidden tokens overlapping, in ticks, a visible token
    of another band in their patch column -- the same signal at another scale; whole locations
    leave 18%, at their edges (d1m, 120 events). Frozen along-wire probe, one run each (r1,
    STATUS): random 0.527, locations 0.573, random without whole-view steps 0.330.
    """
    n = B["n_cells"]; dev = B["plane_id"].device
    own = gen is not None and gen.device.type == dev.type
    rnd = (lambda *s: torch.rand(*s, generator=gen, device=dev)) if own else (lambda *s: torch.rand(*s, device=dev))
    if mode == "random":
        r = draw_ratio(ratio, rnd)
        return rnd(n) < r
    if mode == "block":
        r = draw_ratio(ratio, rnd)
        sc = int(torch.randint(0, int(block_scales) + 1, (), generator=gen if own else None,
                               device=dev if own else "cpu"))
        return block_mask(B, r, sc, rnd(2).double(), gen if own else None)
    if mode != "plane":
        raise ValueError(f"mask mode must be 'random', 'block' or 'plane', got {mode!r}")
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


class FMModel(nn.Module):
    """``rope_split=True`` rotates by time AND wire on the plane-order layers but
    by TIME ONLY on the drift-order ones (whose groups mix planes, and wire_pos
    is a per-plane axis); False rotates by both everywhere. ``wire_rope=False``
    rotates by time only, everywhere.

    Attention groups are chunks of the WHOLE event: each layout's order is taken over every
    token, masked ones included, and cut into chunks of ``gp`` (plane orders) / ``gd`` (drift
    orders) tokens. Masking only removes tokens from their chunks, so which tokens may attend
    which is the same at any mask ratio and with every token visible (downstream), and a group
    never holds more than its size. The decoder's groups are the drift order's chunks: a masked
    token attends the visible tokens of its own chunk. (Chunks of the VISIBLE tokens, as before,
    span ~1 / (1 - mask ratio) times more of the event while masked than at full visibility, a
    mismatch the summed-nats objective does not survive: ``docs/STATUS.md`` 11b. With every
    token visible the two are the same computation, so earlier checkpoints encode as they did.)

    ``lin_amp_scale`` S > 0 adds a linear-amplitude channel: the embedding also reads each slot's
    ``sinh(inp) / S`` (``inp`` is ``asinh(v / sigma)``, so this is the coefficient in noise units,
    uncompressed) beside ``inp`` and ``occ``. Its ``n_slot`` input columns start at zero and every
    other weight is drawn as at S = 0, so a new model computes what the S = 0 model of the same
    seed does until training moves them. 0 (the default) is the model without it.

    ``slot_band`` (n_slot,): the tokenizer's :attr:`~helix.model.tokenize.PatchConfig.slot_band`,
    the band whose bin edges each slot's value is binned with on top of its token's ``band_id``
    (:func:`helix.model.loss.losses_cat`); None (all zeros) is band tokens. A model config states
    it, so a run reads back with it; :meth:`check_tokenizer` refuses a tokenizer it does not
    match."""

    def __init__(self, n_slot, n_band, n_plane, n_bins, d=128, blocks=4, dec_blocks=2,
                 heads=4, ffn_mult=4, lam_t=(8.0, 4336.0), lam_w=(32.0, 2048.0),
                 mup=False, d_base=128, wire_rope=True, qk_norm=False,
                 rope_split=False, gp=1024, gd=2048, lin_amp_scale=0.0, slot_band=None,
                 latent=None, latent_k=1024, latent_dp=256):
        super().__init__()
        if int(n_bins) <= 0:
            raise ValueError(f"n_bins={n_bins}: the value head is categorical and needs >= 1 bin")
        self.d, self.n_slot, self.heads, self.n_bins = d, n_slot, heads, int(n_bins)
        self.lam_t, self.lam_w = lam_t, lam_w     # per-axis RoPE wavelength band (time / wire)
        # wire_rope=False: RoPE on TIME ONLY. wire_pos is a PER-PLANE projection axis (non-metric
        # across planes), so relative wire rotation injects nonsense phase onto cross-plane
        # attention pairs (the triangulation pairs). Wire identity still enters via FiLM.
        self.wire_rope = wire_rope
        self.rope_split, self.gp, self.gd = rope_split, gp, gd
        # Not persistent: the model config states it (a checkpoint from before it existed loads).
        sb = torch.zeros(n_slot, dtype=torch.long) if slot_band is None else torch.as_tensor(slot_band, dtype=torch.long)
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
        self.mup, self.d_base = mup, d_base
        self.m = d / d_base if mup else 1.0
        self.readout_mult = 1.0 / self.m         # output multiplier (1 if mup=False)
        self.embed = nn.Linear(2 * n_slot, d)
        self.film = ResponseFiLM(d, n_band, n_plane)
        self.band_emb = nn.Embedding(n_band, d)              # learned identity (non-metric)
        self.plane_emb = nn.Embedding(n_plane, d)
        self.mask_tok = nn.Parameter(torch.zeros(d))
        self.enc = nn.ModuleList(Block(d, heads, ffn_mult, qk_norm) for _ in range(blocks))
        self.dec = nn.ModuleList(CrossBlock(d, heads, ffn_mult, qk_norm) for _ in range(dec_blocks))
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
        # The latent objective (helix.model.latent): built LAST, so a model without it draws every
        # parameter exactly as before. The teacher is a frozen copy of the encoder side (and of
        # the prototype head), moved by EMA in training forwards; it is in the state_dict, so a
        # resumed run continues its teacher and a read-back run can be probed with either tower.
        if latent is not None and latent not in LATENT_MODES:
            raise ValueError(f"latent={latent!r}: None or one of {LATENT_MODES}")
        self.latent = latent
        parts = TEACHER_PARTS
        if latent == "proto":
            self.lat_head = ProtoHead(d, int(latent_k), int(latent_dp))
            parts = parts + ("lat_head",)
        elif latent == "l2":
            self.lat_out = nn.Linear(d, d)
        elif latent == "capi":
            self.lat_out = nn.Linear(d, int(latent_k))                 # the student's linear head
            self.lat_protos = nn.Parameter(torch.randn(int(latent_k), d) / d ** 0.5)   # clustering, own loss
        self._teacher_parts = parts
        if latent is not None:
            self.teacher = make_teacher(self, parts)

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
        if self.latent == "l2":
            hidden.add("lat_out.weight")                # l2: d -> d
        output = {"occ_head.weight", "val_head.weight", "lat_head.proj.weight"}   # fixed fan_out
        if self.latent == "capi":
            output.add("lat_out.weight")                # capi: d -> K
        cats = {}
        for n, p in self.named_parameters():
            if n in hidden:       cats[n] = "hidden"
            elif n in output:     cats[n] = "output"
            else:                 cats[n] = "input"     # embed/emb/mask_tok/film/all biases/LN
        return cats

    def param_groups(self, base_lr, weight_decay=None):
        """AdamW param groups with muP per-category LR multipliers.
        HIDDEN: lr = base_lr / m. INPUT & OUTPUT (+ biases, LayerNorm): lr = base_lr.
        With mup=False, m==1 so every group gets base_lr (identical to a flat AdamW).

        weight_decay: if given, DECOUPLE decay from the muP LR scaling. AdamW applies
        decoupled decay as lr*wd*p, so a hidden LR of base_lr/m would otherwise shrink
        effective decay by 1/m across width (a width-scaling confound -- up to ~6x weaker
        at d768). We set the hidden group's wd = weight_decay*m so effective decay
        (lr*wd = base_lr*weight_decay) is width-invariant. weight_decay=None leaves
        per-group wd unset (the optimizer's constructor value applies, LR-coupled)."""
        cats = self._mup_categories()
        qk_mode = getattr(self, "qk_gain", "train")
        if qk_mode not in QK_GAIN_MODES:
            raise ValueError(f"qk_gain={qk_mode!r}: one of {QK_GAIN_MODES}")
        # NO-DECAY group (nanoGPT/timm standard): decay only 2-D weight matrices; exclude
        # all 1-D params (biases, LayerNorm) and tokens from weight decay. The split
        # takes effect only when weight_decay is passed.
        buckets = {"hidden": [], "decay": [], "nodecay": [], "qk_gain": []}
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if qk_mode == "mup" and n.endswith((".qn.weight", ".kn.weight")):
                buckets["qk_gain"].append(p)                                    # QK-norm gains at base_lr / m
            elif cats.get(n) == "hidden":
                buckets["hidden"].append(p)                                     # muP-scaled 2-D weights
            elif p.dim() >= 2 and not n.endswith(("protos", "lat_protos")):
                buckets["decay"].append(p)                                      # other 2-D weights (heads, embed, film)
            else:
                buckets["nodecay"].append(p)                                    # biases, LayerNorm, 1-D tokens,
                                                                                # prototypes (scale-free: used normalised)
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
        if buckets["qk_gain"]:
            g = {"params": buckets["qk_gain"], "lr": base_lr / self.m}          # qk_gain="mup"
            if weight_decay is not None:
                g["weight_decay"] = 0.0
            groups.append(g)
        return groups

    # ---- encoder / decoder -------------------------------------------------

    def _fused(self):
        """``fused_qk`` (a train option) after checking it can apply: the kernel
        is QK-norm + RoPE at head dim 64."""
        if not self.fused_qk:
            return False
        hd = self.d // self.heads
        if not (self.enc[0].qn is not None and hd == 64):
            raise ValueError(f"fused_qk needs qk_norm=True and head dim 64 "
                             f"(got qk_norm={self.enc[0].qn is not None}, hd={hd})")
        return True

    def _layouts(self, plane, t, wire):
        """The encoder's distinct (order, group size, wire RoPE on) layouts;
        block i uses ``layouts[i % 4]``."""
        bp = plane.double()
        o_pt = torch.argsort(bp * 1e9 + t.double())
        o_pw = torch.argsort(bp * 1e13 + wire.double() * 1e6 + t.double())
        o_t = torch.argsort(t.double()); o_ts = torch.roll(o_t, self.gd // 2)
        dw = not self.rope_split                                   # drift-layer wire RoPE: off if split
        cell = [(o_pt, self.gp, True), (o_t, self.gd, dw), (o_pw, self.gp, True), (o_ts, self.gd, dw)]
        return cell[:len(self.enc)]

    def _groups(self, B, idx):
        """The encoder's layouts over rows ``idx`` of B (None = all): per layout, (the rows'
        order, varlen ``cu``, a bound on a group's length, wire RoPE on).

        Each order is taken over EVERY token of B and cut into chunks of the layout's size; the
        rows keep their places in it, and a chunk none of them is in is a zero-length group (no
        host sync to drop it)."""
        N = B["plane_id"].shape[0]
        T, out = (N if idx is None else idx.numel()), []
        for o, g, uw in self._layouts(B["plane_id"], B["t_phys"], B["wire_pos"]):
            r = _inverse(o) if idx is None else _inverse(o)[idx]   # each row's place in the event's order
            cnt = torch.bincount(r // g, minlength=(N + g - 1) // g)
            cu = torch.cat([cnt.new_zeros(1), torch.cumsum(cnt, 0)]).to(torch.int32)
            out.append((o if idx is None else torch.argsort(r), cu, min(g, T), uw))
        return out

    def _emb(self, B, idx=None, net=None):
        """Embedded tokens (rows ``idx`` of B, None = all), FiLM-conditioned on
        (band, plane, wire) plus the additive band and plane identities. ``net``: whose
        embedding (None: this model's; the latent objective's teacher otherwise)."""
        net = self if net is None else net
        sel = slice(None) if idx is None else idx
        band, plane = B["band_id"][sel], B["plane_id"][sel]
        parts = [B["inp"][sel], B["occ"][sel]]
        if self.lin_amp_scale > 0:                     # the amplitude, linear in the coefficient
            parts.append(torch.sinh(B["inp"][sel].float()).to(B["inp"].dtype) / self.lin_amp_scale)
        x = net.embed(torch.cat(parts, -1))
        g, b = net.film(band, plane, B["wirefeat"][sel])
        return g * x + b + net.band_emb(band) + net.plane_emb(plane)

    def _angles(self, B):
        """RoPE angles (time, wire) per token; wire is None when ``wire_rope`` is off."""
        hd = self.d // self.heads
        return (rope_angles(B["t_phys"], hd, *self.lam_t),
                rope_angles(B["wire_pos"], hd, *self.lam_w) if self.wire_rope else None)

    def _encode(self, B, idx, at, aw, layers=(), net=None):
        """The encoder over rows ``idx`` of B (None = all) -> (x, {layer: x}),
        both in natural order. ``at``/``aw`` are already those rows'. The residual
        stream is fp32 (the weights' dtype), whatever autocast made of the embedding.
        ``net``: whose embedding and blocks (None: this model's; the teacher otherwise)."""
        net = self if net is None else net
        x = self._emb(B, idx, net).to(self.embed.weight.dtype)
        lay = []
        for o, cu, mx, uw in self._groups(B, idx):
            cos, sin = rope_tables(at[o], aw[o] if (uw and aw is not None) else None, x.dtype)
            lay.append((o, _inverse(o), cu, mx, cos, sin))
        if not lay:
            return x, {}
        # layout j's rows, gathered from layout j-1's stream
        step = [lay[j - 1][1][lay[j][0]] for j in range(len(lay))]
        self_blk, fused = _ckpt(_blocks(self)[0], self), self._fused()
        xp, out = _permute(x, lay[0][0]), {}
        for i, blk in enumerate(net.enc):
            j = i % len(lay)
            if i:
                xp = _permute(xp, step[j])
            _, inv, cu, mx, cos, sin = lay[j]
            xp = self_blk(blk, xp, cos, sin, cu, mx, fused)
            if i + 1 in layers:
                out[i + 1] = _permute(xp, inv)
        return _permute(xp, inv), out

    def _decode(self, qm, xv, qpos, kpos, t_all):
        """The grouped-cross decoder. ``qpos`` / ``kpos`` are (t_phys, ang_t, ang_w)
        of the queries / keys; ``t_all`` is every token's time.

        The groups are the event's: the drift order of ALL tokens cut into chunks of ``gd``,
        i.e. the times at which chunk 1, 2, ... start. Keys and queries join the chunk their
        time falls in, so a hidden view's queries meet the keys of their own time whatever is
        hidden. A chunk with queries and no keys (only at extreme masking) is merged into the
        nearest earlier chunk that has keys (the first one, if none is earlier). Query and key
        groups are uneven and may be empty; the varlen ``cu`` boundaries carry both.

        ``rope_split`` does not reach the decoder: it keeps the wire rotation,
        since it needs the wire address to know which wire it reconstructs
        (dropping it froze reconstruction, var_expl ~2%)."""
        (qt, qat, qaw), (kt, kat, kaw) = qpos, kpos
        qts, oq = torch.sort(qt.double()); kts, okv = torch.sort(kt.double())
        ta = torch.sort(t_all.double()).values
        nb = (ta.numel() + self.gd - 1) // self.gd
        start = ta[self.gd::self.gd].contiguous()        # chunk j >= 1 starts at its first token's time
        gk = torch.searchsorted(start, kts, right=True)
        gq = torch.searchsorted(start, qts, right=True)
        keyed = (torch.cumsum(torch.bincount(gk, minlength=nb) > 0, 0) - 1).clamp_(min=0)
        ck, cq = torch.bincount(keyed[gk], minlength=nb), torch.bincount(keyed[gq], minlength=nb)
        cuk = torch.cat([ck.new_zeros(1), torch.cumsum(ck, 0)]).to(torch.int32)
        cuq = torch.cat([cq.new_zeros(1), torch.cumsum(cq, 0)]).to(torch.int32)
        mq, mk = torch.stack([cq.max(), ck.max()]).tolist()
        qcos, qsin = rope_tables(qat[oq], None if qaw is None else qaw[oq], qm.dtype)
        kcos, ksin = rope_tables(kat[okv], None if kaw is None else kaw[okv], xv.dtype)
        cross_blk, fused = _ckpt(_blocks(self)[1], self), self._fused()
        qp, kvp = _permute(qm, oq), _permute(xv, okv)
        for blk in self.dec:
            qp = cross_blk(blk, qp, kvp, qcos, qsin, kcos, ksin, cuq, cuk, mq, mk, fused)
        return _permute(qp, _inverse(oq))

    def encode(self, B):
        """Per-token encoder representation with ALL tokens visible (no masking).
        This is the frozen feature the deconvolution probe reads."""
        at, aw = self._angles(B)
        return self._encode(B, None, at, aw)[0]

    def encode_layers(self, B, layers):
        """Per-token features after each requested encoder block (1-based). {k: (N,d)}.
        For probing WHICH layer carries the best representation (MAE: often mid-encoder)."""
        at, aw = self._angles(B)
        return self._encode(B, None, at, aw, layers)[1]

    def forward_feat(self, B, tok_mask, masked_only=False):
        """(N, d) decoded features: visible rows are the encoder's output, masked
        rows the decoder's. ``masked_only`` -> (decoded rows, their indices), for
        an objective that reads nothing else."""
        at, aw = self._angles(B)
        # ONE host sync (the visible count) instead of one per boolean-mask index
        # below: a stable argsort of the mask lists visible rows then masked rows,
        # each ascending -- the same rows, in the same order, as nonzero().
        n_vis = int((~tok_mask).sum())
        order = torch.argsort(tok_mask.to(torch.uint8), stable=True)
        vis_idx, mask_idx = order[:n_vis], order[n_vis:]
        rows = lambda a, i: None if a is None else a[i]
        atv, awv = at[vis_idx], rows(aw, vis_idx)
        xv, _ = self._encode(B, vis_idx, atv, awv)

        # the mask queries carry the (known) position and response conditioning
        band, plane = B["band_id"][mask_idx], B["plane_id"][mask_idx]
        g, b = self.film(band, plane, B["wirefeat"][mask_idx])
        qm = g * self.mask_tok.expand(mask_idx.numel(), self.d) + b
        qm = (qm + self.band_emb(band) + self.plane_emb(plane)).to(xv.dtype)
        qm = self._decode(qm, xv, (B["t_phys"][mask_idx], at[mask_idx], rows(aw, mask_idx)),
                          (B["t_phys"][vis_idx], atv, awv), B["t_phys"])
        if masked_only:
            return self.dec_norm(qm), mask_idx
        x = torch.zeros(B["inp"].shape[0], self.d, dtype=xv.dtype, device=xv.device)
        return self.dec_norm(x.index_copy(0, vis_idx, xv).index_copy(0, mask_idx, qm))

    def raw_heads(self, B, tok_mask):
        """Head outputs over the whole grid: (occupancy logits (n_cells, n_slot),
        value logits (n_cells, n_slot, n_bins)). (Not ``heads``: ``self.heads``
        is the attention-head count.)"""
        x = self.forward_feat(B, tok_mask)
        occ = self.occ_head(x) * self.readout_mult      # muP output multiplier (1/m; 1 if mup=False)
        val = self.val_head(x) * self.readout_mult
        return occ, val.view(-1, self.n_slot, self.n_bins)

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

        With ``shared_mask_draw`` and a ``mask_step`` set (FMTrainer sets it every step) and no
        ``gen``, the mode and the share are drawn from the step's own generator, identically on
        every rank; without a ``mask_step`` (outside training) it draws as when off.
        """
        step = getattr(self, "mask_step", None)
        if self.shared_mask_draw and gen is None and step is not None:
            # The step's mode and share from a CPU generator seeded by the global step: the
            # same on every rank. The positions below use the rank's own RNG (gen=None).
            g = torch.Generator().manual_seed(1000003 * (int(step) + 1))
            m = self.mask_mode if mode is None else mode
            if mode is None and float(torch.rand((), generator=g)) < self.plane_frac:
                m = "plane"
            r = draw_ratio(self.mask_ratio if ratio is None else ratio,
                           lambda *s: torch.rand(*s, generator=g))
            return make_mask(B, m, r, self.n_planes if n_planes is None else n_planes,
                             block_scales=self.block_scales)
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

    def require_batch_keys(self, B):
        """Raise a named KeyError for anything the objective needs and lacks.

        A METHOD, not inline in ``forward``, because ``forward`` is not the only
        entry point: the evaluator reproduces the objective from a single
        ``raw_heads`` call and must run the same check, so a missing ``tgt`` is
        named instead of surfacing as a bare KeyError from inside the loss.
        """
        gone = [k for k in ("occ", "valid", "inp", "tgt") if k not in B]
        if gone:
            raise KeyError(
                f"batch is missing {gone} required by the categorical objective "
                f"(losses_cat); "
                f"helix.model.tokenize.to_fm() emits all of them")

    def forward(self, batch, tok_mask=None):
        """pimm Trainer contract: ``model(batch) -> dict`` carrying ``loss``: the masked tokens'
        negative log-likelihood in nats, per occupied masked slot (``occ + val``, its parts).

        Draws the mask (unless one is supplied), decodes the masked rows and applies the
        objective to them."""
        B = dict(batch)
        B.setdefault("n_cells", B["plane_id"].shape[0])
        self.require_batch_keys(B)
        return self._forward_one(B, self.make_mask(B) if tok_mask is None else tok_mask)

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
        if self.latent is None:
            occ, val, n = cat_head_sparse(self, feat, B, rows)
            n = n.clamp(min=1)
            return {"loss": (occ + val) / n, "occ": (occ / n).detach(), "val": (val / n).detach(),
                    "masked_frac": m.float().mean().detach()}
        # The pixel heads always train on the decoded features; ``pix_weight`` scales only the
        # gradient their loss sends into the trunk (the value is the features' either way).
        w = float(self.pix_weight)
        fp = feat if w == 1.0 else (feat.detach() if w == 0.0 else w * feat + (1.0 - w) * feat.detach())
        occ, val, n = cat_head_sparse(self, fp, B, rows)
        n = n.clamp(min=1)
        pix = (occ + val) / n
        lat, stats = self._latent(B, feat, rows)
        out = {"loss": pix + float(self.lat_weight) * lat, "pix": pix.detach(),
               "occ": (occ / n).detach(), "val": (val / n).detach(), "lat": lat.detach(),
               "masked_frac": m.float().mean().detach()}
        out.update(stats)
        return out

    # ---- the latent objective (helix.model.latent) ---------------------------------------

    def teacher_encode(self, B):
        """The teacher's per-token representation, every token visible (no grad)."""
        at, aw = self._angles(B)
        with torch.no_grad():
            return self._encode(B, None, at, aw, net=self.teacher)[0]

    def latent_targets(self, B):
        """Every token's latent target (no grad), fp32 and LayerNorm'd: the teacher's last block output,
        or (``tgt_layers`` K > 1) the mean of its top-K block outputs each instance-normalised over the
        event's tokens; with ``tgt_center`` T > 0, minus the mean target of the token's (plane, T-tick
        drift block) in the event."""
        at, aw = self._angles(B)
        K, nb = int(self.tgt_layers), len(self.enc)
        with torch.no_grad():
            if K <= 1:
                x = self._encode(B, None, at, aw, net=self.teacher)[0].float()
            else:
                ls = self._encode(B, None, at, aw, layers=tuple(range(nb - K + 1, nb + 1)), net=self.teacher)[1]
                xs = [v.float() for v in ls.values()]
                x = sum((v - v.mean(0)) / v.std(0).clamp_min(1e-6) for v in xs) / len(xs)
            T = float(self.tgt_center)
            if T > 0:
                tb = torch.div(B["t_phys"].double(), T, rounding_mode="floor").long()
                _, g = torch.unique(torch.stack([B["plane_id"].long(), tb], 1), dim=0, return_inverse=True)
                ng = int(g.max()) + 1
                cnt = torch.zeros(ng, device=x.device).index_add_(0, g, torch.ones_like(g, dtype=x.dtype))
                mu = torch.zeros(ng, x.shape[1], device=x.device).index_add_(0, g, x) / cnt[:, None]
                x = x - mu[g]
            return F.layer_norm(x, (x.shape[-1],))

    def _latent(self, B, feat, rows):
        """``(L_lat, stats)`` for the decoded hidden rows ``rows`` (features ``feat``): the EMA
        step (training forwards only), the teacher's targets at those rows, the loss and detached
        collapse monitors -- ``lat_std`` (mean over dims of the targets' std across tokens; 0 is
        collapse), ``lat_erank`` / ``pred_erank`` (effective rank of the targets / predictions)
        and, for ``proto``, ``t_ppl`` (perplexity of the teacher's pre-Sinkhorn marginal over
        prototypes), ``s_ppl`` (the student's), ``q_ent`` (mean entropy of a teacher code)."""
        if self.training and torch.is_grad_enabled():
            ema_update(self.teacher, self, self._teacher_parts,
                       ema_momentum(self.ema, getattr(self, "mask_step", None), self.ema_steps))
        t = self.latent_targets(B)[rows]
        stats = {"lat_std": t.std(0).mean().detach(), "lat_erank": effective_rank(t)}
        if self.latent == "capi":
            # The clustering: prototypes on the L2-normalised teacher tokens, Sinkhorn per plane; its
            # own cross-entropy trains only them (the teacher is detached). Then the student's.
            tn = F.normalize(t, dim=-1)
            cl = tn @ F.normalize(self.lat_protos.float(), dim=-1).t()
            with torch.no_grad():
                q = sinkhorn_grouped(cl.detach() / float(self.tau_t), B["plane_id"][rows],
                                     self.film.plane.num_embeddings, self.sk_iters)
                stats["t_ppl"] = perplexity(torch.softmax(cl / float(self.tau_t), -1).mean(0))
                stats["q_ent"] = -(q * torch.log(q.clamp_min(1e-30))).sum(-1).mean()
            clust = -(q * torch.log_softmax(cl / float(self.tau_s), -1)).sum(-1).mean()
            sl = self.lat_out(feat).float() * self.readout_mult / float(self.tau_s)
            logp = torch.log_softmax(sl, -1)
            stats["s_ppl"] = perplexity(logp.detach().exp().mean(0))
            stats["pred_erank"] = effective_rank(sl.detach())
            stats["clust"] = clust.detach()
            return -(q * logp).sum(-1).mean() + clust, stats
        if self.latent == "l2":
            pred = self.lat_out(feat).float()
            stats["pred_erank"] = effective_rank(pred.detach())
            return ((pred - t) ** 2).mean(), stats
        with torch.no_grad():
            tl = self.teacher.lat_head(t, self.readout_mult) / float(self.tau_t)
            q = sinkhorn(tl, self.sk_iters)
            stats["t_ppl"] = perplexity(torch.softmax(tl, -1).mean(0))
            stats["q_ent"] = -(q * torch.log(q.clamp_min(1e-30))).sum(-1).mean()
        sl = self.lat_head(feat, self.readout_mult) / float(self.tau_s)
        logp = torch.log_softmax(sl, -1)
        stats["s_ppl"] = perplexity(logp.detach().exp().mean(0))
        stats["pred_erank"] = effective_rank(sl.detach())
        return -(q * logp).sum(-1).mean(), stats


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
    for k, v in train.items():
        setattr(model, k, v)
    if model.qk_gain not in QK_GAIN_MODES:
        raise ValueError(f"qk_gain={model.qk_gain!r}: one of {QK_GAIN_MODES}")
    if model.qk_gain == "fixed":
        # At build, before DDP registers which parameters take gradients.
        for blk in list(model.enc) + list(model.dec):
            for nm in (blk.qn, blk.kn):
                if nm is not None:
                    nm.weight.requires_grad_(False)
    return model
