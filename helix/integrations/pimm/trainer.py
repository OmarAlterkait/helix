"""``FMTrainer`` and the schedules.

The trainer exists because a rank's batch must be exactly ``events_per_gpu`` events (the FM
keeps them apart by ``ev_offset``; a model without that, the denoiser, takes 1); and because muP needs
per-group LR ratios pimm's default optimizer build does not produce. It trains
both of helix's models: the FM (``configs/pimm/fm.py``) and the denoiser built on
an FM run (``configs/pimm/denoise.py``).
"""

from __future__ import annotations

import math
from functools import partial

from torch.optim.lr_scheduler import LambdaLR as _LambdaLR

from pimm.datasets import build_dataset, collate_fn
from pimm.distributed import unwrap_model
from pimm.engines.train import TRAINERS, Trainer
from pimm.utils import comm
from pimm.utils.optimizer import OPTIMIZERS
from pimm.utils.scheduler import SCHEDULERS

from helix.model import schedule as cadence
from helix.model.schedule import param_group_ratios


def events_per_gpu(cfg):
    """``cfg.events_per_gpu`` (default 1): the events one rank's step holds. Above 1 the FM keeps
    them apart by ``ev_offset`` (``CoeffCollect``, ``helix.model.fm.events``); a model without
    that path (the denoiser's labels index one event's tokens) keeps 1."""
    return int(getattr(cfg, "events_per_gpu", None) or 1)


def check_world(cfg, world):
    """Refuse a run whose global batch does not fit its rank count: exactly ``events_per_gpu``
    events per rank (``FMTrainer.build_train_loader``)."""
    k = events_per_gpu(cfg)
    if cfg.batch_size != world * k:
        raise ValueError(
            f"batch_size={cfg.batch_size} over world_size={world} is not events_per_gpu={k} per "
            f"GPU. A per-GPU batch other than the one configured would silently change the step "
            f"(and with events_per_gpu=1 a model without event separation would attend ACROSS "
            f"events). Set batch_size to ranks x events_per_gpu (scripts/submit.sh appends "
            f"batch_size=<nodes x GPUs>; multiply it by events_per_gpu).")


@TRAINERS.register_module()
class FMTrainer(Trainer):
    """pimm's Trainer with what the FM needs, and nothing else.

    Config: ``train = dict(type="FMTrainer")``.

    pimm's own machinery covers everything else — DDP, resume, logging, hooks,
    the loop itself, the training step. What cannot be expressed in config: the
    one-event-per-rank check, muP's param groups, the peak LR's sqrt(world) scaling
    (:func:`scaled_lr`) with the rest of the sde rule (AdamW's beta2 and weight decay, and
    warmup and save spacing in events: :mod:`helix.model.schedule`), the ``"auto"`` cadences
    that follow from the run's step count, a ``CoeffTokenize`` with ``cfg="model"`` -- the
    tokenizer of the FM run a model is built on, known only once the model is
    (:func:`resolve_tokenizer`) -- and a length in events (:meth:`build_train_loader`): an
    ``events`` budget, or a cooldown's ``cooldown_frac`` of the events its ``model.init`` had
    trained on, whose optimizer (LR, betas, weight decay, ``lr_ref_world``) it continues.
    ``optimizer.beta2`` is AdamW's beta2 with beta1 0.9, a scalar a ``key=value`` override can
    set. Besides: no GradScaler under bf16 and an optional timed resume-state save
    (``save_every_minutes``).
    """

    def build_train_loader(self):
        """Refuse a per-GPU batch other than 1.

        pimm's ``batch_size`` is GLOBAL and ``batch_size_per_gpu`` is derived as
        ``batch_size // world_size``. The FM has NO event separation — attention
        runs over whatever tokens it is handed — so a per-GPU batch above 1
        concatenates unrelated events into one token set and silently trains a
        model whose tokens attend across event boundaries. Nothing downstream
        can see that; the loss simply means something else.

        It is easy to hit by accident, because the correct global value tracks
        the GPU count: ``batch_size = 4`` is right on 4 ranks and wrong on 1.
        See docs/ARCHITECTURE.md §7.
        """
        check_world(self.cfg, comm.get_world_size())
        if events_per_gpu(self.cfg) > 1 and not hasattr(unwrap_model(self.model), "make_mask_batch"):
            raise ValueError(f"events_per_gpu={events_per_gpu(self.cfg)}: "
                             f"{type(unwrap_model(self.model)).__name__} has no event separation")
        # Before the loader is built (the only one: evaluate=False builds no val/test loader).
        core = unwrap_model(self.model)
        if resolve_tokenizer(self.cfg.data, getattr(core, "tokenizer", None)):
            self.logger.info(f"tokenizer from the model's FM run: {core.tokenizer}")
        check_tokenizers(self.cfg.data, getattr(core, "fm", core))      # the denoiser's encoder is an FM
        init = self._init_point()
        if init is not None:
            self._continue_optimizer(init)
        data = build_dataset(self.cfg.data.train)
        budget = self._events_budget(init)
        if budget:
            self._set_length(data, budget)
        return self._build_stateful_train_loader(data, partial(collate_fn, mix_prob=self.cfg.mix_prob))

    def _init_point(self):
        """The warm start (``model.init``, :func:`helix.model.checkpoint.init_point`) or None; a
        cooldown schedule refuses to run without one."""
        from helix.model.checkpoint import init_point
        spec = (self.cfg.model or {}).get("init")
        if not spec:
            if (self.cfg.scheduler or {}).get("type") == "WSDCooldownLR" or self.cfg.get("cooldown_frac"):
                raise ValueError("a cooldown branches from a run: model.init=<run>@epoch<k> or <run>@last")
            return None
        return init_point(spec)

    def _continue_optimizer(self, p):
        """The branch continues ``p``'s optimizer: its LR, betas and weight decay at its
        ``lr_ref_world`` (this run's sde rule then maps them to this world size)."""
        oc, mine = dict(p.config.get("optimizer") or {}), self.cfg.optimizer
        for k in ("betas", "beta2"):
            mine.pop(k, None)
        for k in ("lr", "weight_decay", "betas", "beta2"):
            if k in oc:
                mine[k] = oc[k]
        self.cfg.lr_ref_world = p.config.get("lr_ref_world")
        # The branch is built with the init run's architecture (Coeff-FM's ``init``), and reading
        # the branch back ignores ``init``: so its config must carry that architecture itself, or
        # a branch of a non-default width reads back at the default one.
        from helix.model.checkpoint import arch_keys
        arch = {k: v for k, v in (p.config.get("model") or {}).items() if k in arch_keys()}
        self._record(dict(optimizer=dict(mine), lr_ref_world=self.cfg.lr_ref_world, model=arch,
                          init_point=dict(weights=p.weights, epoch=p.epoch, step=p.step, events=p.events)))
        self.logger.info(f"branch from {p.weights} (epoch {p.epoch}, step {p.step}, {p.events} events): "
                         f"its optimizer {dict(mine)} at lr_ref_world {self.cfg.lr_ref_world}")

    def _events_budget(self, init):
        """The run's length in events: ``events``, or ``cooldown_frac`` x the events ``init``
        had trained on; None for a length in epochs."""
        events, frac = self.cfg.get("events"), self.cfg.get("cooldown_frac")
        if events and frac:
            raise ValueError("events and cooldown_frac both set: a run has one length")
        if frac:
            return round(float(frac) * init.events)
        return int(events) if events else None

    def _set_length(self, data, budget):
        """``budget`` events as whole passes over a nested subset of the training split
        (``CoeffTPCDataset``'s ``n_events``): ``epoch = ceil(budget / N)`` passes over the first
        ``round(budget / epoch)`` events of the split's fixed permutation."""
        if self.cfg.data.train.get("n_events") is not None:
            raise ValueError("data.train.n_events and an events budget both set: the budget sets the subset")
        n = len(data)
        epoch = max(1, math.ceil(budget / n))
        keep = min(n, round(budget / epoch))
        if keep < n:
            data._subset(keep, int(self.cfg.data.train.get("subset_seed", 0)))
        self.cfg.epoch = self.max_epoch = epoch
        self.logger.info(f"length {budget} events: {epoch} epoch(s) over {keep} of the split's {n} events")
        self._record(dict(epoch=epoch, train_events=keep, events_budget=budget))

    def _record(self, values):
        """Write what this run derived (its length, a branch's optimizer) into its
        ``resolved_config.json`` -- pimm dumps it before the trainer exists -- so the run reads
        back as it trained (rank 0)."""
        import json
        import os
        if comm.get_rank() != 0:
            return
        path = os.path.join(self.cfg.save_path, "resolved_config.json")
        if not os.path.isfile(path):
            return
        c = json.load(open(path))
        values = dict(values)
        if "model" in values:                       # merged into the model section, not replacing it
            c["model"] = {**(c.get("model") or {}), **values.pop("model")}
        c.update(values)
        with open(path + ".tmp", "w") as f:
            json.dump(c, f, indent=2, default=str)
        os.replace(path + ".tmp", path)

    def build_optimizer(self):
        """Take param groups from the MODEL rather than from name matching.

        pimm's ``build_optimizer`` groups parameters by substring matches against
        ``cfg.param_dicts`` keywords. muP cannot be written that way: the hidden
        group's ``lr / m`` and its compensating ``weight_decay * m`` come from
        the model's width multiplier, not from anything in a parameter's name.
        ``FMModel.param_groups`` already computes them.
        """
        model = unwrap_model(self.model)          # may be DDP-wrapped by build_model
        if not hasattr(model, "param_groups"):
            raise TypeError(
                f"{type(model).__name__} has no param_groups(); FMTrainer exists "
                f"to use it. Use pimm's DefaultTrainer for models without muP.")
        if self.cfg.param_dicts:
            raise ValueError(
                "param_dicts is set, but FMTrainer takes its groups from "
                "model.param_groups(). Keyword matching cannot express muP, and "
                "having both would silently pick one — remove param_dicts.")

        cfg = dict(self.cfg.optimizer)
        if "beta2" in cfg:
            if "betas" in cfg:
                raise ValueError("optimizer: betas and beta2 both set; write beta2 (beta1 is 0.9)")
            cfg["betas"] = (0.9, float(cfg.pop("beta2")))
        base_lr = cfg["lr"] = scaled_lr(cfg.get("lr"), getattr(self.cfg, "lr_ref_world", None),
                                        comm.get_world_size() * events_per_gpu(self.cfg))
        if base_lr != self.cfg.optimizer.get("lr"):
            self.logger.info(f"peak LR {self.cfg.optimizer.get('lr'):g} at {self.cfg.lr_ref_world} "
                             f"ranks -> {base_lr:g} at {comm.get_world_size()}")
        groups = model.param_groups(base_lr, weight_decay=cfg.get("weight_decay"))
        cfg["params"] = groups                    # type/betas/etc still honoured
        opt = OPTIMIZERS.build(cfg)
        kappa = batch_kappa(self.cfg)
        if kappa is not None:
            self._apply_sde(opt, kappa, cfg.get("betas", ()))
        ratios = param_group_ratios(opt.param_groups, base_lr)
        self.logger.info(
            f"muP param groups: " + ", ".join(
                f"[{i}] {sum(p.numel() for p in g['params'])/1e6:.1f}M "
                f"lr x{r:.3f} wd={g.get('weight_decay')}"
                for i, (g, r) in enumerate(zip(opt.param_groups, ratios))))
        return opt

    def _apply_sde(self, opt, kappa, betas):
        """Every group's beta2 and weight_decay at ``kappa`` times the reference batch
        (:func:`helix.model.schedule.sde_adamw`; beta1 and eps unchanged); each group's own
        values are scaled, so muP's per-group weight decay keeps its ratio."""
        for g in opt.param_groups:
            g["betas"], g["eps"], g["weight_decay"] = cadence.sde_adamw(
                g["betas"], g["eps"], g.get("weight_decay"), kappa)
        g0 = opt.param_groups[0]
        self.logger.info(
            f"sde rule: kappa = {comm.get_world_size()} / {self.cfg.lr_ref_world} = "
            f"{kappa:g}; betas {tuple(betas)} -> "
            f"({g0['betas'][0]:.6g}, {g0['betas'][1]:.6g}), eps {g0['eps']:.6g}, "
            f"weight_decay x{kappa ** 0.5:.6g} -> "
            + ", ".join(f"[{i}] {g.get('weight_decay')!r}" for i, g in enumerate(opt.param_groups)))

    def build_scheduler(self):
        """Resolve the ``"auto"`` cadences, then build as pimm does."""
        self._resolve_cadence()
        return super().build_scheduler()

    def build_scaler(self):
        """No loss scaling under bf16: its exponent range is fp32's, so a scaled loss changes
        no gradient (a power of two in and out, exact) and costs an unscale pass and host syncs
        every step (the profile, 2026-12-03). A disabled ``GradScaler`` keeps pimm's step as it
        is: ``scale`` and ``unscale_`` return at once, ``step`` is ``optimizer.step()``, and its
        empty state loads over a checkpoint's."""
        if self.cfg.enable_amp and self.cfg.amp_dtype == "bfloat16":
            import torch
            self.logger.info("bf16 autocast: no GradScaler (loss scaling disabled)")
            return torch.amp.GradScaler(self.parallel_context.device.type, enabled=False)
        return super().build_scaler()

    def register_hooks(self, hooks):
        """pimm's, plus a :class:`~helix.integrations.pimm.hooks.TimedCheckpointSaver` when
        ``save_every_minutes`` is set, placed after the last checkpoint saver (so before the
        ``StepWatchdog``, whose timer must start after a save)."""
        minutes = getattr(self.cfg, "save_every_minutes", None)
        if minutes:
            hooks = list(hooks)
            at = [i for i, h in enumerate(hooks)
                  if isinstance(h, dict) and str(h.get("type", "")).startswith("CheckpointSaver")]
            hooks.insert(at[-1] + 1 if at else len(hooks),
                         dict(type="TimedCheckpointSaver", minutes=float(minutes)))
            self.logger.info(f"resume-state save every {float(minutes):g} min (model/last)")
        return super().register_hooks(hooks)

    def _total_steps(self):
        """The run's optimizer steps: pimm's own ``iters_per_epoch * epoch``."""
        per_epoch = getattr(self, "_iters_per_epoch", None)
        n = per_epoch() if callable(per_epoch) else len(self.train_loader)
        return int(n) * int(self.cfg.epoch)

    def _resolve_cadence(self):
        """Fill every ``"auto"`` / ``"epoch"`` cadence from the run's actual step count
        (:mod:`helix.model.schedule`).

        A config states intent (epochs, model width), never a step count: that follows from
        the corpus, the split and the GPU count. ``"auto"`` is accepted for the scheduler's
        ``warmup`` and, in every hook, ``save_freq``; ``save_freq="epoch"`` saves once per epoch
        (its steps, ``iters_per_epoch``), so with ``save_iter_checkpoints=True`` every epoch keeps
        an ``iter_N.pth`` that can be probed. Hooks are patched as config and, if pimm has built
        them already, as objects.
        """
        steps = self._total_steps()
        core = unwrap_model(self.model)
        fm = getattr(core, "fm", core)            # the denoiser's encoder is an FM
        kappa = batch_kappa(self.cfg)
        val = {("save_freq", "auto"): (cadence.save_every(steps) if kappa is None else
                                       cadence.sde_steps(cadence.save_every(round(steps * kappa)),
                                                         kappa)),
               ("save_freq", "epoch"): max(1, steps // max(1, int(self.cfg.epoch)))}
        sch = self.cfg.scheduler
        if kappa is None:
            if sch.get("warmup") == "auto":
                sch.warmup = cadence.warmup_steps(steps, fm.d, fm.d_base)
        elif sch.get("warmup") is not None:
            # In events: the warmup a run at lr_ref_world ranks takes over the same events (its
            # "auto" from ITS step count), in this run's steps. The run's own length is in events
            # already (epochs over n_events, or an events budget), and so is a cooldown's.
            ref = (cadence.warmup_steps(round(steps * kappa), fm.d, fm.d_base)
                   if sch.get("warmup") == "auto" else int(sch.get("warmup")))
            sch.warmup = cadence.sde_steps(ref, kappa)
            self.logger.info(f"sde rule: warmup {ref} steps at {self.cfg.lr_ref_world} "
                             f"ranks = {ref * self.cfg.lr_ref_world} events -> {sch.warmup} steps "
                             f"at {comm.get_world_size()}; run {steps} steps "
                             f"= {steps * comm.get_world_size()} events")
        saves = set()
        for h in list(self.cfg.hooks) + list(getattr(self, "hooks", None) or []):
            for (k, word), v in val.items():
                if isinstance(h, dict) and h.get(k) == word:
                    h[k] = v
                    saves.add(v)
                elif not isinstance(h, dict) and getattr(h, k, None) == word:
                    setattr(h, k, v)
                    saves.add(v)
        self.logger.info(f"cadence over {steps} steps: warmup {sch.get('warmup')}, "
                         f"save every {sorted(saves) or None}")


def batch_kappa(cfg):
    """``events per step / lr_ref_world`` (events per step = world x ``events_per_gpu``): the batch
    relative to the one the config's optimizer is written for (the sde rule,
    :mod:`helix.model.schedule`; ``lr_ref_world`` is in events per step, one per rank); None for
    an absolute LR (``lr_ref_world=None``, the denoiser's), which nothing moves."""
    ref = getattr(cfg, "lr_ref_world", None)
    return cadence.sde_kappa(comm.get_world_size() * events_per_gpu(cfg), ref) if ref else None


def scaled_lr(lr, ref_world, world):
    """``lr * sqrt(world / ref_world)``: the peak LR scales as sqrt(batch), and the batch is the
    world size. A config's ``optimizer.lr`` is the LR at ``lr_ref_world`` ranks (fm.py: 3.11e-3 at
    16), so it states one number for any GPU count; ``ref_world=None`` keeps it absolute (the
    denoiser's)."""
    if not ref_world or lr is None:
        return lr
    return lr * (world / float(ref_world)) ** 0.5


def resolve_tokenizer(data, tokenizer):
    """Fill every ``CoeffTokenize`` of ``data`` (the config's ``data`` section, every split)
    whose ``cfg`` is ``"model"`` with ``tokenizer`` (a ``PatchConfig``); returns whether any was.

    A model built on an FM run (``Coeff-Denoise``) must read tokens exactly as that run's
    weights saw them, and the run is a model key that a ``key=value`` override may change; so
    the config names the tokenizer by reference and it is resolved from the built model, never
    written down twice. ``helix.model.checkpoint.tokenizer_config`` resolves the same reference
    when the run is read back.
    """
    from dataclasses import asdict
    hit = False
    for split in (data or {}).values():
        for t in (split.get("transform") or []) if isinstance(split, dict) else []:
            if isinstance(t, dict) and t.get("type") == "CoeffTokenize" and t.get("cfg") == "model":
                if tokenizer is None:
                    raise ValueError("CoeffTokenize cfg='model', but the model has no FM run's tokenizer")
                t["cfg"] = asdict(tokenizer)
                hit = True
    return hit


def check_tokenizers(data, fm):
    """``fm.check_tokenizer`` for every ``CoeffTokenize`` of ``data`` (every split): a model and a
    tokenizer are stated separately in a config, and a model whose slots disagree with the
    tokenizer's would bin values with another band's edges without failing."""
    from helix.model.tokenize import patch_config
    for split in (data or {}).values():
        for t in (split.get("transform") or []) if isinstance(split, dict) else []:
            if isinstance(t, dict) and t.get("type") == "CoeffTokenize":
                fm.check_tokenizer(patch_config(t.get("cfg")))


@SCHEDULERS.register_module()
class WarmupCosineLR(_LambdaLR):
    """Linear warmup over ``warmup`` steps, then a cosine from 1 to ``floor`` at ``total_steps``
    (pimm injects it: ``iters_per_epoch * epoch``). The denoiser's schedule; ``warmup="auto"`` is
    resolved by FMTrainer. A LambdaLR, so each param group keeps its own LR (muP's ratios, the head's own LR)."""

    def __init__(self, optimizer, total_steps, warmup=0, floor=0.02, last_epoch=-1):
        def f(s):
            if s < warmup:
                return (s + 1) / warmup
            p = min(1.0, (s - warmup) / max(1, total_steps - warmup))
            return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * p))

        super().__init__(optimizer=optimizer, lr_lambda=f, last_epoch=last_epoch)


@SCHEDULERS.register_module()
class WSDStableLR(_LambdaLR):
    """Warmup-stable phase: a linear ramp over ``warmup`` STEPS (a config writes ``"auto"``, which
    FMTrainer resolves), then flat. ``total_steps``, which pimm injects (``iters_per_epoch * epoch``),
    is ignored: the stable phase needs no horizon, and a warmup written as a share of it would move
    with the run's length and GPU count."""

    def __init__(self, optimizer, warmup, total_steps=None, last_epoch=-1):
        # total_steps is accepted and ignored: the trainer injects it whether or
        # not it is wanted, and silently dropping it beats failing on a kwarg
        # the caller never set.
        def stable(s):
            return min(1.0, s / warmup) if warmup > 0 else 1.0

        super().__init__(optimizer=optimizer, lr_lambda=stable,
                         last_epoch=last_epoch)


@SCHEDULERS.register_module()
class WSDCooldownLR(_LambdaLR):
    """The cooldown half of warmup-stable-decay: ``lr * max(floor, 1 - sqrt(p))``.

    The stable run commits to no total step count, so it can be extended; the
    decay is a SEPARATE short run started from a stable-phase checkpoint. A
    stable-phase checkpoint is therefore not an annealed model and should not be
    read as one.

    pimm has no equivalent. ``PolyLR`` is ``(1-p)**power``, which is a different
    curve: at p=0.25 this gives 0.500 and PolyLR(power=0.5) gives 0.866.
    ``1 - sqrt(p)`` drops fast and early, which is what a short cooldown wants.
    Warmup, if any, is in absolute steps for the reason given on
    :class:`WSDStableLR`.

    Being a LambdaLR, this scales each param group's own ``base_lr``, so muP's
    per-group ratios survive.
    """

    def __init__(self, optimizer, total_steps, warmup=0, floor=1e-3, last_epoch=-1):
        def wsd(s):
            if warmup and s < warmup:
                return s / warmup
            p = max(0.0, s - warmup) / max(1, total_steps - warmup)
            return max(floor, 1.0 - math.sqrt(min(p, 1.0)))

        super().__init__(optimizer=optimizer, lr_lambda=wsd, last_epoch=last_epoch)
