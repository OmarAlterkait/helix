"""pimm config: the supervised denoiser -- a pretrained FM run plus a per-cell head.

Noisy coefficient tokens -> pre-response charge per 2-wire x 16-tick cell, with a presence head
(helix.model.denoise; labels: helix.data.denoise.DenoiseBlocks on the ``cells`` truth). The default
is the categorical head with the linear-amplitude input and conditional charge, chosen by the
full-length d1m comparison (docs/STATUS.md, 2026-11-13):

* the encoder is the FM run ``model.fm`` (default ``$HELIX_EXP/fm_cooldown``, the cooled FM): its architecture, its
  tokenizer (``CoeffTokenize(cfg="model")``, filled by FMTrainer from that run) and, with
  ``model.pretrained=True``, its last weights; ``pretrained=False`` is the from-scratch baseline
  on the same architecture; ``model.freeze_encoder=True`` keeps the encoder fixed;
* ``model.cond_charge``: True (default; charge regressed on charged cells only); False = M6d;
* ``model.lin_amp_scale``: 30 (default) adds the linear amplitude sinh(inp) / S as input
  columns, zero at the start; 0 = the FM's input alone (asinh per slot). On d1m it tightened
  bright charge (64-256k e- hw68 0.033 -> 0.027) at unchanged detection;
* ``model.dist``: the charge head -- ``"cat"`` (default: one categorical over no-charge + 256
  charge bins; needs ``cond_charge=True``), ``"point"`` (squared error) or ``"gauss"`` (learned
  width). Full-length d1m (all labels, `last`), clear / crowded@near 0.1-0.2 MeV and 64-256k e-
  hw68 U/V/Y: point+lin 0.616 / 0.609, 0.027/0.031/0.024; cat+lin 0.601 / 0.591,
  0.015/0.019/0.010; gauss+lin 0.571 / 0.567, 0.018/0.022/0.012;
* presence = q > 25 e- (``_SUPPORT_MIN_Q``: the cells-3 truth's own cut, the evaluation's
  ``--presence-q``), shared by the labels and the model (cat's bin 0);
* encoder LR 3e-3 (muP-scaled), head LR 1e-2 (``model.lr_head``), linear warmup ("auto") then a
  cosine to 2%; 4 epochs (~38k steps at 16 GPUs, the study's 40k);
* label cells drawn from the INPUT alone (``DenoiseBlocks``): every covered cell of 2,000 random
  16-wire x 128-tick blocks, for presence and charge, plus 20,000 of the event's charged cells
  for the charge term alone, which is weighted 2x (``model.charge_weight``). ``DenoiseRows``'
  truth-dependent mix trained presence at that mix's rate, ~2.1 log-odds above the natural one at
  1 x 4 (the haze). Full length at 1 x 4 against it (dn1x4_cat, 4,113 events, 2026-11-29):
  detection tied (LAUC clear 0.1-0.2 MeV +0.0006, 95% -0.0016..+0.0025), calibrated with no
  offset (ECE 0.0004 vs 0.033-0.052), ~15x fewer empty cells above 50 e-; the 16-64k e- charge
  spread wider (4.4/4.7/3.8% vs 3.2/3.6/2.7%, U/V/Y);
* the train split is the FM's identity-hash HOLDOUT; the run's weight is its last checkpoint
  (``model/last``). No in-training evaluation and no best-checkpoint selection: a validation
  loss is comparable within one ``dist`` only, and the scoring below is what decides.

Label efficiency: ``data.train.n_events=N`` trains on a fixed, nested random subset of the train
split (``data.train.subset_seed``); raise ``epoch`` with it, since the length is in epochs. The
evaluation protocol (1,024 events, 16 epochs, 4 ranks) is ``ft_eval.py`` on this base. Scoring is
``python -m helix.eval <this run> --out e.json`` (its ``model/last``; ``--weights best`` reads an
older run's ``model_best.pth``).

    scripts/submit.sh denoise --resources.nnodes 4 [-- key=value ...]
    scripts/submit.sh denoise --run.name denoise_m6dc -- model.cond_charge=True
    scripts/submit.sh denoise --run.name denoise_gauss -- model.cond_charge=True model.dist=gauss
    scripts/submit.sh denoise --run.name denoise_cat -- model.cond_charge=True model.dist=cat
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm.py"]

save_path = str(_root("HELIX_EXP") / "denoise")
epoch = 4

_SUPPORT_MIN_Q = 25.0                                            # e-: presence = q above this

model = dict(
    _delete_=True,
    type="Coeff-Denoise",
    fm=str(_root("HELIX_EXP") / "fm_cooldown"),
    pretrained=True,
    freeze_encoder=False,
    cond_charge=True,
    lr_head=1e-2,
    lin_amp_scale=30.0,
    dist="cat",
    support_min_q=_SUPPORT_MIN_Q,
    charge_weight=2.0,
    compile_blocks=True,
)
optimizer = dict(lr=3e-3)
lr_ref_world = None                     # the denoiser's LR is absolute (fm.py's scales with sqrt(world))
scheduler = dict(_delete_=True, type="WarmupCosineLR", warmup="auto", floor=0.02)

# ---------------------------------------------------------------------------- data
_tokenize = dict(type="CoeffTokenize", part="coeff", cfg="model")
_collect = dict(type="CoeffCollect", part="coeff")
data = dict(
    train=dict(modalities=("coeff", "cells"), cells_columns=("key", "q"), n_events=None, subset_seed=0,
               transform=[_tokenize, dict(type="DenoiseBlocks", part="coeff", n_blocks=2000, n_charged=20000,
                                          support_min_q=_SUPPORT_MIN_Q), _collect]),
)

# ---------------------------------------------------------------------------- hooks
hooks = [                                   # the order is fm.py's, and why
    dict(type="CheckpointLoader"),
    dict(type="HelixProvenance"),
    dict(type="ModelHook"),
    dict(type="IterationTimer", warmup_iter=1),
    dict(type="InformationWriter", log_frequency=50),
    dict(type="FiniteGuard", check_every=100, max_skips=20),
    dict(type="CheckpointSaverIteration", save_freq="auto"),
    dict(type="StepWatchdog", timeout=300),     # a stuck rank dumps its stacks before NCCL's 600 s
]

del _root, _tokenize, _collect, _SUPPORT_MIN_Q
