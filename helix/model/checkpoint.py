"""Reading a pimm run: the model it trained, the tokenizer it trained with, and what it was.

A run is pimm's ``save_path``. Everything needed to score it is already there, written by pimm
and by helix's hooks, so nothing is exported or promoted first:

    resolved_config.json     pimm's dump of the config the run trained with: the model section
                             (the architecture, ``build_fm``), the train split's CoeffTokenize cfg
                             (the tokenizer), the corpus (data.train)
    model/last/weights.pth   pimm's split checkpoint: {state_dict}; its step is in
                             model/last/trainer.dcp (``trainer.global_step``). THE weight set
    model/iter_N.pth         pimm's CheckpointSaver with save_iter_checkpoints: {state_dict}, one
                             per save (fm.py: per epoch), the points a cooldown branches from
    provenance.json          HelixProvenance: one record per link (code, corpus identity, step)

``load_run(path)`` takes the run directory (its ``model/last``) or one weight file / the ``last``
directory, and returns a
:class:`Run`: the model in eval mode with the bins it trained with (``bin_edges`` and the
centroid tables are persistent buffers, so they ride in every weight file), the tokenizer's
``PatchConfig``, and the run's provenance.

Two kinds of run, by the model section's ``type``: an FM (``Coeff-FM``, ``configs/pimm/fm.py``)
and a denoiser (``Coeff-Denoise``, ``configs/pimm/denoise.py``), whose model names the FM run it
is built on. A denoiser's architecture and tokenizer are that run's, so reading a denoiser reads
the FM run's ``resolved_config.json`` too (its weights are the denoiser's own).

A TRAINING run warm-starts through this loader: the ``Coeff-FM`` model key ``init``
(``configs/pimm/fm_cooldown.py``; ``<run>@epoch<k>`` or ``<run>@last``, :func:`init_point`) and a
denoiser's encoder from its FM run (:func:`helix.model.denoise.build_denoise`) both read another
run's weights with it.

No pimm import: pimm is needed to write a run, not to read one.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

_CONFIG = "resolved_config.json"


@dataclass
class Run:
    """A trained model and what it was trained with."""
    model: object                   # FMModel or DenoiseModel, eval mode, requires_grad off
    tokenizer: object               # PatchConfig
    config: dict                    # resolved_config.json
    provenance: dict = field(default_factory=dict)


def run_dir(path):
    """The run directory (``save_path``) of ``path``: itself or the nearest ancestor holding
    ``resolved_config.json``."""
    p = os.path.abspath(str(path))
    if not os.path.exists(p):
        raise FileNotFoundError(f"no run or checkpoint at {p}")
    d = p if os.path.isdir(p) else os.path.dirname(p)
    for _ in range(4):
        if os.path.isfile(os.path.join(d, _CONFIG)):
            return d
        d = os.path.dirname(d)
    raise FileNotFoundError(f"{p}: no {_CONFIG} in it or above it -- not inside a pimm run directory")


#: Architecture options removed at the one value the model keeps (:mod:`helix.model.fm`): a run
#: recording that value reads, any other value is refused -- its weights compute something else.
#: RoPE by time AND wire in every layer; muP at base width 128, QK-norm, the MLP at 4 d, the RoPE
#: wavelengths; ``heads`` is ``d / 64`` (checked apart: it depends on ``d``).
RETIRED_ARCH = dict(rope_split=False, wire_rope=True, mup=True, qk_norm=True, d_base=128, ffn_mult=4,
                    lam_t=(8.0, 4336.0), lam_w=(32.0, 2048.0))


def _architecture(m, keys):
    """The keys of the model section ``m`` that are architecture (``keys``), lists as tuples (JSON
    has none). Reading a run needs only its architecture: every other key -- training policy
    (masking, compilation, the warm start ``init``, the bins path: the bins ride in the weights),
    including options since removed -- is ignored. A :data:`RETIRED_ARCH` key at any value but
    the kept one is refused."""
    m = {k: tuple(v) if isinstance(v, list) else v for k, v in m.items()}
    kept = dict(RETIRED_ARCH, heads=int(m.get("d", 1024)) // 64)
    for k, keep in kept.items():
        if k in m and m[k] != keep:
            raise ValueError(f"a run with {k}={m[k]!r}: that option was removed, only {k}={keep!r} "
                             f"builds (helix.model.fm's fixed architecture)")
    return {k: v for k, v in m.items() if k in keys}


def arch_keys():
    """The FM's architecture: the ``FMModel`` constructor's parameters."""
    import inspect

    from helix.model.fm import FMModel
    return set(inspect.signature(FMModel.__init__).parameters) - {"self"}


def model_config(config):
    """``build_fm`` kwargs from a resolved config: the FM's architecture (:func:`_architecture`
    of :func:`arch_keys`)."""
    return _architecture(dict(config["model"]), arch_keys())


def tokenizer_config(config):
    """The ``PatchConfig`` of the train split's ``CoeffTokenize`` -- what the weights saw. A
    ``cfg="model"`` (a denoiser's) is the tokenizer of the FM run its model is built on
    (``helix.integrations.pimm.trainer.resolve_tokenizer`` resolved it the same way)."""
    from helix.model.tokenize import patch_config
    for t in (config.get("data") or {}).get("train", {}).get("transform") or []:
        if isinstance(t, dict) and t.get("type") == "CoeffTokenize":
            if t.get("cfg") == "model":
                return tokenizer_config(_read_config(config["model"]["fm"]))
            return patch_config(t.get("cfg"))
    raise ValueError("the run's config has no CoeffTokenize in data.train.transform")


def build_model(config, n_bins=None):
    """A freshly initialised model of the run's architecture: an FM (no bins), or a denoiser on
    its FM run's architecture (that run's weights NOT loaded). ``n_bins``: the FM's bin count where
    the config does not record it (the bins table sets it when training; :func:`n_bins_of` reads
    it from the weights)."""
    m = dict(config["model"])
    if m.get("type") == "Coeff-Denoise":
        from helix.model.denoise import ARCH_KEYS, build_denoise
        return build_denoise(m["fm"], **_architecture(m, ARCH_KEYS), pretrained=False, compile_blocks=False,
                             n_bins=n_bins)
    from helix.model import build_fm
    arch = model_config(config)
    arch.setdefault("n_bins", n_bins)
    if arch["n_bins"] is None:
        raise ValueError("the run records no n_bins and none was given (n_bins_of its weights)")
    return build_fm(arch)


def n_bins_of(state_dict):
    """The FM's bin count from a state dict of an FM or a denoiser (its ``bin_edges``, K + 1)."""
    for k in ("bin_edges", "fm.bin_edges"):
        if k in state_dict:
            return int(state_dict[k].shape[-1]) - 1
    raise KeyError("no bin_edges in the state dict")


def _read_config(path):
    return json.load(open(os.path.join(run_dir(path), _CONFIG)))


@dataclass(frozen=True)
class InitPoint:
    """Where a branch starts: a run's checkpoint at the end of one of its epochs."""
    run: str                        # the run directory
    weights: str                    # its model/iter_<step>.pth
    epoch: int                      # the epochs it had trained
    step: int                       # its optimizer steps there
    world: int                      # its ranks: one event per rank per step
    config: dict                    # its resolved_config.json

    @property
    def events(self):
        """The events it had trained on."""
        return self.step * self.world


def init_point(spec):
    """``<run>@epoch<k>`` (the end of epoch k) or ``<run>@last`` (the end of the run: its
    ``epoch``) -> :class:`InitPoint`. ``<run>`` is a run directory or a run name under
    ``HELIX_EXP``. The run's saver keeps one ``iter_<N>.pth`` per epoch (``fm.py``), so epoch k
    ends at ``k`` times the first one's step; a checkpoint that is not there is refused (for
    ``@last``: the run has not finished)."""
    run, sep, at = str(spec).rpartition("@")
    m = re.fullmatch(r"epoch(\d+)", at)
    if not sep or not run or not (at == "last" or m):
        raise ValueError(f"model.init={spec!r}: write <run>@epoch<k> or <run>@last")
    if not os.path.isabs(run) and not os.path.exists(run):
        from helix.paths import root
        run = str(root("HELIX_EXP") / run)
    d = run_dir(run)
    config = _read_config(d)
    iters = sorted(int(x.group(1)) for x in (re.fullmatch(r"iter_(\d+)\.pth", f)
                                              for f in os.listdir(os.path.join(d, "model"))) if x)
    if not iters:
        raise FileNotFoundError(f"{d}/model: no iter_<N>.pth (the per-epoch saves a branch starts from)")
    k = int(config["epoch"]) if at == "last" else int(m.group(1))
    step = k * iters[0]
    path = os.path.join(d, "model", f"iter_{step}.pth")
    if k < 1 or not os.path.isfile(path):
        raise FileNotFoundError(f"{spec}: no {path} (epochs saved: {[n // iters[0] for n in iters]})")
    return InitPoint(run=d, weights=path, epoch=k, step=step, world=int(config["batch_size"]), config=config)


def load_run(path, *, device=None, fm=None):
    """A :class:`Run` from a run directory (its ``model/last``), or from one weight file (or
    ``last`` directory) of it. A missing one is an error, never a fallback to another.
    ``fm``: for a denoiser, where its FM run is at this site when the recorded ``model.fm`` (an
    absolute path) has moved -- its architecture and tokenizer are read from there.
    """
    import torch

    rd = run_dir(path)
    config = json.load(open(os.path.join(rd, _CONFIG)))
    if fm is not None:
        config["model"]["fm"] = str(fm)
    p = os.path.abspath(str(path))
    if p == rd:
        p = os.path.join(rd, "model", "last")
        if not os.path.exists(p):
            raise FileNotFoundError(f"{rd}: no model/last")
    kind = os.path.basename(p)
    wfile = os.path.join(p, "weights.pth") if os.path.isdir(p) else p
    blob = torch.load(wfile, map_location="cpu", weights_only=False)
    sd = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    step = blob.get("step") if isinstance(blob, dict) else None
    if step is None and kind == "last":
        step = _dcp_step(os.path.join(p, "trainer.dcp"))
    if step is None:
        m = re.fullmatch(r"iter_(\d+)\.pth", os.path.basename(wfile))
        step = int(m.group(1)) if m else None

    model = build_model(config, n_bins=n_bins_of(sd))
    model.load_state_dict(sd, strict=True)
    tokenizer = tokenizer_config(config)
    getattr(model, "fm", model).check_tokenizer(tokenizer)          # a denoiser's encoder is an FM
    if hasattr(model, "bin_edges") and not torch.isfinite(model.bin_edges).all():
        raise ValueError(f"{wfile}: its bin_edges are unset -- these weights cannot be scored")
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    links = []
    pp = os.path.join(rd, "provenance.json")
    if os.path.exists(pp):
        links = json.load(open(pp))
    last = links[-1] if links else {}
    train = (config.get("data") or {}).get("train", {})
    prov = dict(run=rd, weights=kind, checkpoint=wfile, step=None if step is None else int(step),
                bins=config["model"].get("bins"),
                corpus=dict(data_root=train.get("data_root"), split=train.get("split"),
                            dataset_name=train.get("dataset_name"), holdout=train.get("holdout"),
                            identity=last.get("corpus")),
                code={k: last.get(k) for k in ("helix", "pimm", "pimm_data")}, links=len(links))
    return Run(model=_frozen(model, dev), tokenizer=tokenizer, config=config, provenance=prov)


def _frozen(model, device):
    model.to(device).eval()
    for q in model.parameters():
        q.requires_grad_(False)
    return model


def _dcp_step(trainer_dir):
    """``trainer.global_step`` from a pimm split checkpoint's trainer-state DCP, or None."""
    if not os.path.isdir(trainer_dir):
        return None
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
    state = {"trainer": {"global_step": 0}}
    dcp.load(state, checkpoint_id=trainer_dir, planner=DefaultLoadPlanner(allow_partial_load=True))
    return int(state["trainer"]["global_step"])


def apply_bins(model, bins, *, log=None):
    """Install a bin table onto ``model``. The ONLY caller of ``set_bins``.

    ``bins`` is the mapping ``helix.data.bins`` writes (``helix.data.bins.load``): ``edges``
    required, ``cent_asinh``/``cent_ratio`` optional (``set_bins`` derives what is absent); any
    other key is ignored. When the model already holds finite edges, the largest disagreement is
    reported before overwriting: replacing a checkpoint's own edges with another table's is how a
    model gets evaluated against a grid it never saw.
    """
    import torch

    assert "edges" in bins, f"bin table has no 'edges' (keys: {sorted(bins)})"
    prev = getattr(model, "bin_edges", None)
    if prev is not None and torch.isfinite(prev).all():
        d = (prev.detach().cpu() - torch.as_tensor(bins["edges"], dtype=prev.dtype)).abs().max()
        msg = f"apply_bins: overwriting existing bin_edges, max|delta| = {d:.3e}"
        if d > 0 and log is not None:
            log(msg)
        elif d > 0:
            import warnings
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
    return model.set_bins(bins["edges"], cent_asinh=bins.get("cent_asinh"), cent_ratio=bins.get("cent_ratio"))
