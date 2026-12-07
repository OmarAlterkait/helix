"""helix.model -- the FM, its tokenizer and the denoiser built on it.

The tokenizer lives here because the patch geometry is a property of the model: the token size
(``pw`` wires x ``tt`` ticks), the RoPE time coordinate and the arcsinh normalisation are what
the FM consumes. ``tokenize.assemble`` turns coefficient rows into tokens.

Model attributes are imported lazily (PEP 562): ``helix.model.tokenize`` is pure numpy and must
import without torch (DataLoader workers, the DSP install without ``[torch]``), while ``from
helix.model import build_fm`` still works.
"""

_LAZY = {
    "FMModel": "helix.model.fm",
    "build_fm": "helix.model.fm",
    "hide": "helix.model.mask",
    "draw_mask": "helix.model.mask",
    "Mask": "helix.model.mask",
}

__all__ = sorted(_LAZY) + ["tokenize"]


def __getattr__(name):                     # PEP 562: defer the torch import
    if name in _LAZY:
        import importlib
        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(__all__) | set(globals()))
