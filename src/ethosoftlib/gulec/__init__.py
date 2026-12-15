"""Experimental Güleç architecture SDK, independent of MercanRuntime.

Importing this namespace does not load Torch, Nedo or a JVM.
"""
from importlib import import_module

_EXPORTS = {
    "OrderedComposer": "composer",
    "RaggedBatch": "composer",
    "EncoderConfig": "model",
    "EncoderBatch": "model",
    "EncoderOutput": "model",
    "GulecEncoder": "model",
    "SpaceCodec": "tokenization.whitespace_codec",
    "AlignedUnit": "alignment",
    "encode_aligned_batch": "alignment",
    "create_tokenizer": "assets",
    "codec_from_tokenizer": "assets",
    "tokenizer_contract": "assets",
    "save_encoder": "checkpoint",
    "load_encoder": "checkpoint",
    "EncoderEmbedder": "embedding",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    try:
        value = getattr(import_module("." + _EXPORTS[name], __name__), name)
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            raise ImportError("Güleç model code requires pip install 'ethosoftlib[gulec]'") from exc
        raise
    globals()[name] = value
    return value
