"""Strict SDK encoder checkpoint format, not a research-checkpoint converter."""
from dataclasses import asdict
from pathlib import Path
import torch
from .model import EncoderConfig, GulecEncoder
from .composer import mapping_digest
from .assets import tokenizer_contract, codec_from_tokenizer

SCHEMA = "ethosoftlib_gulec_encoder_v1"


def save_encoder(model, path, *, tokenizer):
    contract = tokenizer_contract(tokenizer)
    mapping = mapping_digest(codec_from_tokenizer(tokenizer))
    if model.composer.mapping_sha256 != mapping:
        raise ValueError("model/tokenizer space mapping mismatch")
    torch.save({"schema": SCHEMA, "config": asdict(model.config),
                "tokenizer": contract, "mapping_sha256": mapping,
                "state_dict": model.state_dict()}, Path(path))


def load_encoder(path, *, tokenizer, device="cpu"):
    """Load SDK checkpoints only; validate tokenizer and mapping before weights."""
    data = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError("unsupported Güleç SDK checkpoint schema")
    if data.get("tokenizer") != tokenizer_contract(tokenizer):
        raise ValueError("checkpoint/tokenizer contract mismatch")
    codec = codec_from_tokenizer(tokenizer)
    if data.get("mapping_sha256") != mapping_digest(codec):
        raise ValueError("checkpoint space mapping mismatch")
    model = GulecEncoder(EncoderConfig(**data["config"]), codec)
    model.load_state_dict(data["state_dict"], strict=True)
    return model.to(device).eval()
