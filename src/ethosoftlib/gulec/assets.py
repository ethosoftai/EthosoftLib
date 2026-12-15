"""Explicit, versioned external tokenizer assets; no downloads or silent fallback."""
from pathlib import Path
import hashlib
import re
from .tokenization.whitespace_codec import SpaceCodec

ZEMBEREK_COMMIT = "cf13c7c8736724c7ac822b31b347647b0547c1a4"
METADATA_SCHEMA = "gulec_zemberek021_full_morph_v1"
TOKENIZER_SCHEMA = "gulec_mixed_root_control_v4"
MORPH_VOCAB = 337
LEXICAL_VOCAB = 32000
_HEX = re.compile(r"[0-9a-f]{64}")


def tokenizer_contract(tokenizer):
    """Extract the semantic asset contract, rejecting incompatible versions."""
    m = tokenizer.manifest()
    expected = {"schema": TOKENIZER_SCHEMA, "lexical_vocab": LEXICAL_VOCAB,
                "morph_vocab": MORPH_VOCAB, "zemberek": "0.21.0",
                "zemberek_commit": ZEMBEREK_COMMIT}
    for key, value in expected.items():
        if m.get(key) != value:
            raise ValueError(f"incompatible tokenizer {key}: {m.get(key)!r}")
    out = dict(expected)
    out["metadata_schema"] = METADATA_SCHEMA
    for key in ("surface_vocab_sha256", "morph_contract_sha256",
                "realizer_source_sha256"):
        value = m.get(key)
        if not isinstance(value, str) or not _HEX.fullmatch(value):
            raise ValueError(f"invalid tokenizer digest: {key}")
        out[key] = value
    bridge = tokenizer.v1.java
    if getattr(bridge, "metadata_schema", None) != METADATA_SCHEMA:
        raise ValueError("incompatible Nedo morphology metadata")
    return out


def create_tokenizer(vocabulary, morph_vocab, *, root, classes, java=None,
                     expected_contract=None):
    """Use the separately installed, compatible native Nedo 0.2.0 + Java bridge.

    vocabulary must be exact bytes (or a path to them); morph_vocab is the
    checkpoint-specific JSON/dict; root and classes locate external assets.
    No data, jars or vocabulary are distributed by this function.
    """
    try:
        import nedotokenizer
    except ImportError as exc:
        raise ImportError("Install the compatible NedoTokenizer 0.2.0 with the Zemberek 0.21 adapter separately") from exc
    if (getattr(nedotokenizer, "__version__", None) != "0.2.0" or
            not hasattr(nedotokenizer, "GulecZemberekTokenizer")):
        raise ValueError("Güleç requires the versioned Nedo 0.2.0 Zemberek adapter")
    from .tokenization.mixed_tokenizer_v4 import MixedTokenizerV4
    raw = vocabulary if isinstance(vocabulary, bytes) else Path(vocabulary).read_bytes()
    tok = MixedTokenizerV4(raw, morph_vocab, root=root, classes=classes, java=java)
    actual = tokenizer_contract(tok)
    if expected_contract is not None and actual != expected_contract:
        raise ValueError("tokenizer assets do not match expected checkpoint contract")
    return tok


def codec_from_tokenizer(tokenizer):
    tokenizer_contract(tokenizer)
    return SpaceCodec.from_pieces([
        tokenizer.lex.decode_ids([i]) if i >= 3 else b""
        for i in range(LEXICAL_VOCAB)
    ])
