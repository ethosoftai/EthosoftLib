"""Source alignment for understanding tasks, never a generation sidecar."""
from dataclasses import dataclass
from .tokenization.whitespace_global_codec import normalize_units


@dataclass(frozen=True)
class AlignedUnit:
    root: tuple
    morph: tuple
    byte_start: int
    byte_end: int
    char_start: int | None
    char_end: int | None


def encode_aligned_batch(tokenizer, documents, codec):
    """Use V4 exact realization to compute offsets, including surface splits.
    Invalid UTF-8 or boundaries inside a codepoint have no character offset.
    Preserve bytes, case and whitespace; fail closed on any mismatch.
    Not a fast production packer: benchmark before large-scale use.
    """
    raw = list(documents)
    if any(not isinstance(x, bytes) for x in raw):
        raise TypeError("bytes required")
    encoded = tokenizer.encode_batch(raw)
    if len(encoded) != len(raw):
        raise ValueError("tokenizer batch mismatch")
    normalized = [normalize_units([(u.root, u.morph) for u in row], codec)
                  for row in encoded]
    from .tokenization.mixed_v4_stream import flatten
    streams = [flatten([u]) for row in normalized for u in row]
    pieces = tokenizer.decode_batch(streams) if streams else []
    if len(pieces) != len(streams):
        raise ValueError("realizer batch mismatch")
    out, cursor = [], 0
    for source, row in zip(raw, normalized):
        chunks = pieces[cursor:cursor + len(row)]
        cursor += len(row)
        if b"".join(chunks) != source or any(not p for p in chunks):
            raise ValueError("non-exact per-unit source alignment")
        boundaries = {}
        try:
            text = source.decode("utf8")
        except UnicodeDecodeError:
            pass
        else:
            p = 0
            boundaries[0] = 0
            for i, char in enumerate(text, 1):
                p += len(char.encode("utf8"))
                boundaries[p] = i
        p, aligned = 0, []
        for (r, m), part in zip(row, chunks):
            end = p + len(part)
            aligned.append(AlignedUnit(r, m, p, end, boundaries.get(p),
                                       boundaries.get(end)))
            p = end
        out.append(tuple(aligned))
    return out
