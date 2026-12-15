"""Decoder-free extraction of vMTP full_bag C/S/T (FP32 weights).
Inputs use native V4 root IDs and 0-based morph IDs; no generation heads.
CPU metadata can be cached only for an identical input and mapping.
"""
from dataclasses import dataclass, replace, fields
import hashlib
import json
import torch
from torch import nn
from torch.nn import functional as F
from .tokenization.mixed_v4_stream import flatten
from .tokenization.whitespace_global_codec import normalize_units


def mapping_digest(codec):
    data = [list(codec.old_to_new), list(codec.flags), list(codec.bare),
            list(codec.spaced)]
    return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


def _layout(lengths):
    lens = torch.tensor(lengths, dtype=torch.long)
    offsets = torch.cat((lens.new_zeros(1), lens.cumsum(0)))
    owner = torch.repeat_interleave(torch.arange(len(lens)), lens)
    local = torch.arange(len(owner)) - offsets[owner]
    weights = (1. + local.float() / 16.) * lens[owner].float().rsqrt()
    return offsets, owner, weights


@dataclass(frozen=True)
class RaggedBatch:
    roots: torch.Tensor
    root_offsets: torch.Tensor
    root_weights: torch.Tensor
    morphs: torch.Tensor
    morph_offsets: torch.Tensor
    morph_weights: torch.Tensor
    space_coeff: torch.Tensor
    doc_offsets: torch.Tensor
    mapping_sha256: str

    @classmethod
    def from_documents(cls, documents, codec):
        """CPU collator. Each document is a sequence of native (roots, morphs).
        Global-space normalization can split a surface unit, never truncates.
        Returned doc_offsets count normalized units, not words or BPE IDs.
        """
        roots, morphs, rl, ml, flags, counts = [], [], [], [], [], []
        for doc in documents:
            doc = [(tuple(r), tuple(m)) for r, m in doc]
            flatten(doc)  # strict native V4 grammar/ranges
            units = normalize_units(doc, codec)
            counts.append(len(units))
            for r, m in units:
                rl.append(len(r))
                ml.append(len(m))
                for i in r:
                    y, b = codec.factor_id(i)
                    roots.append(y)
                    flags.append((b - .5) if codec.spaced[y] >= 0 else 0.)
                morphs.extend(m)
        if not counts or not sum(counts):
            raise ValueError("batch must contain at least one content unit")
        ro, owner, rw = _layout(rl)
        mo, _, mw = _layout(ml)
        coeff = torch.zeros(len(rl), dtype=torch.float32).index_add_(
            0, owner, torch.tensor(flags, dtype=torch.float32) * rw)
        n = torch.tensor(counts, dtype=torch.long)
        return cls(torch.tensor(roots, dtype=torch.long), ro, rw,
                   torch.tensor(morphs, dtype=torch.long), mo, mw, coeff,
                   torch.cat((n.new_zeros(1), n.cumsum(0))), mapping_digest(codec))

    def to(self, device, non_blocking=False):
        return replace(self, **{f.name: getattr(self, f.name).to(
            device, non_blocking=non_blocking) for f in fields(self)
            if isinstance(getattr(self, f.name), torch.Tensor)})


class OrderedComposer(nn.Module):
    """T-free ordered C/S, paired-space input factorization and weighted bags.
    Fresh initialization, not an automatic import of decoder checkpoints.
    FP32 parameters are required; BF16 autocast outside CST is supported.
    """
    def __init__(self, dim, codec):
        super().__init__()
        if dim <= 0 or len(codec.old_to_new) != 32000:
            raise ValueError("invalid dimension or V4 vocabulary")
        for i in range(32000):
            if codec.restore_id(*codec.factor_id(i)) != i:
                raise ValueError("non-invertible space mapping")
        self.mapping_sha256 = mapping_digest(codec)
        self.lexical = nn.Embedding(len(codec.bare), dim)
        self.morph = nn.Embedding(337, dim)
        self.space_embedding = nn.Parameter(torch.zeros(dim))
        self.root_norm = nn.RMSNorm(dim)
        self.morph_norm = nn.RMSNorm(dim)
        nn.init.normal_(self.lexical.weight, std=.02)
        nn.init.normal_(self.morph.weight, std=.02)

    def get_extra_state(self):
        return {"schema": "gulec_encoder_cst_v2", "mapping_sha256": self.mapping_sha256}

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("incompatible encoder composer schema or mapping")

    def forward(self, batch, mode="bag"):
        if batch.mapping_sha256 != self.mapping_sha256:
            raise ValueError("batch/model space mapping mismatch")
        if any(p.dtype != torch.float32 for p in self.parameters()):
            raise TypeError("CST V2 requires FP32 weights (use autocast for backbone)")
        if mode not in ("bag", "reference"):
            raise ValueError("unknown CST implementation")
        def reduce(ids, table, offsets, weights):
            if mode == "bag":
                return F.embedding_bag(ids, table, offsets, mode="sum",
                                       per_sample_weights=weights,
                                       include_last_offset=True)
            # Explicit materialized-vector reference; same mathematical function,
            # not the original CUDA Triton reduction or a bitwise parity claim.
            return torch.segment_reduce(F.embedding(ids, table) * weights[:, None],
                                        "sum", lengths=offsets.diff())
        with torch.autocast(self.lexical.weight.device.type, enabled=False):
            r = reduce(batch.roots, self.lexical.weight, batch.root_offsets,
                       batch.root_weights)
            r = self.root_norm(r + batch.space_coeff[:, None] * self.space_embedding)
            if batch.morphs.numel():
                s = reduce(batch.morphs, self.morph.weight, batch.morph_offsets,
                           batch.morph_weights)
            else:
                s = torch.zeros_like(r) + self.morph.weight.reshape(-1)[0] * 0.
            active = (batch.morph_offsets[1:] > batch.morph_offsets[:-1])[:, None]
            return torch.where(active, self.morph_norm(r + s), r)
