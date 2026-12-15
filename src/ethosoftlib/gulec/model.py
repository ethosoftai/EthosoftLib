"""Gulec V2 contextual encoder: native V4 units -> CST -> bidirectional SDPA.

No local generation head, no causal mask, no KV cache. Padded SDPA is the
default; bag and explicit reference share parameters, not numerical guarantees.
"""
from dataclasses import dataclass, replace, fields, asdict
import torch
from torch import nn
from torch.nn import functional as F
from .composer import OrderedComposer, RaggedBatch
from .tokenization.whitespace_global_codec import normalize_units

SPECIALS = {"[CLS]": 1, "[SEP]": 2, "[MASK]": 3}


@dataclass(frozen=True)
class EncoderConfig:
    dim: int = 896
    layers: int = 28
    heads: int = 14
    ff: int = 3456
    max_positions: int = 4096
    cst_mode: str = "reference"
    def __post_init__(self):
        if min(self.dim, self.layers, self.heads, self.ff, self.max_positions) <= 0:
            raise ValueError("positive geometry required")
        if self.dim % self.heads:
            raise ValueError("hidden dimension must divide attention heads")
        if self.cst_mode not in ("bag", "reference"):
            raise ValueError("invalid CST mode")


@dataclass(frozen=True)
class EncoderBatch:
    programs: RaggedBatch
    gather: torch.Tensor
    attention_mask: torch.Tensor
    content_mask: torch.Tensor
    special: torch.Tensor
    lengths: tuple

    @classmethod
    def from_documents(cls, documents, codec, *, max_positions=4096,
                       add_cls=False, add_sep=False):
        """CPU-only packing of native (roots,morphs) and explicit special strings.
        Replace masked spans before calling: no original IDs enter this batch.
        A special uses a constant dummy program then a learned embedding.
        No truncation. Empty sequences require a special or are rejected.
        """
        docs, flags, lengths = [], [], []
        for document in documents:
            row, tags = [], []
            items = list(document)
            if add_cls:
                items.insert(0, "[CLS]")
            if add_sep:
                items.append("[SEP]")
            for item in items:
                if isinstance(item, str):
                    if item not in SPECIALS:
                        raise ValueError("unknown special token")
                    row.append(((3,), ()))
                    tags.append(SPECIALS[item])
                else:
                    roots, morphs = item
                    from .tokenization.mixed_v4_stream import flatten
                    unit = (tuple(roots), tuple(morphs))
                    flatten([unit])  # validate before indexing the codec
                    units = normalize_units([unit], codec)
                    row.extend(units)
                    tags.extend([0] * len(units))
            if not row or len(row) > max_positions:
                raise ValueError("empty or over-capacity encoder sequence")
            docs.append(row)
            flags.extend(tags)
            lengths.append(len(row))
        if not docs:
            raise ValueError("empty encoder batch")
        p = RaggedBatch.from_documents(docs, codec)
        # Normalization is idempotent on native units.
        if p.doc_offsets.diff().tolist() != lengths:
            raise RuntimeError("unit normalization mismatch")
        t = max(lengths)
        gather = torch.zeros((len(docs), t), dtype=torch.long)
        valid = torch.zeros_like(gather, dtype=torch.bool)
        content = torch.zeros_like(valid)
        special = torch.tensor(flags, dtype=torch.long)
        offset = 0
        for i, n in enumerate(lengths):
            gather[i, :n] = torch.arange(offset, offset+n)
            valid[i, :n] = True
            content[i, :n] = special[offset:offset+n] == 0
            offset += n
        return cls(p, gather, valid, content, special, tuple(lengths))

    def to(self, device, non_blocking=False):
        return replace(self, programs=self.programs.to(device, non_blocking),
                       **{f.name: getattr(self, f.name).to(device, non_blocking=non_blocking)
                          for f in fields(self)
                          if isinstance(getattr(self, f.name), torch.Tensor)})


class EncoderBlock(nn.Module):
    """Same pre-RMSNorm, QKV and GELU geometry as vMTP; noncausal attention."""
    def __init__(self, c):
        super().__init__()
        self.heads = c.heads
        self.n1 = nn.RMSNorm(c.dim)
        self.n2 = nn.RMSNorm(c.dim)
        self.qkv = nn.Linear(c.dim, 3*c.dim, bias=False)
        self.o = nn.Linear(c.dim, c.dim, bias=False)
        self.ff = nn.Sequential(nn.Linear(c.dim, c.ff), nn.GELU(),
                                nn.Linear(c.ff, c.dim))

    def forward(self, x, key_mask, valid):
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(
            b, t, 3, self.heads, d//self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask,
                                           dropout_p=0., is_causal=False)
        x = x + self.o(a.transpose(1, 2).reshape(b, t, d))
        x = x + self.ff(self.n2(x))
        return x.masked_fill(~valid[..., None], 0.)


@dataclass
class EncoderOutput:
    last_hidden_state: torch.Tensor
    attention_mask: torch.Tensor
    content_mask: torch.Tensor

    def mean_pool(self, normalize=True):
        """Pool content only; special-only sequences return zero, not NaN."""
        mask = self.content_mask[..., None]
        x = (self.last_hidden_state.float() * mask).sum(1) / mask.sum(1).clamp_min(1)
        return F.normalize(x, dim=-1) if normalize else x


class GulecEncoder(nn.Module):
    def __init__(self, config, codec):
        super().__init__()
        self.config = config
        self.composer = OrderedComposer(config.dim, codec)
        self.special = nn.Embedding(len(SPECIALS)+1, config.dim)
        self.pos = nn.Embedding(config.max_positions, config.dim)
        self.blocks = nn.ModuleList(EncoderBlock(config) for _ in range(config.layers))
        self.norm = nn.RMSNorm(config.dim)
        nn.init.normal_(self.special.weight, std=.02)
        nn.init.normal_(self.pos.weight, std=.02)

    def get_extra_state(self):
        # Execution mode can change without altering learned parameters; changing
        # geometry/schema cannot silently load a checkpoint.
        c = asdict(self.config)
        c.pop("cst_mode")
        return {"schema": "gulec_context_encoder_v2", "geometry": c}

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("incompatible contextual encoder geometry/schema")

    def forward(self, batch, *, cst_mode=None):
        if max(batch.lengths) > self.config.max_positions:
            raise ValueError("encoder position capacity exceeded")
        mode = self.config.cst_mode if cst_mode is None else cst_mode
        h = self.composer(batch.programs, mode=mode)
        h = torch.where((batch.special != 0)[:, None], self.special(batch.special), h)
        x = h[batch.gather] + self.pos(torch.arange(batch.gather.shape[1], device=h.device))
        valid = batch.attention_mask
        x = x.masked_fill(~valid[..., None], 0.)
        # All rows have >=1 valid key. For equal lengths pass no mask so SDPA
        # can select the efficient kernel. No GPU data-dependent host read.
        key_mask = None if min(batch.lengths) == max(batch.lengths) else valid[:, None, None, :]
        for block in self.blocks:
            x = block(x, key_mask, valid)
        return EncoderOutput(self.norm(x).masked_fill(~valid[..., None], 0.),
                             valid, batch.content_mask)
