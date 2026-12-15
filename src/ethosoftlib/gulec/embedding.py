"""Encoder pooling adapter (no claim of trained semantic retrieval quality)."""
import torch
from .assets import codec_from_tokenizer
from .composer import mapping_digest
from .model import EncoderBatch


class EncoderEmbedder:
    """Expose caller-supplied encoder weights through the RAG embedder protocol."""
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.codec = codec_from_tokenizer(tokenizer)
        if model.composer.mapping_sha256 != mapping_digest(self.codec):
            raise ValueError("model/tokenizer space mapping mismatch")

    @torch.inference_mode()
    def embed(self, texts):
        texts = list(texts)
        if not texts:
            return []
        if any(not isinstance(text, str) or not text for text in texts):
            raise ValueError("nonempty text strings required")
        documents = [[(unit.root, unit.morph) for unit in row]
                     for row in self.tokenizer.encode_batch([t.encode("utf8") for t in texts])]
        if len(documents) != len(texts) or any(not row for row in documents):
            raise ValueError("invalid tokenizer output")
        batch = EncoderBatch.from_documents(documents, self.codec,
                                             max_positions=self.model.config.max_positions)
        device = next(self.model.parameters()).device
        return self.model(batch.to(device)).mean_pool().cpu().tolist()
