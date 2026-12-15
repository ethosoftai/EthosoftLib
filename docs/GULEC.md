# Güleç SDK — experimental encoder integration

Architecture source snapshot: d9ce03d69abec9664d98781fbf34641594ca29f1
(Encoder V2 common input and contextual encoder). The portable research
composer/model and Mixed V4 implementation are carried over; SDK glue is
separate. The base SDK retains zero mandatory Python dependencies.

```sh
pip install 'ethosoftlib[gulec]'
```

## Build or train a new encoder

```python
from ethosoftlib.gulec import EncoderConfig, EncoderBatch, GulecEncoder
from ethosoftlib.gulec import create_tokenizer, codec_from_tokenizer

tokenizer = create_tokenizer(
    "surface_vocab_file", "morph_vocab.json",
    root="/path/to/compatible/NedoTokenizer",
    classes="/path/to/compiled/realizer",
)
codec = codec_from_tokenizer(tokenizer)
cfg = EncoderConfig(dim=768, layers=12, heads=12, ff=3072, max_positions=512)
model = GulecEncoder(cfg, codec)
docs = [[(u.root, u.morph) for u in row]
        for row in tokenizer.encode_batch(["Merhaba Türkiye".encode("utf8")])]
batch = EncoderBatch.from_documents(docs, codec, max_positions=cfg.max_positions)
output = model(batch)
print(output.last_hidden_state.shape)
```

The example initializes random parameters, not a pretrained model.
The caller supplies training objectives, optimizer, data and weights.
Use FP32 composer parameters; autocast can be used for the backbone.
Reference CST mode is the default. Bag mode is explicit; long-context
BF16 stability and CUDA performance are not certified by this SDK.

## External assets

Use the compatible **NedoTokenizer 0.2.0** Python package exposing
SurfaceTokenizer and GulecZemberekTokenizer, actual Zemberek 0.21.0
(commit cf13c7c8736724c7ac822b31b347647b0547c1a4), the original 32K native
surface vocabulary and the checkpoint's 337-ID morph-BPE JSON. The
existing ethosoftlib.nedo API alone cannot replace this adapter.
Supply compiled MixedWordRealizer.class (the Java source is package data)
and the compatible dependency jars under the Nedo root. The SDK never
installs executable assets automatically. Check the real tokenizer manifest
and keep all asset hashes with checkpoints. The tokenizer adapter is
experimental, including its platform/Java transport; real raw-input
round-trip and end-to-end parity must be verified on the target platform.

## Save and load, or connect a trained encoder to RAG

```python
from ethosoftlib.gulec import save_encoder, load_encoder, EncoderEmbedder
from ethosoftlib.rag import Index

# Only after training:
save_encoder(model, "encoder.pt", tokenizer=tokenizer)
model = load_encoder("encoder.pt", tokenizer=tokenizer)
index = Index(embedder=EncoderEmbedder(model, tokenizer))
```

SDK checkpoints record config, semantic tokenizer digests and invertible
space mapping digest; loading uses weights_only and strict state checks.
Existing research checkpoints are NOT automatically compatible. No pretrained
checkpoint, vocabulary, datasets or experiment logs are published here.
Mean pooling alone does not establish semantic retrieval quality.

## Scope and validation

This is an encoder-first integration. vMTP causal decoder, parallel count
and slot generation, async realizer fast path, task-specific trainers,
translation and speech are not included. No claim of Mercan native
inference compatibility or pretrained model availability.

CPU tests exercise the frozen composer/model, masks, padding, gradients,
state validation and lazy imports. They use synthetic pieces only in unit
tests, not as production tokenizer assets. Real external tokenizer assets,
GPU/long-context and quality validation remain separate gates.
