# MLP baseline: 335,572 bytes (2.685 bits per byte)

A byte-level MLP with 1,845,536 parameters that starts from random weights and learns while it codes, using the arithmetic coder in `common/online.py`.

- Context: the last 16 bytes of the stream, each a learned 32-number vector.
- Network: two hidden layers of 1024 with GELU, 256 logits.
- Learning: one Adam step (learning rate 2e-3, betas 0.9 and 0.99) after every step, on the cross-entropy of that step's 100 predictions.
- Streams: the file is cut into 100 contiguous streams of 10,000 bytes, coded side by side.

| | |
|---|---|
| total | 335,572 bytes = 334,956 archive + 616 decompressor |
| time | 54 s compress + 60 s decompress, Apple M4 CPU, 4 threads |

It beats gzip -9 (355,779 bytes) and loses to bzip2 and xz. A 1 MB file is short for a model that starts from nothing: it is still learning at the end. First scored on 2026-12-01 under the version 1 rules (FLOP budget) at 335,512 bytes; rescored under version 2 with the `compress`/`decompress` interface (+56 bytes: the wrapper code and a 4-byte length header).
