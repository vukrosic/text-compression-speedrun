# MLP baseline: 335,512 bytes (2.684 bits per byte)

A byte-level MLP with 1,845,536 parameters that starts from random weights and learns while it codes.

- Context: the last 16 bytes of the stream, each a learned 32-number vector.
- Network: two hidden layers of 1024 with GELU, 256 logits.
- Learning: one Adam step (learning rate 2e-3, betas 0.9 and 0.99) after every step, on the cross-entropy of that step's 100 predictions.
- Streams: the file is cut into 100 contiguous streams of 10,000 bytes, coded side by side.

| | |
|---|---|
| total | 335,512 bytes = 334,952 archive + 560 decompressor |
| bits per byte | 2.684 ± 0.020 |
| FLOPs | 2.23e13 of 2.5e13 (1.115e13 each direction) |
| time | 64 s compress + 70 s decompress, 2:17 wall, Apple M4 CPU |

It beats gzip -9 (355,779 bytes). It loses to zstd -22 (300,058), xz -9e (290,732), bzip2 -9 (281,323) and brotli -q 11 (281,012). A 1 MB file is short for a model that starts from nothing: it is still learning at the end.
