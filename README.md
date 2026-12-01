# Text Compression Speedrun

Compress 1 MB of Wikipedia text losslessly with a neural network that learns while it codes. The score is the size of the archive plus the size of your code. You get a fixed FLOP budget of 2.5e13, which takes about 2.5 minutes on a laptop CPU.

This is the small-scale version of how the best text compressors work: [nncp](https://bellard.org/nncp/), [cmix](https://github.com/byronknoll/cmix) and tufazip. They predict the next byte with a model, code it with an arithmetic coder, and update the model after every byte. The decoder repeats the same predictions and updates, so no weights are stored.

## Leaderboard

Score = archive bytes + decompressor bytes, for the 1,000,000-byte file `enwik6`. Smaller is better.

| # | total bytes | bits per byte | archive | code | entry | by | date |
|---|---|---|---|---|---|---|---|
| 1 | **335,512** | 2.684 ± 0.020 | 334,952 | 560 | [MLP baseline](records/2026-12-01_mlp-baseline) | vukrosic | 2026-12-01 |

Reference rows: standard compressors on the same file. Their archive only is counted, with no program size.

| compressor | bytes | bits per byte |
|---|---|---|
| gzip -9 | 355,779 | 2.846 |
| zstd --ultra -22 | 300,058 | 2.400 |
| xz -9e | 290,732 | 2.326 |
| bzip2 -9 | 281,323 | 2.251 |
| brotli -q 11 -w 24 | 281,012 | 2.248 |

The baseline beats gzip and loses to the other four. The first milestone is to beat brotli, at 281,012 bytes.

## Quick start

```bash
git clone https://github.com/vukrosic/text-compression-speedrun && cd text-compression-speedrun
pip install torch numpy
python3 eval.py compressor.py --bytes 100000   # first 100,000 bytes: about 15 s
python3 eval.py compressor.py                  # the whole file: about 2.5 min
```

The data ships with the repository as `data/enwik6.xz` (291 KB). eval.py unpacks it on the first run and checks its sha256. You do not need a download or a GPU.

`--bytes 100000` scores only the first 100,000 bytes, which is enough to compare ideas quickly. It also prints the FLOPs projected to the whole file, so you can see whether a model fits the budget before the long run. The first 100,000 bytes are the hardest part of the file for a model that starts from nothing. An idea that helps there may not help on the whole file, so confirm a winner with a full run.

## How it works

A submission is one file, `compressor.py`. It has a class `Compressor` with two methods. `eval.py` drives it the same way when it compresses and when it decompresses:

```python
torch.manual_seed(0); model = Compressor()
for t in range(L):                  # L = 1,000,000 / model.STREAMS steps
    logits = model.predict()        # (STREAMS, 256): logits for the next byte of every stream
    code byte t of every stream with softmax(logits), quantized to integers
    model.observe(bytes)            # (STREAMS,) the true bytes; learn from them if you want
```

- **Streams.** The file is cut into `STREAMS` contiguous pieces that are coded side by side, one batch row each. More streams give bigger batches and fewer steps, but each stream is shorter.
- **Coder.** A 32-bit integer arithmetic coder. Every byte gets at least 1/2^24 of the probability. It costs about 1 byte over the ideal code length (`python3 eval.py --check-coder`).
- **Decoding.** The decoder runs in a fresh process and never sees the original file. It rebuilds the model from seed 0 and calls `predict` and `observe` with the decoded bytes. It must produce exactly the same logits, so the decoded file must match the original byte for byte, or the run fails.
- **FLOPs.** Every PyTorch op inside `predict`, the quantization and `observe` is counted with `common/flops.py` (counter `all-ops-v1`, every op charged). Both directions are counted, and compress and decompress must count the same. The budget is 2.5e13 for both together. The baseline uses 2.23e13.

## The four design decisions

**1. Score = archive + decompressor (Hutter style).**
- The decompressor is `compressor.py` with comments and docstrings removed, compressed with `xz -9e`. The baseline's is 560 bytes.
- `eval.py`, `common/` and the PyTorch install are the same for everyone, so they are not counted.
- Without this rule you could store the text, or weights trained on it, in the code. With it, anything you store is paid for byte for byte. This is the same rule as the Hutter Prize and the Large Text Compression Benchmark.
- In practice the score rewards online learning: a model that starts from random weights and learns from the bytes it has already coded.

**2. FLOP budget = compress + decompress = 2.5e13.**
- An online compressor spends about the same compute in both directions, so both count.
- 2.5e13 takes about 2.5 minutes on an Apple M4 CPU with 4 threads. That is long enough for a 1.8M-parameter MLP to learn a lot of English and Wikipedia markup, and short enough for many experiments a day.
- FLOPs, not seconds, so results compare across machines.

**3. Lossless and deterministic.**
- Floating point gives the same result only when the same ops run in the same order on the same machine. So compress and decompress run on the same machine, each in a fresh process.
- Both use 4 threads, `torch.use_deterministic_algorithms(True)` and seed 0.
- Probabilities are quantized to integers before coding, so the coder itself is exact.
- The decoded file is compared byte for byte with the original.
- An archive made on one machine is not promised to decode on another. Each run decodes on the machine that made it, and `check.py --rerun` repeats both directions.

**4. How this differs from training a language model for a fixed budget.**
- There is no held-out test set: the whole file is the data, and every byte is scored once, by a model that has not seen it yet.
- The model has to actually decode. Its predictions must be reproducible bit for bit, and a model that is good but nondeterministic scores nothing.
- Your code size counts.
- Learning speed from the very first byte matters as much as final quality. A model that learns slowly pays for every early byte.

## Fair play

`eval.py` enforces these rules on every run:

1. **Bytes only through `observe()`.** The decoder process cannot open the original file. `compressor.py` cannot use `open`, `exec`, `eval`, `__import__`, `getattr` or similar.
2. **Imports: `torch` and `math` only.** No numpy, files, network, `torch.hub`, `torch.load`, `torch.compile`, custom kernels or `torch.ops`.
3. **All modeling is PyTorch ops**, so all of it is counted. Your Python code may not turn a tensor value into a Python number: no `.item()`, `.tolist()`, `int(t)`, `float(t)` or `if t:`. A run that does this fails. Python-side work would escape the FLOP count. Library code may do it, for example Adam reading its step counter.
4. **No outside knowledge except what you pay for.** Pretrained weights, dictionaries or text stored in the code are allowed, but they count as decompressor bytes.
5. **No tuning to the decoder's machine.** Thread count and deterministic mode are set by eval.py and may not be changed.

If you find a way around these rules, open an issue instead of a record. Closing a loophole is worth more than using one.

## How to submit a record

1. Copy `compressor.py` to `records/YYYY-MM-DD_short-name/compressor.py` and change it.
2. Run it on the whole file and keep the log:
   ```bash
   python3 eval.py records/YYYY-MM-DD_short-name/compressor.py --record > records/YYYY-MM-DD_short-name/train.log 2>&1
   ```
   This writes `per_item.json`: the bits per byte of each of the 1,000 chunks of 1,000 bytes.
3. Add `submission.json` with name, github, date and device, and a short `README.md` that says what you changed.
4. Run `python3 check.py records/YYYY-MM-DD_short-name --rerun`. It repeats both directions and tells you whether the run is a record.
5. Open a pull request.

**Record rule.** A new record must beat the current best by at least 0.1% of total bytes, and the gain must exceed 2 standard errors of the paired per-chunk difference (`common/stats.py`). The 0.1% floor stops records made by deleting one byte of code. The paired test means the gain must hold across the file, not on a few lucky chunks. Entries that are not records can still go on the leaderboard.

## Ideas

- **Learning rate and optimizer.** A large learning rate early and a smaller one later, a per-layer learning rate, a different optimizer, or several optimizer steps per byte.
- **Streams.** Fewer, longer streams give a better model per byte but cost more steps. Try `STREAMS` of 50, 200 or 250.
- **Architecture.** A small Transformer or a gated recurrent model with a longer context; hashed n-gram context features (the core trick of paq and cmix); mixing the predictions of several small models.
- **Byte statistics as features.** Order-1 and order-2 byte counts, kept as tensors and updated in `observe`, fed into the network as extra inputs.
- **Cheap early bytes.** Something that predicts well before the network has learned anything, such as a count-based model mixed in at the start.
- **Second pass.** Code the first part of a stream, then go back over recent bytes for more updates. The budget is the only limit.

## Prior art

| system | what | enwik9 total (1 GB) |
|---|---|---|
| Hutter Prize | 100 MB enwik8, later 1 GB enwik9, score includes the decompressor, limits on CPU time and memory | fx2-cmix (2024): 110,793,128 bytes |
| Large Text Compression Benchmark (Mahoney) | enwik9, score includes a zip of the decompressor | nncp v3.2: about 107.3 MB; cmix v21: about 108.2 MB |
| nncp (Bellard) | Transformer that learns while it codes, no stored weights; the approach of this track | as above |
| cmix / paq8 | context mixing: thousands of small models mixed by small networks, plus an LSTM | as above |
| tufazip (Tufa Labs, 2026) | 163M-parameter Transformer, 4,096-token vocabulary, learns while it codes, 2 GPUs | about 105.4 MB, reported |

This track keeps the rules that matter (code size counts, lossless round trip, learn while coding) and shrinks the file and compute to the scale of a laptop.

## Files

| file | what |
|---|---|
| `compressor.py` | the baseline, the file you change |
| `eval.py` | coder, compress and decompress loops, FLOP count, fair-play checks, score; do not change |
| `check.py` | checks a record folder and runs the record test |
| `prepare_data.py` | checks `data/enwik6`, or rebuilds it from mattmahoney.net with `--download` |
| `track.json` | file, hash, budget and record rule |
| `common/` | FLOP counter and statistics, shared with the other speedrun tracks |
| `records/` | one folder per entry |

## Data and license

`enwik6` is the first 1,000,000 bytes of [enwik8](https://mattmahoney.net/dc/textdata.html): an English Wikipedia XML dump from March 3, 2006. The text is Wikipedia's (CC BY-SA). sha256 `369b688978f649681136198fb96db14c1616756260c55fb4b65e9bc049552cad`.

The code is MIT licensed (see LICENSE).
