# Text Compression Speedrun

Compress 1 MB of Wikipedia text losslessly. Use any method you like. The score is the size of the archive plus the size of your code. Beat the current record.

## Leaderboard

Score = archive bytes + decompressor bytes, for the 1,000,000-byte file `enwik6`. Smaller is better.

| # | total bytes | bits per byte | archive | code | entry | by | date |
|---|---|---|---|---|---|---|---|
| 1 | **281,463** | 2.252 | 281,323 | 140 | [bzip2](records/2026-12-02_bzip2) | vukrosic | 2026-12-02 |
| 2 | 290,896 | 2.327 | 290,732 | 164 | [xz](records/2026-12-02_xz) | vukrosic | 2026-12-02 |
| 3 | 335,572 | 2.685 | 334,956 | 616 | [MLP that learns while it codes](records/2026-12-01_mlp-baseline) | vukrosic | 2026-12-01 |

Reference rows: command-line compressors on the same file, archive only, no program size.

| compressor | bytes | bits per byte |
|---|---|---|
| gzip -9 | 355,779 | 2.846 |
| zstd --ultra -22 | 300,058 | 2.400 |
| xz -9e | 290,732 | 2.326 |
| bzip2 -9 | 281,323 | 2.251 |
| brotli -q 11 -w 24 | 281,012 | 2.248 |

## Quick start

```bash
git clone https://github.com/vukrosic/text-compression-speedrun && cd text-compression-speedrun
pip install torch numpy
python3 eval.py compressor.py --bytes 100000   # first 100,000 bytes, for quick experiments
python3 eval.py compressor.py                  # the whole file
```

The data ships with the repository as `data/enwik6.xz` (291 KB). eval.py unpacks it on the first run and checks its sha256. You do not need a download or a GPU.

## How it works

A submission is one file, `compressor.py`, with two functions:

```python
def compress(data: bytes) -> bytes: ...       # returns the archive
def decompress(archive: bytes) -> bytes: ...  # must return data exactly
```

The starting `compressor.py` is bzip2 in 8 lines. Replace it with anything lossless:
- classic algorithms;
- context mixing;
- a hand-written statistical model;
- a neural network.

`eval.py`:
1. runs `compress` in a fresh process;
2. runs `decompress` in another fresh process that sees only the archive;
3. checks the output byte for byte;
4. measures the size.

The run fails if one byte differs.

**Score = archive + decompressor**, the same rule as the Hutter Prize.
- The decompressor is `compressor.py` with comments and docstrings removed, compressed with `xz -9e`.
- Without this rule you could store the text in the code. With it, anything you store is paid for byte for byte.
- `eval.py`, `common/`, Python, numpy and PyTorch are the same for everyone and are not counted.

**Predict the next byte if you want.** `common/online.py` is an optional, exact arithmetic coder. Give it a model with `predict()` (logits for the next byte) and `observe(byte)` (learn from it), and it does the coding. The decoder replays the same steps, so no weights are stored. This is how nncp and cmix work. [The MLP entry](records/2026-12-01_mlp-baseline/compressor.py) shows how to use it. Check the coder with `python3 eval.py --check-coder`.

**Same machine, both directions.** Floating point gives the same result only when the same ops run in the same order on the same machine. So for a model in PyTorch:
- both directions run on one machine;
- with 4 threads;
- with `torch.use_deterministic_algorithms(True)`;
- after `torch.manual_seed(0)`.

## Fair play

`eval.py` enforces these rules on every run:

1. **The decompressor sees only the archive.** While your code runs it cannot open files outside the Python, numpy and PyTorch installs, write files, start processes or use the network. A Python audit hook enforces this. `open`, `exec`, `eval`, `getattr`, `__import__` and similar are not allowed in `compressor.py`.
2. **Imports:**
   - allowed: the Python standard library, `numpy`, `torch` and `online` (from `common/`);
   - not allowed: modules that read files, start processes, reach the network or load foreign code (`os`, `sys`, `io`, `subprocess`, `socket`, `urllib`, `ctypes`, `importlib` and others; see `DENIED_MODULES` in eval.py).
3. **CPU only, fixed threads.** No `.cuda()`, `torch.load`, `torch.compile`, custom kernels or `torch.ops`, and no changing the thread count.
4. **No outside knowledge except what you pay for.** Dictionaries, pretrained weights or text are allowed inside `compressor.py`, but they count as decompressor bytes.

There is no time limit. Every record is rerun with `check.py --rerun`, so it must finish on a laptop.

If you find a way around these rules, open an issue instead of a record. Closing a loophole is worth more than using one.

## How to submit a record

1. Copy `compressor.py` to `records/YYYY-MM-DD_short-name/compressor.py` and change it.
2. Run it on the whole file and keep the log:
   ```bash
   python3 eval.py records/YYYY-MM-DD_short-name/compressor.py > records/YYYY-MM-DD_short-name/train.log 2>&1
   ```
3. Add `submission.json` with name, github, date and device, and a short `README.md` that says what you changed.
4. Run `python3 check.py records/YYYY-MM-DD_short-name --rerun`. It repeats both directions and tells you whether the run is a record.
5. Open a pull request.

**Record rule.** Beat the current record by at least 0.1% of total bytes (about 280 bytes today). The floor stops records made by deleting one byte of code. The size of a run is the same every time, so there is no statistical test. Entries that are not records can still go on the leaderboard.

## Ideas

- **Tune a classic.** `lzma` with raw filters (`lc`, `lp`, `pb`, dictionary size), or a BWT with a better entropy coder than bzip2's Huffman.
- **Preprocess the text.** Wikipedia XML has many repeated tags and words. A small dictionary or transform before a standard compressor can help, if it costs fewer bytes than it saves.
- **Context mixing.** Order-1 to order-6 byte counts, mixed by a small learned mixer and coded with `common/online.py`: the core of paq and cmix.
- **A model that learns while it codes.** The MLP entry is one; a small Transformer, a recurrent model or a better learning rate schedule may do much better.
- **Mix two models.** A fast count-based one for the first bytes and a network for the rest.

## Prior art

| system | what | enwik9 total (1 GB) |
|---|---|---|
| Hutter Prize | 100 MB enwik8, later 1 GB enwik9, score includes the decompressor, limits on CPU time and memory | fx2-cmix (2024): 110,793,128 bytes |
| Large Text Compression Benchmark (Mahoney) | enwik9, score includes a zip of the decompressor | nncp v3.2: about 107.3 MB; cmix v21: about 108.2 MB |
| nncp (Bellard) | Transformer that learns while it codes, no stored weights | as above |
| cmix / paq8 | context mixing: thousands of small models mixed by small networks, plus an LSTM | as above |
| tufazip (Tufa Labs, 2026) | 163M-parameter Transformer, 4,096-token vocabulary, learns while it codes, 2 GPUs | about 105.4 MB, reported |

This track keeps the rules that matter (code size counts, lossless round trip) and shrinks the file to the scale of a laptop.

## Files

| file | what |
|---|---|
| `compressor.py` | the starting point (bzip2), the file you change |
| `eval.py` | runs both directions, lossless check, size, fair-play checks; do not change |
| `check.py` | checks a record folder and runs the record test |
| `prepare_data.py` | checks `data/enwik6`, or rebuilds it from mattmahoney.net with `--download` |
| `track.json` | file, hash and record rule |
| `common/online.py` | optional arithmetic coder and driver for next-byte models |
| `records/` | one folder per entry |

## Data and license

`enwik6` is the first 1,000,000 bytes of [enwik8](https://mattmahoney.net/dc/textdata.html): an English Wikipedia XML dump from March 3, 2006. The text is Wikipedia's (CC BY-SA). sha256 `369b688978f649681136198fb96db14c1616756260c55fb4b65e9bc049552cad`.

The code is MIT licensed (see LICENSE).
