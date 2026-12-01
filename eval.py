"""The scorer: arithmetic coder, the compress and decompress loops, the lossless check, the size, the FLOP count
and the fair-play checks. Use it as it is.

    python3 eval.py compressor.py                  # whole file: compress, decompress, check, score (2-3 min)
    python3 eval.py compressor.py --bytes 100000   # first 100,000 bytes only, about 12 s, for experiments
    python3 eval.py records/<run>/compressor.py --record   # whole file, writes per_item.json next to it
    python3 eval.py --reference                    # gzip, bzip2, xz, zstd, brotli on the same file
    python3 eval.py --check-coder                  # round trip of the arithmetic coder on random distributions

A submission is one file, compressor.py, with a class Compressor. The harness drives it the same way in both
directions, one step per position of the streams:

    torch.manual_seed(0); model = Compressor()
    for t in range(L):                        # L = N / model.STREAMS steps
        logits = model.predict()              # (STREAMS, 256): logits of the next byte of every stream
        cdf = quantize(logits)                # integer frequencies, every byte at least 1, sum <= TOTAL
        encode (or decode) byte t of every stream with cdf
        model.observe(bytes)                  # (STREAMS,) the true bytes; the model may learn from them

Stream s is the contiguous slice data[s * L : (s + 1) * L]. The decoder calls predict and observe with the same
bytes in the same order, so it computes the same logits as the encoder, bit for bit: both run in fresh processes
on the same machine with THREADS threads and deterministic algorithms. Every PyTorch op inside predict, quantize
and observe is counted by common/flops.py (counter all-ops-v1), in both directions.

Score: total bytes = archive bytes + decompressor bytes, where the decompressor is compressor.py with comments and
docstrings removed, compressed with xz -9e. Bits per byte = 8 x total bytes / N. The archive is the coder's
output only. This file, common/ and the Python and PyTorch installs are the same for everyone and not counted.
The run fails if the decoded file is not byte-identical to the input.
"""
import argparse
import ast
import builtins
import hashlib
import importlib.util
import io
import json
import lzma
import os
import subprocess
import sys
import time
import tokenize

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "common"))
import flops  # noqa: E402
import stats  # noqa: E402

RULES = json.load(open(os.path.join(ROOT, "track.json")))
DATA = os.path.join(ROOT, "data", "enwik6")
N = RULES["n_bytes"]
SHA256 = RULES["sha256"]
BUDGET = RULES["budget"]
THREADS = 4
CHUNK = 1000  # per-item scores: bits per byte of each 1,000-byte chunk of the file

# ---------------------------------------------------------------- arithmetic coder (integer, 32-bit, exact)
BITS = 32
TOP = (1 << BITS) - 1
HALF = 1 << (BITS - 1)
QUARTER = 1 << (BITS - 2)
TOTAL = 1 << 24  # the frequencies of one distribution sum to at most this (below QUARTER, as the coder needs)


def quantize(logits):
    """(B, 256) logits -> (B, 257) integer cumulative frequencies; every byte gets at least 1 of TOTAL."""
    p = torch.softmax(logits.float(), dim=-1)
    freq = (p * (TOTAL - 256)).floor().long() + 1
    return torch.cat([torch.zeros_like(freq[:, :1]), freq.cumsum(-1)], -1)


class Encoder:
    def __init__(self):
        self.low, self.high, self.pending, self.bits = 0, TOP, 0, []

    def _bit(self, b):
        self.bits.append(b)
        if self.pending:
            self.bits.extend([1 - b] * self.pending)
            self.pending = 0

    def encode(self, cdf, s):
        """cdf: 257 cumulative frequencies, s: the byte."""
        r = self.high - self.low + 1
        self.high = self.low + r * cdf[s + 1] // cdf[256] - 1
        self.low = self.low + r * cdf[s] // cdf[256]
        while True:
            if self.high < HALF:
                self._bit(0)
            elif self.low >= HALF:
                self._bit(1)
                self.low -= HALF
                self.high -= HALF
            elif self.low >= QUARTER and self.high < HALF + QUARTER:
                self.pending += 1
                self.low -= QUARTER
                self.high -= QUARTER
            else:
                break
            self.low, self.high = 2 * self.low, 2 * self.high + 1

    def finish(self):
        self.pending += 1
        self._bit(0 if self.low < QUARTER else 1)
        bits = self.bits + [0] * (-len(self.bits) % 8)
        return np.packbits(np.array(bits, dtype=np.uint8)).tobytes()


class Decoder:
    def __init__(self, data):
        self.bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8)).tolist()
        self.i, self.low, self.high, self.value = 0, 0, TOP, 0
        for _ in range(BITS):
            self.value = 2 * self.value + self._next()

    def _next(self):
        b = self.bits[self.i] if self.i < len(self.bits) else 0
        self.i += 1
        return b

    def decode(self, cdf):
        r = self.high - self.low + 1
        target = ((self.value - self.low + 1) * cdf[256] - 1) // r
        lo, hi = 0, 256  # the largest s with cdf[s] <= target
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if cdf[mid] <= target:
                lo = mid
            else:
                hi = mid
        s = lo
        self.high = self.low + r * cdf[s + 1] // cdf[256] - 1
        self.low = self.low + r * cdf[s] // cdf[256]
        while True:
            if self.high < HALF:
                pass
            elif self.low >= HALF:
                self.low -= HALF
                self.high -= HALF
                self.value -= HALF
            elif self.low >= QUARTER and self.high < HALF + QUARTER:
                self.low -= QUARTER
                self.high -= QUARTER
                self.value -= QUARTER
            else:
                break
            self.low, self.high = 2 * self.low, 2 * self.high + 1
            self.value = 2 * self.value + self._next()
        return s


# ---------------------------------------------------------------- fair play
ALLOWED_IMPORTS = {"torch", "math"}
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr", "setattr",
                "delattr", "input", "breakpoint", "memoryview", "bytes", "bytearray", "id", "hash", "print"}
BANNED_ATTRS = {"tolist", "item", "numpy", "data_ptr", "storage", "untyped_storage", "from_file", "load", "save",
                "set_num_threads", "set_num_interop_threads", "use_deterministic_algorithms", "hub", "ops",
                "library", "utils", "jit", "compile", "cuda", "mps", "backends", "frombuffer", "from_numpy"}


def check_source(path):
    """Static fair-play checks on compressor.py. Returns a list of problems (empty = passes)."""
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    errs = []
    for node in ast.walk(tree):
        where = f"compressor.py line {getattr(node, 'lineno', '?')}"
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_IMPORTS:
                    errs.append(f"{where}: import {a.name}; only torch and math may be imported")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                errs.append(f"{where}: from {node.module} import; only torch and math may be imported")
            for a in node.names:
                if a.name in BANNED_ATTRS or a.name.startswith("_"):
                    errs.append(f"{where}: imports {a.name}")
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            errs.append(f"{where}: uses {node.id}()")
        elif isinstance(node, ast.Attribute):
            if node.attr in BANNED_ATTRS:
                errs.append(f"{where}: uses .{node.attr}")
            if node.attr.startswith("__") and node.attr != "__init__":
                errs.append(f"{where}: uses .{node.attr}")
        elif isinstance(node, ast.Global) or isinstance(node, ast.Nonlocal):
            errs.append(f"{where}: global/nonlocal state")
    names = {n.name for n in tree.body if isinstance(n, ast.ClassDef)}
    if "Compressor" not in names:
        errs.append("compressor.py has no class Compressor")
    return errs


class Meter(flops.Meter):
    """The FLOP counter, plus one check: the model's own code may not turn a tensor value into a Python number
    (.item(), int(t), float(t), `if t:`), so its Python control flow cannot depend on the bytes. Library code
    may (Adam reads its step counter this way)."""

    def __init__(self, path):
        super().__init__()
        self.path = os.path.realpath(path)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func._overloadpacket.__name__ == "_local_scalar_dense":
            f = sys._getframe(1)
            skip = (os.path.realpath(__file__), os.path.realpath(flops.__file__))
            while f is not None and (os.path.realpath(f.f_code.co_filename) in skip or
                                     os.sep + os.path.join("torch", "utils", "_python_dispatch") in f.f_code.co_filename
                                     or f.f_code.co_filename.endswith(os.path.join("torch", "_tensor.py"))):
                f = f.f_back
            if f is not None and os.path.realpath(f.f_code.co_filename) == self.path:
                raise RuntimeError(f"compressor.py line {f.f_lineno}: a tensor value became a Python number; "
                                   "the model's Python code may not depend on the bytes (fair play 4)")
        return super().__torch_dispatch__(func, types, args, kwargs)


def guard_open(protected):
    """In the decompress process, refuse to open the original file (the decoder sees only the archive)."""
    real = builtins.open, io.open, os.open
    bad = os.path.realpath(protected)

    def check(p):
        if isinstance(p, (str, bytes, os.PathLike)) and os.path.realpath(os.fsdecode(p)) == bad:
            raise PermissionError("the decompressor may not read the original file")

    def b_open(file, *a, **k):
        check(file)
        return real[0](file, *a, **k)

    def o_open(path, *a, **k):
        check(path)
        return real[2](path, *a, **k)
    builtins.open = io.open = b_open
    os.open = o_open


# ---------------------------------------------------------------- the two directions
def load_data():
    if not os.path.exists(DATA):  # the repository ships data/enwik6.xz (291 KB); unpack it once
        with lzma.open(DATA + ".xz") as f, open(DATA, "wb") as g:
            g.write(f.read())
    data = open(DATA, "rb").read()
    assert len(data) == N and hashlib.sha256(data).hexdigest() == SHA256, "data/enwik6 differs: rerun prepare_data.py"
    return data


def setup(path, n):
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    spec = importlib.util.spec_from_file_location("compressor", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    torch.manual_seed(0)
    model = mod.Compressor()
    b = model.STREAMS
    assert isinstance(b, int) and n % b == 0, f"STREAMS {b} must divide {n:,}"
    return model, b, n // b


def compress(path, data, archive, n):
    model, b, length = setup(path, n)
    cols = torch.tensor(np.frombuffer(data[:n], dtype=np.uint8).astype(np.int64)).view(b, length).t().contiguous()
    meter, enc = Meter(path), Encoder()
    bits = np.zeros((b, length))
    t0 = time.time()
    for t in range(length):
        with meter.step():
            cdf = quantize(model.predict())
        cdf_l, xs = cdf.tolist(), cols[t].tolist()
        for s in range(b):
            c, x = cdf_l[s], xs[s]
            enc.encode(c, x)
            bits[s, t] = np.log2(c[256] / (c[x + 1] - c[x]))
        with meter.step():
            model.observe(cols[t].clone())
        if t % max(1, length // 10) == 0 or t == length - 1:
            done = (t + 1) * b
            print(f"  compress   {done:9,}/{n:,} bytes  {bits[:, :t + 1].sum() / done:.4f} bits per byte so far  "
                  f"{meter.total:.3g} FLOPs  {time.time() - t0:.0f}s", flush=True)
    with open(archive, "wb") as f:
        f.write(enc.finish())
    return dict(flops=meter.total, seconds=time.time() - t0, bits=bits.reshape(-1).tolist(),
                nonstandard=sorted(meter.report()["nonstandard"]))


def decompress(path, archive, out_path, n):
    blob = open(archive, "rb").read()
    guard_open(DATA)
    guard_open(DATA + ".xz")
    model, b, length = setup(path, n)
    dec, meter = Decoder(blob), Meter(path)
    cols = torch.zeros(length, b, dtype=torch.long)
    t0 = time.time()
    for t in range(length):
        with meter.step():
            cdf = quantize(model.predict())
        cdf_l = cdf.tolist()
        row = torch.tensor([dec.decode(cdf_l[s]) for s in range(b)])
        cols[t] = row
        with meter.step():
            model.observe(row)
        if t % max(1, length // 10) == 0 or t == length - 1:
            print(f"  decompress {(t + 1) * b:9,}/{n:,} bytes  {time.time() - t0:.0f}s", flush=True)
    out = cols.t().contiguous().view(-1).to(torch.uint8).numpy().tobytes()
    return out, dict(flops=meter.total, seconds=time.time() - t0)


def strip_source(src):
    """compressor.py without comments and docstrings: what counts as the decompressor."""
    out, prev = [], tokenize.INDENT
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.COMMENT:
            continue
        if tok.type == tokenize.STRING and prev in (tokenize.INDENT, tokenize.NEWLINE, tokenize.DEDENT):
            continue  # a docstring or a bare string statement
        if tok.type != tokenize.NL:
            prev = tok.type
        out.append(tok)
    return tokenize.untokenize(out)


def decompressor_bytes(path):
    src = strip_source(open(path, encoding="utf-8").read())
    return len(lzma.compress(src.encode("utf-8"), preset=9 | lzma.PRESET_EXTREME))


def child(mode, path, work, n):
    """Runs in a fresh process: python3 eval.py --child compress|decompress compressor.py workdir n."""
    archive = os.path.join(work, "archive.bin")
    if mode == "compress":
        res = compress(path, load_data(), archive, n)
    else:
        out, res = decompress(path, archive, os.path.join(work, "restored"), n)
        with open(os.path.join(work, "restored"), "wb") as f:
            f.write(out)
    with open(os.path.join(work, f"{mode}.json"), "w") as f:
        json.dump(res, f)


def score(path, work, n=N):
    """Compress with compressor.py in a fresh process, decompress in another, compare, measure. n < N scores
    only the first n bytes (experiments, not a record)."""
    path = os.path.abspath(path)
    errs = check_source(path)
    if errs:
        sys.exit("fair play:\n  " + "\n  ".join(errs))
    os.makedirs(work, exist_ok=True)
    for f in ("archive.bin", "restored", "compress.json", "decompress.json"):
        if os.path.exists(os.path.join(work, f)):
            os.remove(os.path.join(work, f))
    for mode in ("compress", "decompress"):
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", mode, path, work, str(n)])
        if r.returncode:
            sys.exit(f"{mode} failed")
    c = json.load(open(os.path.join(work, "compress.json")))
    d = json.load(open(os.path.join(work, "decompress.json")))
    lossless = open(os.path.join(work, "restored"), "rb").read() == load_data()[:n]
    arch, code = os.path.getsize(os.path.join(work, "archive.bin")), decompressor_bytes(path)
    total = arch + code
    # per-item: bits per byte of each 1,000-byte chunk in file order, with the coder overhead and the
    # decompressor spread evenly over all bytes, so their mean is bits per byte exactly
    bits = np.asarray(c["bits"])
    bits += (8 * total - bits.sum()) / n
    per_item = bits.reshape(-1, CHUNK).mean(1) if n % CHUNK == 0 else bits.mean(keepdims=True)
    se = stats.se_of_mean(per_item) if len(per_item) > 1 else 0.0
    dec = RULES["decimals"]
    return dict(total_bytes=total, bpb=round(8 * total / n, 5), bpb_se=round(se, 5),
                bpb_text=stats.fmt(8 * total / n, se, dec), archive_bytes=arch, decompressor_bytes=code,
                n_bytes=n, lossless=lossless, flops=float(f"{c['flops'] + d['flops']:.6g}"),
                compress_flops=float(f"{c['flops']:.6g}"), decompress_flops=float(f"{d['flops']:.6g}"),
                counter=flops.COUNTER, version=RULES["version"], nonstandard_ops=c["nonstandard"],
                compress_seconds=round(c["seconds"], 1), decompress_seconds=round(d["seconds"], 1),
                threads=THREADS, per_item=[round(v, 5) for v in per_item.tolist()])


# ---------------------------------------------------------------- reference rows, coder check
def reference():
    import bz2
    import shutil
    import zlib
    data = load_data()
    rows = [("gzip -9 (zlib)", len(zlib.compress(data, 9))), ("bzip2 -9", len(bz2.compress(data, 9))),
            ("xz -9e", len(lzma.compress(data, preset=9 | lzma.PRESET_EXTREME)))]
    for name, cmd in (("zstd --ultra -22", ["zstd", "--ultra", "-22", "-c", "-q", DATA]),
                      ("brotli -q 11 -w 24", ["brotli", "-q", "11", "-w", "24", "-c", DATA])):
        if shutil.which(cmd[0]):
            rows.append((name, len(subprocess.run(cmd, capture_output=True).stdout)))
        else:
            print(f"{name}: not installed, skipped")
    for name, size in rows:
        print(f"{name:20s} {size:9,} bytes  {8 * size / N:.3f} bits per byte  (archive only)")


def check_coder(n=20000, b=8):
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(n // b, b, 256, generator=g) * torch.rand(n // b, b, 1, generator=g) * 12
    cdfs = [quantize(lg).tolist() for lg in logits]
    syms = [[int(torch.multinomial(torch.softmax(lg[s], -1), 1, generator=g)) for s in range(b)] for lg in logits]
    enc, ideal = Encoder(), 0.0
    for c, ss in zip(cdfs, syms):
        for s in range(b):
            enc.encode(c[s], ss[s])
            ideal += np.log2(c[s][256] / (c[s][ss[s] + 1] - c[s][ss[s]]))
    out = enc.finish()
    dec = Decoder(out)
    assert [[dec.decode(c[s]) for s in range(b)] for c in cdfs] == syms, "coder round trip failed"
    print(f"coder ok: {n:,} symbols, {len(out):,} bytes, ideal {ideal / 8:,.0f} bytes (+{len(out) - ideal / 8:.1f})")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("compressor", nargs="?")
    ap.add_argument("--bytes", type=int, default=N, help="score only the first n bytes (experiments)")
    ap.add_argument("--record", action="store_true", help="whole file; writes per_item.json next to compressor.py")
    ap.add_argument("--reference", action="store_true")
    ap.add_argument("--check-coder", action="store_true")
    a = ap.parse_args()
    if a.reference:
        return reference()
    if a.check_coder:
        return check_coder()
    if not a.compressor:
        ap.error("give a compressor.py")
    n = N if a.record else a.bytes
    name = os.path.basename(os.path.dirname(os.path.abspath(a.compressor))) or "run"
    res = score(a.compressor, os.path.join(ROOT, "out", name), n)
    per_item = res.pop("per_item")
    if a.record:
        with open(os.path.join(os.path.dirname(os.path.abspath(a.compressor)), "per_item.json"), "w") as f:
            json.dump(per_item, f, separators=(",", ":"))
    if n < N:
        res["flops_projected_full_file"] = float(f"{res['flops'] * N / n:.3g}")
    print("result " + json.dumps(res))
    if not res["lossless"]:
        sys.exit("FAIL: the decoded file differs from the input")
    if res["compress_flops"] != res["decompress_flops"]:
        sys.exit("FAIL: compress and decompress counted different FLOPs")
    used = res["flops"] if n == N else res["flops_projected_full_file"]
    if used > BUDGET:
        print(f"OVER BUDGET: {used:.4g} FLOPs for the whole file, the budget is {BUDGET:.3g}")
    else:
        print(f"ok: lossless, {res['total_bytes']:,} bytes ({res['bpb_text']} bits per byte), "
              f"{used:.4g} of {BUDGET:.3g} FLOPs" + ("" if n == N else " (projected to the whole file)"))


if __name__ == "__main__":
    main()
