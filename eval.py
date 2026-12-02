"""The scorer: runs your compressor in both directions, checks the round trip is lossless and measures the size.
Use it as it is.

    python3 eval.py compressor.py                   # whole file: compress, decompress, check, score
    python3 eval.py compressor.py --bytes 100000    # first 100,000 bytes only, for quick experiments
    python3 eval.py records/<run>/compressor.py     # same; keep the output as train.log for a record
    python3 eval.py --reference                     # gzip, bzip2, xz, zstd, brotli on the same file
    python3 eval.py --check-coder                   # round trip of the arithmetic coder in common/online.py

A submission is one file, compressor.py, with two functions:

    compress(data: bytes) -> bytes        # the archive
    decompress(archive: bytes) -> bytes   # must give back data exactly

Any lossless method is allowed: classic algorithms, hand-written models, neural networks, anything in the
Python standard library, numpy or PyTorch. common/online.py is an optional arithmetic coder for compressors that
predict the next byte.

Each direction runs in a fresh process on the same machine with THREADS PyTorch threads, deterministic algorithms
and torch.manual_seed(0). The decompress process gets only the archive: it cannot read files or use the network.

Score: total bytes = archive bytes + decompressor bytes, where the decompressor is compressor.py with comments and
docstrings removed, compressed with xz -9e. Bits per byte = 8 x total bytes / N. This file, common/ and the
Python, numpy and PyTorch installs are the same for everyone and not counted. The run fails if the decoded file
is not byte-identical to the input.
"""
import argparse
import ast
import hashlib
import io
import json
import lzma
import os
import site
import subprocess
import sys
import time
import tokenize
import types

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "common"))

RULES = json.load(open(os.path.join(ROOT, "track.json")))
DATA = os.path.join(ROOT, "data", "enwik6")
N = RULES["n_bytes"]
SHA256 = RULES["sha256"]
THREADS = RULES["threads"]

# ---------------------------------------------------------------- fair play
# Imports: the Python standard library, numpy, torch and common/online.py, except modules that read files, start
# processes, reach the network or load foreign code.
DENIED_MODULES = {
    "os", "sys", "io", "_io", "builtins", "importlib", "pkgutil", "runpy", "zipimport", "imp", "site", "ctypes",
    "subprocess", "multiprocessing", "concurrent", "threading", "_thread", "signal", "pty", "pdb", "code", "codeop",
    "shutil", "pathlib", "glob", "tempfile", "fileinput", "linecache", "tokenize", "inspect", "gc", "mmap",
    "socket", "ssl", "select", "selectors", "socketserver", "asyncio", "urllib", "http", "ftplib", "smtplib",
    "poplib", "imaplib", "telnetlib", "nntplib", "xmlrpc", "webbrowser", "email", "mailbox", "sqlite3", "dbm",
    "shelve", "zipfile", "tarfile", "ensurepip", "venv", "distutils", "sysconfig", "platform", "resource",
}
ALLOWED_MODULES = (set(sys.stdlib_module_names) - DENIED_MODULES) | {"torch", "numpy", "online"}
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr", "setattr",
                "delattr", "input", "breakpoint"}
BANNED_ATTRS = {"load", "save", "from_file", "fromfile", "tofile", "memmap", "hub", "ops", "library", "utils",
                "cpp_extension", "jit", "compile", "set_num_threads", "set_num_interop_threads",
                "use_deterministic_algorithms", "cuda", "mps", "backends", "data_ptr", "storage",
                "untyped_storage"}


def check_source(path):
    """Static fair-play checks on compressor.py. Returns a list of problems (empty = passes)."""
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    errs = []
    for node in ast.walk(tree):
        where = f"compressor.py line {getattr(node, 'lineno', '?')}"
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_MODULES:
                    errs.append(f"{where}: import {a.name} is not allowed")
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").split(".")[0] not in ALLOWED_MODULES:
                errs.append(f"{where}: from {'.' * node.level}{node.module or ''} import is not allowed")
            for a in node.names:
                if a.name in BANNED_ATTRS or a.name.startswith("_"):
                    errs.append(f"{where}: imports {a.name}")
        elif isinstance(node, ast.Name) and (node.id in BANNED_NAMES or node.id.startswith("__")):
            errs.append(f"{where}: uses {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr in BANNED_ATTRS:
                errs.append(f"{where}: uses .{node.attr}")
            if node.attr.startswith("__") and node.attr not in ("__init__", "__call__"):
                errs.append(f"{where}: uses .{node.attr}")
    funcs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    funcs |= {t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    for f in ("compress", "decompress"):
        if f not in funcs:
            errs.append(f"compressor.py has no top-level {f}()")
    return errs


GUARD = {"on": False}


def lock_down():
    """In a child process, after the libraries are imported: while compressor.py runs it may not open files outside
    the Python, numpy and PyTorch installs, write files, start processes or use the network. It gets its input only
    as an argument. A Python audit hook enforces this; it cannot be removed once added."""
    allowed = tuple(os.path.realpath(p) + os.sep for p in [sys.prefix, sys.base_prefix, sys.exec_prefix,
                                                           *site.getsitepackages(), site.getusersitepackages()] if p)
    blocked = ("socket.", "subprocess.", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork",
               "ctypes.", "urllib.", "http.", "ftplib.", "smtplib.", "webbrowser.", "pty.", "shutil.", "os.remove",
               "os.rename", "os.mkdir", "os.rmdir", "os.unlink", "os.chdir", "glob.")

    def hook(event, args):
        if not GUARD["on"]:
            return
        if event == "open":
            path, mode, flags = args
            if isinstance(path, int):
                return
            writing = (mode is not None and any(c in str(mode) for c in "wax+")) or (
                mode is None and isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT))
            rp = os.path.realpath(os.fsdecode(path))
            if writing or not rp.startswith(allowed):
                raise PermissionError(f"compressor.py may not open {path}")
        elif event.startswith(blocked):
            raise PermissionError(f"compressor.py may not do {event}")
    sys.addaudithook(hook)


# ---------------------------------------------------------------- the two directions
def load_data():
    if not os.path.exists(DATA):  # the repository ships data/enwik6.xz (291 KB); unpack it once
        with lzma.open(DATA + ".xz") as f, open(DATA, "wb") as g:
            g.write(f.read())
    data = open(DATA, "rb").read()
    assert len(data) == N and hashlib.sha256(data).hexdigest() == SHA256, "data/enwik6 differs: rerun prepare_data.py"
    return data


def warm_up(torch):
    """Some PyTorch modules import more of PyTorch (and make temp folders) the first time they run. Run them once
    before the lock-down so a compressor that uses them is not blocked."""
    w = torch.nn.Linear(4, 4)
    for opt in (torch.optim.Adam, torch.optim.AdamW, torch.optim.SGD, torch.optim.RMSprop, torch.optim.Adagrad):
        o = opt(w.parameters(), lr=1e-3)
        torch.nn.functional.cross_entropy(w(torch.randn(2, 4)), torch.tensor([0, 1])).backward()
        o.step()
        o.zero_grad()


def child(mode, path, work):
    """Runs in a fresh process: python3 eval.py --child compress|decompress compressor.py workdir."""
    import numpy  # noqa: F401  (imported before the lock-down, like the other libraries)
    import torch
    import online  # noqa: F401
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    warm_up(torch)
    src = os.path.join(work, "input.bin" if mode == "compress" else "archive.bin")
    with open(src, "rb") as f:
        blob = f.read()
    with open(path, encoding="utf-8") as f:
        code = compile(f.read(), path, "exec")
    mod = types.ModuleType("compressor")
    mod.__file__ = path
    lock_down()
    GUARD["on"] = True
    exec(code, mod.__dict__)
    torch.manual_seed(0)
    t0 = time.time()
    out = mod.compress(blob) if mode == "compress" else mod.decompress(blob)
    seconds = time.time() - t0
    GUARD["on"] = False
    assert isinstance(out, (bytes, bytearray)), f"{mode}() must return bytes"
    with open(os.path.join(work, "archive.bin" if mode == "compress" else "restored"), "wb") as f:
        f.write(out)
    with open(os.path.join(work, f"{mode}.json"), "w") as f:
        json.dump(dict(seconds=seconds), f)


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


def score(path, work, n=N):
    """Compress in a fresh process, decompress in another, compare, measure. n < N scores only the first n bytes
    (experiments, not a record)."""
    path = os.path.abspath(path)
    errs = check_source(path)
    if errs:
        sys.exit("fair play:\n  " + "\n  ".join(errs))
    data = load_data()[:n]
    os.makedirs(work, exist_ok=True)
    for f in ("input.bin", "archive.bin", "restored", "compress.json", "decompress.json"):
        if os.path.exists(os.path.join(work, f)):
            os.remove(os.path.join(work, f))
    with open(os.path.join(work, "input.bin"), "wb") as f:
        f.write(data)
    for mode in ("compress", "decompress"):
        if mode == "decompress":
            os.remove(os.path.join(work, "input.bin"))
        print(f"{mode} ...", flush=True)
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", mode, path, work])
        if r.returncode:
            sys.exit(f"{mode} failed")
    c = json.load(open(os.path.join(work, "compress.json")))
    d = json.load(open(os.path.join(work, "decompress.json")))
    lossless = open(os.path.join(work, "restored"), "rb").read() == data
    arch, code = os.path.getsize(os.path.join(work, "archive.bin")), decompressor_bytes(path)
    total = arch + code
    return dict(total_bytes=total, bpb=round(8 * total / n, 5), archive_bytes=arch, decompressor_bytes=code,
                n_bytes=n, lossless=lossless, version=RULES["version"], threads=THREADS,
                compress_seconds=round(c["seconds"], 1), decompress_seconds=round(d["seconds"], 1))


# ---------------------------------------------------------------- reference rows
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


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3], sys.argv[4])
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("compressor", nargs="?")
    ap.add_argument("--bytes", type=int, default=N, help="score only the first n bytes (experiments)")
    ap.add_argument("--reference", action="store_true")
    ap.add_argument("--check-coder", action="store_true")
    a = ap.parse_args()
    if a.reference:
        return reference()
    if a.check_coder:
        import online
        return online.check_coder()
    if not a.compressor:
        ap.error("give a compressor.py")
    name = os.path.basename(os.path.dirname(os.path.abspath(a.compressor))) or "run"
    res = score(a.compressor, os.path.join(ROOT, "out", name), a.bytes)
    print("result " + json.dumps(res))
    if not res["lossless"]:
        sys.exit("FAIL: the decoded file differs from the input")
    print(f"ok: lossless, {res['total_bytes']:,} bytes = {res['archive_bytes']:,} archive + "
          f"{res['decompressor_bytes']:,} decompressor ({res['bpb']:.3f} bits per byte), "
          f"{res['compress_seconds']} s compress + {res['decompress_seconds']} s decompress"
          + ("" if a.bytes == N else f" (first {a.bytes:,} bytes only, not a record)"))


if __name__ == "__main__":
    main()
