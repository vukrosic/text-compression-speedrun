"""Check a record folder before opening a pull request, and say whether it beats the current record.

    python3 check.py records/<date>_<name>            # file checks, fair-play checks, record test (seconds)
    python3 check.py records/<date>_<name> --rerun    # also compresses and decompresses again

A record needs a total at least min_gain_fraction (0.1%) smaller than the current best record. The size of a run is
the same every time, so there is no statistical test.
"""
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import eval as ev  # noqa: E402

RULES = ev.RULES


def result_of(folder):
    lines = [l for l in open(os.path.join(folder, "train.log"), encoding="utf-8") if l.startswith("result ")]
    if not lines:
        raise ValueError(f"{folder}/train.log has no 'result {{...}}' line")
    return json.loads(lines[-1][len("result "):])


def check(folder, rerun=False):
    folder = os.path.abspath(folder)
    errs = [f"missing {f}" for f in RULES["record_files"] if not os.path.exists(os.path.join(folder, f))]
    if errs:
        return errs, None
    sub = json.load(open(os.path.join(folder, "submission.json")))
    errs += [f"submission.json: no {k}" for k in RULES["submission_fields"] if not sub.get(k)]
    path = os.path.join(folder, "compressor.py")
    errs += ev.check_source(path)
    res = result_of(folder)
    want = dict(n_bytes=RULES["n_bytes"], version=RULES["version"], lossless=True, threads=ev.THREADS,
                decompressor_bytes=ev.decompressor_bytes(path))
    errs += [f"train.log: {k} is {res.get(k)!r}, want {v!r}" for k, v in want.items() if res.get(k) != v]
    if res.get("total_bytes") != res.get("archive_bytes", 0) + res.get("decompressor_bytes", 0):
        errs.append("train.log: total_bytes is not archive_bytes + decompressor_bytes")
    if rerun and not errs:
        print("rerunning: compress, decompress, compare ...", flush=True)
        r = subprocess.run([sys.executable, os.path.join(ROOT, "eval.py"), path], capture_output=True, text=True)
        new = [l for l in r.stdout.splitlines() if l.startswith("result ")]
        if r.returncode or not new:
            errs.append("rerun failed:\n" + r.stdout[-2000:] + r.stderr[-2000:])
        else:
            again = json.loads(new[0][len("result "):])
            if again["total_bytes"] != res["total_bytes"] or not again["lossless"]:
                errs.append(f"rerun: {again['total_bytes']:,} bytes (lossless {again['lossless']}), "
                            f"train.log says {res['total_bytes']:,}")
            else:
                print(f"rerun matches: {again['total_bytes']:,} bytes, lossless")
    return errs, res


def best_record(exclude):
    best = None
    recs = os.path.join(ROOT, "records")
    for name in sorted(os.listdir(recs)):
        f = os.path.join(recs, name)
        if os.path.realpath(f) == os.path.realpath(exclude) or not os.path.exists(os.path.join(f, "train.log")):
            continue
        res = result_of(f)
        if best is None or res["total_bytes"] < best[1]["total_bytes"]:
            best = (name, res)
    return best


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    folder = sys.argv[1]
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}_[a-z0-9-]+", os.path.basename(os.path.normpath(folder))):
        print("note: name the folder records/YYYY-MM-DD_short-name")
    errs, res = check(folder, "--rerun" in sys.argv)
    if errs:
        sys.exit("FAIL\n  " + "\n  ".join(errs))
    print(f"checks pass: {res['total_bytes']:,} bytes = {res['archive_bytes']:,} archive + "
          f"{res['decompressor_bytes']:,} decompressor, {res['bpb']:.3f} bits per byte")
    best = best_record(folder)
    if best is None:
        print("no earlier record: this is the first one")
        return
    name, bres = best
    cut = 1 - res["total_bytes"] / bres["total_bytes"]
    need = RULES["min_gain_fraction"]
    print(f"current record {name}: {bres['total_bytes']:,} bytes. This run: {cut:+.3%} bytes (needs {need:.1%})")
    print("NEW RECORD" if cut >= need else "not a record (it can still go on the leaderboard as an entry)")


if __name__ == "__main__":
    main()
