"""Get the file: enwik6, the first 1,000,000 bytes of enwik8 (and of enwik9).

    python3 prepare_data.py              # unpacks data/enwik6.xz (in the repository, 291 KB) and checks the sha256
    python3 prepare_data.py --download   # rebuilds it from the source instead: streams the first ~0.4 MB of
                                         # mattmahoney.net/dc/enwik8.zip and cuts at 1,000,000 bytes

eval.py unpacks data/enwik6.xz by itself, so this script is only needed to check the file or rebuild it.
"""
import hashlib
import json
import lzma
import os
import struct
import sys
import urllib.request
import zlib

ROOT = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(ROOT, "data", "enwik6")
RULES = json.load(open(os.path.join(ROOT, "track.json")))
N, SHA256 = RULES["n_bytes"], RULES["sha256"]
URL = "https://mattmahoney.net/dc/enwik8.zip"


def download():
    req = urllib.request.Request(URL, headers={"User-Agent": "prepare-data"})
    with urllib.request.urlopen(req, timeout=60) as r:
        sig, _, _, method, _, _, _, _, _, name_len, extra_len = struct.unpack("<IHHHHHIIIHH", r.read(30))
        assert sig == 0x04034B50 and method == 8, "enwik8.zip: not a deflate zip entry"
        r.read(name_len + extra_len)
        d, out = zlib.decompressobj(-15), bytearray()
        while len(out) < N:
            chunk = r.read(1 << 16)
            assert chunk, "enwik8.zip ended early"
            out += d.decompress(chunk)
    return bytes(out[:N])


def main():
    data = download() if "--download" in sys.argv else lzma.open(PATH + ".xz").read()
    got = hashlib.sha256(data).hexdigest()
    assert len(data) == N and got == SHA256, f"{len(data):,} bytes, sha256 {got}; want {N:,} bytes, {SHA256}"
    with open(PATH, "wb") as f:
        f.write(data)
    print(f"{PATH}: {N:,} bytes, sha256 {got} ok")


if __name__ == "__main__":
    main()
