"""Optional helper for compressors that predict the next byte with a model: an exact integer arithmetic coder and
a driver that codes the file as STREAMS side-by-side streams. It is shared code, not counted in your size, and you
do not have to use it.

    import online
    def compress(data): return online.compress(Model, data)
    def decompress(archive): return online.decompress(Model, archive)

Model() has STREAMS (an int that divides the file length), predict() -> (STREAMS, 256) logits of the next byte of
every stream, and observe(x) with the (STREAMS,) true bytes, where the model may learn. The decoder rebuilds the
model from torch.manual_seed(0) and replays the same predict/observe calls, so it must give the same logits bit for
bit (eval.py runs both directions on one machine with deterministic algorithms). The archive is a 4-byte length
followed by the coder's output.
"""
import numpy as np
import torch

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


def _model(model_cls, n):
    torch.manual_seed(0)
    model = model_cls()
    b = model.STREAMS
    assert isinstance(b, int) and n % b == 0, f"STREAMS {b} must divide {n:,}"
    return model, b, n // b


def compress(model_cls, data, log=True):
    n = len(data)
    model, b, length = _model(model_cls, n)
    cols = torch.tensor(np.frombuffer(data, dtype=np.uint8).astype(np.int64)).view(b, length).t().contiguous()
    enc = Encoder()
    for t in range(length):
        cdf_l, xs = quantize(model.predict()).tolist(), cols[t].tolist()
        for s in range(b):
            enc.encode(cdf_l[s], xs[s])
        model.observe(cols[t].clone())
        if log and (t % max(1, length // 10) == 0 or t == length - 1):
            print(f"  compress   {(t + 1) * b:9,}/{n:,} bytes", flush=True)
    return n.to_bytes(4, "little") + enc.finish()


def decompress(model_cls, archive, log=True):
    n = int.from_bytes(archive[:4], "little")
    model, b, length = _model(model_cls, n)
    dec = Decoder(archive[4:])
    cols = torch.zeros(length, b, dtype=torch.long)
    for t in range(length):
        cdf_l = quantize(model.predict()).tolist()
        row = torch.tensor([dec.decode(cdf_l[s]) for s in range(b)])
        cols[t] = row
        model.observe(row)
        if log and (t % max(1, length // 10) == 0 or t == length - 1):
            print(f"  decompress {(t + 1) * b:9,}/{n:,} bytes", flush=True)
    return cols.t().contiguous().view(-1).to(torch.uint8).numpy().tobytes()


def check_coder(n=20000, b=8):
    """Round trip of the coder on random distributions; prints the overhead over the ideal code length."""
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
