"""Baseline: a byte-level MLP that starts from random weights and learns while it codes.

Model: the last CONTEXT bytes of a stream, each a learned EMBED-number vector, concatenated, two hidden layers of
WIDTH with GELU, 256 logits. The file is cut into STREAMS contiguous streams coded side by side (one batch row
each). After every step the cross-entropy of the predictions on the true bytes is backpropagated and Adam takes
one step, so every byte is coded by a model that has not seen it yet. 1,845,536 parameters.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import online  # common/online.py: arithmetic coder + driver

STREAMS = 100        # streams coded side by side; must divide 1,000,000
CONTEXT = 16         # bytes of context
EMBED = 32           # numbers per context byte
WIDTH = 1024         # hidden layer width
LR = 2e-3


class Compressor(nn.Module):
    STREAMS = STREAMS

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(257, EMBED)  # 256 = "before the start of the stream"
        self.net = nn.Sequential(nn.Linear(CONTEXT * EMBED, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH), nn.GELU(),
                                 nn.Linear(WIDTH, 256))
        self.opt = torch.optim.Adam(self.parameters(), lr=LR, betas=(0.9, 0.99))
        self.ctx = torch.full((STREAMS, CONTEXT), 256, dtype=torch.long)

    def predict(self):
        self.logits = self.net(self.emb(self.ctx).flatten(1))
        return self.logits.detach()

    def observe(self, x):
        F.cross_entropy(self.logits, x).backward()
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.ctx = torch.cat([self.ctx[:, 1:], x[:, None]], 1)


def compress(data):
    return online.compress(Compressor, data)


def decompress(archive):
    return online.decompress(Compressor, archive)
