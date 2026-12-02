"""xz (LZMA2) at its strongest preset, from the Python standard library."""
import lzma


def compress(data):
    return lzma.compress(data, preset=9 | lzma.PRESET_EXTREME)


def decompress(archive):
    return lzma.decompress(archive)
