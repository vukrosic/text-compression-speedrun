"""Starting point: bzip2 from the Python standard library. Replace it with any lossless method."""
import bz2


def compress(data):
    return bz2.compress(data, 9)


def decompress(archive):
    return bz2.decompress(archive)
