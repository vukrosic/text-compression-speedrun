# bzip2: 281,463 bytes (2.252 bits per byte)

`bz2.compress(data, 9)` from the Python standard library: the Burrows-Wheeler transform, move-to-front and Huffman coding.

| | |
|---|---|
| total | 281,463 bytes = 281,323 archive + 140 decompressor |
| time | under 1 s each direction |

The best of the standard-library compressors on this file, so it is the record to beat.
