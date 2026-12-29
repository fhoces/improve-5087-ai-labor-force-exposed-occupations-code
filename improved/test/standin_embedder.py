"""Stand-in for the language model in tests: hashed bag of words (512 dimensions). Not a model of meaning."""
import re, zlib
import numpy as np

DIM = 512


def embed(texts):
    out = np.zeros((len(texts), DIM))
    for i, t in enumerate(texts):
        for w in re.findall(r"[a-z]+", str(t).lower()):
            h = zlib.crc32(w.encode())
            out[i, h % DIM] += 1.0 if (h >> 16) & 1 else -1.0
    return out
