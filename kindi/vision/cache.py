"""An LRU cache of encoded images, so a chat that sends the same screenshot again does not encode it again.

The key is sha256 of the resized pixels (with their size), plus the tower's identity: the file's own digest, or for a
safetensors tower its path and size, and the tower options. Entries are the merger output (any device) and the merged
grid. The capacity is set in bytes (KINDI_IMAGE_CACHE_MB, default 256); a 1,024-token image of a 2,048-wide model in
fp32 takes 8 MB."""
import hashlib
import os
from collections import OrderedDict


def pixel_key(img):
    """sha256 hex of an RGB uint8 image (its shape included)"""
    h = hashlib.sha256()
    h.update(("%dx%dx%d|" % tuple(img.shape)).encode())
    h.update(memoryview(img.tobytes()))
    return h.hexdigest()


def tower_id(T, opt=None):
    src = getattr(T, "source", "") or ""
    try:
        st = os.stat(src)
        base = "%s|%d|%d" % (os.path.abspath(src), st.st_size, int(st.st_mtime))
    except OSError:
        base = "%s|%d|%d" % (src, T.D, T.depth)
    return hashlib.sha256((base + "|" + repr(opt)).encode()).hexdigest()[:16]


class EncodedCache(object):
    def __init__(self, max_bytes=None):
        if max_bytes is None:
            max_bytes = int(float(os.environ.get("KINDI_IMAGE_CACHE_MB", "256")) * 2 ** 20)
        self.max_bytes = int(max_bytes)
        self.d = OrderedDict()
        self.bytes = 0
        self.hits = self.misses = 0

    @staticmethod
    def _size(e):
        return e.numel() * e.element_size()

    def get(self, key):
        v = self.d.get(key)
        if v is None:
            self.misses += 1
            return None
        self.d.move_to_end(key)
        self.hits += 1
        return v

    def put(self, key, emb, grid):
        n = self._size(emb)
        if n > self.max_bytes:
            return
        if key in self.d:
            self.bytes -= self._size(self.d.pop(key)[0])
        self.d[key] = (emb, grid)
        self.bytes += n
        while self.bytes > self.max_bytes:
            _, (e, _) = self.d.popitem(last=False)
            self.bytes -= self._size(e)

    def __len__(self):
        return len(self.d)

    def encode(self, tower_key, img, fn):
        """img: the resized RGB image; fn(img) -> (emb, grid). Returns (emb, grid, hit)."""
        k = tower_key + ":" + pixel_key(img)
        v = self.get(k)
        if v is not None:
            return v[0], v[1], True
        emb, grid = fn(img)
        self.put(k, emb, grid)
        return emb, grid, False
