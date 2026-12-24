"""Native tokenizer acceleration (kindi/fasttok.c). The tokenizer modules keep their pure-Python encoders as the
reference and the fallback; each one asks native_for() for a NativeTok and uses it when there is one.

The native encoder returns exactly the ids of the Python encoder (tests/test_fasttok.py compares them on a corpus, on
random strings and on rendered chat prompts). It is skipped, with no change in behavior, when

  * KINDI_FASTTOK=0, or
  * no C compiler can build the library (gcc or clang; KINDI_CC overrides), or
  * the tokenizer's tables fail the build checks (a merge whose pieces are not all in the vocabulary, special
    tokens that SentencePiece's sequential split would treat differently from one scan), or
  * the text cannot be written as UTF-8 (a lone surrogate) or the native call reports an anomaly.

The library is built with no -march flags (AVX2 is a run-time-dispatched function inside it), into KINDI_CPU_CACHE
(default ~/.cache/kindi), keyed by source, compiler and flags. Unicode classes come from this interpreter's own
unicodedata, so they are the classes the Python tokenizers see.

Long prompts: the text is cut at checkpoints (a newline that ends a pre-token, no special token across it) and the
pieces are encoded on KINDI_FASTTOK_THREADS threads (default min(8, CPUs)) above KINDI_FASTTOK_PAR_MIN bytes
(default 65536). The last few encoded prompts are kept; a prompt that starts with an earlier one (an agent that
resends its conversation plus a new turn) re-encodes only from the last checkpoint inside the shared prefix.
KINDI_FASTTOK_REUSE=0 turns that off."""
import bisect
import ctypes
import glob
import hashlib
import itertools
import os
import platform
import shutil
import subprocess
import sys
import threading
import unicodedata
from array import array

HERE = os.path.dirname(os.path.abspath(__file__))
FAM = {"qwen35": 0, "p3": 1, "dsv41": 2, "gpt4o": 3, "pixtral": 4, "gemma4": 5, "spm": 6}
F_L, F_M, F_N, F_P, F_S, F_UP, F_LO, F_PYSP, F_WSA, F_WSB = (1 << i for i in range(10))
INTERNAL_MASK = (1 << 63) - 1
REUSE_MIN = 4096          # bytes: shorter prompts are not worth a checkpoint scan
HISTORY = 4

_lock = threading.Lock()
_lib = None
_lib_error = None
_debug = bool(os.environ.get("KINDI_FASTTOK_DEBUG"))


def _log(msg):
    if _debug:
        print("kindi.fasttok: " + msg, file=sys.stderr, flush=True)


def enabled():
    return os.environ.get("KINDI_FASTTOK", "1").strip().lower() not in ("0", "off", "no", "false")


# ------------------------------------------------------------------------------------------ build and load
def _cache_dir():
    d = os.environ.get("KINDI_CPU_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "kindi")
    os.makedirs(d, exist_ok=True)
    return d


def _vcvars():
    """vcvarsall.bat of a Visual Studio (Build Tools) install with the C++ tools, or None"""
    for root in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles")):
        if not root:
            continue
        for year in ("2022", "2019", "2017"):
            for edition in ("BuildTools", "Community", "Professional", "Enterprise"):
                vc = os.path.join(root, "Microsoft Visual Studio", year, edition, "VC")
                p = os.path.join(vc, "Auxiliary", "Build", "vcvarsall.bat")
                if os.path.exists(p) and glob.glob(os.path.join(vc, "Tools", "MSVC", "*", "bin", "Hostx64", "x64", "cl.exe")):
                    return p
    return None


def _compiler():
    """gcc, clang or cc from KINDI_CC or the PATH; on Windows with neither, "msvc:<vcvarsall.bat>" (cl through the
    Visual Studio Build Tools environment)"""
    cc = os.environ.get("KINDI_CC")
    if cc:
        return cc
    for name in ("gcc", "clang", "cc"):
        if shutil.which(name):
            return name
    if os.name == "nt":
        v = _vcvars()
        if v:
            return "msvc:" + v
    return None


def _is_msvc(cc):
    return bool(cc) and str(cc).startswith("msvc:")


def _build_cmd(cc, src, out):
    if _is_msvc(cc):
        return ["cl", "/nologo", "/O2", "/LD", "/Fe:" + out, src]
    cmd = [cc, "-O2", "-fno-strict-aliasing", "-shared"]
    if os.name != "nt":
        cmd += ["-fPIC", "-pthread"]
    extra = os.environ.get("KINDI_FASTTOK_CFLAGS", "").split()
    return cmd + extra + ["-o", out, src] + ([] if os.name == "nt" else ["-lm"])


def _lib_path(cc):
    with open(os.path.join(HERE, "fasttok.c"), "rb") as f:
        src = f.read()
    key = hashlib.sha256(b"\n".join([src, os.name.encode(), platform.machine().encode(), str(cc).encode(),
                                     " ".join(_build_cmd(cc or "cc", "fasttok.c", "x")).encode(),
                                     sys.platform.encode()])).hexdigest()[:16]
    return os.path.join(_cache_dir(), "fasttok-%s.%s" % (key, "dll" if os.name == "nt" else "so"))


def _build(cc, so):
    tmp = "%s.%d.tmp.%s" % (so[:-len(os.path.splitext(so)[1])], os.getpid(), os.path.splitext(so)[1][1:])
    src = os.path.join(HERE, "fasttok.c")
    cmd = _build_cmd(cc, src, tmp)
    _log("building: " + " ".join(cmd))
    if _is_msvc(cc):
        work = os.path.join(_cache_dir(), "fasttok-build-%d" % os.getpid())
        os.makedirs(work, exist_ok=True)
        bat = os.path.join(work, "build.bat")
        with open(bat, "w") as f:
            f.write('@echo off\r\nset "PATH=%%PATH%%;%%ProgramFiles(x86)%%\\Microsoft Visual Studio\\Installer"\r\n'
                    'call "%s" x64 >nul\r\nif errorlevel 1 exit /b 1\r\n'
                    'cl /nologo /O2 /LD /Fo.\\ /Fe:"%s" "%s"\r\n' % (cc[5:], tmp, src))
        r = subprocess.run(["cmd", "/c", bat], cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True)
        shutil.rmtree(work, ignore_errors=True)
        for ext in (".lib", ".exp"):
            try:
                os.unlink(os.path.splitext(tmp)[0] + ext)
            except OSError:
                pass
    else:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    if r.returncode or not os.path.exists(tmp):
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise RuntimeError("build failed: " + (r.stdout or "")[-400:])
    os.replace(tmp, so)


def _unicode_flags():
    """the 0x110000-entry flag table (uint16) from this interpreter's unicodedata and the two modules' space sets"""
    from . import dsv41_tokenizer, inkling2_tokenizer
    ws_a, ws_b = dsv41_tokenizer._WS, inkling2_tokenizer._WS
    ident = hashlib.sha1(repr((unicodedata.unidata_version, sorted(ws_a), sorted(ws_b), sys.version_info[:2])).encode()
                         ).hexdigest()[:12]
    path = os.path.join(_cache_dir(), "fasttok-uni-%s.bin" % ident)
    try:
        with open(path, "rb") as f:
            data = f.read()
        if len(data) == 2 * 0x110000:
            return data
    except OSError:
        pass
    by_cat = {}
    tab = array("H", bytes(2 * 0x110000))
    cat = unicodedata.category
    for cp in range(0x110000):
        c = cat(chr(cp))
        f = by_cat.get(c)
        if f is None:
            f = 0
            first = c[0]
            f |= {"L": F_L, "M": F_M, "N": F_N, "P": F_P, "S": F_S}.get(first, 0)
            if c in ("Lu", "Lt", "Lm", "Lo"):
                f |= F_UP
            if c in ("Ll", "Lm", "Lo"):
                f |= F_LO
            by_cat[c] = f
        tab[cp] = f
    for cp in range(0x110000):
        if chr(cp).isspace():
            tab[cp] |= F_PYSP
    for ch in ws_a:
        tab[ord(ch)] |= F_WSA
    for ch in ws_b:
        tab[ord(ch)] |= F_WSB
    data = tab.tobytes()
    try:
        tmp = "%s.%d.tmp" % (path, os.getpid())
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except OSError:
        pass
    return data


def _load():
    """the loaded library, or None (the reason is in _lib_error)"""
    global _lib, _lib_error
    if _lib is not None or _lib_error is not None:
        return _lib
    with _lock:
        if _lib is not None or _lib_error is not None:
            return _lib
        try:
            assert array("i").itemsize == 4 and array("Q").itemsize == 8 and array("f").itemsize == 4
            cc = _compiler()
            so = os.environ.get("KINDI_FASTTOK_LIB")
            if not so:
                if cc is None:
                    raise RuntimeError("no C compiler (gcc or clang)")
                so = _lib_path(cc)
                if not os.path.exists(so):
                    _build(cc, so)
            lib = ctypes.CDLL(so)
            V, I, I64, U32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_uint32
            lib.ft_set_unicode.argtypes = [V, U32]
            lib.ft_set_unicode.restype = I
            lib.ft_build.argtypes = ([I] * 6 + [ctypes.c_int32, V, V, V, I64, V, V, V, V, V, V, ctypes.c_int32, V, V, V, V,
                                                V, V, V, I, I64, ctypes.c_char_p, I])
            lib.ft_build.restype = V
            lib.ft_destroy.argtypes = [V]
            lib.ft_encode.argtypes = [V, V, I64, ctypes.c_int32, I, I, I, V]
            lib.ft_encode.restype = I
            lib.ft_result_free.argtypes = [V]
            lib.ft_common_prefix.argtypes = [V, I64, V, I64]
            lib.ft_common_prefix.restype = I64
            lib.ft_set_param.argtypes = [I, I64]
            lib.ft_set_simd.argtypes = [I]
            lib.ft_set_simd.restype = I
            lib.ft_isa_name.restype = ctypes.c_char_p
            table = _unicode_flags()
            buf = ctypes.create_string_buffer(table, len(table))
            if lib.ft_set_unicode(ctypes.addressof(buf), 0x110000):
                raise RuntimeError("ft_set_unicode failed")
            _lib = lib
            _log("loaded %s (%s)" % (so, lib.ft_isa_name().decode()))
        except Exception as e:           # no compiler, build error, load error: the Python tokenizers carry on
            _lib_error = "%s: %s" % (type(e).__name__, e)
            _log("unavailable: " + _lib_error)
        return _lib


def available():
    return enabled() and _load() is not None


def isa():
    lib = _load()
    return lib.ft_isa_name().decode() if lib else None


def set_simd(level):
    """cap the SIMD level for tests and benchmarks (0 scalar, 1 SSE2/NEON, 2 AVX2); returns the level in force"""
    return _load().ft_set_simd(int(level))


class _Result(ctypes.Structure):
    _fields_ = [("ids", ctypes.c_void_p), ("n", ctypes.c_int64), ("ck", ctypes.c_void_p), ("nck", ctypes.c_int64)]


def _addr(a):
    return a.buffer_info()[0]


def _strs(items):
    """UTF-8 blob, offsets (uint64) and lengths (int32; -1 for None) of a list of str/None; raises on a lone surrogate"""
    enc = [s.encode("utf-8") if s is not None else None for s in items]
    lens = array("i", [-1 if e is None else len(e) for e in enc])
    offs = array("Q", itertools.accumulate(itertools.chain([0], (0 if e is None else len(e) for e in enc))))
    del offs[-1]
    blob = b"".join(e for e in enc if e is not None)
    return blob, offs, lens


def _offsets_in(offs, lens):
    return offs, lens


# ------------------------------------------------------------------------------------------ the native tokenizer
class NativeTok(object):
    def __init__(self, handle, family, max_special, quirk=False):
        self._lib = _lib
        self.quirk = quirk              # no special tokens: the Python split regex is "()" and raises; leave that to it
        self._h = handle
        self.family = family
        self.max_special = max_special
        self._hist = []
        self._hlock = threading.Lock()
        self.reuse = os.environ.get("KINDI_FASTTOK_REUSE", "1") != "0"
        self.stats = {"calls": 0, "reused_bytes": 0, "encoded_bytes": 0}

    def __del__(self):
        h, self._h = getattr(self, "_h", None), None
        if h and _lib is not None:
            try:
                _lib.ft_destroy(h)
            except Exception:
                pass

    # one call into C: text bytes (or a window of them) -> (ids array('i'), checkpoints array('Q') or None)
    def _call(self, data, start, bos, special, nthreads, want_ck, no_prefix=False):
        res = _Result()
        n = len(data) - start
        p = ctypes.cast(ctypes.c_char_p(data), ctypes.c_void_p).value + start
        rc = self._lib.ft_encode(self._h, p, n, bos, (1 if special else 0) | (2 if no_prefix else 0), nthreads, 1 if want_ck else 0,
                                 ctypes.addressof(res))
        if rc:
            return None
        try:
            ids = array("i")
            if res.n:
                ids.frombytes(ctypes.string_at(res.ids, res.n * 4))
            ck = None
            if want_ck:
                ck = array("Q")
                if res.nck:
                    ck.frombytes(ctypes.string_at(res.ck, res.nck * 24))
        finally:
            self._lib.ft_result_free(ctypes.addressof(res))
        return ids, ck

    def encode_bytes(self, data, special=True, bos=-1, threads=0, reuse=True):
        """ids (list of int) of UTF-8 text, or None when the native encoder declines (the caller uses Python)"""
        self.stats["calls"] += 1
        n = len(data)
        key = (bool(special), bos)
        want_ck = self.reuse and reuse and n >= REUSE_MIN
        if want_ck:
            hit = self._reuse(data, key)
            if hit is not None:
                return _as_np(hit) if _tl.want_array else hit
        r = self._call(data, 0, bos, special, threads, want_ck)
        if r is None:
            return None
        ids, ck = r
        self.stats["encoded_bytes"] += n
        if _tl.want_array and not want_ck:
            return _as_np(ids)
        out = ids.tolist()
        if want_ck:
            self._remember(data, key, out, ck)
        return out

    def _remember(self, data, key, ids, ck):
        offs = ck[0::3].tolist()
        needs = list(itertools.accumulate(ck[1::3].tolist(), max))
        counts = ck[2::3].tolist()
        with self._hlock:
            self._hist = [e for e in self._hist if e[0] != key or not data.startswith(e[1])][:HISTORY - 1]
            self._hist.insert(0, (key, data, ids, offs, needs, counts))

    def _reuse(self, data, key):
        with self._hlock:
            hist = list(self._hist)
        best, best_l = None, 0
        for e in hist:
            if e[0] != key:
                continue
            l = self._lib.ft_common_prefix(ctypes.cast(ctypes.c_char_p(e[1]), ctypes.c_void_p).value, len(e[1]),
                                           ctypes.cast(ctypes.c_char_p(data), ctypes.c_void_p).value, len(data))
            if l > best_l:
                best, best_l = e, l
        if best is None or best_l < REUSE_MIN:
            return None
        _, old, old_ids, offs, needs, counts = best
        idx = min(bisect.bisect_right(offs, best_l), bisect.bisect_right(needs, best_l)) - 1
        if idx < 0:
            return None
        s, cnt = offs[idx], counts[idx]
        r = self._call(data, s, -1, key[0], 0, True, no_prefix=bool(cnt >> 63))
        cnt &= INTERNAL_MASK
        if r is None:
            return None
        tail, ck = r
        self.stats["reused_bytes"] += s
        self.stats["encoded_bytes"] += len(data) - s
        out = old_ids[:cnt]
        out.extend(tail.tolist())
        t_offs = [o + s for o in ck[0::3].tolist()]
        t_needs = [x + s for x in ck[1::3].tolist()]
        t_counts = [c + cnt for c in ck[2::3].tolist()]
        base = needs[idx]
        # Python 3.6 has no accumulate(initial=): prepend base and drop it again.
        new_needs = needs[:idx + 1] + list(itertools.accumulate(itertools.chain((base,), t_needs), max))[1:]
        with self._hlock:
            self._hist = [e for e in self._hist if e[0] != key or not data.startswith(e[1])][:HISTORY - 1]
            self._hist.insert(0, (key, data, out, offs[:idx + 1] + t_offs, new_needs, counts[:idx + 1] + t_counts))
        return list(out)

    def encode(self, text, special=True, bos=-1, **kw):
        if type(text) is not str or (self.quirk and special):
            return None
        try:
            data = text.encode("utf-8")
        except UnicodeEncodeError:
            return None
        return self.encode_bytes(data, special, bos, **kw)


class _Want(threading.local):
    want_array = False


_tl = _Want()


def _as_np(ids):
    import numpy as np
    if isinstance(ids, array):
        return np.frombuffer(ids, dtype=np.int32)
    return np.asarray(ids, dtype=np.int32)


def encode_np(t, text, *a, **kw):
    """t.encode(text, ...) as a numpy int32 array. The native encoder hands its C result over without making a Python
    int per token; the Python encoder (or a declined text) goes through np.asarray, so the ids are always the same as
    np.asarray(t.encode(text, ...), np.int32)."""
    import numpy as np
    _tl.want_array = True
    try:
        r = t.encode(text, *a, **kw)
    finally:
        _tl.want_array = False
    return r if isinstance(r, np.ndarray) else np.asarray(r, dtype=np.int32)


def _int(x):
    return int(x)


def _pack(family, vocab, ranks, specials, whole=False, ndig=3, digit_split=False, space_prefix=False,
          first_wins=False, scores=None, byte_tok=None, quirk=False):
    """the arrays ft_build takes (None when the spec cannot be handed over)"""
    from .tokenizer import _B2U
    try:
        vblob, voff, vlen = _strs(vocab)
        if ranks:
            pairs = list(ranks.items())
            mblob_l = [p.encode("utf-8") for (k, _) in pairs for p in k]
        else:
            pairs, mblob_l = [], []
        lens = [len(x) for x in mblob_l]
        offs = array("Q", itertools.accumulate(itertools.chain([0], lens)))
        del offs[-1]
        spec_items = list(specials)
        sblob, soff, slen = _strs([s for s, _ in spec_items])
        if any(l <= 0 for l in slen):
            return None
        sc = array("f", scores) if scores is not None else array("f", [0.0])
        if scores is not None and any(a != b for a, b in zip(sc, scores)):
            return None                                   # a score that float32 does not hold exactly
        bt = array("i", [-1] * 256)
        if byte_tok:
            for b, i in byte_tok.items():
                bt[b] = i
        return dict(
            family=family, ndig=ndig, digit_split=1 if digit_split else 0, whole=1 if whole else 0,
            space_prefix=1 if space_prefix else 0, first_wins=1 if first_wins else 0, n_vocab=len(vocab),
            vblob=vblob, voff=voff, vlen=vlen, n_merges=len(pairs), mblob=b"".join(mblob_l),
            moff_a=array("Q", offs[0::2]), moff_b=array("Q", offs[1::2]), mlen_a=array("i", lens[0::2]),
            mlen_b=array("i", lens[1::2]), mrank=array("I", [r for (_, r) in pairs]), n_special=len(spec_items),
            sblob=sblob, soff=soff, slen=slen, sids=array("i", [i for _, i in spec_items]), scores=sc, byte_tok=bt,
            b2u=array("I", [ord(_B2U[b]) for b in range(256)]),
            max_special=max([len(s.encode("utf-8")) for s, _ in spec_items] or [0]), quirk=quirk and not spec_items)
    except (UnicodeEncodeError, TypeError, ValueError, OverflowError) as e:
        _log("spec rejected: %r" % (e,))
        return None


def _build_native(**spec):
    lib = _load()
    if lib is None:
        return None
    p = _pack(**spec)
    if p is None:
        return None
    threads = int(os.environ.get("KINDI_FASTTOK_THREADS", "0") or 0) or min(8, os.cpu_count() or 1)
    par_min = int(os.environ.get("KINDI_FASTTOK_PAR_MIN", "65536") or 65536)
    err = ctypes.create_string_buffer(256)
    h = lib.ft_build(FAM[p["family"]], p["ndig"], p["digit_split"], p["whole"], p["space_prefix"], p["first_wins"],
                     p["n_vocab"], p["vblob"], _addr(p["voff"]), _addr(p["vlen"]), p["n_merges"], p["mblob"],
                     _addr(p["moff_a"]), _addr(p["mlen_a"]), _addr(p["moff_b"]), _addr(p["mlen_b"]), _addr(p["mrank"]),
                     p["n_special"], p["sblob"], _addr(p["soff"]), _addr(p["slen"]), _addr(p["sids"]),
                     _addr(p["scores"]), _addr(p["byte_tok"]), _addr(p["b2u"]), threads, par_min, err, 256)
    if not h:
        _log("build declined (%s): %s" % (p["family"], err.value.decode("utf-8", "replace")))
        return None
    return NativeTok(h, p["family"], p["max_special"], quirk=p["quirk"])


# ------------------------------------------------------------------------------------------ per-tokenizer specs
def _spec(kind, t):
    """NativeTok kwargs from the attributes of a Python tokenizer object of the given kind"""
    if kind == "qwen35":                                   # kindi.tokenizer.Tok
        vocab = [s if isinstance(s, str) else None for s in t.vocab]
        return dict(family="qwen35", vocab=vocab, ranks=t.ranks, quirk=True,
                    specials=[(s, t.sid[s]) for s in dict.fromkeys(t.added)])
    if kind == "bpe":                                      # kindi.bpe_tok.BPETokenizer
        fam = dict(family="p3", ndig=1 if t.pre == "qwen2" else 3, digit_split=t.pre == "minicpm5",
                   whole=bool(t.ignore_merges))
        return dict(vocab=t.vocab, ranks=t.ranks, specials=[(s, t.sid[s]) for s in t.special], quirk=True, **fam)
    if kind == "dsv41":                                    # kindi.dsv41_tokenizer.Tok
        return dict(family="dsv41", vocab=t.vocab, ranks=t.ranks, quirk=True,
                    specials=[(t.vocab[i], t.sid[t.vocab[i]]) for i in sorted(t.special)])
    if kind == "inkling2":                                 # kindi.inkling2_tokenizer.Inkling2Tokenizer
        return dict(family="gpt4o", vocab=t.vocab, ranks=t.ranks,
                    specials=[(t.vocab[i], t.sid[t.vocab[i]]) for i in sorted(t.special)])
    if kind == "lightning":                                # kindi.lightning_tokenizer.LightningTokenizer
        from .tokenizer import pretoken as qwen_pretoken
        fam = "qwen35" if t.pretoken is qwen_pretoken else "pixtral"
        return dict(family=fam, vocab=t.vocab, ranks=t.ranks, whole=True, quirk=True,
                    specials=[(s, t.sid[s]) for s in dict.fromkeys(t._whole)])
    if kind == "gemma4":                                   # kindi.gemma4_tokenizer.Tok
        bt = {}
        for b in range(256):
            i = t.ids.get("<0x%02X>" % b)
            if i is not None:
                bt[b] = i
        return dict(family="gemma4", vocab=t.tokens, ranks=t.ranks, first_wins=True,
                    specials=list(t.special.items()), byte_tok=bt)
    if kind == "spm":                                      # kindi.spm.SPM
        return dict(family="spm", vocab=t.tokens, ranks=None, first_wins=True, space_prefix=t.space_prefix,
                    specials=[(s, t.index[s]) for s in dict.fromkeys(t.special)], scores=[float(x) for x in t.scores],
                    byte_tok=dict(t.byte_tok))
    raise ValueError(kind)


BUILD_MIN = 256       # characters: the first prompt shorter than this does not pay for building the tables
_build_lock = threading.Lock()
_kicked = False


def _kick():
    """compile and load the library in the background while the first short texts take the Python path"""
    global _kicked
    if not _kicked:
        _kicked = True
        threading.Thread(target=_load, name="fasttok-build", daemon=True).start()


def native_for(t, kind, size=BUILD_MIN):
    """the NativeTok of a Python tokenizer object (built on the first text of BUILD_MIN characters or more), or None"""
    if not enabled():
        return None
    n = t.__dict__.get("_fasttok")
    if n is None:
        if size < BUILD_MIN:
            _kick()
            return None
        with _build_lock:
            n = t.__dict__.get("_fasttok")
            if n is None:
                n = False
                if _load() is not None:
                    try:
                        n = _build_native(**_spec(kind, t)) or False
                    except Exception as e:                 # a spec the build cannot take: keep Python
                        _log("spec failed (%s): %r" % (kind, e))
                        n = False
                t.__dict__["_fasttok"] = n
                t.__dict__["_fasttok_kind"] = kind
    return n or None


def encode_array(t, text, special=True, bos=-1, threads=0):
    """ids of text as an array('i') straight from C (no Python int objects), or None when the native encoder is
    off or declines; bos is the id to put first (-1: none). For the callers that feed the ids to numpy."""
    n = native_for(t, t.__dict__.get("_fasttok_kind") or "", len(text)) if "_fasttok_kind" in t.__dict__ else None
    if n is None or type(text) is not str or (n.quirk and special):
        return None
    try:
        data = text.encode("utf-8")
    except UnicodeEncodeError:
        return None
    r = n._call(data, 0, bos, special, threads, False)
    return r[0] if r else None
