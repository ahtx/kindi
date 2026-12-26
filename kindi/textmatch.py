"""Find the cached prefix of a prompt by its text, not only by its token ids (1.0 item R1).

A prompt cache matches a new prompt to the tokens it holds by token id. The tokens of a reply are the ones the model
wrote; when the client sends the reply back as text in the next request, the server tokenises that text again, and
BPE does not always split it the same way (" hel" + "lo" written, " hello" read back). The ids then part at the first
such token although the text is the same, and everything after it is read again. On an engine with recurrent state
(Gated DeltaNet, Mamba) there is no K/V row to roll back to, so the read goes back to the last checkpoint, or to
token 0 on the CPU engines.

align() walks the cached tokens and the new prompt's tokens from the point where their ids part, comparing the bytes
they decode to. Where the two byte streams are equal up to a point that is a token boundary on both sides, the new
prompt's tokens up to there are replaced with the cached ones. The prompt's text is unchanged; only the split of the
part that the cache already holds is the cache's (the model's own split of its reply). After the matched part the
prompt keeps its own tokens.

Control tokens (types 3/4/5, Qwen's added tokens) are never matched by text: a walk stops at one unless the ids are
the same, so a literal "<tool_call>" typed in a message never takes the place of the control token.

KINDI_TEXT_MATCH=0 turns it off (the prompt is matched by token ids only, as before 1.0)."""
import os


def enabled():
    return os.environ.get("KINDI_TEXT_MATCH", "1") != "0"


def _lcp(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def piece_fn(tok):
    """tok -> f(id) = the bytes of the token, or None for a control token (never matched by text). Cached per id."""
    types = getattr(tok, "types", None)
    if hasattr(tok, "piece") and types is not None:              # SentencePiece (kindi/spm.py)
        raw = tok.piece
    elif hasattr(tok, "decode_bytes"):
        raw = tok.decode_bytes
    else:
        raw = lambda i: tok.decode([i]).encode("utf-8")  # noqa: E731
    added = None
    if types is None and hasattr(tok, "added") and hasattr(tok, "sid"):      # kindi/tokenizer.py (Qwen 3.5 packs)
        added = set(tok.sid[s] for s in tok.added if s in tok.sid)
    memo = {}

    def f(i):
        i = int(i)
        v = memo.get(i, False)
        if v is not False:
            return v
        try:
            if i < 0:                       # an image row's pseudo-id (kindi/vision/seq.py): never matched by text
                v = None
            elif types is not None and int(types[i]) in (3, 4, 5):
                v = None
            elif added is not None and i in added:
                v = None
            else:
                v = raw(i)
                if not isinstance(v, (bytes, bytearray)):
                    v = str(v).encode("utf-8")
                v = bytes(v)
        except (IndexError, KeyError, TypeError, ValueError):
            v = None
        if len(memo) < 400000:
            memo[i] = v
        return v
    return f


def _walk(C, T, L, piece, limit):
    """from position L (where the ids part) to the furthest point (i in C, j in T) where both are at a token boundary
    and C[:i], T[:j] decode to the same bytes; (L, L) when there is none"""
    i = j = L
    best = (L, L)
    bc, bt = b"", b""                 # the bytes of C[i0:i] and T[j0:j] past the last aligned point (one is a prefix)
    steps = 0
    nC, nT = len(C), len(T)
    while i < nC and j < nT and steps < limit:
        steps += 1
        if not bc and not bt:          # aligned: equal ids go together (a control token too)
            if C[i] == T[j]:
                i += 1
                j += 1
                best = (i, j)
                continue
        if len(bc) <= len(bt):
            p = piece(C[i])
            if p is None:
                break
            bc += p
            i += 1
        else:
            p = piece(T[j])
            if p is None:
                break
            bt += p
            j += 1
        n = min(len(bc), len(bt))
        if bc[:n] != bt[:n]:
            break
        if len(bc) == len(bt):
            bc = bt = b""
            best = (i, j)
    return best


def align(T, cands, piece, limit=200000):
    """T: the new prompt's ids; cands: token lists the cache holds (the active conversation, parked ones, a
    snapshot's). Returns (T2, gained): T2 = the prompt with its text-matched prefix in the cached tokens' split,
    gained = how many more cached tokens T2 shares with the best candidate than T did (0: T unchanged)."""
    T = list(T)
    base = _best_id_lcp(T, cands)
    best_total, best = base, None
    for C in cands:
        if not C:
            continue
        C = list(C)
        L = _lcp(C, T)
        if L >= len(C) or L >= len(T):
            continue                   # the ids already cover the cache (or the prompt): nothing to find
        i, j = _walk(C, T, L, piece, limit)
        if i > L and i > best_total:
            best_total, best = i, (C, i, j)
    if best is None:
        return T, 0
    C, i, j = best
    T2 = C[:i] + T[j:]
    return T2, i - base


def _best_id_lcp(T, cands):
    return max([_lcp(list(C), T) for C in cands if C] or [0])


def apply(owner, T, cands, tok, log=None):
    """align() for a server or backend `owner`: sets owner.text_matched_last (for cachestats) and logs a match.
    Returns the ids to read (T itself when off or no match)."""
    owner.text_matched_last = 0
    if not enabled() or not cands:
        return T
    f = getattr(owner, "_textmatch_piece", None)
    if f is None or getattr(owner, "_textmatch_tok", None) is not tok:
        f = piece_fn(tok)
        owner._textmatch_piece, owner._textmatch_tok = f, tok
    try:
        T2, gained = align(T, cands, f)
    except Exception as e:  # noqa: BLE001 - matching is an optimisation; the prompt is read as it is
        if log:
            log("text match skipped: %s" % e)
        return T
    if gained <= 0:
        return T
    owner.text_matched_last = gained
    if log:
        log("prompt cache: %d more tokens matched by text (the reply was tokenised again differently)" % gained)
    return T2
