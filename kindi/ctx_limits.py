"""Context limits that an engine applies before it reads a prompt (no torch here: the unit tests import it)."""
import os


def multi_card_ctx_limit(devices):
    """1.0: the context of the 27B over several cards (0: no limit). After a prompt of 8K or more the first decode
    step's K/V growth ran out of memory on 2x RTX 3080 10 GB (12-03); 2,048 positions passed. KINDI_QD_MULTI_CTX sets
    another limit (0: none). The K/V plan of 1.0.1 lifts it."""
    if len(set(devices)) < 2:
        return 0
    return int(os.environ.get("KINDI_QD_MULTI_CTX", "2048"))


def check_ctx(limit, pos, n):
    """OverflowError (the server's 400 context-length answer) when n more positions after pos pass the limit"""
    if limit and pos + n > limit:
        raise OverflowError("qwen3.8-27b on several cards: context limited to %d in 1.0 (longer contexts in 1.0.1); "
                            "this request needs %d" % (limit, pos + n))
