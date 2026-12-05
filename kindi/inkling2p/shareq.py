"""Per-visit sharing of an attention activation's int8 quantisation (INK2_DECODE_SHAREQ, default ON; =0 off switch).

The q / k / v / gate GEMVs of a sliding-window visit all read ONE activation (the k and v streams are the query's stream), but each GEMV
re-quantised it (quant_x8, a separate launch) and re-converted it to fp16.  Inside one attention_fixed call the first quantisation of an
array is kept and handed to the later GEMVs of the same array: the very same bytes (quantisation is a pure function of the fp16 values), so
decode output is bitwise unchanged, with fewer launches in the captured graph.  The key is the identity of the fp16 array, which the memo keeps
alive, so an id can never be reused inside a visit.
"""
import os


def default_enabled(environ=None):
    """INK2_DECODE_SHAREQ: ON unless set to 0."""
    return (os.environ if environ is None else environ).get("INK2_DECODE_SHAREQ", "1") != "0"


class QuantMemo:
    def __init__(self):
        self.d = {}

    @staticmethod
    def key(x16, rows, cols, perm, x2):
        return (id(x16), int(rows), int(cols), int(perm), bool(x2))

    def get(self, x16, rows, cols, perm, x2):
        e = self.d.get(self.key(x16, rows, cols, perm, x2))
        return None if e is None else e[1]

    def put(self, x16, rows, cols, perm, x2, res):
        self.d[self.key(x16, rows, cols, perm, x2)] = (x16, res)      # x16 kept alive: its id stays unique for the visit
