"""Constrained decoding inside a JSON tool call (<tool_call>{"name": ..., "arguments": {...}}</tool_call>).

From the call's opening tag to its closing tag every token the model writes must keep the text a valid prefix of
  ws* {"name": <one of the request's tool names>, "arguments": <JSON object>} ws* </tool_call>
(keys in any order; other top-level keys are refused). A token that would break it (a raw double quote inside a string
followed by code, closers in the wrong order, a stop token before the object is closed) is replaced by the best-scored
token that keeps the text valid. The grammar is RFC 8259 JSON, checked byte by byte: bytes of 0x80 and up only inside
strings (a token may hold part of a UTF-8 character). The idea follows llama.cpp's documented "lazy grammar" for tool
calls (free text until the call's trigger, a grammar after it); this module is written from the JSON specification.
"""
import os

CLOSE = b"</tool_call>"
_WS = b" \t\r\n"
_HEX = b"0123456789abcdefABCDEF"
_ESC = b'"\\/bfnrtu'


def enabled():
    return os.environ.get("KINDI_CONSTRAIN_CALLS", "0") == "1"


class JsonCallGuard(object):
    """the state of a JSON tool call being written; feed(b) -> False when the bytes cannot continue a valid call"""

    __slots__ = ("names", "stack", "mode", "lit", "hexn", "key", "keys", "cur", "isname", "closed", "nnum")

    def __init__(self, names):
        self.names = tuple(n.encode("utf-8") for n in names if n)
        self.stack = []          # open containers: b"{" or b"["
        self.mode = "start"      # start, value, key_or_end, key, colon, after, str, esc, hex, num, lit, done
        self.lit = b""           # the rest of a literal (true / false / null)
        self.hexn = 0
        self.key = None          # the top-level key whose value is being written
        self.keys = set()        # the top-level keys written
        self.cur = b""           # the text of the current top-level key, or of the "name" value
        self.isname = False      # the current string is a top-level key (k), the value of "name" (n) or a nested key (j)
        self.closed = 0          # bytes of </tool_call> matched after the object
        self.nnum = False

    def copy(self):
        g = JsonCallGuard.__new__(JsonCallGuard)
        for s in self.__slots__:
            setattr(g, s, getattr(self, s))
        g.stack = list(self.stack)
        g.keys = set(self.keys)
        return g

    @property
    def complete(self):
        """the object is closed (the closing tag may follow)"""
        return self.mode == "done"

    def _end_value(self):
        if not self.stack:
            self.mode = "done"
        else:
            self.mode = "after"

    def _start_value(self, c):
        depth = len(self.stack)
        if depth == 1 and self.key == b"arguments" and c != 0x7B:      # "arguments" is an object
            return False
        if depth == 1 and self.key == b"name" and c != 0x22:           # "name" is a string
            return False
        if c == 0x7B:                                                   # {
            self.stack.append(b"{")
            self.mode = "key_or_end"
        elif c == 0x5B:                                                 # [
            self.stack.append(b"[")
            self.mode = "value"
            self.nnum = True                                            # (an empty array may close at once)
        elif c == 0x22:                                                 # "
            self.mode = "str"
            self.isname = "n" if (depth == 1 and self.key == b"name") else False
            self.cur = b""
        elif c in b"-0123456789":
            self.mode = "num"
        elif c in b"tfn":
            self.lit = {0x74: b"rue", 0x66: b"alse", 0x6E: b"ull"}[c]
            self.mode = "lit"
        else:
            return False
        return True

    def _byte(self, c):
        m = self.mode
        if m == "str":
            if c == 0x5C:
                self.mode = "esc"
                if self.isname in ("k", "n"):
                    return False                                        # (no escapes in a key or a tool name)
                return True
            if c == 0x22:
                if self.isname == "k":
                    if self.cur not in (b"name", b"arguments") or self.cur in self.keys:
                        return False
                    self.key = self.cur
                    self.keys.add(self.cur)
                    self.mode = "colon"
                    return True
                if self.isname == "j":                              # (a key inside the arguments)
                    self.isname = False
                    self.mode = "colon"
                    return True
                if self.isname == "n" and self.cur not in self.names:
                    return False
                self.isname = False
                self._end_value()
                return True
            if c < 0x20:
                return False
            if self.isname in ("k", "n"):
                self.cur += bytes((c,))
                pool = (b"name", b"arguments") if self.isname == "k" else self.names
                return any(p.startswith(self.cur) for p in pool)
            return True
        if m == "esc":
            if c not in _ESC:
                return False
            if c == 0x75:
                self.mode, self.hexn = "hex", 4
            else:
                self.mode = "str"
            return True
        if m == "hex":
            if c not in _HEX:
                return False
            self.hexn -= 1
            if self.hexn == 0:
                self.mode = "str"
            return True
        if m == "lit":
            if not self.lit or c != self.lit[0]:
                return False
            self.lit = self.lit[1:]
            if not self.lit:
                self._end_value()
            return True
        if m == "num":
            if c in b"0123456789+-.eE":
                return True
            self._end_value()
            return self._byte(c)                                        # (the byte after a number is structural)
        if m == "done":
            if self.closed == 0 and c in _WS:
                return True
            if self.closed < len(CLOSE) and c == CLOSE[self.closed]:
                self.closed += 1
                return True
            return False
        if c in _WS:
            return True
        if m == "start":
            if c != 0x7B:
                return False
            self.stack.append(b"{")
            self.mode = "key_or_end"
            return True
        if m in ("key_or_end", "key"):
            if c == 0x7D and m == "key_or_end":
                return self._close(c)
            if c != 0x22:
                return False
            if len(self.stack) == 1:
                self.isname, self.cur = "k", b""
            else:
                self.isname = "j"
            self.mode = "str"
            return True
        if m == "colon":
            if c != 0x3A:
                return False
            self.mode = "value"
            self.nnum = False
            return True
        if m == "value":
            if c == 0x5D and self.nnum and self.stack and self.stack[-1] == b"[":
                return self._close(c)
            self.nnum = False
            return self._start_value(c)
        if m == "after":
            top = self.stack[-1]
            if c == 0x2C:                                               # ,
                if top == b"{":
                    self.mode = "key"
                    if len(self.stack) == 1:
                        self.key = None
                else:
                    self.mode = "value"
                    self.nnum = False
                return True
            return self._close(c)
        return False

    def _close(self, c):
        top = self.stack[-1] if self.stack else None
        if c not in (0x7D, 0x5D):
            return False
        if (c == 0x7D and top != b"{") or (c == 0x5D and top != b"["):
            return False
        if c == 0x7D and len(self.stack) == 1 and not ({b"name", b"arguments"} <= self.keys):
            return False                                                # (both keys before the call closes)
        self.stack.pop()
        if len(self.stack) == 1:
            self.key = None
        self._end_value()
        return True

    def feed(self, b):
        """b: the bytes of a token; False (and the state undefined) when they break the call"""
        for c in b:
            if not self._byte(c):
                return False
        return True

    def ok(self, b):
        """would b keep the call valid (the state is not changed)"""
        return self.copy().feed(b)
