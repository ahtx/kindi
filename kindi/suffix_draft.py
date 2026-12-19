"""Suffix drafting: propose the next tokens by finding the longest earlier occurrence of the text's end (the prompt
and the reply so far) and copying what followed it. Code edits and agent turns rewrite text the prompt already holds
(a file, a tool result, an earlier answer); there a long run of drafted tokens is right at once. A proposal costs no
model work: the engine checks it in one pass of the main model and keeps the agreeing prefix, so the output is the
plain greedy output token for token.

The index is a suffix automaton over token ids, built online: each new token costs O(1) amortized, and after it the
longest suffix of the text that also ends earlier is known (its length is the match length). Unlike a fixed n-gram
table (kindi.lookup), the match has no length cap, so a long copy is recognised as long and drafted at full length,
while a short, chance match drafts little or nothing.

The draft length follows the measured acceptance and the engine's cost of a check pass of n tokens (CHECK_COST, in
one-token steps): the length with the most expected tokens per unit of time, or no draft when a draft is expected to
lose time. The engines pass their own measured table.

Interface (shared by the engines, kept small so the decode loops can change around it):
    ix = SuffixIndex(prompt_ids)        # or SuffixIndex() then extend(ids)
    drafts = ix.propose(kmax)           # [] = decode one token plainly
    ... verify [last token] + drafts in one pass, j drafts agree ...
    ix.kept(j, len(drafts)); ix.extend(new_tokens)
"""
import os

# the time of a check pass of n tokens, in one-token steps; a default for engines without their own table
CHECK_COST = {1: 1.0, 2: 1.2, 3: 1.45, 4: 1.7, 5: 1.95, 6: 2.2, 7: 2.5, 8: 2.8}


class SuffixIndex(object):
    """the suffix automaton of the text, with an earlier end position per state.

    nmin: the shortest match that drafts at all; nlong: a match this long drafts at full length whatever the running
    acceptance (a copy in progress); upd: how many states up the suffix-link chain take the newest end position
    per token (the rest keep an older, still valid, occurrence)."""

    def __init__(self, ids=(), nmin=None, nlong=None, cost=None, upd=24):
        self.nmin = int(nmin if nmin is not None else os.environ.get("KINDI_SUFFIX_MIN", "3"))
        self.nlong = int(nlong if nlong is not None else os.environ.get("KINDI_SUFFIX_LONG", "12"))
        self.cost = cost or CHECK_COST
        self.upd = upd
        self.h = []
        self.nx = [{}]          # transitions
        self.link = [-1]        # suffix links
        self.ln = [0]           # longest string length per state
        self.endp = [-1]        # an end position (index into h) of an earlier occurrence
        self.last = 0
        self.mlen, self.mend = 0, -1      # the current match: its length and the earlier end position
        self.acc, self.tries = 3.0, 4.0   # accepted / checked drafted tokens, decayed (prior 75%)
        # back-off on novel text (1.2): a reply starts backed off, and after KINDI_SUFFIX_BACKOFF check passes in a row
        # that kept less than half their drafts it backs off again: then only a match of nlong or more drafts, until a
        # pass keeps at least half (0: off). Inkling chat on novel prompts paid 2-6 short passes a 128-token reply,
        # keeping about one draft in three: 1.5% of its write speed (cbench, 3090, 12-14)
        self.backoff = int(os.environ.get("KINDI_SUFFIX_BACKOFF", "2"))
        self.misses = self.backoff
        self.extend(ids)

    def __len__(self):
        return len(self.h)

    # ---- building
    def add(self, t):
        h, nx, link, ln, endp = self.h, self.nx, self.link, self.ln, self.endp
        i = len(h)
        h.append(t)
        cur = len(ln)
        nx.append({})
        link.append(0)
        ln.append(ln[self.last] + 1)
        endp.append(i)
        p = self.last
        while p != -1 and t not in nx[p]:
            nx[p][t] = cur
            p = link[p]
        if p != -1:
            q = nx[p][t]
            if ln[p] + 1 == ln[q]:
                link[cur] = q
            else:
                c = len(ln)
                nx.append(dict(nx[q]))
                link.append(link[q])
                ln.append(ln[p] + 1)
                endp.append(endp[q])
                while p != -1 and nx[p].get(t) == q:
                    nx[p][t] = c
                    p = link[p]
                link[q] = link[cur] = c
        self.last = cur
        # the longest suffix that ends earlier too: the state cur links to (its end position is < i: not updated yet)
        s = link[cur]
        self.mlen = ln[s] if s > 0 else 0
        self.mend = endp[s] if s > 0 else -1
        # the newest occurrence for the states of this suffix chain (bounded; deeper states keep an older one)
        n = 0
        while s > 0 and n < self.upd:
            endp[s] = i
            s = link[s]
            n += 1

    def extend(self, ids):
        for t in ids:
            self.add(int(t))

    # ---- drafting
    def length(self, kmax):
        """the draft length with the most expected tokens per unit of time at acceptance a per token (a pass with k
        drafts gives 1 + a + ... + a^k tokens at cost[k + 1]); 0: a draft is expected to cost time"""
        a = self.acc / self.tries
        best, kb, got = 1.0, 0, 1.0
        for k in range(1, kmax + 1):
            got += a ** k
            v = got / self.cost.get(k + 1, 99.0)
            if v > best:
                best, kb = v, k
        return kb

    def propose(self, kmax):
        """up to kmax tokens that followed the earlier occurrence of the text's end; [] when the match is shorter
        than nmin or a draft is expected to lose time"""
        if kmax <= 0 or self.mlen < self.nmin or self.mend < 0:
            return []
        if self.backoff and self.misses >= self.backoff and self.mlen < self.nlong:
            return []
        k = kmax if self.mlen >= self.nlong else self.length(kmax)
        if k <= 0:
            if self.mlen < 2 * self.nmin:
                return []
            k = 1                       # a fair match: one token, so the acceptance is measured again
        e = self.mend + 1
        return self.h[e:e + k]

    def kept(self, j, n):
        """a check pass kept j of n drafted tokens (the first refused one, if any, counts as a try)"""
        if n <= 0:
            return
        self.misses = self.misses + 1 if 2 * j < n else 0
        self.acc = 0.8 * self.acc + j
        self.tries = 0.8 * self.tries + j + (j < n)


class SuffixStats(dict):
    """passes / drafted / accepted / plain counters for the engines' logs and /health"""

    def __init__(self):
        dict.__init__(self, passes=0, drafted=0, accepted=0, plain=0)

    def note(self, j, n):
        if n:
            self["passes"] += 1
            self["drafted"] += n
            self["accepted"] += j
        else:
            self["plain"] += 1
