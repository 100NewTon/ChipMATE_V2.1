"""Cross-problem pattern library (plan M3): BM25 over the decontaminated memory dataset.

Context discipline for the 4B agents:
  - abstain: no block when the best score is under `min_score` (tune it on the dev slice, not VerilogEval);
  - the example's module is renamed to `Example` and cut to `cap` chars so the model can't copy names/ports;
  - a fixed dev slice of verified VeriCoder items is held out of the library for tuning.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import re
import sys

DEV_FRACTION = 0.03  # ~350 verified VeriCoder items held out for tuning min_score / caps
LABEL = ("Example from a DIFFERENT problem with a similar pattern. "
         "Do not copy its module name, ports or widths; follow the Question above.\n")


def is_dev(item):
    if item["source"] != "vericoder_rtlcoder" or item["tier"] != "verified":
        return False
    h = int(hashlib.sha1(item["id"].encode()).hexdigest()[:8], 16)
    return h < DEV_FRACTION * 0x100000000


def _words(s):
    return re.findall(r"[a-z0-9_]+", s.lower())


def sanitize(verilog, cap):
    m = re.search(r"\bmodule\s+(\w+)", verilog)
    if m:
        verilog = re.sub(rf"\b{re.escape(m.group(1))}\b", "Example", verilog)
    if len(verilog) > cap:
        verilog = verilog[:cap] + "\n// ...(truncated)..."
    return verilog


class Library:
    def __init__(self, path, tiers=("verified", "compiles"), k1=1.5, b=0.75):
        items = [it for it in map(json.loads, open(path))
                 if it["tier"] in tiers and it.get("verilog") and not is_dev(it)]
        self._index(items, k1, b)

    def _index(self, items, k1=1.5, b=0.75):
        self.items = items
        self.k1, self.b = k1, b
        self.tf = [collections.Counter(_words(it["spec"])) for it in self.items]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.len) / max(len(self.len), 1)
        self.post = collections.defaultdict(list)
        for d, c in enumerate(self.tf):
            for w in c:
                self.post[w].append(d)
        n = len(self.items)
        self.idf = {w: math.log(1 + (n - len(ds) + 0.5) / (len(ds) + 0.5)) for w, ds in self.post.items()}

    def scores(self, query):
        s = collections.defaultdict(float)
        for w in set(_words(query)):
            for d in self.post.get(w, ()):
                f = self.tf[d][w]
                s[d] += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[d] / self.avg))
        return s

    def top(self, query):
        """Best entry and its score. `compiles` wins only if no `verified` entry is within 10% of it."""
        best = {}
        for d, sc in self.scores(query).items():
            t = self.items[d]["tier"]
            if sc > best.get(t, (None, -1.0))[1]:
                best[t] = (d, sc)
        v, c = best.get("verified"), best.get("compiles")
        pick = v if v and (not c or v[1] >= 0.9 * c[1]) else c
        return (self.items[pick[0]], pick[1]) if pick else (None, 0.0)

    def block(self, query, min_score=0.0, cap=1500):
        """Prompt block for turn 0, or '' when retrieval is too weak (abstain)."""
        item, sc = self.top(query)
        if item is None or sc < min_score:
            return ""
        return LABEL + "```verilog\n" + sanitize(item["verilog"], cap) + "\n```\n\n"

    def placebo_block(self, query, min_score=0.0, cap=1500):
        """Placebo arm: shown exactly when block() would be, about as long, but from an entry that barely matches
        the query (BM25 under 20% of the best). Picked by a hash of the query, so every sample sees the same one."""
        real = self.block(query, min_score, cap)
        if not real:
            return ""
        s = self.scores(query)
        top = max(s.values())
        size = lambda d: min(len(self.items[d]["verilog"]), cap)
        pool = sorted((d for d in range(len(self.items)) if s.get(d, 0.0) < 0.2 * top),
                      key=lambda d: (abs(size(d) - (len(real) - len(LABEL) - 16)), d))[:50]
        d = pool[int(hashlib.sha1(query.encode()).hexdigest()[:8], 16) % len(pool)]
        return LABEL + "```verilog\n" + sanitize(self.items[d]["verilog"], cap) + "\n```\n\n"


REPAIR_LABEL = ("Fixes that worked on DIFFERENT problems: the check that failed, then the change that made the design "
                "pass its testbench. Use them only as hints about common mistakes; follow the Question above.\n")


class RepairBank(Library):
    """Testbench-confirmed repair records (plan M4, built by memory_src/build_repairs.py), BM25 over their specs."""

    def __init__(self, path):
        self._index([json.loads(l) for l in open(path)])

    def block(self, query, k=2, cap=700):
        s = self.scores(query)
        parts = []
        for d in sorted(s, key=lambda d: (-s[d], d))[:k]:
            r = self.items[d]
            fb = re.sub(r"/tmp/\S+?/", "", r["feedback"])[:300]
            diff = r["diff"] if len(r["diff"]) <= cap else r["diff"][:cap] + "\n...(truncated)..."
            parts.append(f"Failed check ({r['error_class']}):\n{fb}\nChange that fixed it:\n```diff\n{diff}\n```")
        return REPAIR_LABEL + "\n\n".join(parts) + "\n\n" if parts else ""


if __name__ == "__main__":
    # python -m chipmate.memory memory_dataset.jsonl dev.jsonl : write the held-out dev slice
    with open(sys.argv[2], "w") as out:
        for line in open(sys.argv[1]):
            if is_dev(json.loads(line)):
                out.write(line)
