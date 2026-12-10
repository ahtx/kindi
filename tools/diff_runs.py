"""Diff two dsv4_gpu_device.py run logs position by position.

Usage: python tools/diff_runs.py a.log b.log [--from N]
Prints the first differing position, and a summary of how many positions agree.
"""
import re
import sys

PAT = re.compile(r"^pos (\d+) tok (\d+) -> argmax (\d+) top5 \[([0-9, ]+)\]")


def load(path):
    out = {}
    raw = open(path, "rb").read()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = raw.decode("utf-16")
    else:
        text = raw.decode("utf-8", "replace")
    for line in text.splitlines():
        m = PAT.match(line)
        if m:
            out[int(m.group(1))] = (int(m.group(3)), [int(x) for x in m.group(4).split(",")])
    return out


def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    lo = 0
    if "--from" in sys.argv:
        lo = int(sys.argv[sys.argv.index("--from") + 1])
    common = sorted(set(a) & set(b))
    common = [p for p in common if p >= lo]
    if not common:
        print("no common positions")
        return
    first_top1 = next((p for p in common if a[p][0] != b[p][0]), None)
    first_top5 = next((p for p in common if a[p][1] != b[p][1]), None)
    same5 = sum(1 for p in common if a[p][1] == b[p][1])
    print("positions compared: %d (%d..%d)" % (len(common), common[0], common[-1]))
    print("top-5 identical:    %d/%d" % (same5, len(common)))
    print("first top-1 diff:   %s" % first_top1)
    print("first top-5 diff:   %s" % first_top5)
    if first_top5 is not None:
        p = first_top5
        print("  pos %d  a %s  b %s" % (p, a[p][1], b[p][1]))


if __name__ == "__main__":
    main()
