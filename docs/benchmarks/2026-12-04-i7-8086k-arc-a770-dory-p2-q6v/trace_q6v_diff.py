"""Compare the device p2 trace with Q6 attention-V off versus on.

Usage from the repository root:

    DORY_MODEL=<MODEL>/dory-q5_k_m.gguf python docs/benchmarks/2026-12-04-i7-8086k-arc-a770-dory-p2-q6v/trace_q6v_diff.py

Set ``DORY_EMULATE`` to a comma list such as ``q8k,bf16-head,flash`` to run the same comparison
without the F16 K/V emulation.  The default model path is the released file under ``~/.kindi/models``.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

from tools import dory_reference as ref

MODEL = os.environ.get(
    "DORY_MODEL", os.path.join(os.path.expanduser("~"), ".kindi", "models", "dory-q5_k_m.gguf"))
EMULATE = os.environ.get("DORY_EMULATE", "all")
IDS = [23322, 6610, 1261, 2142, 1044, 2156, 1486, 1261,
       3709, 1044, 1457, 93651]

spec = ref.spec_of(MODEL)
emulate = ref._emulation_from_names(EMULATE)
weights = ref.open_gguf_weights(MODEL, spec)
runs = {}
for q6v in (False, True):
    device = ref.DoryKQuantDevice(MODEL, spec, "Arc", q6v=q6v)
    trace = []
    try:
        logits = ref.forward(IDS, weights, spec, 1, device, emulate, trace=trace)
    finally:
        device.close()
    runs[q6v] = (trace, logits[-1])
    print("q6v=%s: %d traced nodes" % (q6v, len(trace)), flush=True)

result = ref.compare_layer_traces(runs[False][0], runs[True][0])
for row in result["rows"]:
    print("%3d %-10s max|d| %.6e mean|d| %.6e"
          % (row["index"], row["layer"], row["max_abs"], row["mean_abs"]))
for key in ("first_nonzero", "first_above", "worst"):
    row = result[key]
    print("%s: %s" % (key, None if row is None else
                      "%s node %d max|d| %.6e" % (row["layer"], row["index"], row["max_abs"])))
false_logits, true_logits = runs[False][1], runs[True][1]
print("logits max|d| %.6e" % float(np.max(np.abs(false_logits - true_logits))))
print("off top5 %s" % [int(i) for i in np.argsort(false_logits)[-5:][::-1]])
print("on  top5 %s" % [int(i) for i in np.argsort(true_logits)[-5:][::-1]])
