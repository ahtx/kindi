# SPDX-License-Identifier: AGPL-3.0-only
"""Dory1.0-4B (`dory`) intake: recognize, validate, map and refuse.

Dory is a looped (latent-recurrent) normalized-GPT: 16 input, 40 shared recurrent and 16
output physical layers. The recurrent block runs k times (``dory.num_loops``, 1-4), so one
file is ``32 + 40k`` virtual layer applications and the depth is chosen at inference.

Unlike SenseNova and Inkling (kindi/looped.py), every physical block here is stored under
its own index and ``block_count`` is the *physical* count, so the stored index is the
identity and the loop is an order over blocks, not a second name for one. A loader that
walks ``range(block_count)`` runs 72 layers regardless of k and silently ignores the
recurrence, which is why the virtual map lives here.

The rules below are transcribed from the pinned reference - llama.cpp PR 30306,
``src/models/dory.cpp`` at ``1c3cdd2`` - and from the released Q5_K_M file's own ``dory.*``
metadata. Nothing is inferred from a dense engine. There is no Dory kernel, pack, catalog
entry or server profile yet: a match here means Kindi names the family, checks the metadata,
prints the exact layer order and refuses with the real reason. Phase D1 (map and metadata,
then a CPU reference at k=1) is in ``docs/DORY.md``.
"""
import math
from collections import namedtuple

ARCH = "dory"
NAME = "Dory1.0-4B"
MAX_LOOPS = 4                      # dory.cpp: n_loops > 4 is refused
KV_MODES = ("per_loop", "last_loop")
ATTENTION, SLIDING, MLP = "attn", "attn-swa", "mlp"

DorySpec = namedtuple(
    "DorySpec",
    "arch name n_input n_recurrent n_output loops kv_mode pattern profile "
    "theta_1 theta_2 window embd heads heads_kv key_len value_len ffn context "
    "init_std alpha_init gate_init",
)
DoryStep = namedtuple("DoryStep", "virtual physical phase pass_index kind rope_slot")
DoryKv = namedtuple("DoryKv", "mode loops positions bytes_per_token sliding_bytes full_bytes total_bytes")


def _kv(g):
    return getattr(g, "kv", None) or {}


def _has(kv, key):
    return key in kv and kv[key] is not None


def _num(kv, key):
    """One numeric metadata value as int/float, or None when it is absent or not a number."""
    value = kv.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def is_dory(g):
    """Whether this GGUF declares the Dory architecture, whatever its metadata contains."""
    return _kv(g).get("general.architecture") == ARCH


def problems(g):
    """Every metadata problem against the reference's own checks, as readable phrases.

    An empty list means the file satisfies the contract ``dory.cpp`` enforces before it
    builds a graph; it does not mean Kindi can run it.
    """
    kv = _kv(g)
    if not is_dory(g):
        return []
    out = []
    counts = {}
    for key, label in (("dory.input_layer_count", "input"), ("dory.recurrent_layer_count", "recurrent"),
                       ("dory.output_layer_count", "output"), ("dory.num_loops", "num_loops")):
        value = _num(kv, key)
        if value is None or value != int(value) or value < 1:
            out.append("%s must be a positive integer, got %r" % (label, kv.get(key)))
        else:
            counts[label] = int(value)
    loops = counts.get("num_loops")
    if loops is not None and loops > MAX_LOOPS:
        out.append("num_loops %d exceeds the %d-loop maximum" % (loops, MAX_LOOPS))
    physical = None
    if all(name in counts for name in ("input", "recurrent", "output")):
        physical = counts["input"] + counts["recurrent"] + counts["output"]
    block_count = _num(kv, "dory.block_count")
    if block_count is None:
        out.append("block_count is missing")
    elif physical is not None and int(block_count) != physical:
        out.append("block_count %d does not match input+recurrent+output = %d"
                   % (int(block_count), physical))
    if (loops is not None and physical is not None and "recurrent" in counts
            and physical + counts["recurrent"] * (loops - 1) > 512):
        out.append("the virtual layer count exceeds the 512-layer maximum")
    pattern = kv.get("dory.layer_pattern")
    if not isinstance(pattern, str):
        out.append("layer_pattern is missing")
    else:
        if physical is not None and len(pattern) != physical:
            out.append("layer_pattern has %d entries for %d physical layers" % (len(pattern), physical))
        bad = sorted(set(ch for ch in pattern if ch not in "S*-"))
        if bad:
            out.append("layer_pattern uses %s, expected only S, * and -" % ", ".join(repr(c) for c in bad))
        if "S" not in pattern:
            out.append("layer_pattern has no sliding-window layer")
        if "*" not in pattern:
            out.append("layer_pattern has no full-attention layer")
    profile = kv.get("dory.rope.profile")
    if not isinstance(profile, list):
        out.append("rope.profile is missing")
    else:
        if physical is not None and len(profile) != physical:
            out.append("rope.profile has %d entries for %d physical layers" % (len(profile), physical))
        bad = sorted(set(p for p in profile if p not in (1, 2)))
        if bad:
            out.append("rope.profile uses %s, expected 1 or 2" % ", ".join(str(b) for b in bad))
    mode = kv.get("dory.recurrent_kv_cache_mode", "per_loop")
    if mode not in KV_MODES:
        out.append("recurrent_kv_cache_mode %r is not one of %s" % (mode, "/".join(KV_MODES)))
    for key, label in (("dory.rope.freq_base", "rope.freq_base"),
                       ("dory.rope.freq_base_2", "rope.freq_base_2"),
                       ("dory.attention.sliding_window", "attention.sliding_window"),
                       ("dory.context_length", "context_length"),
                       ("dory.embedding_length", "embedding_length"),
                       ("dory.feed_forward_length", "feed_forward_length"),
                       ("dory.init_std", "init_std"),
                       ("dory.alpha_init", "alpha_init"),
                       ("dory.gate_init", "gate_init")):
        value = _num(kv, key)
        if value is None or value <= 0:
            out.append("%s must be a positive number, got %r" % (label, kv.get(key)))
    heads, heads_kv = _num(kv, "dory.attention.head_count"), _num(kv, "dory.attention.head_count_kv")
    key_len, value_len = _num(kv, "dory.attention.key_length"), _num(kv, "dory.attention.value_length")
    rope_dims = _num(kv, "dory.rope.dimension_count")
    if heads is None or heads != int(heads) or heads < 1:
        out.append("attention.head_count must be a positive integer, got %r" % kv.get("dory.attention.head_count"))
    if heads_kv is None or heads_kv != int(heads_kv) or heads_kv < 1:
        out.append("attention.head_count_kv must be a positive integer, got %r"
                   % kv.get("dory.attention.head_count_kv"))
    elif heads is not None and heads == int(heads) and int(heads) % int(heads_kv):
        out.append("attention.head_count %d is not a multiple of head_count_kv %d" % (int(heads), int(heads_kv)))
    if key_len is None or key_len < 1 or value_len is None or value_len < 1:
        out.append("attention key_length and value_length must be positive")
    elif key_len != value_len:
        out.append("attention key_length %d and value_length %d differ" % (key_len, value_len))
    if rope_dims is None or key_len is None or rope_dims != key_len:
        out.append("rope.dimension_count %r does not cover the %r-wide key"
                   % (kv.get("dory.rope.dimension_count"), kv.get("dory.attention.key_length")))
    return out


def spec_from_gguf(g):
    """The validated Dory spec for this GGUF, or None when it is not Dory or fails the contract."""
    kv = _kv(g)
    if not is_dory(g) or problems(g):
        return None
    pattern, profile = kv["dory.layer_pattern"], list(kv["dory.rope.profile"])
    return DorySpec(
        arch=ARCH, name=NAME,
        n_input=int(kv["dory.input_layer_count"]),
        n_recurrent=int(kv["dory.recurrent_layer_count"]),
        n_output=int(kv["dory.output_layer_count"]),
        loops=int(kv["dory.num_loops"]),
        kv_mode=kv.get("dory.recurrent_kv_cache_mode", "per_loop"),
        pattern=pattern, profile=profile,
        theta_1=float(kv["dory.rope.freq_base"]),
        theta_2=float(kv["dory.rope.freq_base_2"]),
        window=int(kv["dory.attention.sliding_window"]),
        embd=int(kv["dory.embedding_length"]),
        heads=int(kv["dory.attention.head_count"]),
        heads_kv=int(kv["dory.attention.head_count_kv"]),
        key_len=int(kv["dory.attention.key_length"]),
        value_len=int(kv["dory.attention.value_length"]),
        ffn=int(kv["dory.feed_forward_length"]),
        context=int(kv["dory.context_length"]),
        init_std=float(kv["dory.init_std"]),
        alpha_init=float(kv["dory.alpha_init"]),
        gate_init=float(kv["dory.gate_init"]),
    )


def spec_virtual_layers(spec, loops=None):
    """How many layer applications a run of `loops` makes: input + recurrent x k + output."""
    loops = spec.loops if loops is None else int(loops)
    if loops < 1 or loops > MAX_LOOPS:
        raise ValueError("Dory loops must be 1..%d, got %r" % (MAX_LOOPS, loops))
    return spec.n_input + spec.n_recurrent * loops + spec.n_output


def physical_layers(spec, loops=None):
    """The physical block each virtual layer runs, in order: input, recurrent x k, output."""
    loops = spec.loops if loops is None else int(loops)
    if loops < 1 or loops > MAX_LOOPS:
        raise ValueError("Dory loops must be 1..%d, got %r" % (MAX_LOOPS, loops))
    order = list(range(spec.n_input))
    for _ in range(loops):
        order.extend(range(spec.n_input, spec.n_input + spec.n_recurrent))
    order.extend(range(spec.n_input + spec.n_recurrent, spec.n_input + spec.n_recurrent + spec.n_output))
    return tuple(order)


def step_kind(spec, physical):
    """`attn-swa`, `attn` or `mlp` for one physical block, from the file's own pattern."""
    mark = spec.pattern[physical]
    if mark == "-":
        return MLP
    return SLIDING if mark == "S" else ATTENTION


def rope_slot(spec, physical):
    """The RoPE base a physical block uses: 1 for `freq_base`, 2 for `freq_base_2`, 0 for none.

    A non-attention block has no RoPE; the reference still records its profile entry.
    """
    if spec.pattern[physical] == "-":
        return 0
    return int(spec.profile[physical])


def theta(spec, slot):
    """The RoPE base for one profile slot (``dory.cpp``: 2 -> freq_base_2, else freq_base)."""
    return spec.theta_2 if slot == 2 else spec.theta_1


def plan(spec, loops=None):
    """The virtual layer order with the physical block, phase, loop pass and attention kind.

    ``phase`` is ``input``, ``loop`` or ``output``; ``pass_index`` counts recurrent passes
    from 1 and is 0 outside the loop.
    """
    loops = spec.loops if loops is None else int(loops)
    steps = []
    for virtual, physical in enumerate(physical_layers(spec, loops)):
        if virtual < spec.n_input:
            phase, index = "input", 0
        elif virtual < spec.n_input + spec.n_recurrent * loops:
            phase = "loop"
            index = (virtual - spec.n_input) // spec.n_recurrent + 1
        else:
            phase, index = "output", 0
        steps.append(DoryStep(virtual, physical, phase, index, step_kind(spec, physical),
                              rope_slot(spec, physical)))
    return tuple(steps)


def attention_layers(spec, loops=None):
    """How many attention applications of each kind a run of `loops` makes."""
    steps = plan(spec, loops)
    return (sum(1 for s in steps if s.kind == SLIDING), sum(1 for s in steps if s.kind == ATTENTION))


def kv_envelope(spec, loops=None, mode=None, context=None, bytes_per_element=2):
    """KV footprint for one sequence at `loops`, `mode` and `context`, computed from the file.

    One position in one attention layer is `2 * heads_kv * key_len` elements (K and V).
    Sliding layers hold at most `window` positions. `per_loop` keeps one cache per loop for
    the recurrent layers, `last_loop` overwrites the single cache each pass (lossy; the
    reference documents it and it cannot be token-exact).
    """
    loops = spec.loops if loops is None else int(loops)
    mode = spec.kv_mode if mode is None else mode
    if mode not in KV_MODES:
        raise ValueError("Dory KV mode must be one of %s, got %r" % ("/".join(KV_MODES), mode))
    context = spec.context if context is None else int(context)
    if context < 1:
        raise ValueError("context must be positive, got %r" % (context,))
    per_position = 2 * spec.heads_kv * spec.key_len * int(bytes_per_element)
    sliding_positions = min(context, spec.window)
    caches = 1
    if mode == "per_loop":
        caches = loops

    def layers_of(kind, indexes):
        """Attention layers of one kind within the given physical block indices."""
        return sum(1 for p in indexes if step_kind(spec, p) == kind)

    core = range(spec.n_input, spec.n_input + spec.n_recurrent)
    outer = list(range(spec.n_input)) + list(range(spec.n_input + spec.n_recurrent,
                                                 spec.n_input + spec.n_recurrent + spec.n_output))
    sliding_caches = layers_of(SLIDING, core) * caches + layers_of(SLIDING, outer)
    full_caches = layers_of(ATTENTION, core) * caches + layers_of(ATTENTION, outer)
    sliding_bytes = sliding_caches * sliding_positions * per_position
    full_bytes = full_caches * context * per_position
    return DoryKv(mode=mode, loops=loops, positions=context, bytes_per_token=per_position,
                  sliding_bytes=sliding_bytes, full_bytes=full_bytes,
                  total_bytes=sliding_bytes + full_bytes)


def mismatch(g):
    """The first metadata problem as one sentence, or None for a valid file or a non-Dory one."""
    found = problems(g)
    if not found:
        return None
    return ("%s (%s) declares recurrence metadata the pinned reference would reject: %s. "
            "Refusing rather than guessing the loop; the contract is in docs/DORY.md and "
            "kindi/dory.py." % (NAME, ARCH, "; ".join(found)))


def refusal(g):
    """A specific refusal for a recognized Dory file, else None."""
    if not is_dory(g):
        return None
    changed = mismatch(g)
    if changed:
        return changed
    spec = spec_from_gguf(g)
    if spec is None:
        return changed
    return (
        "%s (%s) is a recognized looped normalized-GPT: %d input + %d recurrent + %d output "
        "physical layers, and the recurrent block runs %d times, so this file is %d layer "
        "applications per token. Kindi has the map and the metadata check but no nGPT "
        "sublayer, sliding/per-loop KV or looped engine yet, so it cannot convert or serve it. "
        "The pinned reference semantics and the D1 gate are in docs/DORY.md; inspect the map "
        "with `kindi loop-info FILE.gguf --loops K`."
        % (spec.name, spec.arch, spec.n_input, spec.n_recurrent, spec.n_output, spec.loops,
           spec.n_input + spec.n_recurrent * spec.loops + spec.n_output)
    )


def _ranges(values):
    """`0-3,7,9-10` formatting for layer lists."""
    values = sorted(set(int(v) for v in values))
    if not values:
        return "none"
    parts = []
    start = previous = values[0]
    for value in values[1:]:
        if value == previous + 1:
            previous = value
            continue
        parts.append(str(start) if start == previous else "%d-%d" % (start, previous))
        start = previous = value
    parts.append(str(start) if start == previous else "%d-%d" % (start, previous))
    return ",".join(parts)


def report_dict(spec, loops=None):
    """A JSON-ready view of the Dory map for one loop count."""
    loops = spec.loops if loops is None else int(loops)
    steps = plan(spec, loops)
    kv = dict((mode, kv_envelope(spec, loops, mode).total_bytes) for mode in KV_MODES)
    return {
        "arch": spec.arch, "name": spec.name,
        "physical_layers": spec.n_input + spec.n_recurrent + spec.n_output,
        "input": spec.n_input, "recurrent": spec.n_recurrent, "output": spec.n_output,
        "declared_loops": spec.loops, "loops": loops, "virtual_layers": len(steps),
        "kv_mode": spec.kv_mode, "sliding_window": spec.window, "context": spec.context,
        "heads": spec.heads, "heads_kv": spec.heads_kv, "key_len": spec.key_len,
        "rope_bases": [spec.theta_1, spec.theta_2],
        "kv_bytes_at_context": kv,
        "steps": [
            {"virtual": s.virtual, "physical": s.physical, "phase": s.phase, "pass": s.pass_index,
             "kind": s.kind, "rope_base": None if not s.rope_slot else theta(spec, s.rope_slot)}
            for s in steps
        ],
    }


def _plan_ranges(steps):
    groups = []
    for step in steps:
        key = (step.phase, step.pass_index)
        if groups and groups[-1][0] == key and step.virtual == groups[-1][2] + 1:
            groups[-1] = (key, groups[-1][1], step.virtual)
        else:
            groups.append((key, step.virtual, step.virtual))
    out = []
    for (phase, index), first, last in groups:
        label = phase if phase != "loop" else "loop pass %d" % index
        out.append("%s %d-%d" % (label, first, last))
    return "; ".join(out)


def render(spec, loops=None):
    """Human-readable lines for `kindi loop-info` on a Dory file."""
    loops = spec.loops if loops is None else int(loops)
    steps = plan(spec, loops)
    swa, full = attention_layers(spec, loops)
    physical = spec.n_input + spec.n_recurrent + spec.n_output
    lines = [
        "%s (%s)" % (spec.name, spec.arch),
        "  physical blocks: %d = %d input + %d recurrent + %d output; every block is stored"
        % (physical, spec.n_input, spec.n_recurrent, spec.n_output),
        "  loops: file declares %d; this plan runs %d -> %d layer applications (prefix %d + %d x recurrent)"
        % (spec.loops, loops, len(steps), spec.n_input + spec.n_output, spec.n_recurrent),
        "  attention: %d sliding-window + %d full (window %d, heads %d/%d, key %d); "
        "RoPE %g / %g"
        % (swa, full, spec.window, spec.heads, spec.heads_kv, spec.key_len,
           spec.theta_1, spec.theta_2),
        "  plan: " + _plan_ranges(steps),
    ]
    for mode in KV_MODES:
        kv = kv_envelope(spec, loops, mode)
        lines.append("  KV %s at %d tokens, %d B/element: %.2f GiB (sliding %.2f + full %.2f)"
                     % (mode, kv.positions, 2, kv.total_bytes / float(1 << 30),
                        kv.sliding_bytes / float(1 << 30), kv.full_bytes / float(1 << 30)))
    lines.append("  no Dory nGPT sublayer or looped engine is implemented (D1 in docs/DORY.md); "
                 "this is a map and metadata check.")
    return lines
