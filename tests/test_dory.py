# SPDX-License-Identifier: AGPL-3.0-only
"""The Dory1.0-4B map, metadata contract and KV envelope (REQ-0031, docs/DORY.md).

The metadata below is the released Q5_K_M file's own ``dory.*`` block (sha256
``96080be4...``), not an assumption: 72 physical layers as 16 input + 40 recurrent + 16
output, the 40 recurrent layers run ``dory.num_loops`` times, so one file is 32 + 40k
layer applications. The reference that defines the contract is llama.cpp PR 30306 at
``1c3cdd2`` (``src/models/dory.cpp``).
"""
import copy
import os

import pytest

from kindi import convert, dory

# The released file's metadata (D0 inventory, docs/benchmarks/dory-d0/README.md).
REAL_KV = {
    "general.architecture": "dory",
    "general.name": "Ss Rl 0927 Rl0923S200 Gbs6144 Lc030 Identity20 Nos35 Cp8 Bf16Kv Lr2E 6_iter21",
    "dory.block_count": 72,
    "dory.input_layer_count": 16,
    "dory.recurrent_layer_count": 40,
    "dory.output_layer_count": 16,
    "dory.num_loops": 4,
    "dory.recurrent_kv_cache_mode": "per_loop",
    "dory.layer_pattern": "S-S-S-*-" * 9,
    "dory.rope.profile": [2, 1, 2, 1, 2, 1, 1, 1] * 9,
    "dory.rope.dimension_count": 256,
    "dory.rope.freq_base": 10000000.0,
    "dory.rope.freq_base_2": 10000.0,
    "dory.attention.head_count": 16,
    "dory.attention.head_count_kv": 4,
    "dory.attention.key_length": 256,
    "dory.attention.value_length": 256,
    "dory.attention.sliding_window": 1024,
    "dory.embedding_length": 2560,
    "dory.feed_forward_length": 7168,
    "dory.context_length": 262144,
    "dory.init_std": 0.01769999973475933,
    "dory.alpha_init": 0.05000000074505806,
    "dory.gate_init": 50.59644317626953,
}


class FakeGGUF(object):
    def __init__(self, kv):
        self.kv = kv
        self.tensors = []


def fake(**changes):
    kv = copy.deepcopy(REAL_KV)
    for key, value in changes.items():
        key = key.replace("__", ".")
        if value is None:
            kv.pop(key, None)
        else:
            kv[key] = value
    return FakeGGUF(kv)


def spec():
    return dory.spec_from_gguf(fake())


def test_the_released_metadata_satisfies_the_pinned_contract():
    assert dory.is_dory(fake())
    assert dory.problems(fake()) == []
    s = spec()
    assert (s.n_input, s.n_recurrent, s.n_output, s.loops) == (16, 40, 16, 4)
    assert (s.kv_mode, s.window, s.context) == ("per_loop", 1024, 262144)
    assert (s.heads, s.heads_kv, s.key_len, s.value_len) == (16, 4, 256, 256)
    assert (s.embd, s.ffn) == (2560, 7168)
    assert s.theta_1 == 10000000.0 and s.theta_2 == 10000.0


@pytest.mark.parametrize("loops,virtual", [(1, 72), (2, 112), (3, 152), (4, 192)])
def test_a_run_is_the_input_block_the_recurrent_block_k_times_then_the_output_block(loops, virtual):
    s = spec()
    steps = dory.plan(s, loops)
    assert len(steps) == virtual == dory.spec_virtual_layers(s, loops) == s.n_input + s.n_recurrent * loops + s.n_output
    assert [step.physical for step in steps[:16]] == list(range(16))
    for index in range(loops):
        start = 16 + index * 40
        assert [step.physical for step in steps[start:start + 40]] == list(range(16, 56))
        assert all(step.phase == "loop" and step.pass_index == index + 1 for step in steps[start:start + 40])
    assert [step.physical for step in steps[-16:]] == list(range(56, 72))
    assert all(step.phase == "output" and step.pass_index == 0 for step in steps[-16:])


def test_one_loop_is_the_identity_map_over_the_72_stored_blocks():
    s = spec()
    assert dory.physical_layers(s, 1) == tuple(range(72))
    assert dory.physical_layers(s) == dory.physical_layers(s, 4)     # the file's own default


def test_the_two_ends_of_the_loop_are_marked_once_per_pass():
    s = spec()
    steps = dory.plan(s, 2)
    assert (steps[15].phase, steps[15].pass_index) == ("input", 0)
    assert (steps[16].phase, steps[16].pass_index) == ("loop", 1)
    assert (steps[55].phase, steps[55].pass_index) == ("loop", 1)
    assert (steps[56].phase, steps[56].pass_index) == ("loop", 2)
    assert (steps[95].phase, steps[95].pass_index) == ("loop", 2)
    assert (steps[96].phase, steps[96].pass_index) == ("output", 0)


@pytest.mark.parametrize("loops,sliding,full", [(1, 27, 9), (2, 42, 14), (4, 72, 24)])
def test_attention_counts_follow_the_files_own_layer_pattern(loops, sliding, full):
    assert dory.attention_layers(spec(), loops) == (sliding, full)


def test_attention_kind_and_rope_base_come_from_the_pattern_and_profile():
    s = spec()
    steps = dory.plan(s, 1)
    assert steps[0].kind == dory.SLIDING and steps[0].rope_slot == 2
    assert dory.theta(s, steps[0].rope_slot) == 10000.0          # sliding -> freq_base_2
    assert steps[6].kind == dory.ATTENTION and steps[6].rope_slot == 1
    assert dory.theta(s, steps[6].rope_slot) == 10000000.0       # full -> freq_base
    assert steps[1].kind == dory.MLP and steps[1].rope_slot == 0
    assert steps[1].kind == "mlp" and steps[0].kind == "attn-swa" and steps[6].kind == "attn"


def test_one_position_in_one_attention_layer_costs_4_kib():
    s = spec()
    kv = dory.kv_envelope(s, 1, context=1024)
    assert kv.bytes_per_token == 2 * 4 * 256 * 2 == 4096
    assert kv.full_bytes == 9 * 1024 * 4096
    assert kv.sliding_bytes == 27 * 1024 * 4096                  # a sliding cache holds the window
    assert kv.total_bytes == kv.sliding_bytes + kv.full_bytes


def test_per_loop_kv_grows_with_the_loop_count_and_last_loop_does_not():
    s = spec()
    full = {}
    for loops in (1, 2, 4):
        per_loop = dory.kv_envelope(s, loops, "per_loop")
        last_loop = dory.kv_envelope(s, loops, "last_loop")
        full[loops] = (per_loop.full_bytes, last_loop.full_bytes)
        assert per_loop.total_bytes > last_loop.total_bytes or loops == 1
    assert full[1][0] == full[1][1]                              # one loop: the modes coincide
    assert [full[k][0] for k in (1, 2, 4)] == [9 * 262144 * 4096,
                                               14 * 262144 * 4096,
                                               24 * 262144 * 4096]
    assert full[2][1] == full[4][1] == 9 * 262144 * 4096


def test_the_sliding_caches_are_capped_by_the_window_not_the_context():
    s = spec()
    for context in (2048, 8192, 262144):
        kv = dory.kv_envelope(s, 2, context=context)
        assert kv.sliding_bytes == 42 * 1024 * 4096
        assert kv.full_bytes == 14 * context * 4096


@pytest.mark.parametrize("changes,expected", [
    ({"dory__block_count": 71}, "block_count 71 does not match"),
    ({"dory__block_count": 73}, "block_count 73 does not match"),
    ({"dory__block_count": None}, "block_count is missing"),
    ({"dory__num_loops": 5}, "num_loops 5 exceeds the 4-loop maximum"),
    ({"dory__num_loops": 0}, "num_loops must be a positive integer"),
    ({"dory__input_layer_count": 0}, "input must be a positive integer"),
    ({"dory__layer_pattern": "S-S-S-*-" * 8}, "layer_pattern has 64 entries"),
    ({"dory__layer_pattern": "X" * 72}, "layer_pattern uses 'X'"),
    ({"dory__layer_pattern": "-" * 72}, "no sliding-window layer"),
    ({"dory__rope__profile": [2, 1] * 32}, "rope.profile has 64 entries"),
    ({"dory__rope__profile": [3] * 72}, "rope.profile uses 3"),
    ({"dory__recurrent_kv_cache_mode": "rolling"}, "rolling"),
    ({"dory__attention__head_count_kv": 5}, "not a multiple of head_count_kv 5"),
    ({"dory__rope__dimension_count": 128}, "does not cover"),
    ({"dory__attention__sliding_window": 0}, "sliding_window must be a positive number"),
    ({"dory__alpha_init": None}, "alpha_init must be a positive number"),
    ({"dory__init_std": -1.0}, "init_std must be a positive number"),
])
def test_a_broken_metadata_value_names_itself_and_is_refused(changes, expected):
    broken = fake(**changes)
    found = dory.problems(broken)
    assert any(expected in problem for problem in found), found
    assert dory.spec_from_gguf(broken) is None
    assert expected in dory.mismatch(broken)
    assert expected in dory.refusal(broken)


def test_a_non_dory_architecture_is_not_claimed_or_described():
    other = FakeGGUF({"general.architecture": "llama"})
    assert not dory.is_dory(other)
    assert dory.problems(other) == []
    assert dory.spec_from_gguf(other) is None
    assert dory.mismatch(other) is None and dory.refusal(other) is None


def test_the_refusal_names_the_model_the_map_and_the_next_step():
    message = dory.refusal(fake())
    assert "Dory1.0-4B (dory)" in message
    assert "16 input + 40 recurrent + 16 output" in message
    assert "192 layer applications" in message          # the file declares 4 loops: 32 + 40*4
    assert "docs/DORY.md" in message and "kindi loop-info" in message


def test_convert_refuses_a_dory_gguf_before_its_generic_arch_error(tmp_path, monkeypatch):
    monkeypatch.setattr(convert, "GGUF", lambda _path: fake())
    with pytest.raises(SystemExit) as excinfo:
        convert.convert("model.gguf", str(tmp_path))
    message = str(excinfo.value)
    assert "recognized looped normalized-GPT" in message
    assert "docs/DORY.md" in message
    assert "expected a qwen35" not in message


def test_the_report_is_json_ready_and_carries_the_plan_and_the_envelope():
    import json

    report = dory.report_dict(spec(), 2)
    json.dumps(report)
    assert report["virtual_layers"] == 112 == len(report["steps"])
    assert report["steps"][0]["kind"] == "attn-swa"
    assert report["steps"][0]["rope_base"] == 10000.0
    assert report["steps"][6]["rope_base"] == 10000000.0
    assert report["steps"][1]["rope_base"] is None
    assert set(report["kv_bytes_at_context"]) == set(dory.KV_MODES)
    assert report["kv_bytes_at_context"]["per_loop"] > report["kv_bytes_at_context"]["last_loop"]


def test_the_rendered_lines_name_the_map_the_plan_and_the_two_envelopes():
    lines = dory.render(spec(), 1)
    text = "\n".join(lines)
    assert "72 = 16 input + 40 recurrent + 16 output" in text
    assert "input 0-15; loop pass 1 16-55; output 56-71" in text
    assert "KV per_loop" in text and "KV last_loop" in text
    assert "no Dory nGPT sublayer or looped engine is implemented" in text


@pytest.mark.skipif(not os.environ.get("KINDI_DORY_GGUF"),
                    reason="set KINDI_DORY_GGUF to the released Q5_K_M file to check the real map")
def test_the_released_file_satisfies_the_contract_and_its_blocks_are_all_present():
    from kindi.gguf import GGUF

    g = GGUF(os.environ["KINDI_DORY_GGUF"])
    assert dory.problems(g) == []
    s = dory.spec_from_gguf(g)
    assert (s.n_input, s.n_recurrent, s.n_output, s.loops) == (16, 40, 16, 4)
    blocks = set()
    for name, _ne, _ty, _off in g.tensors:
        if name.startswith("blk."):
            blocks.add(int(name.split(".")[1]))
    assert blocks == set(range(72))

def test_convert_routes_a_dory_gguf_to_the_refusal_before_the_destination_check(tmp_path, monkeypatch):
    """The file type decides: a Dory file in a directory that holds a pack still gets the Dory refusal.

    `cmd_convert` checked the destination first, so `kindi convert dory-q5_k_m.gguf` answered
    "already holds a pack" and the refusal in `kindi/dory.py` was never reached - the released
    file's own metadata never got a say.
    """
    from types import SimpleNamespace

    from kindi import __main__ as cli

    out = tmp_path / "pack"
    out.mkdir()
    (out / "kindi_pack.json").write_text("{}", encoding="utf-8")
    model = tmp_path / "dory.gguf"
    model.write_bytes(b"GGUF")                    # `convert.GGUF` is patched: the bytes do not matter
    monkeypatch.setattr(convert, "GGUF", lambda _path: fake())
    args = SimpleNamespace(gguf=str(model), out=None, force=False)
    with pytest.raises(SystemExit) as excinfo:
        cli.cmd_convert({"pack": str(out)}, args)
    message = str(excinfo.value)
    assert "already holds a pack" not in message
    assert "recognized looped normalized-GPT" in message
    assert "192 layer applications" in message
    assert "docs/DORY.md" in message and "kindi loop-info" in message


def test_convert_still_names_the_destination_for_a_file_it_does_not_refuse(tmp_path, monkeypatch):
    """The routing moved one check earlier, not away: a convertible file still meets the pack guard."""
    from types import SimpleNamespace

    from kindi import __main__ as cli

    out = tmp_path / "pack"
    out.mkdir()
    (out / "kindi_pack.json").write_text("{}", encoding="utf-8")
    model = tmp_path / "other.gguf"
    model.write_bytes(b"GGUF")
    monkeypatch.setattr(convert, "GGUF", lambda _path: FakeGGUF({"general.architecture": "llama"}))
    args = SimpleNamespace(gguf=str(model), out=None, force=False)
    with pytest.raises(SystemExit) as excinfo:
        cli.cmd_convert({"pack": str(out)}, args)
    assert "already holds a pack" in str(excinfo.value)


def test_loop_info_prints_the_virtual_map_and_the_kv_envelope(monkeypatch, capsys):
    import kindi.gguf as gguf_mod
    from types import SimpleNamespace
    from kindi import __main__ as cli

    monkeypatch.setattr(gguf_mod, "GGUF", lambda _path: fake())
    rc = cli.cmd_loop_info({}, SimpleNamespace(gguf="dory.gguf", loops=2, json=False))
    text = capsys.readouterr().out
    assert rc == 0
    assert "112 layer applications (prefix 32 + 40 x recurrent)" in text
    assert "loop pass 2 56-95" in text
    assert "KV per_loop" in text and "KV last_loop" in text
