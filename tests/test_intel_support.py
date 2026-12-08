# SPDX-License-Identifier: AGPL-3.0-only
"""The Arc readiness report: byte arithmetic, family routing and honest limits.

No hardware: the device is the injected `caps` dict, and the pack is a manifest
with the 27B dimensions.  The report is metadata only, so a wrong formula here is
a wrong command/fit line, not a model load.
"""
import json
import os

import pytest

from kindi import cards, intel_support
from kindi.intel_gate import SERVER_2B_SOURCE_SHA256, SERVER_27B_MTP_SOURCE_SHA256, SERVER_27B_SOURCE_SHA256

DEVICE = {"result": "pass", "device_index": 0, "device": {
    "name": "Intel(R) Arc(TM) A770 Graphics", "driver_version": "32.0.101.9175",
    "opencl_c_version": "OpenCL C 1.2", "global_mem_mib": 15932,
    "max_alloc_mib": 4095, "local_mem_kib": 64, "max_work_group_size": 1024}}


def _pack(tmp_path, model="Ternary-Bonsai-2.5-27B"):
    (tmp_path / "kindi_pack.json").write_text(json.dumps({
        "model": model,
        "source_format": "PTQ1_0",
        "source_sha256": SERVER_27B_SOURCE_SHA256,
        "context_length": 262144,
        "bcodes_bytes": 6717440000,
        "dpm_bytes": 419840000,
        "f32_bytes": 104953856,
        "dimensions": {"layers": 64, "width": 5120, "ffn": 17408,
                       "full_attention_interval": 4, "heads": 24, "kv_heads": 4,
                       "head_dim": 256},
    }), encoding="utf-8")
    return tmp_path


def test_kv_sizes_match_the_step_layout():
    kv = intel_support._kv_sizes(16, 4096, 4, 256)
    cells = 16 * 4096 * 4 * 256
    assert cells == 67_108_864
    assert kv["f16"] == 2 * cells * 2
    assert int(kv["q8_0"]) == int(cells * 2 * (1 + 2 / 32))
    assert kv["k8v4"] < kv["q8_0"] < kv["f16"]


def test_bonsai_report_is_the_server_path_and_prices_the_pack(tmp_path):
    report = intel_support.inspect_path(_pack(tmp_path), ctx=8192, caps=DEVICE)
    model = report["model"]
    assert report["result"] == "ok"
    assert model["path_kind"] == "server"
    assert model["geometry"]["attention_layers"] == 16
    assert model["weights"]["stored_bytes"] == 6717440000 + 419840000 + 104953856
    # The server path uses host attention, so it no longer reserves device K/V.
    assert model["device_kv_bytes"] == 0
    assert model["resident_bytes"] == model["weights"]["stored_bytes"]
    assert model["chunked_codes"] is True          # 6.26 GiB codes vs a 4 GiB cap
    assert "KINDI_DEVICE=intel" in model["command"]
    assert model["command"].index("--pack") < model["command"].index("serve")
    assert model["command"].rstrip().endswith(" serve")   # nothing after the subcommand
    assert model["fits"] is True
    assert "host K/V at 8192" in intel_support.render(report)
    assert "server" in intel_support.render(report)


def test_a_same_shaped_bonsai_2_27b_is_a_probe_not_a_server(tmp_path):
    report = intel_support.inspect_path(_pack(tmp_path, model="Ternary-Bonsai-2-27B"),
                                        ctx=8192, caps=DEVICE)
    assert report["model"]["path_kind"] == "probe"
    assert "intel-step" in report["model"]["command"]
    assert "Bonsai 2.5 27B" in report["model"]["reason"]


def test_smaller_arc_pack_is_a_probe_not_a_serving_claim(tmp_path):
    manifest = json.loads((_pack(tmp_path) / "kindi_pack.json").read_text(encoding="utf-8"))
    manifest["dimensions"]["width"] = 2048
    manifest["dimensions"]["layers"] = 32
    (tmp_path / "kindi_pack.json").write_text(json.dumps(manifest), encoding="utf-8")
    model = intel_support.inspect_path(tmp_path, caps=DEVICE)["model"]
    assert model["path_kind"] == "probe"
    assert "intel-step" in model["command"]
    assert "server" not in model["reason"]


def test_the_measured_2b_pack_is_a_server_path(tmp_path):
    manifest = json.loads((_pack(tmp_path) / "kindi_pack.json").read_text(encoding="utf-8"))
    manifest["model"] = "Ternary-Bonsai-2-2B"
    manifest["source_sha256"] = SERVER_2B_SOURCE_SHA256
    manifest["dimensions"].update(width=2048, layers=24)
    manifest.pop("source_format", None)
    (tmp_path / "kindi_pack.json").write_text(json.dumps(manifest), encoding="utf-8")
    model = intel_support.inspect_path(tmp_path, caps=DEVICE)["model"]
    assert model["path_kind"] == "server"
    assert "Bonsai 2 2B" in model["reason"]
    assert "serve" in model["command"]


def test_the_catalog_arc_artifacts_are_the_gate_measured_sources():
    """`kindi models` labels catalog rows; each must name the exact source file
    the server gate was measured on, not just a shape."""
    from kindi.catalog import MODELS
    from kindi.intel_gate import SERVER_2B_SOURCE_SHA256, SERVER_27B_MTP_SOURCE_SHA256, SERVER_27B_SOURCE_SHA256

    assert MODELS["bonsai-2b"]["sha"] == SERVER_2B_SOURCE_SHA256
    assert MODELS["bonsai-2.5-27b"]["sha"] == SERVER_27B_SOURCE_SHA256
    assert MODELS["bonsai25-27b"]["sha"] == SERVER_27B_SOURCE_SHA256
    assert MODELS["bonsai-2.5-27b-mtp"]["sha"] == SERVER_27B_MTP_SOURCE_SHA256


def test_a_2b_pack_from_another_source_quantization_stays_a_probe(tmp_path):
    manifest = json.loads((_pack(tmp_path) / "kindi_pack.json").read_text(encoding="utf-8"))
    manifest["model"] = "Ternary-Bonsai-2-2B"
    manifest["source_sha256"] = SERVER_2B_SOURCE_SHA256
    manifest["dimensions"].update(width=2048, layers=24)
    manifest["source_format"] = "PQ2_0"
    (tmp_path / "kindi_pack.json").write_text(json.dumps(manifest), encoding="utf-8")
    model = intel_support.inspect_path(tmp_path, caps=DEVICE)["model"]
    assert model["path_kind"] == "probe"
    assert "intel-step" in model["command"]


def test_a_five_trit_2b_pack_stays_a_probe(tmp_path):
    manifest = json.loads((_pack(tmp_path) / "kindi_pack.json").read_text(encoding="utf-8"))
    manifest["model"] = "Ternary-Bonsai-2-2B"
    manifest["source_sha256"] = SERVER_2B_SOURCE_SHA256
    manifest["dimensions"].update(width=2048, layers=24)
    manifest["trit_pack"] = 5
    (tmp_path / "kindi_pack.json").write_text(json.dumps(manifest), encoding="utf-8")
    model = intel_support.inspect_path(tmp_path, caps=DEVICE)["model"]
    assert model["path_kind"] == "probe"
    assert "intel-step" in model["command"]


def test_the_measured_five_trit_27b_is_a_server_path(tmp_path):
    """REQ-0020 M3/M4: only the measured 5-trit base artifact is a server path."""
    manifest = json.loads((_pack(tmp_path) / "kindi_pack.json").read_text(encoding="utf-8"))
    manifest["trit_pack"] = 5
    (tmp_path / "kindi_pack.json").write_text(json.dumps(manifest), encoding="utf-8")
    model = intel_support.inspect_path(tmp_path, caps=DEVICE)["model"]
    assert model["path_kind"] == "server"
    assert "serve" in model["command"]

    manifest["source_sha256"] = SERVER_27B_MTP_SOURCE_SHA256
    (tmp_path / "kindi_pack.json").write_text(json.dumps(manifest), encoding="utf-8")
    model = intel_support.inspect_path(tmp_path, caps=DEVICE)["model"]
    assert model["path_kind"] == "probe"
    assert "intel-step" in model["command"]


def test_a_non_arc_intel_gpu_is_not_advertised_as_an_arc_path(tmp_path):
    caps = {"result": "pass", "device_index": 0, "device": {
        "name": "Intel(R) Iris(R) Xe Graphics", "global_mem_mib": 15932,
        "max_alloc_mib": 4095}}
    report = intel_support.inspect_path(_pack(tmp_path), caps=caps)
    assert report["result"] == "not-arc"
    assert report["device"]["arc"] is False
    assert report["model"]["path_kind"] == "none"
    assert "not an Arc" in report["model"]["reason"]
    assert "intel-caps" in report["model"]["command"]


def test_no_device_is_an_unknown_fit_not_a_crash(tmp_path):
    report = intel_support.inspect_path(_pack(tmp_path), caps={"result": "fail", "error": "no loader"})
    assert report["device"]["available"] is False
    assert report["model"]["fits"] is None
    assert report["result"] == "ok"
    assert "none (no loader)" in intel_support.render(report)


def test_context_beyond_the_declared_length_is_named(tmp_path):
    report = intel_support.inspect_path(_pack(tmp_path), ctx=400000, caps=DEVICE)
    assert any("exceeds the pack's declared" in w for w in report["model"]["warnings"])


def test_missing_manifest_or_model_path_names_itself(tmp_path):
    with pytest.raises(ValueError, match="no kindi_pack.json"):
        intel_support.inspect_path(tmp_path)
    with pytest.raises(ValueError, match="does not exist"):
        intel_support.inspect_path(tmp_path / "absent")


def test_inkling_reports_the_cpu_only_limit_not_a_fake_arc_path(tmp_path, monkeypatch):
    """Inkling is the family with no OpenCL kernels; the report must say so."""
    class _G:
        def __init__(self):
            a = "inkling2_loop"
            self.kv = {"general.architecture": a,
                       a + ".block_count": 24, a + ".embedding_length": 2304,
                       a + ".expert_feed_forward_length": 1152, a + ".expert_count": 128,
                       a + ".expert_used_count": 8, a + ".vocab_size": 201024,
                       a + ".vocab_size_unpadded": 200058, a + ".loop.start": 6,
                       a + ".loop.end": 18, a + ".loop.count": 3,
                       a + ".attention.sliding_window": 1024,
                       a + ".attention.sliding_window_pattern": [True] * 24}
            self.tensors = [("token_embd.weight", (8,), 0, 0), ("output.weight", (8,), 0, 0)]
            for ip in range(24):
                self.tensors.append(("blk.%d.ffn_gate_up_exps.weight" % ip, (8,), 0, 0))
                self.tensors.append(("blk.%d.ffn_down_exps.weight" % ip, (8,), 0, 0))
            self.data_start = 0

    model = tmp_path / "inkling.gguf"
    model.write_bytes(b"")
    monkeypatch.setattr(intel_support, "_gguf", lambda _p: _G())
    report = intel_support.inspect_path(model, caps=DEVICE)
    got = report["model"]
    assert got["family"] == "inkling" and got["path_kind"] == "none"
    assert "no Arc backend" in got["reason"]
    assert "CPU engine" in got["warnings"][0]
    assert "device-resident" in intel_support.render(report)


def test_intel_cards_uses_the_probe_and_never_counts_as_cuda():
    got = cards.intel_cards(probe=lambda: DEVICE)
    assert got and got[0]["vendor"] == "intel" and got[0]["verdict"] == "arc"
    assert got[0]["vram_mib"] == 15932
    assert "Inkling 2 Mini is CPU-only" in got[0]["why"]
    assert cards.intel_cards(probe=lambda: {"result": "fail", "error": "x"}) == []
    text = cards.table({"nvidia": [], "amd": [], "intel": got, "wsl2": False})
    assert "intel0" in text and "Arc" in text
    iris = cards.intel_cards(probe=lambda: {
        "result": "pass", "device_index": 0,
        "device": {"name": "Intel(R) Iris(R) Xe Graphics", "global_mem_mib": 8192}})
    assert iris[0]["verdict"] == "intel"
    assert "not supported" in cards.table({"nvidia": [], "amd": [], "intel": iris,
                                           "wsl2": False})


def test_the_dory_report_uses_the_whole_model_kv_not_one_layer(tmp_path, monkeypatch):
    class _G(object):
        kv = {
            "general.architecture": "dory", "dory.block_count": 72,
            "dory.input_layer_count": 16, "dory.recurrent_layer_count": 40,
            "dory.output_layer_count": 16, "dory.num_loops": 4,
            "dory.recurrent_kv_cache_mode": "per_loop",
            "dory.layer_pattern": "S-S-S-*-" * 9,
            "dory.rope.profile": [2, 1, 2, 1, 2, 1, 1, 1] * 9,
            "dory.rope.dimension_count": 256, "dory.rope.freq_base": 1e7,
            "dory.rope.freq_base_2": 1e4, "dory.attention.head_count": 16,
            "dory.attention.head_count_kv": 4, "dory.attention.key_length": 256,
            "dory.attention.value_length": 256, "dory.attention.sliding_window": 1024,
            "dory.embedding_length": 2560, "dory.feed_forward_length": 7168,
            "dory.context_length": 262144, "dory.init_std": 0.01,
            "dory.alpha_init": 0.05, "dory.gate_init": 50.0,
        }
        tensors = []

    model = tmp_path / "dory.gguf"
    model.write_bytes(b"DORY")
    monkeypatch.setattr(intel_support, "_gguf", lambda _p: _G())
    report = intel_support.inspect_path(model, ctx=4096, loops=2, caps=DEVICE)
    model = report["model"]
    assert model["family"] == "dory" and model["path_kind"] == "reference"
    assert model["kv"]["per_layer_token_bytes"] == 4096
    assert model["kv"]["bytes_per_token"] == model["kv"]["per_loop_bytes"] // 4096
    assert "--loops 2" in model["command"] and "--n-new 1" in model["command"]
    assert any("device weights only" in w for w in model["warnings"])


def test_a_context_beyond_the_dory_file_is_warned(tmp_path, monkeypatch):
    class _G(object):
        kv = {
            "general.architecture": "dory", "dory.block_count": 72,
            "dory.input_layer_count": 16, "dory.recurrent_layer_count": 40,
            "dory.output_layer_count": 16, "dory.num_loops": 4,
            "dory.recurrent_kv_cache_mode": "per_loop",
            "dory.layer_pattern": "S-S-S-*-" * 9,
            "dory.rope.profile": [2, 1, 2, 1, 2, 1, 1, 1] * 9,
            "dory.rope.dimension_count": 256, "dory.rope.freq_base": 1e7,
            "dory.rope.freq_base_2": 1e4, "dory.attention.head_count": 16,
            "dory.attention.head_count_kv": 4, "dory.attention.key_length": 256,
            "dory.attention.value_length": 256, "dory.attention.sliding_window": 1024,
            "dory.embedding_length": 2560, "dory.feed_forward_length": 7168,
            "dory.context_length": 262144, "dory.init_std": 0.01,
            "dory.alpha_init": 0.05, "dory.gate_init": 50.0,
        }
        tensors = []

    model = tmp_path / "dory.gguf"
    model.write_bytes(b"DORY")
    monkeypatch.setattr(intel_support, "_gguf", lambda _p: _G())
    report = intel_support.inspect_path(model, ctx=262145, loops=2, caps=DEVICE)
    assert any("exceeds the file's declared" in w for w in report["model"]["warnings"])
    assert intel_support._human_bytes(1048576) == "1.00 MiB"


def test_the_dory_command_is_absolute_and_carries_the_requested_loops():
    command = intel_support._dory_command("model.gguf", 3)
    tool = os.path.join(intel_support._REPO_ROOT, "tools", "dory_reference.py")
    assert os.path.isabs(tool) and tool in command      # a relative tools/ path would fail
    assert "--loops 3" in command and "--n-new 1" in command


def test_loops_beyond_the_dory_contract_are_refused(tmp_path, monkeypatch):
    class _G(object):
        kv = {
            "general.architecture": "dory", "dory.block_count": 72,
            "dory.input_layer_count": 16, "dory.recurrent_layer_count": 40,
            "dory.output_layer_count": 16, "dory.num_loops": 4,
            "dory.recurrent_kv_cache_mode": "per_loop",
            "dory.layer_pattern": "S-S-S-*-" * 9,
            "dory.rope.profile": [2, 1, 2, 1, 2, 1, 1, 1] * 9,
            "dory.rope.dimension_count": 256, "dory.rope.freq_base": 1e7,
            "dory.rope.freq_base_2": 1e4, "dory.attention.head_count": 16,
            "dory.attention.head_count_kv": 4, "dory.attention.key_length": 256,
            "dory.attention.value_length": 256, "dory.attention.sliding_window": 1024,
            "dory.embedding_length": 2560, "dory.feed_forward_length": 7168,
            "dory.context_length": 262144, "dory.init_std": 0.01,
            "dory.alpha_init": 0.05, "dory.gate_init": 50.0,
        }
        tensors = []

    model = tmp_path / "dory.gguf"
    model.write_bytes(b"DORY")
    monkeypatch.setattr(intel_support, "_gguf", lambda _p: _G())
    with pytest.raises(ValueError, match="Dory loops must be 1..4"):
        intel_support.inspect_path(model, loops=99, caps=DEVICE)


def test_cli_ctx_is_not_erased_by_the_subcommand_default():
    """`kindi --ctx N intel-support PACK` must keep N (the plan subparser had the same bug)."""
    from kindi.__main__ import _build_parser

    p = _build_parser()
    assert p.parse_args(["--ctx", "4096", "intel-support", "x"]).ctx == 4096
    assert p.parse_args(["intel-support", "x", "--ctx", "8192"]).ctx == 8192
    assert p.parse_args(["intel-support", "x"]).ctx is None


def test_json_report_is_sorted_and_serializable(tmp_path):
    report = intel_support.inspect_path(_pack(tmp_path), caps=DEVICE)
    text = intel_support.dumps(report)
    assert '"probe": "intel-support"' in text
    assert json.loads(text)["model"]["path_kind"] == "server"
    assert os.path.isabs(report["model"]["path"])


class _QwenG(object):
    def __init__(self):
        self.kv = {
            "general.architecture": "qwen4exp", "general.name": "Qwen4-35B-A3B",
            "qwen4exp.block_count": 41, "qwen4exp.nextn_predict_layers": 1,
            "qwen4exp.embedding_length": 2048, "qwen4exp.expert_count": 256,
            "qwen4exp.expert_used_count": 8, "qwen4exp.context_length": 262144,
        }
        from kindi import qwen4exp_quant as Q
        self.tensors = [
            ("blk.0.ffn_gate_exps.weight", [2048, 512, 256], Q.Q4_K, 0),
            ("blk.0.ffn_up_exps.weight", [2048, 512, 256], Q.Q4_K, 0),
            ("blk.0.ffn_down_exps.weight", [512, 2048, 256], Q.IQ4_XS, 0),
            ("blk.0.attn_q.weight", [2048, 2048], Q.Q8_0, 0),
            ("blk.40.ffn_gate_exps.weight", [2048, 512, 256], Q.Q4_K, 0),
        ]


class _QwenShard2(object):
    def __init__(self):
        from kindi import qwen4exp_quant as Q
        self.kv = {}
        self.tensors = [("per_layer_token_embd.weight", [2048, 262144], Q.IQ4_NL, 0)]


def _fake_gguf(path):
    return _QwenG() if str(path).endswith("00001-of-00002.gguf") else _QwenShard2()


def test_qwen4_reports_the_arc_expert_reference_and_the_mtp_block(tmp_path, monkeypatch):
    model = tmp_path / "qwen4-00001-of-00002.gguf"
    model.write_bytes(b"Q4")
    (tmp_path / "qwen4-00002-of-00002.gguf").write_bytes(b"Q4")
    monkeypatch.setattr(intel_support, "_gguf", _fake_gguf)
    report = intel_support.inspect_path(model, caps=DEVICE)
    m = report["model"]
    assert report["result"] == "ok"
    assert m["family"] == "qwen4" and m["path_kind"] == "reference"
    assert m["geometry"]["layers"] == 40 and m["geometry"]["mtp_blocks"] == 1
    assert m["tensors"]["experts"] == 3
    assert m["weights"]["mtp_bytes"] > 0
    assert m["weights"]["expert_bytes"] >= m["weights"]["device_hot_bytes"] > 0
    assert m["fits"] is None
    assert "qwen4_arc_reference.py" in m["command"]
    assert any("MTP block" in w for w in m["warnings"])
    text = intel_support.render(report)
    assert "main layers" in text and "hot set" in text


class _QwenBad(_QwenG):
    def __init__(self):
        super().__init__()
        from kindi import qwen4exp_quant as Q
        self.tensors[0] = ("blk.0.ffn_gate_exps.weight", [2048, 512, 256], Q.Q8_0, 0)


def test_qwen4_reports_an_unsupported_expert_type_without_a_command(tmp_path, monkeypatch):
    model = tmp_path / "qwen4-00001-of-00002.gguf"
    model.write_bytes(b"Q4")
    (tmp_path / "qwen4-00002-of-00002.gguf").write_bytes(b"Q4")
    monkeypatch.setattr(intel_support, "_gguf", lambda p: _QwenBad() if str(p).endswith("00001-of-00002.gguf") else _QwenShard2())
    report = intel_support.inspect_path(model, caps=DEVICE)
    m = report["model"]
    assert report["result"] == "unsupported"
    assert m["path_kind"] == "none" and m["command"] == ""
    assert "no Arc expert kernel" in m["reason"]
    assert any("no Arc kernel" in w for w in m["warnings"])


def test_qwen4_reports_a_missing_shard_instead_of_offering_a_broken_command(tmp_path, monkeypatch):
    model = tmp_path / "qwen4-00001-of-00002.gguf"
    model.write_bytes(b"Q4")
    monkeypatch.setattr(intel_support, "_gguf", _fake_gguf)
    report = intel_support.inspect_path(model, caps=DEVICE)
    m = report["model"]
    assert report["result"] == "unsupported"
    assert m["path_kind"] == "none" and m["command"] == ""
    assert "incomplete" in m["reason"]
    assert any("missing" in w for w in m["warnings"])


def test_qwen4_uses_the_configured_hot_set_in_the_report_and_command(tmp_path, monkeypatch):
    model = tmp_path / "qwen4-00001-of-00002.gguf"
    model.write_bytes(b"Q4")
    (tmp_path / "qwen4-00002-of-00002.gguf").write_bytes(b"Q4")
    monkeypatch.setattr(intel_support, "_gguf", _fake_gguf)
    monkeypatch.setenv("KINDI_QWEN4_HOT_GB", "4")
    report = intel_support.inspect_path(model, caps=DEVICE)
    m = report["model"]
    assert "--hot-gb 4.0" in m["command"]
    assert m["weights"]["device_hot_bytes"] == min(4 << 30, m["weights"]["expert_bytes"])
