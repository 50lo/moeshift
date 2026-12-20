#!/usr/bin/env python3
"""Offline synthetic inference checks; requires the existing gguf-py dependencies.

Usage: python test-moeshift-inference.py BUILD_BIN [BASELINE_COMPLETION]
Synthetic weights exercise execution, not model quality or performance.
"""
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gguf-py"))
from gguf import GGUFWriter


def model(path):
    rng = np.random.default_rng(17)
    writer = GGUFWriter(path, "qwen4exp")
    tokens = ["<unk>", "<s>", "</s>"] + [f"<0x{i:02X}>" for i in range(256)] + ["▁"] + list("abcdefghijklmnopqrstuvwxyz")
    writer.add_tokenizer_model("llama")
    writer.add_token_list(tokens)
    writer.add_token_types([2, 3, 3] + [6] * 256 + [1] * 27)
    writer.add_token_scores([0.0] * len(tokens))
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    writer.add_unk_token_id(0)
    writer.add_add_bos_token(True)
    writer.add_chat_template("{{ bos_token }}{% for m in messages %}{{ m['content'] }}{% endfor %}")
    writer.add_context_length(256)
    writer.add_embedding_length(32)
    writer.add_block_count(2)
    writer.add_head_count(4)
    writer.add_layer_norm_rms_eps(1e-5)

    def tensor(name, shape, norm=False):
        data = np.ones(shape, dtype=np.float32) if norm else (rng.standard_normal(shape) * .05).astype(np.float32)
        if name == "output.weight":
            data[:259] = 0  # Keep synthetic output in printable token pieces.
        writer.add_tensor(name, data)

    writer.add_head_count_kv(4)
    writer.add_feed_forward_length(64)
    writer.add_rope_dimension_count(8)
    writer.add_array("qwen4exp.rope.dimension_sections", [2, 2, 0, 0])
    writer.add_ssm_conv_kernel(4)
    writer.add_ssm_inner_size(32)
    writer.add_ssm_state_size(8)
    writer.add_ssm_time_step_rank(4)
    writer.add_ssm_group_count(4)
    writer.add_expert_count(4)
    writer.add_expert_used_count(2)
    writer.add_expert_feed_forward_length(64)
    writer.add_expert_shared_feed_forward_length(64)
    for key, value in {
        "hyper_connection.count": 4,
        "hyper_connection.low_rank": 8,
        "attention.indexer.head_count": 2,
        "attention.indexer.key_length": 8,
        "attention.indexer.top_k": 32,
        "full_attention_interval": 2,
    }.items():
        writer.add_uint32("qwen4exp." + key, value)
    writer.add_array("qwen4exp.attention.compress_ratios", [0, 4])

    tensor("token_embd.weight", (len(tokens), 32))
    tensor("output.weight", (len(tokens), 32))
    tensor("output_hc_norm.weight", (128,), True)
    tensor("output_hc_down.weight", (8, 128))
    tensor("output_hc_up.weight", (128, 8))

    for layer in range(2):
        prefix = f"blk.{layer}."
        for part in ("attn", "ffn"):
            tensor(prefix + f"hc_{part}_norm.weight", (128,), True)
            tensor(prefix + f"hc_{part}_up.weight", (128, 8))
            tensor(prefix + f"hc_{part}_down_inject.weight", (12, 128))
        tensor(prefix + "ffn_gate_inp.weight", (4, 32))
        tensor(prefix + "ffn_gate_inp_shexp.weight", (32,))
        for name, shape in (("gate", (64, 32)), ("up", (64, 32)), ("down", (32, 64))):
            tensor(prefix + f"ffn_{name}_exps.weight", (4, *shape))
            tensor(prefix + f"ffn_{name}_shexp.weight", shape)

    for name, shape in {
        "attn_qkv_gate.weight": (128, 32),
        "ssm_conv1d.weight": (96, 4),
        "ssm_dt.bias": (4,),
        "ssm_a": (4,),
        "ssm_beta_alpha.weight": (8, 32),
        "ssm_norm.weight": (8,),
        "ssm_out.weight": (32, 32),
    }.items():
        tensor("blk.0." + name, shape)
    for name, shape in {
        "attn_q.weight": (64, 32),
        "attn_k.weight": (32, 32),
        "attn_v.weight": (32, 32),
        "attn_output.weight": (32, 32),
        "attn_q_norm.weight": (8,),
        "attn_k_norm.weight": (8,),
        "indexer.q_proj.weight": (16, 32),
        "indexer.k_proj.weight": (8, 32),
        "indexer.q_norm.weight": (8,),
        "indexer.k_norm.weight": (8,),
    }.items():
        tensor("blk.1." + name, shape)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def request(port, method, path, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        conn.request(method, path, None if body is None else json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = response.read()
        assert response.status == 200, data
        return json.loads(data)
    finally:
        conn.close()


if __name__ == "__main__":
    binaries = Path(sys.argv[1]).resolve()
    baseline = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else None
    with tempfile.TemporaryDirectory(prefix="moeshift-inference-") as tmp:
        root = Path(tmp)
        path = root / "qwen4.gguf"
        model(path)
        args = {"model": str(path), "alias": "qwen4", "ctx-size": 128, "n-gpu-layers": 0, "threads": 2}
        profiles = {
            "qwen4": {"args": args},
            "qwen4-offload": {"args": {**args, "alias": "qwen4-offload", "n-gpu-layers": 99}},
        }
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        config = root / "config.json"
        config.write_text(json.dumps({"host": "127.0.0.1", "port": port, "models": profiles}))
        env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_", "LES_", "MB_"))}
        with (root / "server.log").open("w+", errors="replace") as log:
            proc = subprocess.Popen([str(binaries / "moeshift"), "--config", str(config)], env=env, stdout=log, stderr=log)
            try:
                deadline = time.monotonic() + 20
                while True:
                    try:
                        request(port, "GET", "/health")
                        break
                    except OSError:
                        assert proc.poll() is None and time.monotonic() < deadline, "Server did not start"
                        time.sleep(.05)
                for arch in profiles:
                    body = {"model": arch, "prompt": "abc", "max_tokens": 8, "temperature": 0, "seed": 1}
                    result = request(port, "POST", "/v1/completions", body)
                    assert result["usage"]["completion_tokens"] > 0
                    if baseline:
                        command = [str(baseline), "-m", profiles[arch]["args"]["model"], "-p", "abc",
                                   "-n", "8", "-c", "128", "-ngl", "0", "-t", "2", "--temp", "0", "--seed", "1",
                                   "--no-display-prompt", "--no-warmup", "-no-cnv"]
                        expected = subprocess.run(command, env=env, capture_output=True, timeout=30, check=True)
                        assert expected.stdout.decode().strip() == result["choices"][0]["text"].strip(), (arch, expected.stdout, result)
                    chat = request(port, "POST", "/v1/chat/completions", {
                        "model": arch, "messages": [{"role": "user", "content": "abc"}], "max_tokens": 4, "temperature": 0})
                    assert chat["usage"]["completion_tokens"] > 0
                    # A follow-up that repeats the conversation only processes its new tokens.
                    first = request(port, "POST", "/v1/completions", {**body, "cache_prompt": True})
                    follow_up = {**body, "prompt": "abc" + first["choices"][0]["text"] + "xyz"}
                    cached = request(port, "POST", "/v1/completions", {**follow_up, "cache_prompt": True})
                    fresh = request(port, "POST", "/v1/completions", {**follow_up, "cache_prompt": False})
                    live = first["usage"]["total_tokens"] - 1  # The last token was sampled but not processed.
                    assert cached["timings"]["cache_n"] == live, (arch, live, cached["timings"])
                    assert fresh["timings"]["cache_n"] == 0, (arch, fresh["timings"])
                    assert cached["choices"][0]["text"] == fresh["choices"][0]["text"], (arch, cached, fresh)
                    print("PASS synthetic prefill/decode, chat, completions and follow-up:", arch)
            except BaseException:
                log.seek(0)
                print(log.read(), file=sys.stderr)
                raise
            finally:
                proc.terminate()
                proc.wait(timeout=15)
