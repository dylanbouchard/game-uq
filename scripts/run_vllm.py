#!/usr/bin/env python3
"""Serve one local/Hugging Face model on RunPod through vLLM's chat API."""
import argparse
import importlib.util
import json
import os
import shlex
import sys


def command(args):
    if args.api_server_count > 1:
        # Several frontend processes need `vllm serve`; one Python API process becomes
        # CPU-bound serializing per-token alternative logprobs at high concurrency.
        cmd = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", args.model,
               "--api-server-count", str(args.api_server_count)]
    else:
        cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", args.model]
    cmd += ["--host", args.host, "--port", str(args.port),
           "--max-model-len", str(args.max_model_len),
           "--gpu-memory-utilization", str(args.gpu_memory_utilization),
           "--tensor-parallel-size", str(args.tensor_parallel_size),
           "--max-logprobs", str(args.max_logprobs),
           "--dtype", args.dtype, "--seed", str(args.seed),
           "--generation-config", "vllm",
           "--default-chat-template-kwargs", json.dumps({"enable_thinking": args.thinking})]
    if args.served_model_name:
        cmd += ["--served-model-name", args.served_model_name]
    if args.revision:
        cmd += ["--revision", args.revision, "--tokenizer-revision", args.revision]
    # Same tokenizer setting as watermark-uq-source/src/watermarking/models.py.
    tokenizer_mode = args.tokenizer_mode
    if not tokenizer_mode and args.model == "mistralai/Ministral-3-8B-Instruct-2512":
        tokenizer_mode = "mistral"
    if tokenizer_mode:
        cmd += ["--tokenizer-mode", tokenizer_mode]
    if args.quantization:
        cmd += ["--quantization", args.quantization]
    if args.enforce_eager:
        cmd += ["--enforce-eager"]
    if args.max_num_seqs:
        cmd += ["--max-num-seqs", str(args.max_num_seqs)]
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Hub ID or path to downloaded model")
    parser.add_argument("--served-model-name", help="optional API model alias")
    parser.add_argument("--revision", help="pin model and tokenizer to a Hub commit")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-logprobs", type=int, default=50)
    parser.add_argument("--dtype", default="auto", choices=["auto", "half", "bfloat16", "float"])
    parser.add_argument("--tokenizer-mode")
    parser.add_argument("--quantization")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--api-server-count", type=int, default=1,
                        help="frontend API processes (>1 launches through `vllm serve`)")
    parser.add_argument("--max-num-seqs", type=int,
                        help="server cap on concurrent sequences (vLLM default on A100: 256)")
    parser.add_argument("--dry-run", action="store_true", help="print command without loading vLLM")
    args = parser.parse_args()
    if not 0 < args.gpu_memory_utilization < 1:
        parser.error("--gpu-memory-utilization must be between 0 and 1")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if min(args.max_model_len, args.tensor_parallel_size, args.max_logprobs) < 1:
        parser.error("context length, GPU count and max logprobs must be positive")
    if args.host not in ("127.0.0.1", "localhost", "::1") and not os.getenv("VLLM_API_KEY"):
        parser.error("set VLLM_API_KEY before binding to an external interface")
    cmd = command(args)
    print(shlex.join(cmd), flush=True)
    if args.dry_run:
        return
    if importlib.util.find_spec("vllm") is None:
        parser.error("vLLM not installed in this Python; run scripts/setup_vllm.sh on the pod")
    # Keep Hub credentials and API key in the environment, out of the printed command.
    os.environ.setdefault("HF_HOME", "/workspace/huggingface")
    os.execv(sys.executable, cmd)


if __name__ == "__main__":
    main()
