# Local model serving on RunPod

Run these commands **on the existing Linux/NVIDIA pod**, after copying or cloning this
repository there. Setup creates an isolated environment and pins vLLM to `0.34.0`,
matching `../watermark-uq-source/scripts/run_vllm.py`. It does not install the
watermark processors: these experiments need ordinary model generations.

```bash
cd /workspace/game-uq
bash scripts/setup_vllm.sh
# For gated models, export HF_TOKEN with an authorized Hugging Face token first.
/workspace/game-uq-venv/bin/python scripts/run_vllm.py --model Qwen/Qwen3-8B
```

The model is an example, not a finalized study selection. GPU memory requirements
depend on model, context length and concurrency. Default settings use one GPU,
90% GPU memory, 8,192 tokens of total context and up to 50 alternative logprobs.
Use `--tensor-parallel-size 2` for two GPUs, `--max-model-len` to adjust context,
or `--quantization` for a compatible quantized checkpoint. The total context must
cover both the prompt and requested output. If compilation fails, try
`--enforce-eager`. Driver/wheel compatibility must be checked on the actual pod.
Override `VLLM_VERSION` and `VLLM_VENV` during setup if needed; setup records the
installed packages in the environment's `requirements-resolved.txt`.

Keep the server in a persistent terminal, for example `tmux new -s game-vllm`,
and detach with Ctrl-b then d. Stop the server with Ctrl-c before loading a
different model on the same GPU. Model downloads use `/workspace/huggingface`
unless `HF_HOME` is already set; use a mounted persistent volume if your pod's
`/workspace` is ephemeral. Use `--revision COMMIT_SHA` to pin Hub weights and
tokenizer, and retain the printed launch command with the eventual run metadata.

In a second pod terminal, after the server reports it is ready:

```bash
python3 scripts/check_vllm.py
```

This checks `/v1/models`, chat completion and all 50 requested alternatives per
generated token using a synthetic prompt. It does not read the game datasets.
The server defaults to loopback. To call it from your laptop, forward through the
pod's SSH connection (replace the placeholders with its connection details):

```bash
ssh -N -L 8000:127.0.0.1:8000 -p SSH_PORT root@POD_HOST
# In another laptop terminal, from this repository:
python3 scripts/check_vllm.py
```

For a RunPod HTTP proxy, expose port 8000 in the pod configuration and launch with
`--host 0.0.0.0`. The launcher requires `VLLM_API_KEY` in that mode. Set the same
key in the client's environment, and use
`--base-url https://POD_ID-8000.proxy.runpod.net/v1` for the check. Keys stay in
environment variables rather than command arguments.

`--generation-config vllm` avoids checkpoint-specific sampling defaults. Actual
experiment requests must explicitly set temperature, top-p, output budget and
seed. Thinking is disabled via the chat template by default; `--thinking` enables
it where the model supports that switch. This is model-specific: Nemotron Nano
v2 requires a `/no_think` message marker, as in the reference project's model
settings. The launcher carries over the Ministral 3 tokenizer setting. It does
not claim universal reasoning control. For UQ, keep raw per-token API responses;
the existing Together client currently summarizes most token logprobs away.

## Experiment handoff

The current `strategic_uq.run` runner is Together-only and generates its own game
instances. Do not use it as the runner for the frozen RQ1 files. The next stage
is to finalize prompt rendering, model selection, reference-sample count, UQ
scorers and grading tolerances, then connect a dataset reader to this chat API.
Send only rendered `parameters` to the model; keep `optimal_action` and
`optimal_payoff` exclusively for grading. No experiment inference is launched by
these scripts.

References: [vLLM GPU installation](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/)
and [server arguments](https://docs.vllm.ai/en/latest/cli/serve/).
