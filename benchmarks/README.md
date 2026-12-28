# Built-in vLLM serving benchmark: baseline vs glimmer_tree_xpu

All numbers below are produced by the official vLLM benchmark
(`vllm bench serve`), not by a custom script. The comparison isolates one
variable: whether `glimmer_tree_xpu` is installed.

## Method

- Same machine, same image, same model, same vLLM flags for both runs:
  - Hardware: **1x Intel Arc Pro B70 (32 GB)** passed through to the test VM;
    guest PCI address `01:00.0`, host link trained at **PCIe 3.0 x4 (8 GT/s,
    x4)**; `ZE_AFFINITY_MASK=0`
  - Host CPU: AMD Ryzen 9 5950X, 16 cores / 32 threads
  - Host motherboard: ASUSTeK ROG STRIX B550-A GAMING (BIOS AMI 3646)
  - Host RAM: 32 GB DDR4-2133 (4 x 8 GB G.Skill F4-3200C14-8GTZR)
  - VM: Proxmox Q35/OVMF VM `gpu-node`, 16 vCPUs, 24 GB RAM
  - Storage: host WD PC SN740 512 GB NVMe SSD; VM has a 320 GB virtual disk
  - Hypervisor: Proxmox VE 9.3.1, host kernel `7.3.11-1-pve`
  - VM OS: Ubuntu 26.04.1 LTS, kernel `7.0.0-56-generic`, Docker 29.10.2
  - Software: single-GPU run (no multi-GPU or tensor parallelism); image
    `vllm-xpu-muse-dev:q4tree-hybrid`, vLLM
    `0.36.0rc1.dev845+g22b45754a.xpu`, `glimmer_tree_xpu` 0.1.0
  - Model: `/models/muse` (`muse15-gptq-lmhead`); drafter `/models/draft`
    (`muse15-assist-int4`); served as `muse-glimmer-1.5-30b`.
  - Server flags:
    `--served-model-name muse-glimmer-1.5-30b --host 0.0.0.0 --port 8001
    --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.93
    --kv-cache-dtype auto --max-num-seqs 8 --max-num-batched-tokens 4096
    --enable-prefix-caching --reasoning-parser muse_glimmer
    --tool-call-parser muse_glimmer --enable-auto-tool-choice
    --trust-remote-code --speculative-config '{"method":"dflash","model":"/models/draft","num_speculative_tokens":15}'`
    (with `--dtype bfloat16` and `--kv-cache-dtype auto`, KV cache is BF16)
  - Plugin/XPU environment for the plugin run:
    `GLIMMER_TREE_HYBRID=1 GLIMMER_Q4_TREE=1 GLIMMER_W4A8_MIN_TOKENS=72
    GLIMMER_TREE_LAUNCH_SLIDING=32,64,8,2,8
    GLIMMER_TREE_LAUNCH_GLOBAL=32,32,8,2,8 GLIMMER_Q4_TREE_TAU=1.65
    GLIMMER_Q4_TREE_TAU_SAMPLE=1.65 GLIMMER_Q4_TREE_DEBUG=1
    ZE_AFFINITY_MASK=0 ONEAPI_DEVICE_SELECTOR=level_zero:0
    VLLM_TARGET_DEVICE=xpu OMP_NUM_THREADS=4 NEOReadDebugKeys=1
    EnableDeferBacking=1 HF_HUB_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn`
    (baseline uses the same flags/environment with `glimmer_tree_xpu` uninstalled).
- **Baseline:** `glimmer_tree_xpu` uninstalled from the vLLM venv; the separate
  `vllm-fractional-q4` prerequisite remains installed in both runs.
- **Plugin:** `glimmer_tree_xpu` 0.1.0 installed from
  `Miner-Ninja/vllm-glimmer-tree-xpu` commit
  `4d788bfff21f03b168758bc516985f01297b080e` with
  `pip install --no-deps --no-build-isolation`.
- Dataset: public Hugging Face dataset
  [`Aeala/ShareGPT_Vicuna_unfiltered`](https://huggingface.co/datasets/Aeala/ShareGPT_Vicuna_unfiltered),
  file `ShareGPT_V4.3_unfiltered_cleaned_split.json` (ShareGPT V4.3 cleaned split).
- Workload per concurrency point: `--num-prompts 16`,
  `--sharegpt-output-len 512`, `temperature=1.0`, `ignore-eos`, `seed=0`;
  concurrency `C = 1, 2, 4, 8`. Each concurrency point was run once with
  `vllm bench serve`; it reports medians/means over the 16 requests.
- Every executed benchmark run completed **16/16 requests, 0 failed**, for
  both baseline and plugin.

## Where to get the dataset

The dataset is public on Hugging Face:
<https://huggingface.co/datasets/Aeala/ShareGPT_Vicuna_unfiltered/tree/main>.

Download the exact file used for these runs:

```bash
mkdir -p sharegpt
hf download Aeala/ShareGPT_Vicuna_unfiltered \
  ShareGPT_V4.3_unfiltered_cleaned_split.json \
  --repo-type dataset \
  --local-dir sharegpt
```

`hf download` is part of `huggingface_hub` (`pip install huggingface_hub`).
No token is required for this public dataset. From the benchmark host, put the
file at the path expected by the server container:

```bash
docker cp sharegpt/ShareGPT_V4.3_unfiltered_cleaned_split.json \
  vllm-muse-plugin:/tmp/ShareGPT.json
```

The command below uses `--dataset-path /tmp/ShareGPT.json` inside the
container. If the server is launched without a container, pass the local path
to `ShareGPT_V4.3_unfiltered_cleaned_split.json` instead.

## Command

```bash
vllm bench serve \
  --backend openai-chat \
  --base-url http://127.0.0.1:8001 \
  --endpoint /v1/chat/completions \
  --model muse-glimmer-1.5-30b \
  --tokenizer /models/muse \
  --dataset-name sharegpt \
  --dataset-path /tmp/ShareGPT.json \
  --sharegpt-output-len 512 \
  --num-prompts 16 \
  --max-concurrency "$C" \
  --temperature 1.0 \
  --ignore-eos \
  --seed 0 \
  --save-result \
  --result-dir ./results-sharegpt \
  --result-filename "${MODE}-sharegpt-c${C}.json"
```

`C` = 1, 2, 4, 8; `MODE` = `baseline` or `plugin`.

## Results (ShareGPT, BF16)

All percentages below are **plugin relative to baseline**:
`Δ = (plugin - baseline) / baseline * 100%`. For throughput/acceptance a
positive `+` is faster/more; for latency (TTFT/TPOT) a negative `-` is better.
`Output tok/s` is aggregate output tokens over the whole benchmark wall time
(including TTFT). `Per-stream tok/s = 1000 / mean TPOT ms`.

### Throughput

| Concurrency | Baseline output tok/s | Plugin output tok/s | Δ output | Baseline per-stream tok/s | Plugin per-stream tok/s | Δ per-stream |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 76.46 | 91.36 | **+19.5%** | 79.8 | 95.2 | **+19.2%** |
| 2 | 111.04 | 144.34 | **+30.0%** | 60.4 | 78.7 | **+30.2%** |
| 4 | 151.62 | 208.43 | **+37.5%** | 43.7 | 59.5 | **+35.9%** |
| 8 | 187.18 | 252.67 | **+35.0%** | 26.8 | 38.5 | **+43.6%** |

### Latency and speculative acceptance

| Concurrency | Baseline median TTFT | Plugin median TTFT | Δ TTFT | Baseline mean TPOT | Plugin mean TPOT | Δ TPOT | Baseline accept | Plugin accept | Δ accept |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 191.0 ms | 195.6 ms | +2.4% | 12.52 ms | 10.50 ms | **-16.1%** | 15.02% | 18.74% | **+24.8%** |
| 2 | 231.1 ms | 225.6 ms | **-2.4%** | 16.55 ms | 12.71 ms | **-23.2%** | 13.93% | 19.82% | **+42.2%** |
| 4 | 305.5 ms | 320.2 ms | +4.8% | 22.86 ms | 16.82 ms | **-26.4%** | 12.43% | 19.87% | **+59.8%** |
| 8 | 667.2 ms | 499.0 ms | **-25.2%** | 37.28 ms | 25.95 ms | **-30.4%** | 13.92% | 19.32% | **+38.8%** |

Acceptance length mean (`spec_decode_acceptance_length`): baseline 3.25 / 3.09 /
2.86 / 3.09; plugin 3.81 / 3.97 / 3.98 / 3.90 at C=1/2/4/8.

Summary: plugin improves output throughput by **+19.5% to +37.5%** and
per-stream decode speed by **+19.2% to +43.6%**; mean TPOT improves
**-16.1% to -30.4%** (lower is better); speculative acceptance rises from
12.4-15.0% to 18.7-19.9%. Median TTFT is mixed (-25.2% at C=8, +4.8% at C=4).

Raw JSON/log files are in `results-sharegpt/`:
`baseline-sharegpt-c{1,2,4,8}.json` / `.log` and
`plugin-sharegpt-c{1,2,4,8}.json` / `.log`.

## Note on the earlier random-dataset run

An earlier `--dataset-name random` synthetic run was not kept for publication:
random token prompts destroy speculative acceptance (3-5% acceptance vs
12-20% on ShareGPT), so absolute `vllm bench serve` numbers are much lower and
not representative of real prompts.
