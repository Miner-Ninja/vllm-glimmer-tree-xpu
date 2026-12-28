# glimmer_tree_xpu

vLLM general plugin adding XPU probability-tree verification and related
optimizations for Muse-Glimmer 1.5 30B with a DFlash-2 speculative drafter.

The plugin installs through the standard `vllm.general_plugins` entry point and
patches the DFlash-2 speculator, rejection sampler, and attention backend at
class level. No vLLM source files are modified.

Tested against vLLM `0.36.0rc1.dev845+g22b45754a` on Intel Arc Pro B70 (XPU)
with Muse-Glimmer 1.5 30B GPTQ weights and the Meta INT4 assistant model.
The plugin version is pinned to the vLLM internals it patches; check
compatibility before upgrading vLLM.

## Install

From GitHub (recommended):

```bash
pip install --no-deps --no-build-isolation \
  git+https://github.com/Miner-Ninja/vllm-glimmer-tree-xpu.git
```

Or from a local checkout:

```bash
pip install --no-deps --no-build-isolation -e /path/to/vllm-glimmer-tree-xpu
```

vLLM loads the `glimmer_tree` entry point automatically. The plugin only
activates when DFlash-2 speculative decoding is configured; requests that
require chain-ordered logits or sampling (structured outputs, logprobs,
penalties, `extra_args`, watermarking, etc.) automatically fall back to a
chain.

## Configuration

| Variable | Default | Meaning |
|---|---:|---|
| `GLIMMER_Q4_TREE` | `1` | Enable probability-tree verification; `0` disables |
| `GLIMMER_Q4_TREE_CHAIN` | `0` | Force chain verification for A/B testing |
| `GLIMMER_TREE_HYBRID` | `1` | Use the hybrid path for global attention layers |
| `GLIMMER_Q4_TREE_TAU` | `1.65` | Tree verification threshold |
| `GLIMMER_Q4_TREE_TAU_SAMPLE` | `1.65` | Sampling threshold |
| `GLIMMER_Q4_TREE_DEBUG` | `0` | Extra tree diagnostics |
| `GLIMMER_W4A8_MIN_TOKENS` | unset | Enable the W4A8 path at/above this token count |
| `GLIMMER_TREE_LAUNCH_SLIDING` | built-in | Sliding-layer launch configuration |
| `GLIMMER_TREE_LAUNCH_GLOBAL` | built-in | Global-layer launch configuration |
| `GLIMMER_TREE_SCRATCH_TOKENS` | built-in | Scratch-buffer token count |

## Requirements and limitations

- Requires the vLLM internals matching the tested commit; the plugin relies on
  `vllm.general_plugins` and class-level patching of internal speculator and
  attention classes.
- The current tree verifier accepts KV cache dtypes `auto`, `bfloat16`, and
  `float16`. With FP8 KV cache the tree verifier disables itself and logs a
  warning, leaving vLLM's normal speculative path active.
- Vision is handled by vLLM's normal Muse-Glimmer implementation; multimodal
  requests automatically fall back to the plain chain path because DFlash-2
  does not receive multimodal embeddings.
- Muse-Glimmer vision requires `--dtype bfloat16` (or `--dtype auto` choosing
  bfloat16). Forcing `--dtype float16` casts BF16 vision weights to FP16 and
  can corrupt larger image inputs.
- Loading can be restricted with `VLLM_PLUGINS=glimmer_tree`; set
  `GLIMMER_Q4_TREE=0` to disable tree verification at runtime.
