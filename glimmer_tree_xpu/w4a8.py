# SPDX-License-Identifier: Apache-2.0
"""Optional XPU W4A8 fast path for symmetric W4A16 GPTQ linear layers.

Uses the same packed GPTQ weights as XPUwNa16LinearKernel, but dynamically
quantizes activations per token to symmetric int8 and runs oneDNN
int4_gemm_w4a8 when the token count is large enough to pay for it.
Enabled by GLIMMER_W4A8_MIN_TOKENS (default 512; 0 disables).
"""
import functools
import os

_patched = False


def patch(module) -> None:
    global _patched
    if _patched:
        return
    cls = getattr(module, "XPUwNa16LinearKernel", None)
    if cls is None:
        return
    orig = cls.apply_weights
    try:
        min_tokens = int(os.environ.get("GLIMMER_W4A8_MIN_TOKENS", "72"))
    except ValueError:
        min_tokens = 72
    if min_tokens <= 0:
        _patched = True
        return

    @functools.wraps(orig)
    def apply_weights(self, layer, x, bias=None):
        try:
            import torch
            from vllm._xpu_ops import xpu_ops as ops

            reshaped_x = x.reshape(-1, x.shape[-1])
            if reshaped_x.shape[0] >= min_tokens:
                w_q, w_s, w_zp = self._get_weight_params(layer)
                quant_x, x_scale, x_zero = ops.dynamic_per_token_int8_quant_ref(
                    reshaped_x, True, 8
                )
                if w_s.dtype != torch.float16:
                    w_s = w_s.to(torch.float16)
                out = torch.ops._xpu_C.int4_gemm_w4a8(
                    quant_x,
                    x_scale.to(torch.float16),
                    x_zero,
                    w_q.t(),
                    w_s,
                    w_zp,
                    self.config.group_size,
                    None,
                    bias,
                )
                return out.to(x.dtype)
        except Exception:
            pass
        return orig(self, layer, x, bias)

    apply_weights._glimmer_w4a8_wrapped = True
    cls.apply_weights = apply_weights
    _patched = True
