# SPDX-License-Identifier: Apache-2.0
"""Hybrid attention for global layers: Intel paged FlashAttention for the
context part, a small Triton kernel for the up-to-16 tree nodes, then an LSE
merge. Sliding-window layers stay on tree_attention.py."""
import torch
from vllm.triton_utils import tl, triton

_BLOCK_REQS = 16
_BLOCK_BLOCKS = 256
_BLOCK_REL = 16


@triton.jit
def _stage_ctx_kernel(
    ctx_block_ptr,
    ctx_block_stride,
    ctx_seqused_ptr,
    ctx_lens_ptr,
    row_qlen_ptr,
    row_qpos_ptr,
    row_tree_ptr,
    row_bits_ptr,
    block_table_ptr,
    block_table_stride,
    seq_lens_ptr,
    query_start_loc_ptr,
    row_len_in_ptr,
    row_bits_in_ptr,
    num_tokens,
    num_reqs,
    width,
    N: tl.constexpr,
    BLOCK_REQS: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    token = tl.program_id(0)
    bcol = tl.program_id(1)
    if token >= num_tokens:
        return
    r = tl.arange(0, BLOCK_REQS)
    rm = r < num_reqs
    qs_all = tl.load(query_start_loc_ptr + r, mask=rm, other=0)
    qe_all = tl.load(query_start_loc_ptr + r + 1, mask=rm, other=0)
    sel = (token >= qs_all) & (token < qe_all) & rm
    req = tl.sum(tl.where(sel, r, 0))

    qs = tl.load(query_start_loc_ptr + req)
    qe = tl.load(query_start_loc_ptr + req + 1)
    q_len = qe - qs
    seq_len = tl.load(seq_lens_ptr + req)
    ctx_len = seq_len - q_len
    qpos = token - qs
    tlen = tl.load(row_len_in_ptr + req)

    tl.store(ctx_seqused_ptr + token, tl.maximum(ctx_len, 1))
    tl.store(ctx_lens_ptr + token, ctx_len)
    tl.store(row_qlen_ptr + token, q_len)
    tl.store(row_qpos_ptr + token, qpos)
    tl.store(row_tree_ptr + token, tl.where(tlen > 0, 1, 0))
    bit_pos = req * N + qpos
    bit_load_mask = (tlen > 0) & (qpos >= 0) & (qpos < N)
    bits = tl.load(row_bits_in_ptr + bit_pos, mask=bit_load_mask, other=0)
    tl.store(row_bits_ptr + token, bits)

    offs = bcol * BLOCK_B + tl.arange(0, BLOCK_B)
    mask = offs < width
    vals = tl.load(block_table_ptr + req * block_table_stride + offs,
                   mask=mask, other=0)
    tl.store(ctx_block_ptr + token * ctx_block_stride + offs, vals, mask=mask)


@triton.jit
def _local_merge_kernel(
    q_ptr,
    q_stride0,
    out_ptr,
    out_stride0,
    k_ptr,
    k_s0,
    k_s1,
    k_s2,
    v_ptr,
    v_s0,
    v_s1,
    v_s2,
    ctx_block_ptr,
    ctx_block_stride,
    ctx_lens_ptr,
    row_qlen_ptr,
    row_qpos_ptr,
    row_tree_ptr,
    row_bits_ptr,
    ctx_lse_ptr,
    num_tokens,
    block_size,
    width,
    scale,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    BLOCK_REL: tl.constexpr,
):
    pid = tl.program_id(0)
    token = pid // NUM_Q_HEADS
    head = pid - token * NUM_Q_HEADS
    if token >= num_tokens:
        return
    d = tl.arange(0, HEAD_SIZE)
    q = tl.load(q_ptr + token * q_stride0 + head * HEAD_SIZE + d).to(tl.float32)

    ctx_len = tl.load(ctx_lens_ptr + token)
    q_len = tl.load(row_qlen_ptr + token)
    qpos = tl.load(row_qpos_ptr + token)
    is_tree = tl.load(row_tree_ptr + token)
    bits = tl.load(row_bits_ptr + token).to(tl.uint32)
    kvh = head // (NUM_Q_HEADS // NUM_KV_HEADS)

    m = tl.full([], float("-inf"), tl.float32)
    l = tl.full([], 0.0, tl.float32)
    acc = tl.zeros([HEAD_SIZE], dtype=tl.float32)

    for rel in tl.static_range(0, BLOCK_REL):
        valid = rel < q_len
        tree_vis = ((bits >> rel) & 1) != 0
        causal_vis = rel <= qpos
        valid = valid & tl.where(is_tree != 0, tree_vis, causal_vis)
        slot = ctx_len + rel
        blk = slot // block_size
        pos = slot - blk * block_size
        phys = tl.load(ctx_block_ptr + token * ctx_block_stride + blk,
                       mask=valid, other=0)
        koff = (phys.to(tl.int64) * k_s0 + pos.to(tl.int64) * k_s1 +
                kvh.to(tl.int64) * k_s2 + d)
        voff = (phys.to(tl.int64) * v_s0 + pos.to(tl.int64) * v_s1 +
                kvh.to(tl.int64) * v_s2 + d)
        k = tl.load(k_ptr + koff, mask=valid, other=0.0).to(tl.float32)
        v = tl.load(v_ptr + voff, mask=valid, other=0.0).to(tl.float32)
        s = tl.sum(q * k, axis=0) * scale
        s = tl.where(valid, s, float("-inf"))
        new_m = tl.maximum(m, s)
        p = tl.where(new_m > float("-inf"), tl.exp(s - new_m), 0.0)
        alpha = tl.where(m > float("-inf"), tl.exp(m - new_m), 0.0)
        l = l * alpha + p
        acc = acc * alpha + p * v
        m = new_m

    l_safe = tl.maximum(l, 1.0e-30)
    local_lse = m + tl.log(l_safe)
    ctx_l = tl.load(ctx_lse_ptr + head * num_tokens + token)
    use_ctx = ctx_len > 0
    ctx_o = tl.load(out_ptr + token * out_stride0 + head * HEAD_SIZE + d,
                    mask=use_ctx, other=0.0).to(tl.float32)
    ctx_l_eff = tl.where(use_ctx, ctx_l, -1.0e30)
    mx = tl.maximum(local_lse, ctx_l_eff)
    wc = tl.where(use_ctx, tl.exp(ctx_l - mx), 0.0)
    wl = tl.exp(local_lse - mx)
    den = wc + wl
    out_v = (ctx_o * wc + (acc / l_safe) * wl) / den
    tl.store(out_ptr + token * out_stride0 + head * HEAD_SIZE + d, out_v)


def stage_ctx(bufs, block_table, seq_lens, query_start_loc, row_len_in,
              row_bits_in, num_tokens, num_reqs, N):
    width = int(block_table.shape[1])
    grid = (num_tokens, triton.cdiv(width, _BLOCK_BLOCKS))
    _stage_ctx_kernel[grid](
        bufs["ctx_block"], width,
        bufs["ctx_seqused"], bufs["ctx_lens"],
        bufs["row_qlen"], bufs["row_qpos"], bufs["row_tree"], bufs["row_bits"],
        block_table, int(block_table.stride(0)),
        seq_lens, query_start_loc,
        row_len_in, row_bits_in,
        num_tokens, num_reqs, width,
        N=N, BLOCK_REQS=_BLOCK_REQS, BLOCK_B=_BLOCK_BLOCKS,
        num_warps=4,
    )


def local_merge(q_act, out_act, k_cache, v_cache, block_table, bufs,
                ctx_lse, scale, num_tokens, head_size, num_q_heads,
                num_kv_heads):
    width = int(block_table.shape[1])
    block_size = int(k_cache.shape[1])
    q_stride0 = int(q_act.stride(0))
    out_stride0 = int(out_act.stride(0))
    ks = k_cache.stride()
    vs = v_cache.stride()
    grid = (num_tokens * num_q_heads,)
    _local_merge_kernel[grid](
        q_act, q_stride0,
        out_act, out_stride0,
        k_cache, int(ks[0]), int(ks[1]), int(ks[2]),
        v_cache, int(vs[0]), int(vs[1]), int(vs[2]),
        bufs["ctx_block"], width,
        bufs["ctx_lens"], bufs["row_qlen"], bufs["row_qpos"],
        bufs["row_tree"], bufs["row_bits"],
        ctx_lse,
        num_tokens, block_size, width, float(scale),
        NUM_Q_HEADS=num_q_heads, NUM_KV_HEADS=num_kv_heads,
        HEAD_SIZE=head_size, BLOCK_REL=_BLOCK_REL,
        num_warps=4,
    )
