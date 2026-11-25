"""Hopper forgetting attention with packed sequences and trainable per-Q-head gates."""

import torch
import triton
import triton.language as tl

from flash_attn.cute.interface import _flash_attn_bwd, _flash_attn_fwd


@triton.jit
def _scan_chunks(
    G, CU, PREFIX, PARTIAL,
    T: tl.constexpr, H: tl.constexpr, C: tl.constexpr,
    STRIDE_T: tl.constexpr, STRIDE_H: tl.constexpr,
    REVERSE: tl.constexpr, BT: tl.constexpr, BH: tl.constexpr,
):
    chunk, seq, head_block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    bos, eos = tl.load(CU + seq), tl.load(CU + seq + 1)
    pos = bos + chunk * BT + tl.arange(0, BT)
    head = head_block * BH + tl.arange(0, BH)
    values = tl.load(
        G + pos[:, None] * STRIDE_T + head[None, :] * STRIDE_H,
        (pos[:, None] < eos) & (head[None, :] < H), other=0.0,
    )
    scanned = tl.cumsum(values, axis=0, reverse=REVERSE)
    tl.store(
        PREFIX + head[None, :] * T + pos[:, None], scanned,
        (pos[:, None] < eos) & (head[None, :] < H),
    )
    tl.store(
        PARTIAL + (seq * C + chunk) * H + head,
        tl.sum(values, axis=0), head < H,
    )


@triton.jit
def _add_scan_offsets(
    CU, PREFIX, PARTIAL,
    T: tl.constexpr, H: tl.constexpr, C: tl.constexpr,
    REVERSE: tl.constexpr, BT: tl.constexpr, BH: tl.constexpr, BC: tl.constexpr,
):
    chunk, seq, head_block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    bos, eos = tl.load(CU + seq), tl.load(CU + seq + 1)
    head = head_block * BH + tl.arange(0, BH)
    chunks = tl.arange(0, BC)
    before = chunks > chunk if REVERSE else chunks < chunk
    partials = tl.load(
        PARTIAL + (seq * C + chunks[:, None]) * H + head[None, :],
        before[:, None] & (chunks[:, None] < C) & (head[None, :] < H), other=0.0,
    )
    offset = tl.sum(partials, axis=0)
    pos = bos + chunk * BT + tl.arange(0, BT)
    ptr = PREFIX + head[None, :] * T + pos[:, None]
    mask = (pos[:, None] < eos) & (head[None, :] < H)
    tl.store(ptr, tl.load(ptr, mask, other=0.0) + offset[None, :], mask)


def _gate_cumsum(g, cu_seqlens, max_seqlen, *, reverse=False):
    """Segmented FP32 scan: logical [tokens, heads] input, [heads, tokens] output."""
    total, heads = g.shape
    chunks = triton.cdiv(max_seqlen, 256)
    sequences = cu_seqlens.numel() - 1
    prefix = torch.empty((heads, total), device=g.device, dtype=torch.float32)
    partial = torch.empty((sequences, chunks, heads), device=g.device, dtype=torch.float32)
    grid = (chunks, sequences, triton.cdiv(heads, 4))
    _scan_chunks[grid](
        g, cu_seqlens, prefix, partial, total, heads, chunks,
        *g.stride(), reverse, 256, 4, num_warps=4,
    )
    _add_scan_offsets[grid](
        cu_seqlens, prefix, partial, total, heads, chunks,
        reverse, 256, 4, triton.next_power_of_2(chunks), num_warps=4,
    )
    return prefix


class _ForgettingAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, log_gate, cu_seqlens, max_seqlen, window_size, scale, return_lse):
        prefix = _gate_cumsum(log_gate, cu_seqlens, max_seqlen)
        window_left = None if window_size is None else window_size - 1
        out, lse, *_ = _flash_attn_fwd(
            q, k, v,
            cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen, max_seqlen_k=max_seqlen,
            softmax_scale=scale, causal=True,
            pack_gqa=False,
            window_size_left=window_left, window_size_right=0,
            aux_tensors=[prefix], return_lse=True, forgetting=True,
        )
        ctx.save_for_backward(q, k, v, out, lse, prefix, cu_seqlens)
        ctx.max_seqlen = max_seqlen
        ctx.window_left = window_left
        ctx.scale = scale
        lse_out = lse + prefix if return_lse else None
        if return_lse:
            ctx.mark_non_differentiable(lse_out)
        return out, lse_out

    @staticmethod
    def backward(ctx, dout, dlse):
        q, k, v, out, lse, prefix, cu_seqlens = ctx.saved_tensors
        dprefix = torch.zeros_like(prefix)
        dq, dk, dv = _flash_attn_bwd(
            q, k, v, out, dout, lse, ctx.scale, True, 0.0,
            cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens,
            max_seqlen_q=ctx.max_seqlen, max_seqlen_k=ctx.max_seqlen,
            window_size_left=ctx.window_left, window_size_right=0,
            aux_tensors=[prefix, dprefix], forgetting=True,
        )
        dlog_gate = _gate_cumsum(
            dprefix.T, cu_seqlens, ctx.max_seqlen, reverse=True,
        ).T
        return dq, dk, dv, dlog_gate, None, None, None, None, None


def forgetting_attn_varlen_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_gate: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    *,
    window_size: int | None = None,
    softmax_scale: float | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Causal self-attention with log-sigmoid forget gates on Hopper.

    q: [total_tokens, query_heads, head_dim], FP16/BF16.
    k/v: [total_tokens, kv_heads, head_dim], FP16/BF16; GQA is supported.
    log_gate: [total_tokens, query_heads], FP32, normally logsigmoid(gate_logits.float()).
    cu_seqlens: [num_sequences + 1], CUDA int32, as in FlashAttention varlen.
    window_size: number of visible tokens including the current token, or None.

    Autograd computes Q/K/V and log_gate gradients of the attention output.
    return_lse additionally returns detached [query_heads, total_tokens] log-sum-exp
    of the original scores (including Cq - Ck), for diagnostics.
    This prototype supports training/prefill self-attention, with no KV-cache decoding.
    """
    assert torch.cuda.get_device_capability(q.device)[0] == 9, "Requires Hopper (SM90)"
    assert q.ndim == k.ndim == v.ndim == 3
    assert q.shape[0] == k.shape[0] == v.shape[0]
    assert log_gate.shape == q.shape[:2] and log_gate.dtype == torch.float32
    assert cu_seqlens.dtype == torch.int32
    assert window_size is None or window_size > 0
    scale = q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
    out, lse = _ForgettingAttention.apply(
        q, k, v, log_gate, cu_seqlens, max_seqlen, window_size, scale, return_lse,
    )
    return (out, lse) if return_lse else out
