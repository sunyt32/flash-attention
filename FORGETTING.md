# Hopper Forgetting Attention

This branch adds a Hopper forgetting-attention operator to FA4, based on upstream
commit `b038b4974f26ba3bc8ab3c8b840c60b0432ce39b`. The operator lives in
`flash_attn/cute/forgetting.py` and can be imported by an external training project.

## Installation and usage

Clone the public experimental branch:

```bash
git clone --branch yutao/forgetting-sm90 https://github.com/sunyt32/flash-attention.git
```

Use a matching PyTorch/CUDA/Triton environment. The validated combination is
Torch 2.12.0+cu130, Triton 3.7.0, CUTLASS DSL 4.8.1, TVM FFI 0.1.11 and Quack 0.5.3.
Install the runtime dependencies and the FA4 package:

```bash
python -m pip install "nvidia-cutlass-dsl[cu13]==4.8.1" apache-tvm-ffi==0.1.11 \
    torch-c-dlpack-ext==0.1.5 einops
python -m pip install --no-deps quack-kernels==0.5.3
python -m pip install --no-deps ./flash-attention/flash_attn/cute
```

Quack is installed without dependency resolution to retain the validated CUTLASS
version instead of its development-version pin. The FA4 package can also be built
with `pip wheel --no-deps` and transferred with its runtime dependencies for offline
installation.

```python
import torch.nn.functional as F
from flash_attn.cute.forgetting import forgetting_attn_varlen_func

# q: [tokens, 24, 128], k/v: [tokens, 4, 128], BF16 or FP16
# gate_logits: [tokens, 24]; cu_seqlens: CUDA int32
log_gate = F.logsigmoid(gate_logits.float())
out = forgetting_attn_varlen_func(
    q, k, v, log_gate, cu_seqlens, max_seqlen,
    window_size=512,
)
```

`window_size=W` includes the current token and W-1 preceding tokens; `None` means full causal attention. The operator accepts packed self-attention Q/K/V with equal token counts, supports GQA with per-query-head gates, and returns gradients for Q/K/V and log gates. Inputs are ordinary local CUDA tensors. It supports SM90 training/prefill; KV-cache decoding, dropout and deterministic backward are outside this version. Optional `return_lse=True` returns detached LSE for diagnostics. Downstream model code should unwrap DTensors at the operator boundary and reject unsupported generative evaluation explicitly.

## Optimized implementation

For each packed sequence and query head, `C[t] = sum(log_gate[:t+1])`. The original score `scale * dot(q[i], k[j]) + C[i] - C[j]` has the same softmax as `scale * dot(q[i], k[j]) - C[j]`. This implementation uses the latter, eliminating query-prefix loads. Prefix storage and scans remain FP32; both scans reset at `cu_seqlens` boundaries. No token-by-token score/gate matrix is materialized in memory.

Forward retains FA4's TMA/WGMMA and online softmax. It loads a K-prefix vector while QK matrix multiplication is in flight and reuses that vector across query rows. The operator disables internal PackGQA, while preserving the model's Q/KV head counts and sharing: no KV expansion is performed. In the measured 24/4-head case, PackGQA's 6:1 packing prevents the default 128-row Q tile from using TMA and leaves fewer registers for the MMA warps; unpacked Q heads restore TMA Q loads.

Backward keeps the fixed K-prefix vector and its gradient accumulator in registers throughout the Q-block loop. It writes the key-side gradient after that loop. Query-side warp partials are staged in a small shared-memory buffer and reduced to one global atomic per query row per K-block. The buffer follows the Q pipeline stages, and the existing PdS barrier makes partials visible before reduction. There is no added CTA-wide barrier. For D=128, a 48-row Q tile and transposed dQ MMA leave register space for gate state.

The gate derivative uses `dC[i] = sum_j dS[i,j] - sum_j dS[j,i]`, followed by a segmented reverse scan. Although the first term is mathematically zero by softmax row invariance, retaining it prevents numerical row-sum residuals from accumulating into gate-gradient drift. The scans are small Triton kernels; attention remains CuTe DSL.

The initial attempt to retain more gate state with the unchanged tile made backward slower. Inspection of generated machine code found local-memory loads/stores from register pressure. The final implementation combines reuse with an adjusted schedule and lower atomic traffic. In the profiled 512-window intermediate version, forward/reverse gate scans together took about 20 microseconds; the attention kernels dominated.

## Performance

One NVIDIA H100 PCIe, BF16 Q/K/V, FP32 gates, 4 packed sequences of 8192 tokens, 24 query heads, 4 KV heads, D=128. Final FA3, ordinary FA4 and optimized FoX measurements ran in one process on the same tensors: CUDA graph replay, 50 replay warmups, median of three samples of 20 iterations. The original prototype is the earlier matched-shape measurement. Clock/power variation can affect small differences.

Gated timings include forward and reverse scans and all gate gradients. Projections, QK norm, RoPE, gate projection/logsigmoid and output projection are excluded. These are operator timings, not full training-step throughput.

Forward + backward, milliseconds:

| Window | Original FoX | Optimized FoX | FA3 | FA4 |
|---|---:|---:|---:|---:|
| 512 | 5.639 | 4.165 | 3.628 | 3.793 |
| 1024 | 8.505 | 6.230 | 5.559 | 5.419 |
| Full causal | 27.201 | 19.421 | 15.676 | 16.044 |

Forward only, milliseconds:

| Window | Original FoX | Optimized FoX | FA3 | FA4 |
|---|---:|---:|---:|---:|
| 512 | 1.499 | 1.027 | 0.812 | 0.866 |
| 1024 | 2.339 | 1.728 | 1.232 | 1.369 |
| Full causal | 7.951 | 5.242 | 4.197 | 4.153 |

For SWA 512/1024, forward + backward latency is about 26–27% lower than the original prototype, with about 15%/12% overhead over the final matched FA3 baseline. Full causal overhead is about 24%. Forward alone remains about 25–40% slower than FA3; this is not a claim of inference parity.

FA3 3.0.1 is built from `f63c472c4dc19237c0635d6a629df065ff64796e`, with local BF16 D=128 support. Ordinary FA4 and FoX share this local source tree with the forgetting specialization disabled/enabled.

## Validation

Independent FP64 references check output and all Q/K/V/gate gradients for D=64/128, BF16/FP16, MHA/GQA, irregular packed lengths, W=1/73/512/full, strong/weak gates, non-default softmax scale and noncontiguous gate inputs. FP32 scans are compared against FP64 up to length 8193. Additional local-window references cover packed lengths [8192,129] for both strong and weak forgetting; relative L2 errors across outputs/gradients are about 0.18–0.33%, and the mathematically zero first-gate gradients have absolute residuals below 0.0001.

Zero gates reproduce ordinary FA4; gate-only autograd passes. Repeated CUDA graph replay after changing queries and gate values passes for D=64 and D=128. A targeted Compute Sanitizer racecheck exercises packed GQA with multiple Q-pipeline wraps and reports 0 errors and 0 warnings.

These checks validate the operator and its gradients; they do not measure model quality or complete distributed-training throughput.
