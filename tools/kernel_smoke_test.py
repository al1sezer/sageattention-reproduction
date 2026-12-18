# Does the v1 kernel (SAGEAttn-B) run on this GPU, is it correct, roughly how fast is it?
# WSL: cd ~/sage && PYTHONPATH=~/sage/v1 .venv/bin/python <this file>
import time, torch, torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from sageattention import sageattn
from sageattention.core import per_block_int8, attn_false

# met: cosine similarity (%), relative L1 and RMSE of a against reference b
def met(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return f"cos={F.cosine_similarity(a,b,0).item()*100:.3f}% L1={((a-b).abs().sum()/b.abs().sum()).item():.4f} RMSE={((a-b)**2).mean().sqrt().item():.2e}"

# timeit: 5 warm-up calls, then the median of n synchronised calls (seconds)
def timeit(f, n=20):
    for _ in range(5): f()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return sorted(ts)[n // 2]

torch.manual_seed(0)
print("## Accuracy (reference: FP32 softmax attention)")
# 'K shifted': large offset on 4 channels of K, the case smoothing K is meant to fix
for name, shift in (("normal", 0.), ("K shifted", 64.)):
    for causal in (False, True):
        q, k, v = (torch.randn(1, 8, 4096, 64, device="cuda") for _ in range(3))
        k[..., :4] += shift
        # reference in FP32 with the math backend, before casting to FP16
        with sdpa_kernel(SDPBackend.MATH): ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        q, k, v = q.half(), k.half(), v.half()
        for sm in (False, True):
            print(f"{name:10s} causal={causal!s:5s} smooth={sm!s:5s}", met(sageattn(q, k.clone(), v, is_causal=causal, smooth_k=sm), ref))

# speed: FlashAttention2 vs the SAGE-B kernel alone vs sageattn() with its quantization passes
print("## Speed (TOPS, median; batch=1, head=32, causal=False)")
print("headdim   N   FlashAttn2  SAGE-B kernel  SAGE-B total   ratio(kernel) ratio(total)")
for d in (64, 128):
    for n in (1024, 2048, 4096, 8192, 16384, 32768):
        q, k, v = (torch.randn(1, 32, n, d, device="cuda", dtype=torch.float16) for _ in range(3))
        ops = 4 * 32 * d * n * n * 1e-12  # attention ops: 4 * heads * d * N^2, in tera-ops
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION): fa = timeit(lambda: F.scaled_dot_product_attention(q, k, v))
        # quantize once outside the timer, so 'ker' times only the attention kernel
        a, b, c, e = per_block_int8(q, k)
        ker = timeit(lambda: attn_false(a, c, v, b, e))
        tot = timeit(lambda: sageattn(q, k, v))
        print(f"{d:5d} {n:6d} {ops/fa:10.1f} {ops/ker:13.1f} {ops/tot:14.1f} {fa/ker:12.2f}x {fa/tot:11.2f}x", flush=True)
