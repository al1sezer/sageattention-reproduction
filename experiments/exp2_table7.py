# Experiment 2b: paper Table 7 with the paper's own baseline in every row.
# Table 7 compares SageAttention with each model's "original attention": FlashAttention2 for CogVideoX, Llama2 and UltraPixel,
# xformers for Unidiffuser and Torch for TIMM. The authors' bench/bench_baseline.py (main branch) defines these as PyTorch SDPA
# backends: fa2 = FLASH_ATTENTION, xformers = EFFICIENT_ATTENTION (memory-efficient), torch = MATH. We do the same.
# Timing protocol as in exp2_speed.py (median of 5 shuffled rounds).
import random, time, statistics as st
from common import *
# Since PyTorch 2.5 the math backend upcasts FP16 to FP32; the paper used PyTorch 2.4, so keep it in FP16
if hasattr(torch.backends.cuda, 'allow_fp16_bf16_reduction_math_sdp'): torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(True)
# Table 7 baseline name -> PyTorch SDPA backend
BACKEND = {'FlashAttn2': SDPBackend.FLASH_ATTENTION, 'xformers': SDPBackend.EFFICIENT_ATTENTION, 'Torch': SDPBackend.MATH}
# same timing as exp2_speed.measure: warm-up, sync, median over >= duration and >= 10 runs
def measure(f, duration=.4):
    for _ in range(3): f()
    ts = []; start = time.perf_counter()
    while len(ts) < 10 or time.perf_counter()-start < duration:
        torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(time.perf_counter()-t)
    return st.median(ts)
random.seed(0); R = []
# (model, shape, causal, the paper's baseline), shapes from paper Table 7
for name, shape, causal, base in [('CogvideoX', (2, 30, 17776, 64), False, 'FlashAttn2'), ('Llama2', (4, 32, 1536, 128), True, 'FlashAttn2'),
                                  ('UltraPixel', (2, 32, 7285, 64), False, 'FlashAttn2'), ('Unidiffuser', (4, 24, 1105, 64), False, 'xformers'),
                                  ('TIMM', (12, 64, 197, 64), False, 'Torch')]:
    torch.manual_seed(0); B, H, N, d = shape
    q, k, v = (torch.randn(*shape, device='cuda', dtype=torch.float16) for _ in range(3))
    tops = 4*B*H*d*N*N*1e-12 / (2 if causal else 1)   # causal: half the FLOPs
    qi, qs, ki, ks = per_block_int8(q, k)   # quantized inputs for the kernel-only timing
    def baseline():
        with sdpa_kernel(BACKEND[base]): return SDPA(q, k, v, is_causal=causal)
    M = {'baseline': baseline, 'flash': lambda: flash_attn(q, k, v, causal),
         'sage_kernel': (lambda: attn_true(qi, ki, v, qs, ks)) if causal else (lambda: attn_false(qi, ki, v, qs, ks)),   # like the paper: kernel only
         'sage_total': lambda: sageattn(q, k, v, is_causal=causal)}                                                       # with smoothing and quantization passes
    T = {y: [] for y in M}
    # 5 rounds, method order shuffled each round
    for rnd in range(5):
        for y in random.sample(list(M), len(M)): T[y].append(measure(M[y]))
    r = dict(model=name, shape=str(shape), causal=causal, baseline=base)
    for y in M: r[y+'_tops'] = tops/st.median(T[y])
    # speedup = SageAttention TOPS / TOPS of the model's own baseline (as in Table 7)
    r['speedup_kernel'] = r['sage_kernel_tops']/r['baseline_tops']; r['speedup_total'] = r['sage_total_tops']/r['baseline_tops']
    R.append(r)
    print(f"{name:11s} {base:10s} baseline={r['baseline_tops']:.2f} flash={r['flash_tops']:.2f} kernel={r['sage_kernel_tops']:.2f} "
          f"total={r['sage_total_tops']:.2f} TOPS | speedup kernel {r['speedup_kernel']:.2f}x, total {r['speedup_total']:.2f}x", flush=True)
write_csv('exp2_table7.csv', R)
