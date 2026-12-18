# Experiment 2: speed. In every round the methods are measured in shuffled order, the GPU is cooled down before each setting, and the clock speed is recorded.
import random, subprocess, threading, time, statistics as st
from common import *
SMI = 'temperature.gpu,clocks.sm,power.draw'   # nvidia-smi fields: temperature, SM clock, power
def smi():
    s = subprocess.run(['nvidia-smi', f'--query-gpu={SMI}', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout
    return [float(x) for x in s.strip().split(',')]
# background thread: samples nvidia-smi every 50 ms while one method is being timed
class Monitor(threading.Thread):
    def run(self):
        self.o = []; self.stop = False
        while not self.stop:
            try: self.o.append(smi())
            except ValueError: pass
            time.sleep(.05)
# wait until the GPU is below `target` deg C (at most max_wait s) so each setting starts cool
def cool_down(target=55, max_wait=int(os.environ.get('COOLDOWN_S', 60))):
    t = time.time()
    while smi()[0] > target and time.time()-t < max_wait: time.sleep(2)
def measure(f, duration):
    """At least `duration` seconds and 10 repetitions; individual run times."""
    for _ in range(3): f()   # warm-up (Triton compilation, caches)
    ts = []; start = time.perf_counter()
    while len(ts) < 10 or time.perf_counter()-start < duration:
        # synchronize around each call: CUDA is asynchronous, so only finished work is timed
        torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(time.perf_counter()-t)
    return st.median(ts)
fp32 = load_fp32_accumulator_kernel(); random.seed(0); R = []   # FP32-accumulator kernel variant (§4.4)
def setting(name, shape, causal, math=False):
    torch.manual_seed(0)
    B, H, N, d = shape; q, k, v = (torch.randn(*shape, device='cuda', dtype=torch.float16) for _ in range(3))
    tops = 4*B*H*d*N*N*1e-12 / (2 if causal else 1)   # TOPS = 4*B*H*N^2*d / time; causal does half the work
    qi, qs, ki, ks = per_block_int8(q, k)   # quantize once, outside the timed kernel calls
    # sage_total = full sageattn call (smoothing + quantization + kernel)
    M = {'flash': lambda: flash_attn(q, k, v, causal), 'sage_total': lambda: sageattn(q, k, v, is_causal=causal)}
    M |= {'sage_no_smoothing': lambda: sageattn(q, k, v, smooth_k=False, is_causal=causal),
          'sage_kernel': (lambda: attn_true(qi, ki, v, qs, ks)) if causal else (lambda: attn_false(qi, ki, v, qs, ks))}   # kernel: excluding quantization (like the authors' bench)
    if not causal: M['sage_kernel_fp32acc'] = lambda: fp32(qi, ki, v, qs, ks)   # patched kernel is the non-causal one
    if math:
        def m():
            with sdpa_kernel(SDPBackend.MATH): return F.scaled_dot_product_attention(q, k, v)
        # Since PyTorch 2.5 the math backend upcasts FP16 inputs to FP32, which makes this baseline much slower than in the paper's PyTorch 2.4; keep it in FP16
        if hasattr(torch.backends.cuda, 'allow_fp16_bf16_reduction_math_sdp'): torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(True)
        M['torch_math'] = m
    # 5 rounds, method order shuffled each round to spread thermal/clock drift
    cool_down(); T = {y: [] for y in M}; C = {y: [] for y in M}
    for rnd in range(5):
        for y in random.sample(list(M), len(M)):
            mon = Monitor(); mon.start(); T[y].append(measure(M[y], .4)); mon.stop = True; mon.join(); C[y] += mon.o
    r = dict(setting=name, B=B, H=H, N=N, d=d, causal=causal)
    # per method: TOPS from median time, spread (max-min)/median, median SM clock, speedup vs flash
    for y in M:
        t = T[y]; r[y+'_tops'] = tops/st.median(t); r[y+'_spread'] = (max(t)-min(t))/st.median(t)
        r[y+'_mhz'] = st.median(c[1] for c in C[y]) if C[y] else None
        r[y+'_speedup'] = st.median(T['flash'])/st.median(t)
    r['temp_max'] = max(c[0] for y in M for c in C[y]); r['power_max'] = max(c[2] for y in M for c in C[y]); R.append(r)
    print(f"{name:8s} {shape} causal={causal!s:5s} T={r['temp_max']:.0f}C | " + '  '.join(
        f"{y}={r[y+'_tops']:.1f} ({r[y+'_speedup']:.2f}x, {r[y+'_mhz']:.0f}MHz, ±{r[y+'_spread']*50:.0f}%)" for y in M), flush=True)
# synthetic sweep: B=1, H=32, N = 1K..32K, d = 64/128, causal and non-causal
for d in (64, 128):
    for causal in (False, True):
        for N in (1024, 2048, 4096, 8192, 16384, 32768): setting('sweep', (1, 32, N, d), causal)
# The real model sizes from paper Table 7 (the ones that fit in 8 GB)
setting('TIMM', (12, 64, 197, 64), False, math=True); setting('ViT-B', (64, 12, 197, 64), False, math=True)
setting('Unidif', (4, 24, 1105, 64), False); setting('Llama2', (4, 32, 1536, 128), True); setting('UltraPix', (2, 32, 7285, 64), False); setting('CogVid', (2, 30, 17776, 64), False)
# union of all column names (rows differ, e.g. torch_math exists only in some settings)
fields = []
for r in R: fields += [a for a in r if a not in fields]
write_csv('exp2.csv', [{a: r.get(a, '') for a in fields} for r in R])
