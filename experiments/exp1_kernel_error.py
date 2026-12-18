# Experiment 1: how much error does quantization introduce? (compare with paper Tables 9 and 18)
from common import *
R = []   # one row per (dataset, N, method, seed)
def add(dataset, N, method, out, ref): R.append(dict(dataset=dataset, N=N, method=method, **error_metrics(out, ref)))
# synthetic data; shiftX adds X to 4 channels of K (the shared K offset that smoothing removes, §4.2)
for dataset, shift in (('normal', 0), ('shift16', 16), ('shift64', 64), ('shift256', 256)):
    for N in (197, 1024, 4096):           # 197: ViT's sequence length, not a multiple of the block size
        for seed in range(5):
            torch.manual_seed(seed)
            q, k, v = (torch.randn(1, 8, N, 64, device='cuda') for _ in range(3)); k[..., :4] += shift
            # FP32 reference; FlashAttn2 and the kernel get FP16 inputs, simulations the FP32 tensors
            ref = reference_attn(q, k, v); h = [t.half() for t in (q, k, v)]
            add(dataset, N, 'Full FP16 (FlashAttn2)', flash_attn(*h), ref)
            # real per-block kernel vs. its simulation, plus simulated per-token (Table 1 granularities)
            for sm in (False, True):
                e = 'smoothing' if sm else 'no smoothing'
                add(dataset, N, f'SAGE-B kernel, {e}', sage_attn(*h, smooth=sm), ref)
                add(dataset, N, f'SAGE-B sim, {e}', simulate_sage(q, k, v, 'block', sm), ref)
                add(dataset, N, f'SAGE-T sim, {e}', simulate_sage(q, k, v, 'token', sm), ref)
            # vT/vB: additionally quantize P and V to INT8 (SAGEAttn-vT/vB)
            add(dataset, N, 'SAGE-vT sim, smoothing', simulate_sage(q, k, v, 'token', True, True), ref)
            add(dataset, N, 'SAGE-vB sim, smoothing', simulate_sage(q, k, v, 'block', True, True), ref)
# average the metrics over the 5 seeds
G = {}
for r in R: G.setdefault((r['dataset'], r['N'], r['method']), []).append(r)
S = [dict(dataset=a, N=n, method=y, **{m: sum(x[m] for x in l)/len(l) for m in ('cos', 'L1', 'RMSE')}) for (a, n, y), l in G.items()]
write_csv('exp1.csv', S)
for s in S: print(f"{s['dataset']:9s} N={s['N']:5d} {s['method']:30s} cos={s['cos']*100:8.4f}%  L1={s['L1']:.4f}  RMSE={s['RMSE']:.2e}")
