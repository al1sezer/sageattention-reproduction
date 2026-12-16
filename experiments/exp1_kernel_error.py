# Experiment 1: how much error does quantization introduce? (compare with paper Tables 9 and 18)
from common import *
R = []
def add(dataset, N, method, out, ref): R.append(dict(dataset=dataset, N=N, method=method, **error_metrics(out, ref)))
for dataset, shift in (('normal', 0), ('shift16', 16), ('shift64', 64), ('shift256', 256)):
    for N in (197, 1024, 4096):           # 197: ViT's sequence length, not a multiple of the block size
        for seed in range(5):
            torch.manual_seed(seed)
            q, k, v = (torch.randn(1, 8, N, 64, device='cuda') for _ in range(3)); k[..., :4] += shift
            ref = reference_attn(q, k, v); h = [t.half() for t in (q, k, v)]
            add(dataset, N, 'Full FP16 (FlashAttn2)', flash_attn(*h), ref)
            for sm in (False, True):
                e = 'smoothing' if sm else 'no smoothing'
                add(dataset, N, f'SAGE-B kernel, {e}', sage_attn(*h, smooth=sm), ref)
                add(dataset, N, f'SAGE-B sim, {e}', simulate_sage(q, k, v, 'block', sm), ref)
                add(dataset, N, f'SAGE-T sim, {e}', simulate_sage(q, k, v, 'token', sm), ref)
            add(dataset, N, 'SAGE-vT sim, smoothing', simulate_sage(q, k, v, 'token', True, True), ref)
            add(dataset, N, 'SAGE-vB sim, smoothing', simulate_sage(q, k, v, 'block', True, True), ref)
G = {}
for r in R: G.setdefault((r['dataset'], r['N'], r['method']), []).append(r)
S = [dict(dataset=a, N=n, method=y, **{m: sum(x[m] for x in l)/len(l) for m in ('cos', 'L1', 'RMSE')}) for (a, n, y), l in G.items()]
write_csv('exp1.csv', S)
for s in S: print(f"{s['dataset']:9s} N={s['N']:5d} {s['method']:30s} cos={s['cos']*100:8.4f}%  L1={s['L1']:.4f}  RMSE={s['RMSE']:.2e}")
