# Shared parts of the experiments. Run: in WSL,  bash run_local.sh
import os, re, sys, csv, importlib.util
import torch, torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
import sageattention
from sageattention import sageattn
from sageattention.core import per_block_int8, attn_false, attn_true

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.environ.get('RESULTS') or os.path.join(HERE, '..', 'results', 'rtx5060'); os.makedirs(RESULTS, exist_ok=True)
SDPA = F.scaled_dot_product_attention   # the original attention; called from here even while SwapAttention is active

def write_csv(name, rows):
    with open(os.path.join(RESULTS, name), 'w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)

def error_metrics(out, ref):
    """The paper's three metrics: cosine similarity, relative L1, RMSE (out: result, ref: full precision)."""
    out, ref = out.double().flatten(), ref.double().flatten()
    return dict(cos=F.cosine_similarity(out, ref, 0).item(), L1=((out-ref).abs().sum()/ref.abs().sum()).item(),
                RMSE=((out-ref)**2).mean().sqrt().item())

def reference_attn(q, k, v, causal=False):
    """Reference: FP32 attention without quantization."""
    with sdpa_kernel(SDPBackend.MATH):
        return SDPA(q.float(), k.float(), v.float(), is_causal=causal)

def flash_attn(q, k, v, causal=False):
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        return SDPA(q, k, v, is_causal=causal)

def sage_attn(q, k, v, smooth=True, causal=False):
    """The authors' real v1 kernel (SAGEAttn-B). k.clone(): the v1 code modifies k in place."""
    return sageattn(q.contiguous(), k.clone().contiguous(), v.contiguous(), smooth_k=smooth, is_causal=causal)

def fake_int8(x, kind, block=0):
    """Quantize, then dequantize. x: [B,H,N,D]. Scale per row for token, per block for block, per tensor for tensor, per column for channel."""
    N = x.shape[2]
    if kind == 'token': m = x.abs().amax(3, keepdim=True)
    elif kind == 'tensor': m = x.abs().amax((1, 2, 3), keepdim=True)   # one scale for each input's (along the B axis) whole tensor
    elif kind == 'channel': m = x.abs().amax(2, keepdim=True)
    else:
        m = F.pad(x.abs().amax(3), (0, (-N) % block)).unflatten(2, (-1, block)).amax(3)
        m = m.repeat_interleave(block, 2)[:, :, :N, None]
    s = (m / 127).clamp_min(1e-12)
    return (x / s).round().clamp(-127, 127) * s

def simulate_sage(q, k, v, kind, smooth=True, pv8=False, causal=False):
    """Simulation: SAGEAttn-T/B (pv8=False) and vT/vB (pv8=True). Shows only the error, not the speed."""
    q, k, v = q.float() / q.shape[-1]**.5, k.float(), v.float()
    if smooth: k = k - k.mean(2, keepdim=True)
    q, k = fake_int8(q, kind, 128), fake_int8(k, kind, 64)
    s = q @ k.transpose(2, 3)
    if causal:   # aligned to the bottom-right corner (with KV-cached generation Q can be shorter)
        Lq, Lk = s.shape[-2:]; s = s.masked_fill(torch.ones(Lq, Lk, dtype=torch.bool, device=s.device).triu(Lk-Lq+1), -float('inf'))
    if not pv8: return s.softmax(-1) @ v
    v = fake_int8(v, 'channel'); o = l = 0; m = torch.full(s.shape[:3]+(1,), -float('inf'), device=s.device)
    for j in range(0, k.shape[2], 64):
        sj = s[..., j:j+64]; mj = torch.maximum(m, sj.amax(-1, keepdim=True)); a = (m-mj).exp(); p = (sj-mj).exp()
        l = l*a + p.sum(-1, keepdim=True); o = o*a + ((p*127).round()/127) @ v[:, :, j:j+64]; m = mj
    return o / l

def table1_methods():
    """The six rows of paper Table 1: Q, K quantization granularity (token / block / tensor) x smoothing on / off.
    Per-block is the authors' real kernel (SAGEAttn-B); per-token and per-tensor are simulated. Signature: f(q, k, v, causal, layer)."""
    M = {}
    for kind, name in (('token', 'Per-token'), ('block', 'Per-block'), ('tensor', 'Per-tensor')):
        for sm in (True, False):
            n = f'{name}, ' + ('smoothing' if sm else 'no smoothing')
            M[n] = (lambda sm: lambda q, k, v, c=False, i=0: sage_attn(q, k, v, sm, c))(sm) if kind == 'block' else \
                   (lambda kind, sm: lambda q, k, v, c=False, i=0: simulate_sage(q, k, v, kind, sm, causal=c))(kind, sm)
    return M

def load_fp32_accumulator_kernel():
    """The same kernel, with one difference: the P·V sum accumulates in FP32 instead of FP16."""
    src = os.path.join(os.path.dirname(sageattention.__file__), 'attn_qk_int8_per_block.py')
    t = open(src).read(); assert t.count('out_dtype=tl.float16') == 1
    path = os.path.join(RESULTS, '_kernel_fp32_accumulator.py')
    open(path, 'w').write(t.replace('out_dtype=tl.float16', 'out_dtype=tl.float32'))
    sp = importlib.util.spec_from_file_location('kernel_fp32', path); m = importlib.util.module_from_spec(sp)
    sys.modules['kernel_fp32'] = m; sp.loader.exec_module(m); return m.forward

class SwapAttention:
    """Inside a `with` block, replaces the model's attention with f(q, k, v, causal, layer).
    cond: which calls get replaced (e.g. only the main network). The layer counter is reset on every entry into the main network."""
    def __init__(s, net, fn, cond=lambda q, k: True): s.net, s.fn, s.cond, s.layer, s.n, s.skipped = net, fn, cond, 0, 0, 0
    def __enter__(s):
        s.hook = s.net.register_forward_pre_hook(lambda *a: setattr(s, 'layer', 0)); F.scaled_dot_product_attention = s.call; return s
    def __exit__(s, *a): F.scaled_dot_product_attention = SDPA; s.hook.remove()
    def call(s, q, k, v, attn_mask=None, dropout_p=0., is_causal=False, **kw):
        scale = kw.pop('scale', None); default_scale = scale is None or abs(scale*q.shape[-1]**.5 - 1) < 1e-6   # transformers passes 1/√d explicitly
        if not default_scale: kw['scale'] = scale
        if kw.get('enable_gqa') and attn_mask is None and not dropout_p and default_scale and s.cond(q, k):   # GQA (e.g. Mistral): repeat the K/V heads
            kw.pop('enable_gqa'); r = q.shape[1] // k.shape[1]; k, v = k.repeat_interleave(r, 1), v.repeat_interleave(r, 1)
        if attn_mask is not None or dropout_p or any(x is not None and x is not False for x in kw.values()) or not s.cond(q, k):
            s.skipped += 1; return SDPA(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kw)
        i = s.layer; s.layer += 1; s.n += 1
        return s.fn(q, k, v, is_causal, i).to(q.dtype)

_fp32_kernel = None
def sage_attn_fp32acc(q, k, v):
    """SAGEAttn-B (smoothing on) but with the P·V sum in FP32 (the comparison of paper Tables 4-5)."""
    global _fp32_kernel; _fp32_kernel = _fp32_kernel or load_fp32_accumulator_kernel()
    k = k - k.mean(2, keepdim=True); qi, qs, ki, ks = per_block_int8(q.contiguous(), k.contiguous())
    return _fp32_kernel(qi, ki, v.contiguous(), qs, ks)

def k_stats(k):
    """Does K have a shared offset? Largest |K|, and largest |K| after subtracting the mean."""
    k = k.float(); return dict(K_max=k.abs().amax().item(), K_smooth_max=(k-k.mean(2, keepdim=True)).abs().amax().item())
