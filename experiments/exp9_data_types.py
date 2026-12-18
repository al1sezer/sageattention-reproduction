# Experiment 9: data type choice (paper Tables 2, 3 and 17). Question: INT8 or FP8 for Q, K? Are 8 bits enough for P, V, and why FP16?
# Usage: exp9_data_types.py unidiffuser|llama        Results: exp9_<model>.csv (every layer, every combination), exp9_<model>_summary.csv
# Method (paper 4.3): Q, K are quantized per token, the mean is subtracted from K (smoothing). P is computed in the online softmax in blocks
# of 64 as exp(S - row max) (its largest value is 1, fixed scale); V is quantized per channel. FP8 = E4M3 / E5M2.
# Metrics as in the paper, against full-precision (FP32) attention: cosine similarity, relative L1, RMSE.
from common import *
MODEL = sys.argv[1] if len(sys.argv) > 1 else 'unidiffuser'
# unscaled: hypothesis test. Cast to FP8 directly without a scale (small values may round to zero). Result files get the _unscaled suffix.
# Sensitivity tests (choices the paper does not state): block -> Q, K per block (Q 128, K 64 tokens); no_smoothing -> the mean is not subtracted from K;
# prompts=N -> N prompts in Unidiffuser (default 1). The options are appended to the result file names.
UNSCALED, BLOCK, SMOOTH = 'unscaled' in sys.argv, 'block' in sys.argv, 'no_smoothing' not in sys.argv
PROMPTS = next((int(a[8:]) for a in sys.argv if a.startswith('prompts=')), 1)
SUFFIX = ''.join(e for e, a in (('_unscaled', UNSCALED), ('_block', BLOCK), ('_no_smoothing', not SMOOTH), (f'_prompts{PROMPTS}', PROMPTS > 1)) if a)
# scale source: per-token max (default) or per-block max with the 'block' option
def amax(x, block):
    if not BLOCK: return x.abs().amax(3, keepdim=True)
    N = x.shape[2]; m = F.pad(x.abs().amax(3), (0, (-N) % block)).unflatten(2, (-1, block)).amax(3)
    return m.repeat_interleave(block, 2)[:, :, :N, None]
MAXVAL = {'int8': 127., 'e4m3': 448., 'e5m2': 57344.}   # largest representable magnitude per type
DTYPE = {'e4m3': torch.float8_e4m3fn, 'e5m2': torch.float8_e5m2}

def quantize(x, t, m):
    """Quantize x to type t and dequantize back. m: the largest absolute value that sets the scale (broadcastable with x)."""
    if t == 'fp16': return x.half().float()
    # scale = max|x| / MAXVAL; with 'unscaled', FP8 types use scale 1
    s = torch.ones_like(m) if UNSCALED and t != 'int8' else (m / MAXVAL[t]).clamp_min(1e-12); y = x / s
    y = y.round().clamp(-127, 127) if t == 'int8' else y.clamp(-MAXVAL[t], MAXVAL[t]).to(DTYPE[t]).float()   # clamp: torch's FP8 cast does not saturate
    return y * s

def attention(q, k, v, qk, pv, causal):
    q, k, v = q.float() * q.shape[-1]**-.5, k.float(), v.float()   # 1/sqrt(d) folded into Q
    if SMOOTH: k = k - k.mean(2, keepdim=True)
    q, k = quantize(q, qk, amax(q, 128)), quantize(k, qk, amax(k, 64))
    s = q @ k.transpose(2, 3)
    if causal: Lq, Lk = s.shape[-2:]; s = s.masked_fill(torch.ones(Lq, Lk, dtype=torch.bool, device=s.device).triu(Lk-Lq+1), -1e9)
    # V per channel (max over tokens); P has a fixed max of 1, so its scale source is `one`
    v = quantize(v, pv, v.abs().amax(2, keepdim=True)); one = torch.ones((), device=s.device)
    # online softmax over 64-key blocks: rescale running sum l and output o when the row max grows
    o = l = 0; m = torch.full(s.shape[:3]+(1,), -1e9, device=s.device)
    for j in range(0, s.shape[-1], 64):
        sj = s[..., j:j+64]; mj = torch.maximum(m, sj.amax(-1, keepdim=True)); a = (m-mj).exp(); p = (sj-mj).exp()
        l = l*a + p.sum(-1, keepdim=True); o = o*a + quantize(p, pv, one) @ v[:, :, j:j+64]; m = mj
    return o / l

COMBOS = [(a, b) for a in ('e4m3', 'e5m2', 'int8') for b in ('e4m3', 'e5m2', 'int8')] + [('int8', 'fp16')]
LAYERS, QK, FWD = [], [], [-1]
# called by SwapAttention for each attention layer: record errors, return exact FlashAttn output
def measure(q, k, v, causal, i):
    if i == 0: FWD[0] += 1   # layer 0 marks a new forward pass
    for h in range(0, q.shape[1], 8):   # heads in groups of 8, for memory
        a, b, c = q[:, h:h+8], k[:, h:h+8], v[:, h:h+8]; ref = reference_attn(a, b, c, causal)
        for qk, pv in COMBOS: LAYERS.append(dict(forward_pass=FWD[0], layer=i+1, head_start=h, QK=qk, PV=pv, **error_metrics(attention(a, b, c, qk, pv, causal), ref)))
        # Table 17: Q·K only, per-token quantization; with and without smoothing
        for sm in (False, True):
            bb = b.float() - b.float().mean(2, keepdim=True) if sm else b.float(); aa = a.float(); r = aa @ bb.transpose(2, 3)
            for t in ('int8', 'e4m3', 'e5m2'):
                qq, kk = quantize(aa, t, aa.abs().amax(3, keepdim=True)), quantize(bb, t, bb.abs().amax(3, keepdim=True))
                QK.append(dict(forward_pass=FWD[0], layer=i+1, head_start=h, smoothing=sm, dtype=t, **error_metrics(qq @ kk.transpose(2, 3), r)))
    return flash_attn(q, k, v, causal)

with torch.inference_mode():
    # Llama2-7B: one forward pass over the first 2048 WikiText-2 test tokens
    if MODEL == 'llama':
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from datasets import load_dataset
        M = os.environ.get('LLAMA', 'NousResearch/Llama-2-7b-hf'); tok = AutoTokenizer.from_pretrained(M)
        model = AutoModelForCausalLM.from_pretrained(M, **{('dtype' if int(transformers.__version__.split('.')[0]) >= 5 else 'torch_dtype'): torch.float16}, attn_implementation='sdpa', low_cpu_mem_usage=True).cuda().eval()
        x = tok('\n\n'.join(load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='test')['text']), return_tensors='pt').input_ids[:, :2048]
        with SwapAttention(model, measure) as D: model(x.cuda(), use_cache=False)
        assert D.n == model.config.num_hidden_layers and not D.skipped   # every layer was replaced, none skipped
    else:
        # UniDiffuser lives in diffusers' deprecated package; alias it so the pipeline import works
        import diffusers.pipelines, diffusers.pipelines.deprecated.unidiffuser as ud
        from diffusers import UniDiffuserPipeline
        diffusers.pipelines.unidiffuser = ud
        pipe = UniDiffuserPipeline.from_pretrained('thu-ml/unidiffuser-v1', torch_dtype=torch.float16).to('cuda'); pipe.set_progress_bar_config(disable=True); pipe.set_text_to_image_mode()
        # only the main network's self-attention (d=64, square, >1000 tokens)
        main_net = lambda q, k: q.shape[-1] == 64 and q.shape[-2] == k.shape[-2] and q.shape[-2] > 1000
        PROMPT_LIST = ['Beautiful view of the Himalayas', 'An elephant under the sea', 'English Country Garden Design', 'An old red electric rail train in Durango, Colorado',  # paper Figure 13
                    'A cat sleeping on a wooden chair', 'A plate of pasta with tomato sauce', 'A man riding a bicycle on a city street', 'Two dogs playing on the beach']   # the first 8 prompts of experiment 5
        STEPS, counter = 25, {'forward_pass': -1}
        def every5(q, k, v, c, i):   # as in experiment 5: steps 0, 5, 10, 15, 20 of the 25 steps
            if i == 0: counter['forward_pass'] += 1
            return measure(q, k, v, c, i) if counter['forward_pass'] % 5 == 0 else flash_attn(q, k, v, c)
        with SwapAttention(pipe.unet, every5, main_net) as D:
            pipe(prompt=PROMPT_LIST[:PROMPTS], num_inference_steps=STEPS, guidance_scale=8., generator=torch.Generator('cuda').manual_seed(0), output_type='np')
        assert D.n >= STEPS*10   # at least 10 main-network attention calls per step

write_csv(f'exp9_{MODEL}{SUFFIX}.csv', LAYERS); write_csv(f'exp9_{MODEL}{SUFFIX}_qk.csv', QK)
# Aggregate per layer (and step): first the mean over the head groups of the same layer, then the mean over layers (Table 2) and the worst (Table 3)
import collections
def summarize(rows, key, fields=('cos', 'L1', 'RMSE')):
    g = collections.defaultdict(list)
    for r in rows: g[key(r)].append(r)
    return {k: {a: sum(r[a] for r in l)/len(l) for a in fields} for k, l in g.items()}
O = []
per_layer = summarize(LAYERS, lambda r: (r['QK'], r['PV'], r['forward_pass'], r['layer']))
for qk, pv in COMBOS:
    l = [v for (a, b, *_), v in per_layer.items() if (a, b) == (qk, pv)]; worst = min(l, key=lambda r: r['cos'])
    O.append(dict(QK=qk, PV=pv, mean_cos=sum(r['cos'] for r in l)/len(l), mean_L1=sum(r['L1'] for r in l)/len(l), mean_RMSE=sum(r['RMSE'] for r in l)/len(l),
                  worst_cos=worst['cos'], worst_L1=worst['L1'], worst_RMSE=worst['RMSE'], count=len(l)))
    print(f"Q,K {qk:5s} P,V {pv:5s} | mean cos={O[-1]['mean_cos']*100:.2f}% L1={O[-1]['mean_L1']:.4f} RMSE={O[-1]['mean_RMSE']:.2e} | worst cos={worst['cos']*100:.2f}% L1={worst['L1']:.4f} RMSE={worst['RMSE']:.2e}", flush=True)
write_csv(f'exp9_{MODEL}{SUFFIX}_summary.csv', O)
# Table 17 summary: Q·K error per data type, with and without smoothing
for sm in (False, True):
    for t in ('int8', 'e4m3', 'e5m2'):
        l = [r for r in QK if r['smoothing'] == sm and r['dtype'] == t]; k24 = [r for r in l if r['layer'] == 25]   # the paper's "24th layer" counts from 0; our layers count from 1
        print(f"Q·K {t:5s} smoothing={'on' if sm else 'off'} | all layers mean cos={sum(r['cos'] for r in l)/len(l)*100:.2f}% L1={sum(r['L1'] for r in l)/len(l):.3f}"
              + (f" | layer 25 (paper: 24th) cos={sum(r['cos'] for r in k24)/len(k24)*100:.2f}% L1={sum(r['L1'] for r in k24)/len(k24):.3f}" if k24 else ''))
