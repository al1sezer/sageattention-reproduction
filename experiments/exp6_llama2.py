# Experiment 6: Llama2-7B (paper Table 8: WikiText 5.823 -> 5.824; LAMBADA 0.886 -> 0.887; MMLU 0.46 -> 0.46). Lower is better for perplexity, higher for the others.
# Usage: exp6_llama2.py [window count] [questions=N] [ppl] [table1]     --dummy: quick code test without weights
# ppl: WikiText perplexity only. table1: the six rows of paper Table 1 (per-token / block / tensor x smoothing), result in exp6_table1.csv
import math, time
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig, LlamaForCausalLM
from datasets import load_dataset
from common import *
# CLI: positional number of WikiText windows; N = window length in tokens
DUMMY = '--dummy' in sys.argv; A = [int(a) for a in sys.argv[1:] if a.isdigit()]; N = 2048
QUESTIONS = next((int(a[10:]) for a in sys.argv if a.startswith('questions=')), 10**9)
PPL, TABLE1 = 'ppl' in sys.argv, 'table1' in sys.argv; SUFFIX = '_table1' if TABLE1 else ''
if PPL: QUESTIONS = 0
M = os.environ.get('LLAMA', 'NousResearch/Llama-2-7b-hf')    # public copy of Meta's weights; the official repo requires permission
tok = AutoTokenizer.from_pretrained(M)
# --dummy: tiny random 2-layer Llama to test the code path without weights
if DUMMY: model = LlamaForCausalLM(LlamaConfig(hidden_size=512, num_attention_heads=4, num_key_value_heads=4, num_hidden_layers=2, intermediate_size=256, vocab_size=32000)).half()
# Real model: FP16 weights, 'sdpa' attention so the swap hook catches every call
else: model = AutoModelForCausalLM.from_pretrained(M, **{('dtype' if int(transformers.__version__.split('.')[0]) >= 5 else 'torch_dtype'): torch.float16}, attn_implementation='sdpa', low_cpu_mem_usage=True)
model = model.cuda().eval(); L = model.config.num_hidden_layers
# WikiText-2 test set as one token stream, split into W non-overlapping windows of N tokens
ids = tok('\n\n'.join(load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='test')['text']), return_tensors='pt').input_ids; W = min(A[0] if A else 10**9, ids.shape[1]//N)
LAYERS = []; measuring = {'on': False}
def encode(t): return tok(t).input_ids
# LAMBADA: last-word prediction. The paper does not say how it counts; we count both the last token and the whole word.
# Each item: (token ids, token count of the text without its last word)
LAM = [(encode(t), len(encode(t.rsplit(' ', 1)[0]))) for t in load_dataset('cimec/lambada', split='test')['text'][:QUESTIONS]] if QUESTIONS else []
# MMLU: QUESTIONS random questions (seed 0), zero-shot prompt ending in 'Answer:'
d = load_dataset('cais/mmlu', 'all', split='test') if QUESTIONS else []; pick = torch.randperm(len(d), generator=torch.Generator().manual_seed(0))[:QUESTIONS].tolist()
MM = [(encode(f"The following are multiple choice questions (with answers) about {r['subject'].replace('_', ' ')}.\n\n{r['question']}\n" + ''.join(f'{h}. {c}\n' for h, c in zip('ABCD', r['choices'])) + 'Answer:'), r['answer']) for r in (d[i] for i in pick)]
# Token ids of the letters A-D as they appear after 'Answer: '
LETTERS = [encode('Answer: ' + h)[-1] for h in 'ABCD']; assert len(set(LETTERS)) == 4
# Probe hook: per-layer error of SAGE-B with/without smoothing vs FP32 (causal), plus |K| stats
def measure(q, k, v, c, i):
    ref = reference_attn(q, k, v, c)
    for name, sm in (('SAGE-B', True), ('SAGE-B, no smoothing', False)): LAYERS.append(dict(layer=i+1, method=name, **k_stats(k), **error_metrics(sage_attn(q, k, v, sm, c), ref)))
    return flash_attn(q, k, v, c)
# One forward pass with attention f; logits_to_keep keeps only the last positions' logits
def run(f, x, last=None):
    with SwapAttention(model, f) as D: y = model(x.cuda(), use_cache=False, **({'logits_to_keep': last} if last else {})).logits[0]
    # Every layer must be swapped exactly once (no KV cache, a single pass)
    assert D.n == L and not D.skipped, f'attention was not fully swapped: {D.n}/{L}, skipped {D.skipped}'
    return y.float()
# Perplexity: exp of the mean next-token cross-entropy over W windows (summed in 512-token chunks)
def perp(f, W):
    t = 0.
    for w in range(W):
        x = ids[:, w*N:(w+1)*N]; y = run(f, x)[:-1]
        t += sum(F.cross_entropy(a, b, reduction='sum').item() for a, b in zip(y.split(512), x[0, 1:].cuda().split(512)))
    return math.exp(t/(W*(N-1)))
# last: last token predicted correctly; word: every token of the last word correct (greedy)
def lambada(f):
    last = word = 0
    for x, b in LAM:
        n = max(1, len(x)-b); y = run(f, torch.tensor([x]), n+1).argmax(-1).tolist(); last += y[-2] == x[-1]; word += y[:-1] == x[-n:]
    return last/len(LAM), word/len(LAM)
# MMLU: the letter with the highest logit at the last position (prompt cut to 4096 tokens)
def mmlu(f): return [int(run(f, torch.tensor([x[-4096:]]), 1)[-1, LETTERS].argmax()) for x, _ in MM]
# Compared methods; table1 replaces the SAGE-B rows with the six Table 1 variants
METHODS = (('Full precision (FP16)', lambda q, k, v, c, i: flash_attn(q, k, v, c)), ('SAGE-B', lambda q, k, v, c, i: sage_attn(q, k, v, True, c)), ('SAGE-B, no smoothing', lambda q, k, v, c, i: sage_attn(q, k, v, False, c)))
if TABLE1: METHODS = (METHODS[0],) + tuple(table1_methods().items())
S = []; full = None
with torch.inference_mode():
    # First one window with the probe hook, for the per-layer error table
    perp(measure, 1); write_csv(f'exp6_layers{SUFFIX}.csv', LAYERS)
    for name in ('SAGE-B', 'SAGE-B, no smoothing'):
        l = [r for r in LAYERS if r['method'] == name]; print(f"{name:28s} mean cos={sum(r['cos'] for r in l)/len(l)*100:.3f}%  worst={min(r['cos'] for r in l)*100:.3f}%  largest |K|={max(r['K_max'] for r in l):.1f}")
    print(f'WikiText {W} x {N} tokens | LAMBADA {len(LAM)} | MMLU {len(MM)}', flush=True)
    # Same data for each method; full = full-precision MMLU answers, for the agreement column
    for name, f in METHODS:
        t0 = time.time(); p = perp(f, W); a, b = lambada(f) if LAM else (float('nan'),)*2; c = mmlu(f); full = full or c
        S.append(dict(method=name, wikitext_ppl=p, lambada_last_token=a, lambada_word=b, mmlu=sum(x == y for x, (_, y) in zip(c, MM))/max(1, len(MM)) if MM else float('nan'), mmlu_same_as_full=sum(x == y for x, y in zip(c, full))/len(MM) if MM else float('nan'), windows=W, minutes=(time.time()-t0)/60)); write_csv(f'exp6{SUFFIX}.csv', S); r = S[-1]
        print(f"{name:28s} perplexity={p:.4f}  LAMBADA last token={a:.4f} word={b:.4f}  MMLU={r['mmlu']:.4f}  same answer as full precision={r['mmlu_same_as_full']*100:.2f}%  ({r['minutes']:.0f} min)", flush=True)
