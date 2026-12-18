# Experiment 7: Llava1.6-7B, visual question answering (paper Table 8: TextVQA 60.25 -> 60.09; POPE 86.45 -> 86.44; VQAv2 77.55 -> 77.47).
# Usage: exp7_llava.py [questions per dataset]     --dummy: quick code test without weights. The paper does not say which Llava1.6 version it used.
import io, re, time
import pyarrow.parquet as pq
from PIL import Image
from huggingface_hub import hf_hub_download
from transformers import AutoProcessor, AutoConfig, LlavaNextForConditionalGeneration
from common import *
# CLI: questions per dataset, default 400 random ones
DUMMY = '--dummy' in sys.argv; A = [int(a) for a in sys.argv[1:] if a.isdigit()]; COUNT = A[0] if A else 400
# Llava 1.6 (Mistral-7B) by default; the LLAVA env var selects another checkpoint
M = os.environ.get('LLAVA', 'llava-hf/llava-v1.6-mistral-7b-hf'); pr = AutoProcessor.from_pretrained(M)
if DUMMY:
    # --dummy: tiny random-weight model with the same config structure
    c = AutoConfig.from_pretrained(M); c.text_config.update(dict(hidden_size=512, num_attention_heads=4, num_key_value_heads=1, head_dim=128, num_hidden_layers=2, intermediate_size=256)); c.vision_config.update(dict(num_hidden_layers=3, intermediate_size=256))
    model = LlavaNextForConditionalGeneration(c).half()
# Real weights in FP16; 'sdpa' so every attention call goes through F.scaled_dot_product_attention
else: model = LlavaNextForConditionalGeneration.from_pretrained(M, dtype=torch.float16, attn_implementation='sdpa', low_cpu_mem_usage=True)
model = model.cuda().eval()
# Hugging Face copies of the three benchmarks (parquet files)
DATASETS = {'TextVQA': ('lmms-lab/textvqa', ['data/validation-00000-of-00003.parquet']), 'POPE': ('lmms-lab/POPE', [f'data/test-0000{i}-of-00003.parquet' for i in range(3)]), 'VQAv2': ('lmms-lab/VQAv2', None)}
# Pick COUNT random rows (seed 0) across the parquet files; VQAv2 uses its first validation shard
def load(repo, files):
    if files is None:
        from huggingface_hub import list_repo_files
        files = sorted(f for f in list_repo_files(repo, repo_type='dataset') if f.startswith('data/validation-'))[:1]
    T = [pq.ParquetFile(hf_hub_download(repo, f, repo_type='dataset')) for f in files]; n = [t.metadata.num_rows for t in T]
    pick = set(torch.randperm(sum(n), generator=torch.Generator().manual_seed(0))[:COUNT].tolist()); b = 0; R = []
    for t in T:
        for p in t.iter_batches(batch_size=64):
            R += [p.slice(i, 1).to_pylist()[0] for i in range(p.num_rows) if b+i in pick]; b += p.num_rows
    return R
# Number words to digits, as in the official VQA answer normalization
NUMBERS = dict(zip('none zero one two three four five six seven eight nine ten'.split(), '0 0 1 2 3 4 5 6 7 8 9 10'.split()))
def normalize(s):   # short version of the normalization in the VQA evaluation
    s = re.sub(r"(?<!\d)[.,]|[.,](?!\d)|[;/\[\]\"{}()=+\\_\-<>@`?!']", ' ', s.lower()); return ' '.join(NUMBERS.get(w, w) for w in s.split() if w not in ('a', 'an', 'the'))
# POPE: first word must match yes/no. VQA: min(1, matching humans/3), leave-one-out average
def score(name, r, c):
    c = normalize(c)
    if name == 'POPE': return float((c.split() or [''])[0] == normalize(r['answer']))
    y = [normalize(a['answer'] if isinstance(a, dict) else a) for a in r['answers']]
    return sum(min(1, sum(c == b for j, b in enumerate(y) if j != i)/3) for i in range(len(y)))/len(y)
# Greedy answer (max 16 tokens) with attention f; counter sums swapped/skipped calls
def answer(f, r, counter):
    im = Image.open(io.BytesIO(r['image']['bytes'])).convert('RGB'); s = r['question'].strip(); s = s[0].upper() + s[1:]
    m = pr.apply_chat_template([dict(role='user', content=[dict(type='image'), dict(type='text', text=s + '\nAnswer the question using a single word or phrase.')])], add_generation_prompt=True)
    x = pr(images=im, text=m, return_tensors='pt').to('cuda', torch.float16)
    with SwapAttention(model, f) as D: y = model.generate(**x, max_new_tokens=4 if DUMMY else 16, do_sample=False, pad_token_id=pr.tokenizer.eos_token_id)
    counter[0] += D.n; counter[1] += D.skipped; return pr.tokenizer.decode(y[0, x['input_ids'].shape[1]:], skip_special_tokens=True).strip()
# Probe: largest |K| before/after mean subtraction; the attention itself stays FP16
K = {'max': 0., 'smooth': 0.}
def measure(q, k, v, c, i):
    o = k_stats(k); K['max'] = max(K['max'], o['K_max']); K['smooth'] = max(K['smooth'], o['K_smooth_max']); return flash_attn(q, k, v, c)
# Full precision vs SAGE-B with and without smoothing; same questions, greedy decoding
METHODS = (('Full precision (FP16)', lambda q, k, v, c, i: flash_attn(q, k, v, c)), ('SAGE-B', lambda q, k, v, c, i: sage_attn(q, k, v, True, c)), ('SAGE-B, no smoothing', lambda q, k, v, c, i: sage_attn(q, k, v, False, c)))
S = []; H = []
with torch.inference_mode():
    for name, (repo, files) in DATASETS.items():
        R = load(repo, files); full = None
        # Once, on the first question: report the K offset
        if not S: answer(measure, R[0], [0, 0]); print('largest |K|:', round(K['max'], 1), '-> after subtracting the mean', round(K['smooth'], 1))
        for method, f in METHODS:
            # Answer all questions; every attention call must have been swapped
            t0 = time.time(); n = [0, 0]; c = [answer(f, r, n) for r in R]; assert n[0] and not n[1], f'attention was not fully swapped: {n}'
            # Score answers; full keeps the full-precision answers for the same_as_full column
            p = [score(name, r, x) for r, x in zip(R, c)]; full = full or c
            S.append(dict(dataset=name, method=method, questions=len(R), accuracy=sum(p)/len(p), same_as_full=sum(a == b for a, b in zip(c, full))/len(c), minutes=(time.time()-t0)/60)); write_csv('exp7.csv', S)
            H += [dict(dataset=name, method=method, question=r['question'], answer=x, score=q) for r, x, q in zip(R, c, p)]; write_csv('exp7_answers.csv', H); s = S[-1]
            print(f"{name:8s} {method:26s} accuracy={s['accuracy']*100:.2f}%  same answer as full precision={s['same_as_full']*100:.1f}%  ({len(R)} questions, {s['minutes']:.0f} min)", flush=True)
