# Converts the raw results into the paper's table and figure layout, puts the four sources side by side.
# Usage: python paper_tables.py
#   results/<source>/paper_format/  -> T1, T4_5, T7, T8, T9, T10, T13, T18 (CSV) + speed_d64.png, speed_d128.png  (same files in every source)
#   results/comparison.md           -> for each table paper | l4_paper_env | l4_our_env | rtx5060 side by side
import csv, glob, math, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
# K: results/ folder next to this script; each source has its own subfolder
K = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
# the four sources, in the column order of comparison.md
SOURCE = {'paper': 'Paper (RTX 4090)', 'l4_paper_env': 'L4, paper environment', 'l4_our_env': 'L4, our environment', 'rtx5060': 'RTX 5060 Laptop, our environment'}

# ---------- table layouts (rows and columns as in the paper) ----------
T1_ROWS = ['Full-Precision', 'Per-token ✗', 'Per-token ✓', 'Per-block ✗', 'Per-block ✓', 'Per-tensor ✗', 'Per-tensor ✓', 'FlashAttn3 (with quant)']
T1_COLS = ['Llama WikiText↓', 'CogVideo Fscore↑', 'Unidiffuser FID↓', 'UltraPixel FID↓', 'TIMM ImageNet↑']
# TABLES: key -> (title, row labels, column labels); fixes the shape of every output table
TABLES = {
    'T1': ('Table 1: quantization granularity and smoothing (✓: smoothing K on)', T1_ROWS, T1_COLS),
    'T4_5': ('Table 4–5: P·V accumulator, mean and worst over layers', ['FP32 mean', 'FP16 mean', 'FP32 worst', 'FP16 worst'], ['Cos Sim↑', 'Relative L1↓', 'RMSE↓']),
    'T7': ('Table 7: speed at real model shapes (TOPS)', ['CogvideoX (2,30,17776,64)', 'Llama2 (4,32,1536,128)', 'UltraPixel (2,32,7285,64)', 'Unidiffuser (4,24,1105,64)', 'TIMM (12,64,197,64)'],
           ['Original attention', 'SageAttention', 'Speedup', 'SageAttention with passes', 'Speedup with passes']),
    'T8': ('Table 8: end-to-end metrics', ['Llama2 WikiText↓', 'Llama2 Lambada↑', 'Llama2 MMLU↑', 'CogvideoX CLIPSIM↑', 'CogvideoX FScore↑',
           'Unidiffuser FID↓', 'Unidiffuser sFID↓', 'Unidiffuser CLIP↑', 'Unidiffuser IR↑', 'UltraPixel FID↓', 'UltraPixel sFID↓', 'UltraPixel CLIP↑', 'UltraPixel IR↑',
           'TIMM ImageNet↑', 'TIMM Sketch↑', 'TIMM ImageNet-r↑', 'Llava1.6 TextVQA↑', 'Llava1.6 POPE↑', 'Llava1.6 VQAv2↑'], ['Full-Precision', 'SageAttention']),
    'T9': ('Table 9: kernel accuracy, normally distributed Q, K, V', ['SAGEAttn-T', 'SAGEAttn-B', 'SAGEAttn-vT', 'SAGEAttn-vB'], ['Cos Sim↑', 'Relative L1↓', 'RMSE↓']),
    'T10': ('Table 10: speed cost of smoothing K (TOPS)', ['CogvideoX ✗', 'CogvideoX ✓', 'UltraPixel ✗', 'UltraPixel ✓'], ['TOPS']),
    'T13': ('Table 13: Llama2-7B WikiText perplexity (an AWQ comparison in the paper; only the Full-Precision and SageAttention columns)', ['Full-Precision', 'SageAttention'], ['Perplexity↓']),
    'T17': ('Table 17: numerical error of Q·K with per-token quantization in different data types (Unidiffuser, smoothing on)', ['INT8', 'E4M3', 'E5M2'], ['Cos Sim↑', 'Relative L1↓']),
    'T18': ('Table 18: attention error with and without smoothing K', ['Per-token ✗', 'Per-token ✓', 'Per-block ✗', 'Per-block ✓', 'Per-tensor ✗', 'Per-tensor ✓', 'FlashAttention-3 (quant)'],
            ['Cos Sim↑', 'Relative L1↓', 'RMSE↓']),
}

# ---------- numbers from the paper (arXiv 2410.02367v9) ----------
# PAPER: same keys and row order as TABLES; None = not reported in the paper
PAPER = {
 'T1': {'Full-Precision': [5.823, 3.768, 163.33, 179.78, 84.79], 'Per-token ✗': [5.824, 1.924, 221.18, 193.36, 84.21], 'Per-token ✓': [5.824, 3.734, 166.52, 179.79, 84.74],
        'Per-block ✗': [5.825, 2.014, 229.08, 195.67, 84.18], 'Per-block ✓': [5.824, 3.718, 166.93, 179.98, 84.76], 'Per-tensor ✗': [5.826, 1.902, 267.06, 196.26, 84.12],
        'Per-tensor ✓': [5.824, 3.640, 167.65, 180.21, 84.69], 'FlashAttn3 (with quant)': [5.850, 3.394, 394.13, 383.61, 84.70]},
 'T4_5': {'FP32 mean': [99.98, 0.0156, 2.94e-3], 'FP16 mean': [99.98, 0.0156, 2.94e-3], 'FP32 worst': [99.84, 0.0511, 4.229e-3], 'FP16 worst': [99.84, 0.0511, 4.229e-3]},
 'T7': {'CogvideoX (2,30,17776,64)': [163.37, 327.57, 2.01, None, None], 'Llama2 (4,32,1536,128)': [130.99, 231.74, 1.77, None, None], 'UltraPixel (2,32,7285,64)': [152.03, 325.18, 2.14, None, None],
        'Unidiffuser (4,24,1105,64)': [105.68, 246.93, 2.34, None, None], 'TIMM (12,64,197,64)': [18.910, 111.41, 5.89, None, None]},
 'T8': {'Llama2 WikiText↓': [5.823, 5.824], 'Llama2 Lambada↑': [0.886, 0.887], 'Llama2 MMLU↑': [0.46, 0.46], 'CogvideoX CLIPSIM↑': [0.1837, 0.1836], 'CogvideoX FScore↑': [3.7684, 3.8339],
        'Unidiffuser FID↓': [163.33, 166.49], 'Unidiffuser sFID↓': [145.08, 143.18], 'Unidiffuser CLIP↑': [0.3152, 0.3154], 'Unidiffuser IR↑': [0.1609, 0.1521],
        'UltraPixel FID↓': [179.78, 179.79], 'UltraPixel sFID↓': [141.35, 141.63], 'UltraPixel CLIP↑': [0.3132, 0.3131], 'UltraPixel IR↑': [0.6169, 0.6110],
        'TIMM ImageNet↑': [84.79, 84.74], 'TIMM Sketch↑': [45.32, 45.78], 'TIMM ImageNet-r↑': [59.55, 60.32], 'Llava1.6 TextVQA↑': [60.25, 60.09], 'Llava1.6 POPE↑': [86.45, 86.44], 'Llava1.6 VQAv2↑': [77.55, 77.47]},
 'T9': {'SAGEAttn-T': [100.0, 0.019, 6.8e-4], 'SAGEAttn-B': [100.0, 0.021, 7.3e-4], 'SAGEAttn-vT': [99.9, 0.064, 0.065], 'SAGEAttn-vB': [98.9, 0.138, 0.067]},
 'T10': {'CogvideoX ✗': [327.57], 'CogvideoX ✓': [327.52], 'UltraPixel ✗': [325.18], 'UltraPixel ✓': [324.56]},
 'T13': {'Full-Precision': [5.4721], 'SageAttention': [5.4729]},
 'T17': {'INT8': [99.54, 0.084], 'E4M3': [92.83, 0.342], 'E5M2': [77.95, 0.681]},
 'T18': {'Per-token ✗': [62.24, 1.187, 0.294], 'Per-token ✓': [99.47, 0.045, 0.031], 'Per-block ✗': [30.60, 1.286, 0.464], 'Per-block ✓': [99.31, 0.072, 0.035],
         'Per-tensor ✗': [41.40, 1.554, 0.399], 'Per-tensor ✓': [98.06, 0.126, 0.059], 'FlashAttention-3 (quant)': [26.76, 2.5354, 0.5378]},
}

# ---------- reading raw files ----------
def read(root, name):
    """merge all CSVs with the given name in the source folder (including subfolders)."""
    R = []
    for y in sorted(glob.glob(os.path.join(root, '**', name), recursive=True)):
        if '_failed' in y or 'paper_format' in y: continue
        R += list(csv.DictReader(open(y, encoding='utf8')))
    return R
# f: string -> float, None if empty or not a number
def f(x):
    try: return float(x)
    except (TypeError, ValueError): return None
# find: first row whose columns match all given values (a tuple means any of these)
def find(R, **cond):
    for r in R:
        if all(r.get(a) in (b if isinstance(b, tuple) else (b,)) for a, b in cond.items()): return r
    return None
# d: column a of row r as a number times mul; None if the row or value is missing or NaN
def d(r, a, mul=1.):
    v = f(r.get(a)) if r else None
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else v * mul

# ours: build every table of one reproduction source from its raw experiment CSVs
def ours(root, source):
    T = {k: {} for k in TABLES}
    # raw CSVs per experiment (exp1..exp8); labels differ between runs, so lookups try several names
    d1, d2, d4, d4k = read(root, 'exp1.csv'), read(root, 'exp2.csv'), read(root, 'exp4.csv'), read(root, 'exp4_layers.csv')
    d5, d5t, d6, d6t, d7, d8 = read(root, 'exp5.csv'), read(root, 'exp5_table1.csv'), read(root, 'exp6.csv'), read(root, 'exp6_table1.csv'), read(root, 'exp7.csv'), read(root, 'exp8.csv') + read(root, 'exp8_resume*.csv')
    # T1
    # names: Table 1 row -> the method labels that mean this row in the raw CSVs
    names = {'Full-Precision': ('Full precision (FP16)', 'Full FP16'), 'Per-token ✗': ('Per-token, no smoothing', 'SAGE-T (sim), no smoothing', 'SAGE-T sim, no smoothing'),
          'Per-token ✓': ('Per-token, smoothing', 'SAGE-T (sim)', 'SAGE-T sim, smoothing'), 'Per-block ✗': ('Per-block, no smoothing', 'SAGE-B, no smoothing', 'SAGE-B kernel, no smoothing'),
          'Per-block ✓': ('Per-block, smoothing', 'SAGE-B', 'SAGE-B kernel, smoothing'), 'Per-tensor ✗': ('Per-tensor, no smoothing',), 'Per-tensor ✓': ('Per-tensor, smoothing',)}
    # columns: Llama2 ppl (exp6), CogVideo (not run), Unidiffuser FID (exp5), UltraPixel (not run), ViT (exp4)
    for s, a in names.items():
        T['T1'][s] = [d(find(d6t + d6, method=a), 'wikitext_ppl'), None, d(find(d5 + d5t, method=a), 'fid'), None, d(find(d4, dataset='in1k', method=a), 'top1')]
    # T4-5 (ViT layers here; Llama2 + Unidiffuser in the paper)
    for kind in ('FP32', 'FP16'):
        # per-layer errors of the SAGE-B kernel with FP32 vs FP16 P·V accumulator
        l = [r for r in d4k if r['method'] == f'SAGE-B, {kind} accumulator']
        if l:
            T['T4_5'][f'{kind} mean'] = [sum(f(r['cos']) for r in l)/len(l)*100, sum(f(r['L1']) for r in l)/len(l), sum(f(r['RMSE']) for r in l)/len(l)]
            T['T4_5'][f'{kind} worst'] = [min(f(r['cos']) for r in l)*100, max(f(r['L1']) for r in l), max(f(r['RMSE']) for r in l)]
    # T7, T10
    # exp2_table7: the paper's baseline in every row (FlashAttention2 / xformers / Torch); SageAttention timed as the kernel only, like the paper, and with the passes
    d7t = read(root, 'exp2_table7.csv')
    for s, a in zip(TABLES['T7'][1], ('CogvideoX', 'Llama2', 'UltraPixel', 'Unidiffuser', 'TIMM')):
        r = find(d7t, model=a)
        if r:
            # row: baseline, kernel-only, speedup, kernel + passes, speedup with passes
            o, g, t = d(r, 'baseline_tops'), d(r, 'sage_kernel_tops'), d(r, 'sage_total_tops')
            T['T7'][s] = [o, g, g/o if o and g else None, t, t/o if o and t else None]
    # T10: speed of the named exp2 settings without (✗) and with (✓) smoothing K
    for m, a in (('CogvideoX', 'CogVid'), ('UltraPixel', 'UltraPix')):
        r = find(d2, setting=a); T['T10'][m + ' ✗'] = [d(r, 'sage_no_smoothing_tops')]; T['T10'][m + ' ✓'] = [d(r, 'sage_total_tops')]
    # T8
    # label sets that mean full precision / SageAttention in the different CSVs
    full, sg = ('Full precision (FP16)', 'Full FP16', 'Full precision'), ('SAGE-B', 'SAGE-B kernel, smoothing', 'SageAttention', 'Per-block, smoothing')
    T8 = T['T8']
    for s, a, k in (('Llama2 WikiText↓', 'wikitext_ppl', 1), ('Llama2 Lambada↑', 'lambada_last_token', 1), ('Llama2 MMLU↑', 'mmlu', 1)):
        l6 = d6 or d6t   # the paper environment ran Llama2 only in the Table 1 run (exp6_table1), which includes full precision and SageAttention
        T8[s] = [d(find(l6, method=full), a, k), d(find(l6, method=sg), a, k)]
    T8['Unidiffuser FID↓'] = [d(find(d5, method=full), 'fid'), d(find(d5, method=sg), 'fid')]
    T8['Unidiffuser CLIP↑'] = [d(find(d5, method=full), 'clip'), d(find(d5, method=sg), 'clip')]
    # UltraPixel CLIP: mean over all exp8 rows of each method
    for y, i in ((full, 0), (sg, 1)):
        l = [f(r['clip']) for r in d8 if r['method'] in y]
        T8.setdefault('UltraPixel CLIP↑', [None, None])[i] = sum(l)/len(l) if l else None
    # TIMM rows: ViT top-1 from exp4 on ImageNet, Sketch and ImageNet-R
    for s, v in (('TIMM ImageNet↑', 'in1k'), ('TIMM Sketch↑', 'sketch'), ('TIMM ImageNet-r↑', 'r')):
        T8[s] = [d(find(d4, dataset=v, method=full), 'top1'), d(find(d4, dataset=v, method=sg), 'top1')]
    # Llava rows from exp7; accuracy is stored as a fraction, x100 for percent
    for s, v in (('Llava1.6 TextVQA↑', 'TextVQA'), ('Llava1.6 POPE↑', 'POPE'), ('Llava1.6 VQAv2↑', 'VQAv2')):
        T8[s] = [d(find(d7, dataset=v, method=full), 'accuracy', 100), d(find(d7, dataset=v, method=sg), 'accuracy', 100)]
    # T9 (N = 4096, normal distribution)
    for s, a in (('SAGEAttn-T', 'SAGE-T sim, smoothing'), ('SAGEAttn-B', 'SAGE-B kernel, smoothing'), ('SAGEAttn-vT', 'SAGE-vT sim, smoothing'), ('SAGEAttn-vB', 'SAGE-vB sim, smoothing')):
        r = find(d1, dataset='normal', N='4096', method=a); T['T9'][s] = [d(r, 'cos', 100), d(r, 'L1'), d(r, 'RMSE')]
    # T13
    # Table 13 reuses the WikiText perplexity of the Llama2 run
    l6 = d6 or d6t
    T['T13'] = {'Full-Precision': [d(find(l6, method=full), 'wikitext_ppl')], 'SageAttention': [d(find(l6, method=sg), 'wikitext_ppl')]}
    # T18: Unidiffuser's layer with the largest K, mean over the measured steps
    k5 = read(root, 'exp5_layers.csv') + read(root, 'exp5_layers_table1.csv')
    if k5:
        top = max(k5, key=lambda r: f(r['K_max']))['layer']  # layer whose K has the largest max value
        for s, a in names.items():
            if s == 'Full-Precision': continue
            l = [r for r in k5 if r['layer'] == top and r['method'] in a]
            if l: T['T18'][s] = [sum(f(r['cos']) for r in l)/len(l)*100, sum(f(r['L1']) for r in l)/len(l), sum(f(r['RMSE']) for r in l)/len(l)]
    # T17: the paper's "24th layer" counted from 0 = our layer 25 (the layer with the outlier K)
    q9 = read(root, 'exp9_unidiffuser_qk.csv')
    for s in ('INT8', 'E4M3', 'E5M2'):
        # exp9 rows: smoothing on, this data type, layer 25
        l = [r for r in q9 if r['smoothing'] == 'True' and r['dtype'] == s.lower() and r['layer'] == '25']
        if l: T['T17'][s] = [sum(f(r['cos']) for r in l)/len(l)*100, sum(f(r['L1']) for r in l)/len(l)]
    # d2 (exp2 speed rows) is also returned for the speed plots
    return T, d2

# ---------- writing ----------
# fmt: number -> short string for markdown, '—' for a missing value
def fmt(v, col=''):
    if v is None: return '—'
    if abs(v) >= 1000 or (abs(v) < 0.01 and v != 0): return f'{v:.3g}'
    return f'{v:.4f}'.rstrip('0').rstrip('.') if abs(v) < 10 else f'{v:.2f}'
# write_tables: one CSV per table in <source>/paper_format/, empty cell = missing
def write_tables(root, T):
    o = os.path.join(root, 'paper_format'); os.makedirs(o, exist_ok=True)
    for k, (title, rows, cols) in TABLES.items():
        with open(os.path.join(o, k + '.csv'), 'w', newline='', encoding='utf8') as fh:
            w = csv.writer(fh); w.writerow([''] + cols)
            for s in rows: w.writerow([s] + ['' if v is None else v for v in (T[k].get(s) or [None]*len(cols))])
    return o

# bar colours per method in the speed plots
COLOR = {'Torch': '#C9CDD3', 'xformers': '#A9AFB8', 'FlashAttn2': '#6B7280', 'SageAttn-T': '#9DB9D6', 'SageAttn-vT': '#C9DCEC', 'SageAttn-B': '#2B5C8A', 'SageAttn-B (incl. quantization)': '#B8571F', 'SageAttn-vB': '#5E86AD'}
def plot_speed(series, title, path):
    """Paper Figure 6-7 layout: two panels (causal off / on), method bars per length, value above the bar."""
    N = [1024, 2048, 4096, 8192, 16384, 32768]
    fig, ax = plt.subplots(1, 2, figsize=(16, 4.6), sharey=True)
    # common y-limit for both panels, with headroom for the value labels
    ymax = max([v for (c, y), l in series.items() for v in l if v] + [1]) * 1.18
    for i, c in enumerate((False, True)):
        # Y: methods in this panel; their bars sit side by side at each sequence length
        Y = [y for (cc, y) in series if cc == c]; wid = .8 / max(1, len(Y))
        for j, y in enumerate(Y):
            for n, v in enumerate(series[(c, y)]):
                x = n + (j - (len(Y)-1)/2) * wid
                if v: ax[i].bar(x, v, wid*.92, color=COLOR.get(y, '#888'), label=y if n == 0 else None); ax[i].text(x, v + ymax*.01, f'{v:.0f}', ha='center', va='bottom', fontsize=6.5, rotation=90)
                else: ax[i].text(x, ymax*.02, 'OOM', ha='center', fontsize=6, rotation=90, color='#999')  # no value (out of memory or not measured)
        ax[i].set_xticks(range(6), ['1K', '2K', '4K', '8K', '16K', '32K']); ax[i].set_xlabel('Sequence length'); ax[i].set_title(f'{title}, causal = {c}', fontsize=11)
        ax[i].set_ylim(0, ymax); ax[i].spines[['top', 'right']].set_visible(False); ax[i].grid(axis='y', color='#eee'); ax[i].set_axisbelow(True)
    ax[0].set_ylabel('Speed (TOPS)'); ax[1].legend(frameon=False, fontsize=8, loc='upper left', ncol=2)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)

# speed_ours: exp2 sweep rows for one head dim -> {(causal, method): TOPS per sequence length}
def speed_ours(d2, dh):
    S = {}
    for c in (False, True):
        l = sorted([r for r in d2 if r['setting'] == 'sweep' and int(r['d']) == dh and r['causal'] == str(c)], key=lambda r: int(r['N']))
        if not l: continue
        S[(c, 'FlashAttn2')] = [d(r, 'flash_tops') for r in l]
        # kernel-only series only if this run measured it
        if any(d(r, 'sage_kernel_tops') for r in l): S[(c, 'SageAttn-B')] = [d(r, 'sage_kernel_tops') for r in l]
        S[(c, 'SageAttn-B (incl. quantization)')] = [d(r, 'sage_total_tops') for r in l]
    return S

# ---------- run ----------
ALL = {}
# m: the paper's per-method speed values for Figures 6-9 (results/paper/fig6_9_speed.csv)
m = list(csv.DictReader(open(os.path.join(K, 'paper', 'fig6_9_speed.csv'), encoding='utf8')))
for source in SOURCE:
    root = os.path.join(K, source); os.makedirs(root, exist_ok=True)
    # paper: tables from PAPER, speed plots for RTX 4090 and RTX 3090
    if source == 'paper':
        T = {k: dict(v) for k, v in PAPER.items()}
        for dh in (64, 128):
            for gpu, suf in (('RTX4090', ''), ('RTX3090', '_rtx3090')):
                S = {}
                for c in (False, True):
                    for y in ('Torch', 'xformers', 'FlashAttn2', 'SageAttn-T', 'SageAttn-vT', 'SageAttn-B', 'SageAttn-vB'):
                        S[(c, y)] = [f(r['tops']) for r in m if r['gpu'] == gpu and r['d'] == str(dh) and r['causal'] == str(c) and r['method'] == y]
                o = write_tables(root, T); plot_speed(S, f'{gpu}, head dim = {dh}', os.path.join(o, f'speed_d{dh}{suf}.png'))
    else:
        # reproduction source: tables from raw CSVs; remove an old plot if there is no sweep data
        T, d2 = ours(root, source); o = write_tables(root, T)
        for dh in (64, 128):
            S = speed_ours(d2, dh); path = os.path.join(o, f'speed_d{dh}.png')
            if S: plot_speed(S, f'{SOURCE[source]}, head dim = {dh}', path)
            elif os.path.exists(path): os.remove(path)
    ALL[source] = T

# comparison page
# header: what each source is (GPU and software versions)
md = ['# The paper and three reproduction environments, in the paper\'s table layout', '',
      'Generated by: `python paper_tables.py`. Empty cell (—): that measurement was not done in that environment. The CSVs and plots of each source are in `results/<source>/paper_format/`.', '',
      '| Source | GPU | Software |', '|---|---|---|', '| paper | RTX 4090 (Figures 8-9 and Table 19: RTX 3090) | Python 3.11, PyTorch 2.4.0+cu121, Triton nightly 20240816 |',
      '| l4_paper_env | L4 | Python 3.11, PyTorch 2.4.0+cu121, Triton 3.0.0 |', '| l4_our_env | L4 | Python 3.13, PyTorch 2.11.0+cu130, Triton 3.6.0 |', '| rtx5060 | RTX 5060 Laptop | Python 3.12, PyTorch 2.11.0+cu128, Triton 3.6.0 |', '']
# NOTE: what differs from the paper, printed under each table title
NOTE = {'T1': 'Per-block is the authors\' real kernel here; per-token and per-tensor are simulations. FlashAttention-3 cannot be measured because it needs a Hopper GPU. CogVideo Fscore and UltraPixel FID were not measured.',
       'T4_5': 'The paper uses Llama2 and Unidiffuser layers; we use the 12 layers of ViT-B/16.',
       'T7': 'Original attention as in the paper: FlashAttention2 for CogvideoX, Llama2 and UltraPixel, xformers for Unidiffuser, Torch for TIMM; defined as in the authors\' bench/bench_baseline.py (PyTorch SDPA flash / memory-efficient / math backend). SageAttention: the kernel only, as timed in the paper; "with passes" adds the separate smoothing and quantization passes of the v1 code. From PyTorch 2.5 on the math backend is slower even in FP16, so the TIMM row is comparable to the paper only in l4_paper_env (PyTorch 2.4). Experiment exp2_table7.py.',
       'T8': 'Full precision is FP16 for Unidiffuser and UltraPixel. UltraPixel: 8 images here (256 in the paper), no FID. Lambada: last-token accuracy. Llava: 400 random questions per set here.',
       'T9': 'N = 4096 here (the paper does not state it). T, vT, vB are simulations; B is the real kernel.',
       'T10': '✗: smoothing off, ✓: on; both include quantization.',
       'T17': 'The paper reports its 24th layer; counted from 0 this is our layer 25. Mean over the 30 measured head groups and steps of exp9.',
       'T18': 'The paper says it measured “across various models” and does not name the layer. We took Unidiffuser\'s layer with the largest K, averaged over the measured steps.'}
# one markdown table per column; T8 puts full precision -> SageAttention in one cell
for k, (title, rows, cols) in TABLES.items():
    md += [f'## {title}', '']
    if k in NOTE: md += [NOTE[k], '']
    head = '| | ' + ' | '.join(SOURCE) + ' |\n|---' * 1 + '|---' * len(SOURCE) + '|'
    def cell(kn, s, i): return fmt((ALL[kn][k].get(s) or [None]*len(cols))[i])  # formatted value, '—' if missing
    if k == 'T8':   # full → SageAttention
        md += ['| Metric | ' + ' | '.join(SOURCE) + ' |', '|---' * (1 + len(SOURCE)) + '|']
        md += [f'| {s} | ' + ' | '.join(f'{cell(kn, s, 0)} → {cell(kn, s, 1)}' for kn in SOURCE) + ' |' for s in rows]
        md.append('')
    else:
        for i, col in enumerate(cols):
            if len(cols) > 1: md += [f'**{col}**', '']
            md += ['| | ' + ' | '.join(SOURCE) + ' |', '|---' * (1 + len(SOURCE)) + '|']
            md += [f'| {s} | ' + ' | '.join(cell(kn, s, i) for kn in SOURCE) + ' |' for s in rows]
            md.append('')
md += ['## Figure 6–7: speed', '', 'The paper also plots the Torch, xformers, SAGE-T, vT and vB kernels; since the v1 repository only has the SAGE-B kernel, we measure FlashAttention2 and SAGE-B.', '']
# link the speed plots that exist for each source
for kn in SOURCE:
    for dh in (64, 128):
        y = f'{kn}/paper_format/speed_d{dh}.png'
        if os.path.exists(os.path.join(K, y)): md.append(f'**{SOURCE[kn]}, d = {dh}**\n\n![]({y})\n')
open(os.path.join(K, 'comparison.md'), 'w', encoding='utf8').write('\n'.join(md))
print('written:', os.path.join(K, 'comparison.md'))
