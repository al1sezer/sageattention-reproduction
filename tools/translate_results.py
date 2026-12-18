# One-off: translate the Turkish column names and labels in results/**/*.csv to English (run once, 2026-12-16).
# The experiments were run before the code was translated; this keeps the stored CSVs consistent with the current code.
# Only names change, never numbers. Log files (*.log) are kept exactly as the runs printed them (Turkish).
# Usage: python tools/translate_results.py [results folder]
import csv, glob, os, re, sys
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
# COL: Turkish column name -> English
COL = {'yontem': 'method', 'veri': 'dataset', 'goruntu': 'images', 'uyusma': 'agreement', 'bozulan': 'broken', 'duzelen': 'fixed', 'olasilik_farki': 'prob_diff',
       'katman': 'layer', 'adim': 'step', 'sekil': 'shape', 'K_kayma_orani': 'K_shift_ratio', 'ileri': 'forward_pass', 'bas': 'head_start', 'tip': 'dtype',
       'ort_cos': 'mean_cos', 'ort_L1': 'mean_L1', 'ort_RMSE': 'mean_RMSE', 'kotu_cos': 'worst_cos', 'kotu_L1': 'worst_L1', 'kotu_RMSE': 'worst_RMSE', 'olcum': 'count',
       'ayar': 'setting', 'sicaklik_max': 'temp_max', 'guc_max': 'power_max', 'lambada_son_token': 'lambada_last_token', 'lambada_sozcuk': 'lambada_word',
       'mmlu_ozgunle_ayni': 'mmlu_same_as_full', 'pencere': 'windows', 'dakika': 'minutes', 'stageC_sn': 'stageC_s', 'degisen_attention': 'swapped_calls',
       'istek': 'prompt', 'cagri': 'call', 'K_boyu': 'K_len', 'dogruluk': 'accuracy', 'ozgunle_ayni': 'same_as_full', 'cevap': 'answer', 'puan': 'score', 'kart': 'gpu'}
# speed columns: method prefix and field suffix are translated separately
SPEED_M = {'sage_toplam': 'sage_total', 'sage_smoothingsiz': 'sage_no_smoothing', 'sage_kernel_fp32top': 'sage_kernel_fp32acc'}
SPEED_F = {'yayilim': 'spread', 'hizlanma': 'speedup'}
# LABEL: Turkish method labels -> English
LABEL = {'Tam FP32': 'Full FP32', 'Tam FP16': 'Full FP16', 'tam FP16 (FlashAttn2)': 'Full FP16 (FlashAttn2)', 'Tam hassasiyet': 'Full precision',
         'Tam hassasiyet (FP16)': 'Full precision (FP16)', 'SAGE-B kernel, smoothingsiz': 'SAGE-B kernel, no smoothing', 'SAGE-B kernel, smoothing kapalı': 'SAGE-B kernel, no smoothing',
         'SAGE-B sim, smoothingsiz': 'SAGE-B sim, no smoothing', 'SAGE-T sim, smoothingsiz': 'SAGE-T sim, no smoothing', 'SAGE-T sim, smoothing kapalı': 'SAGE-T sim, no smoothing',
         'SAGE-T (sim), smoothing kapalı': 'SAGE-T (sim), no smoothing', 'SAGE-B, smoothing kapalı': 'SAGE-B, no smoothing',
         'SAGE-B, FP16 toplayıcı': 'SAGE-B, FP16 accumulator', 'SAGE-B, FP32 toplayıcı': 'SAGE-B, FP32 accumulator', 'SAGE-vB her katmanda (sim)': 'SAGE-vB in every layer (sim)',
         'Uyarlamalı (B + vB sim)': 'Adaptive (B + vB sim)', 'Smoothing kapalı': 'No smoothing', 'Per-token, smoothing yok': 'Per-token, no smoothing',
         'Per-block, smoothing yok': 'Per-block, no smoothing', 'Per-tensor, smoothing yok': 'Per-tensor, no smoothing'}
# VALUE: value translations for specific columns
VALUE = {'dataset': {'kayma16': 'shift16', 'kayma64': 'shift64', 'kayma256': 'shift256'}, 'setting': {'tarama': 'sweep'}}

# col: translate one column name ('soru' depends on the file)
def col(c, fname):
    if c == 'soru': return 'question' if fname.endswith('_answers.csv') else 'questions'
    if c in COL: return COL[c]
    for a, b in SPEED_M.items():
        if c.startswith(a + '_'): c = b + c[len(a):]; break
    for a, b in SPEED_F.items():
        if c.endswith('_' + a): c = c[:-len(a)] + b
    return c
# label: translate a method label, including the 'kayma N | ...' (shift) form
def label(v):
    m = re.fullmatch(r'kayma (\d+) \| (.*)', v)
    return f'shift {m.group(1)} | {LABEL.get(m.group(2), m.group(2))}' if m else LABEL.get(v, v)

n = 0
# rewrite a CSV only if something changed
for f in sorted(glob.glob(os.path.join(ROOT, '**', '*.csv'), recursive=True)):
    with open(f, encoding='utf8', newline='') as h: rows = list(csv.reader(h))
    if not rows: continue
    head = [col(c, os.path.basename(f)) for c in rows[0]]
    out = [head] + [[label(v) if head[i] == 'method' else VALUE.get(head[i], {}).get(v, v) for i, v in enumerate(r)] for r in rows[1:]]
    if out != rows:
        with open(f, 'w', encoding='utf8', newline='') as h: csv.writer(h).writerows(out)
        n += 1
print(n, 'files translated')
