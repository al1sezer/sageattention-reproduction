# Experiment 4: ViT on the paper's datasets (Tables 1 and 8), FP16 accumulator (Tables 4-5), adaptive quantization (Section 4.5).
# Usage: exp4_vit_imagenet.py name=folder [name=folder ...] [--count N]     name: in1k (the original ImageNet, parquet folder), v2, sketch, r
import glob, io, json, math, time, timm
import pyarrow.parquet as pq
from common import *
from PIL import Image
from torch.utils.data import Dataset, DataLoader
# CLI: name=folder pairs; --count N keeps an evenly spaced subset of each dataset
A = sys.argv[1:]; COUNT = int(A.pop(A.index('--count')+1)) if '--count' in A else 10**9; SETS = dict(a.split('=', 1) for a in A if '=' in a)
# Class lists shipped with timm: WordNet IDs of the 1000 ImageNet classes and ImageNet-R's 200
info = lambda a: open(os.path.join(os.path.dirname(timm.__file__), 'data', '_info', a)).read().split()
WNID = {w: i for i, w in enumerate(info('imagenet_synsets.txt'))}; R200 = [WNID[w] for w in info('imagenet_r_synsets.txt')]
# Pretrained ViT-B/16 in FP16; its attention uses F.scaled_dot_product_attention (swappable)
model = timm.create_model('vit_base_patch16_224.augreg2_in21k_ft_in1k', pretrained=True).cuda().eval().half()
# Same resize/crop/normalize preprocessing the model expects
transform = timm.data.create_transform(**timm.data.resolve_model_data_config(model))
# Image-folder dataset: label from the folder name (WordNet ID or class index)
class Images(Dataset):
    def __init__(s, root):
        s.y = sorted(y for y in glob.glob(os.path.join(root, '*', '*')) if y.lower().endswith(('.jpg', '.jpeg', '.png')))
        # Keep every k-th image so that at most COUNT remain
        assert s.y, f'no images: {root}'; s.y = s.y[::max(1, math.ceil(len(s.y)/COUNT))]
        cls = lambda y: os.path.basename(os.path.dirname(y)); s.s = [WNID[c] if c in WNID else int(c) for c in map(cls, s.y)]
    def __len__(s): return len(s.y)
    def __getitem__(s, i): return transform(Image.open(s.y[i]).convert('RGB')), s.s[i]
class Parquet(Dataset):
    """The ImageNet validation set on Hugging Face: 50,000 images, JPEG bytes and class index inside parquet."""
    def __init__(s, root):
        s.files = [pq.ParquetFile(y, memory_map=True) for y in sorted(glob.glob(os.path.join(root, 'validation-*.parquet')))]
        # Index every row as (row group, row inside group); row groups are read lazily
        s.groups = [(f, g, n) for f, p in enumerate(s.files) for g in range(p.num_row_groups) for n in [p.metadata.row_group(g).num_rows]]
        s.pos = [(i, j) for i, (_, _, n) in enumerate(s.groups) for j in range(n)]; s.last = (None, None)
        assert len(s.pos) == 50000, f'expected 50000 images, found {len(s.pos)}'; s.pos = s.pos[::max(1, math.ceil(len(s.pos)/COUNT))]
    def __len__(s): return len(s.pos)
    def __getitem__(s, i):
        g, j = s.pos[i]
        # Cache the last row group, so sequential reads decode each group only once
        if s.last[0] != g: s.last = (g, s.files[s.groups[g][0]].read_row_group(s.groups[g][1], columns=['image', 'label']))
        r = s.last[1].slice(j, 1).to_pylist()[0]; return transform(Image.open(io.BytesIO(r['image']['bytes'])).convert('RGB')), r['label']
# Choose the reader from the folder contents; batches of 100 images
def dataset(root): return (Parquet if glob.glob(os.path.join(root, 'validation-*.parquet')) else Images)(root)
def loader(root): return DataLoader(dataset(root), batch_size=100, num_workers=min(12, os.cpu_count()), pin_memory=True)

# vB: block-wise Q,K plus 8-bit P and V, simulated (paper Section 4.5); smoothing on
vB = lambda q, k, v: simulate_sage(q, k, v, 'block', True, True)
# Methods compared per layer against the FP32 reference (FP16 vs FP32 accumulator: Tables 4-5)
PROBED = {'SAGE-B, FP16 accumulator': sage_attn, 'SAGE-B, FP32 accumulator': sage_attn_fp32acc, 'SAGE-vB (sim)': vB}
K = []
# Probe hook: log each method's error in this layer, then continue with FP16 flash attention
def probe(q, k, v, c, i):
    ref = reference_attn(q, k, v)
    for name, f in PROBED.items(): K.append(dict(layer=i+1, method=name, **error_metrics(f(q, k, v), ref)))
    return flash_attn(q, k, v)
T = []
with torch.inference_mode():
    # Per-layer measurement: 100 shuffled images from each dataset
    for name, root in SETS.items():
        d = dataset(root); x = torch.stack([d[int(i)][0] for i in torch.randperm(len(d), generator=torch.Generator().manual_seed(0))[:100]])
        with SwapAttention(model, probe) as D: model(x.cuda().half())
        # ViT-B has 12 attention layers; all of them must have been swapped
        assert D.n == 12 and not D.skipped, (D.n, D.skipped)
    O = {}
    # Group per-layer results across datasets and average the three error metrics
    for r in K: O.setdefault((r['layer'], r['method']), []).append(r)
    write_csv('exp4_layers.csv', [dict(layer=a, method=b, **{m: sum(x[m] for x in l)/len(l) for m in ('cos', 'L1', 'RMSE')}) for (a, b), l in O.items()])
    print('FP16 / FP32 accumulator (paper Tables 4-5):')
    for name in PROBED:
        l = [r for r in K if r['method'] == name]
        print(f"  {name:24s} mean cos={sum(r['cos'] for r in l)/len(l)*100:.4f}%  worst={min(r['cos'] for r in l)*100:.4f}%  mean L1={sum(r['L1'] for r in l)/len(l):.5f}")
    # Paper rule: vB in the layers where vB's similarity is > 99.8% on all inputs, B in the others
    use_vB = {i: min(r['cos'] for r in O[(i+1, 'SAGE-vB (sim)')]) > .998 for i in range(12)}
    print('Adaptive choice, layers using vB:', [i+1 for i in use_vB if use_vB[i]], flush=True)
    # End-to-end methods: the whole model runs with this attention function in every layer
    M = {'Full precision (FP16)': lambda q, k, v, c, i: flash_attn(q, k, v), 'SAGE-B': lambda q, k, v, c, i: sage_attn(q, k, v),
         'SAGE-B, no smoothing': lambda q, k, v, c, i: sage_attn(q, k, v, False), 'SAGE-vB in every layer (sim)': lambda q, k, v, c, i: vB(q, k, v),
         'Adaptive (B + vB sim)': lambda q, k, v, c, i: vB(q, k, v) if use_vB[i] else sage_attn(q, k, v)}
    TOKEN = {k: f for k, f in table1_methods().items() if not k.startswith('Per-block')}   # paper Table 1: per-token and per-tensor (sim); per-block = the SAGE-B rows
    base = M
    for name, root in SETS.items():
        M = base | TOKEN if name == 'in1k' else base    # paper Table 1 is only on the original ImageNet
        # P: predictions per method, G: true labels, t: start time
        P = {y: [] for y in M}; G = []; t = time.time()
        for x, g in loader(root):
            x = x.cuda(non_blocking=True).half(); G.append(g)
            # Same batch through the model once per method
            for y, f in M.items():
                with SwapAttention(model, f): p = model(x).float()
                if name == 'r': m = torch.full_like(p, -1e9); m[:, R200] = p[:, R200]; p = m    # ImageNet-R has 200 classes
                P[y].append(p.argmax(1).cpu())
        G = torch.cat(G); ref = torch.cat(P['Full precision (FP16)'])
        # top1: accuracy vs labels; agreement: same prediction as full precision
        for y in M:
            p = torch.cat(P[y]); T.append(dict(dataset=name, images=len(G), method=y, top1=(p == G).float().mean().item()*100, agreement=(p == ref).float().mean().item()*100))
            print(f"{name:7s} {len(G):6d} {y:30s} correct={T[-1]['top1']:.2f}%  agreement={T[-1]['agreement']:.2f}%", flush=True)
        print(f'  {time.time()-t:.0f} s'); write_csv('exp4.csv', T)
