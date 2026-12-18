# Experiment 8: UltraPixel, 2560x5120 image generation (paper Table 7: attention 2.14x; Table 8: FID 179.78 -> 179.79, CLIP 0.3132 -> 0.3131).
# Runs inside the UltraPixel repository folder; the flow is the same as inference/test_t2i.py. Only Stage C's attention is swapped: its shape is (2,32,7285,64), same as in the paper.
# Usage: exp8_ultrapixel.py [image count] coco=captions_val2014.json [size=2560x5120] [start=3: skip the first 3 images, resume from there]
import json, time, types, importlib.machinery
from unittest.mock import MagicMock
for m in ('wandb', 'webdataset', 'webdataset.handlers', 'warmup_scheduler', 'onnx', 'onnx2torch', 'insightface', 'insightface.utils', 'lmdb', 'cv2', 'kornia'):   # packages needed only for training and ControlNet
    sys_m = MagicMock(); sys_m.__spec__ = importlib.machinery.ModuleSpec(m, None); __import__('sys').modules[m] = sys_m
import yaml
from common import *
from PIL import Image, ImageDraw
# UltraPixel's own modules are imported from the current folder
sys.path.insert(0, os.getcwd())
from inference.utils import calculate_latent_sizes, get_target_lr_size, generation_c, decode_b, show_images
from gdf import DDPMSampler
# CLI: image count, coco captions file, output size, and resume index
A = [int(a) for a in sys.argv[1:] if a.isdigit()]; COUNT = A[0] if A else 8; P = dict(a.split('=', 1) for a in sys.argv if '=' in a); HEIGHT, WIDTH = map(int, P.get('size', '2560x5120').split('x')); START = int(P.get('start', 0)); SUFFIX = f'_resume{START}' if START else ''
def sage16(smooth): return lambda q, k, v, c, i: sage_attn(q.half(), k.half(), v.half(), smooth)     # the model uses bf16, the kernel's accumulator is FP16
# Stage C attention variants: full precision (flash) vs SAGE-B with and without smoothing
METHODS = (('Full precision', lambda q, k, v, c, i: flash_attn(q, k, v)), ('SageAttention', sage16(True)), ('No smoothing', sage16(False)))
LAYERS = []
# Probe hook: error of each method vs FP32 for the first calls (up to 400 rows)
def measure(q, k, v, c, i):
    if len(LAYERS) < 400:
        ref = reference_attn(q, k, v)
        for name, f in METHODS: LAYERS.append(dict(call=len(LAYERS)//3, method=name, shape='x'.join(map(str, q.shape)), K_len=k.shape[2], **k_stats(k), **error_metrics(f(q, k, v, c, i), ref)))
    return flash_attn(q, k, v)
# Only attention calls with head dim 64 are swapped
d64 = lambda q, k: q.shape[-1] == 64
def stage_c(f, *a, **kw):
    """Runs generation_c with attention replaced by f and measures its time."""
    gen = a[1].generator
    with SwapAttention(gen, f, d64) as D, torch.autocast('cuda', dtype=torch.bfloat16):
        torch.cuda.synchronize(); t = time.time(); c = generation_c(*a, **kw); torch.cuda.synchronize()
    assert D.n, 'attention was not swapped'; return c, time.time()-t, D
if __name__ == '__main__':
    from train import WurstCoreB, WurstCore_t2i as WurstCoreC
    dev = torch.device('cuda:0'); prompts = [a['caption'].strip() for a in json.load(open(P['coco'], encoding='utf8'))['annotations'][:COUNT]]
    # Load Stage C and Stage B as in inference/test_t2i.py
    core = WurstCoreC(config_dict=yaml.safe_load(open('configs/training/t2i.yaml', encoding='utf8')), device=dev, training=False); ex = core.setup_extras_pre(); mo = core.setup_models(ex); mo.generator.eval().requires_grad_(False)
    coreb = WurstCoreB(config_dict=yaml.safe_load(open('configs/inference/stage_b_1b.yaml', encoding='utf8')), device=dev, training=False); exb = coreb.setup_extras_pre(); mb = coreb.setup_models(exb, skip_clip=True)
    mb = WurstCoreB.Models(**{**mb.to_dict(), 'tokenizer': mo.tokenizer, 'text_model': mo.text_model}); mb.generator.bfloat16().eval().requires_grad_(False)
    # UltraPixel's extra weights (train_norm) for high-resolution generation
    mo.train_norm.load_state_dict({k[7:]: v for k, v in torch.load('models/ultrapixel_t2i.safetensors', map_location='cpu', weights_only=True).items()}); mo.train_norm.eval()
    # Latent sizes for the target resolution and its low-resolution guide
    cs, bs = calculate_latent_sizes(HEIGHT, WIDTH, batch_size=1); cs_lr, _ = calculate_latent_sizes(*get_target_lr_size(HEIGHT/WIDTH, std_size=32), batch_size=1)
    # Sampling: Stage C 20 steps with cfg 4, Stage B 10 steps
    ex.sampling_configs.update(cfg=4, shift=1, timesteps=20, t_start=1.0, sampler=DDPMSampler(ex.gdf)); exb.sampling_configs.update(cfg=1.1, shift=1, timesteps=10, t_start=1.0)
    from transformers import CLIPModel, CLIPProcessor
    # CLIP ViT-L/14 on CPU; score = cosine of image and text embeddings (paper Table 8)
    CM = 'openai/clip-vit-large-patch14'; clip = CLIPModel.from_pretrained(CM).eval(); cp = CLIPProcessor.from_pretrained(CM); S = []; small = {}
    def clip_score(im, t):
        o = clip(**cp(text=[t], images=im, return_tensors='pt', truncation=True, padding=True)); return F.cosine_similarity(o.image_embeds, o.text_embeds).item()
    with torch.no_grad():
        for n, text in enumerate(prompts):
            if n < START: continue
            b = {'captions': [text]}; cond = lambda c, m, e, u, **kw: c.get_conditions(b, m, e, is_eval=True, is_unconditional=u, **kw)
            # Only one stage's generator on the GPU at a time, to save memory
            mb.generator.cpu(); torch.cuda.empty_cache(); mo.generator.cuda()
            # Conditional and unconditional text conditions (for classifier-free guidance) of both stages
            kc, uc = (cond(core, mo, ex, u, eval_image_embeds=False) for u in (False, True)); kb, ub = (cond(coreb, mb, exb, u) for u in (False, True))
            arg = (b, mo, ex, core, cs, cs_lr, dev); C = {}
            if n == START:
                torch.manual_seed(123); stage_c(measure, *arg, conditions=kc, unconditions=uc); write_csv(f'exp8_layers{SUFFIX}.csv', LAYERS)     # warm-up and per-layer measurement
                top = max(LAYERS, key=lambda r: r['K_max']); print('largest |K|:', round(top['K_max'], 1), '-> after subtracting the mean', round(top['K_smooth_max'], 1))
                for name, _ in METHODS: l = [r['cos'] for r in LAYERS if r['method'] == name]; print(f'  {name:18s} mean cos={sum(l)/len(l)*100:.3f}%  worst={min(l)*100:.3f}%')
            # Stage C once per method with the same seed, so differences come only from attention
            for name, f in METHODS: torch.manual_seed(123+n); C[name] = stage_c(f, *arg, conditions=kc, unconditions=uc)
            mo.generator.cpu(); torch.cuda.empty_cache(); base = None
            # Decode each Stage C result with Stage B (same seed); PSNR vs the full-precision image
            for name, (c, secs, D) in C.items():
                kb['effnet'] = c; ub['effnet'] = torch.zeros_like(c); torch.manual_seed(123+n)
                with torch.autocast('cuda', dtype=torch.bfloat16): x = decode_b(kb, ub, mb, bs, exb, dev, stage_a_tiled=True, stride=128)     # tiles with stride 128 instead of 24: much faster
                x = x.clamp(0, 1); base = x if base is None else base; im = show_images(x)[0]; im.save(os.path.join(RESULTS, f'ultrapixel_{n:02d}_{name.replace(" ", "_")}.jpg'), quality=90); small[n, name] = im.resize((768, round(768*HEIGHT/WIDTH)))
                psnr = float('inf') if x is base else (-10*torch.log10(((x-base)**2).mean())).item()
                S.append(dict(image=n, method=name, stageC_s=secs, psnr_dB=psnr, clip=clip_score(im, text), swapped_calls=D.n, prompt=text)); write_csv(f'exp8{SUFFIX}.csv', S); s = S[-1]
                print(f"{n+1}/{COUNT} {name:18s} Stage C={secs:.1f} s  PSNR={psnr:.1f} dB  CLIP={s['clip']:.4f}", flush=True)
            # Side-by-side image: one column per method, one row per prompt
            g = 768; h = round(768*HEIGHT/WIDTH); k = Image.new('RGB', (g*3, 24+(n+1-START)*h), 'white'); draw = ImageDraw.Draw(k)
            for j, (name, _) in enumerate(METHODS):
                draw.text((g*j+8, 6), name, fill='black')
                for i in range(START, n+1): k.paste(small[i, name], (g*j, 24+(i-START)*h))
            k.save(os.path.join(RESULTS, f'ultrapixel_comparison{SUFFIX}.jpg'), quality=88)
    # Summary: mean Stage C time and CLIP score per method
    for name, _ in METHODS:
        l = [s for s in S if s['method'] == name]; print(f"{name:18s} Stage C mean={sum(s['stageC_s'] for s in l)/len(l):.1f} s  CLIP={sum(s['clip'] for s in l)/len(l):.4f}")
