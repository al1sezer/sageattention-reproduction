# Experiment 5: text-to-image with Unidiffuser (the model in paper Tables 1 and 18). Question: is there a K shift in a real model, and does smoothing help?
# Usage: exp5_unidiffuser.py [image count] [steps] [coco=captions_val2014.json] [table1]
# If coco is given, the first 256 captions of COCO 2014val are used as in the paper (A.3) and FID is computed.      --dummy: quick code test without weights
import io, json, math, time, urllib.request
from diffusers import UniDiffuserPipeline
from PIL import Image, ImageDraw
from common import *
DUMMY = '--dummy' in sys.argv; A = [int(a) for a in sys.argv[1:] if a.isdigit()]; COCO = next((a[5:] for a in sys.argv if a.startswith('coco=')), None); COUNT = A[0] if A else 256 if COCO else 32; STEPS = A[1] if len(A) > 1 else 25
PROMPTS = ['Beautiful view of the Himalayas', 'An elephant under the sea', 'English Country Garden Design', 'An old red electric rail train in Durango, Colorado',  # paper Figure 13
 'A cat sleeping on a wooden chair', 'A plate of pasta with tomato sauce', 'A man riding a bicycle on a city street', 'Two dogs playing on the beach',
 'A red bus parked near a brick building', 'A bowl of fresh fruit on a kitchen table', 'A woman holding a yellow umbrella in the rain', 'A snowy mountain with pine trees',
 'A sailboat on a calm lake at sunset', 'A desk with a laptop and a cup of coffee', 'A giraffe standing in a grassy field', 'A bathroom with a white sink and mirror',
 'A slice of chocolate cake on a plate', 'A surfer riding a large wave', 'A stop sign on a street corner', 'A vase of sunflowers by the window',
 'A brown horse running in a field', 'A clock tower in an old town', 'An airplane flying over the ocean', 'A child playing with a kite in a park',
 'A wooden bridge in an autumn forest', 'A pizza with mushrooms and cheese', 'A black motorcycle on the road', 'A flock of birds over a river',
 'A small living room with a blue sofa', 'A polar bear on the ice', 'A market stall full of vegetables', 'A lighthouse on a rocky coast']
if COCO:
    d = json.load(open(COCO, encoding='utf8')); pairs = d['annotations'][:COUNT]; PROMPTS = [a['caption'].strip() for a in pairs]; IMG_URL = {r['id']: r['coco_url'] for r in d['images']}
COUNT = min(COUNT, len(PROMPTS))
if DUMMY:
    from transformers import CLIPTextModel, CLIPVisionModelWithProjection, CLIPImageProcessor, CLIPTokenizer, GPT2Tokenizer, AutoConfig
    from diffusers import UniDiffuserModel, UniDiffuserTextDecoder, AutoencoderKL, DPMSolverMultistepScheduler
    M = 'thu-ml/unidiffuser-v1'; c = lambda a, x: AutoConfig.from_pretrained(M, subfolder=x)
    pipe = UniDiffuserPipeline(vae=AutoencoderKL.from_config(AutoencoderKL.load_config(M, subfolder='vae')), text_encoder=CLIPTextModel(c(0, 'text_encoder')),
        image_encoder=CLIPVisionModelWithProjection(c(0, 'image_encoder').vision_config if hasattr(c(0, 'image_encoder'), 'vision_config') else c(0, 'image_encoder')),
        clip_image_processor=CLIPImageProcessor.from_pretrained(M, subfolder='clip_image_processor'), clip_tokenizer=CLIPTokenizer.from_pretrained(M, subfolder='clip_tokenizer'),
        text_decoder=UniDiffuserTextDecoder.from_config(UniDiffuserTextDecoder.load_config(M, subfolder='text_decoder')), text_tokenizer=GPT2Tokenizer.from_pretrained(M, subfolder='text_tokenizer'),
        unet=UniDiffuserModel.from_config(UniDiffuserModel.load_config(M, subfolder='unet')), scheduler=DPMSolverMultistepScheduler.from_pretrained(M, subfolder='scheduler')).to(torch.float16)
else:
    import diffusers.pipelines, diffusers.pipelines.deprecated.unidiffuser as ud
    diffusers.pipelines.unidiffuser = ud     # newer diffusers moved the model under deprecated/, but model_index.json looks for the old location
    pipe = UniDiffuserPipeline.from_pretrained('thu-ml/unidiffuser-v1', torch_dtype=torch.float16)
pipe.to('cuda'); pipe.set_progress_bar_config(disable=True); pipe.set_text_to_image_mode()
main_net = lambda q, k: q.shape[-1] == 64 and q.shape[-2] == k.shape[-2] and q.shape[-2] > 1000     # only the network that generates the image (1105 tokens)
def generate(f, prompts, seed):
    with SwapAttention(pipe.unet, f, main_net) as D:
        g = [torch.Generator('cuda').manual_seed(seed+i) for i in range(len(prompts))]
        c = pipe(prompt=prompts, num_inference_steps=STEPS, guidance_scale=8., generator=g, output_type='np').images
    assert D.n >= STEPS*10, f'attention was not swapped: {D.n} calls'
    return torch.from_numpy(c)

METHODS = {'Full FP32': reference_attn, 'Full FP16': flash_attn, 'SAGE-B kernel, smoothing': sage_attn, 'SAGE-B kernel, no smoothing': lambda q, k, v: sage_attn(q, k, v, False),
          'SAGE-T sim, smoothing': lambda q, k, v: simulate_sage(q, k, v, 'token'), 'SAGE-T sim, no smoothing': lambda q, k, v: simulate_sage(q, k, v, 'token', False)}
GENERATE = ('Full FP16', 'Full FP32', 'SAGE-B kernel, smoothing', 'SAGE-B kernel, no smoothing')
TABLE1 = 'table1' in sys.argv; SUFFIX = '_table1' if TABLE1 else ''   # paper Table 1: per-token and per-tensor rows (regenerated for the FP16 PSNR reference)
if TABLE1:
    T1 = {k: f for k, f in table1_methods().items() if not k.startswith('Per-block')}
    METHODS |= {k: (lambda f: lambda q, k, v: f(q, k, v))(f) for k, f in T1.items()}; GENERATE = ('Full FP16',) + tuple(T1)
LAYERS = []; counter = {'forward_pass': -1}
def measure(q, k, v, c, i):
    if i == 0: counter['forward_pass'] += 1
    if counter['forward_pass'] % max(1, STEPS//5) == 0:
        ref = reference_attn(q, k, v)
        for name, f in METHODS.items():
            if name != 'Full FP32': LAYERS.append(dict(step=counter['forward_pass'], layer=i+1, method=name, shape='x'.join(map(str, q.shape)), **k_stats(k), **error_metrics(f(q, k, v), ref)))
    return flash_attn(q, k, v)
with torch.inference_mode():
    generate(measure, PROMPTS[:1], 0); write_csv(f'exp5_layers{SUFFIX}.csv', LAYERS)
    top = max(LAYERS, key=lambda r: r['K_max']); print('Q shape', top['shape'], '| largest |K|:', round(top['K_max'], 1), '-> after subtracting the mean', round(top['K_smooth_max'], 1), f"(layer {top['layer']})")
    for name in METHODS:
        l = [r for r in LAYERS if r['method'] == name]
        if l: print(f"  {name:32s} mean cos={sum(r['cos'] for r in l)/len(l)*100:.3f}%  worst={min(r['cos'] for r in l)*100:.3f}%  mean L1={sum(r['L1'] for r in l)/len(l):.4f}", flush=True)
    G = {}
    for name in GENERATE:
        t = time.time(); f = METHODS[name]
        G[name] = torch.cat([generate(lambda q, k, v, c, i: f(q, k, v), PROMPTS[a:min(a+4, COUNT)], 100*a) for a in range(0, COUNT, 4)])
        print(f'{name}: {len(G[name])} images, {time.time()-t:.0f} s', flush=True)
    score = {}
    if not DUMMY:
        try:
            from transformers import CLIPModel, CLIPProcessor
            C = 'openai/clip-vit-large-patch14'; m = CLIPModel.from_pretrained(C, torch_dtype=torch.float16).cuda(); pr = CLIPProcessor.from_pretrained(C)
            for name, g in G.items():
                p = []
                for j in range(0, len(g), 32):
                    b = pr(text=PROMPTS[j:j+32], images=[Image.fromarray((x.numpy()*255).round().astype('uint8')) for x in g[j:j+32]], return_tensors='pt', padding=True, truncation=True).to('cuda')
                    b['pixel_values'] = b['pixel_values'].half(); p.append(m(**b).logits_per_image.diag().float().cpu())
                score[name] = torch.cat(p).mean().item()/100
        except Exception as e: print('Could not compute CLIP score, images are saved anyway:', repr(e))
    fid = {}
    if COCO and not DUMMY:
        try:
            from pytorch_fid.inception import InceptionV3
            net = InceptionV3([3]).cuda().eval()
            def features(X): return torch.cat([net(X[j:j+32].permute(0, 3, 1, 2).cuda().float())[0].flatten(1) for j in range(0, len(X), 32)]).double()
            def distance(a, b):
                """Frechet distance. tr sqrt(Sa Sb) = sum of the singular values of the product of the mean-subtracted features."""
                ma, mb = a.mean(0), b.mean(0); a, b = (a-ma)/(len(a)-1)**.5, (b-mb)/(len(b)-1)**.5
                return (((ma-mb)**2).sum() + (a**2).sum() + (b**2).sum() - 2*torch.linalg.svdvals(a @ b.T).sum()).item()
            def download(u):
                r = Image.open(io.BytesIO(urllib.request.urlopen(u, timeout=60).read())).convert('RGB'); e = min(r.size); x, y = (r.width-e)//2, (r.height-e)//2
                return torch.from_numpy(__import__('numpy').array(r.crop((x, y, x+e, y+e)).resize((512, 512), Image.BICUBIC))).float()/255
            url = {a['image_id']: IMG_URL[a['image_id']].replace('http://images.cocodataset.org', 'https://s3.amazonaws.com/images.cocodataset.org') for a in pairs}
            real = {k: download(u) for k, u in url.items()}; print(f'COCO: {len(pairs)} captions, {len(real)} distinct images')
            o = features(torch.stack([real[a['image_id']] for a in pairs])); fid = {name: distance(features(g), o) for name, g in G.items()}
        except Exception as e: print('Could not compute FID, other results are saved anyway:', repr(e))
ref = G['Full FP16']; S = []
for name, g in G.items():
    mse = ((g.double()-ref.double())**2).mean((1, 2, 3)); psnr = float('inf') if name == 'Full FP16' else (-10*torch.log10(mse.clamp_min(1e-12))).mean().item()
    S.append(dict(method=name, images=len(g), psnr_dB=psnr, clip=score.get(name, ''), fid=fid.get(name, '')))
    print(f"{name:32s} similarity to full precision (PSNR)={psnr:.1f} dB  CLIP={score.get(name, float('nan')):.4f}  FID={fid.get(name, float('nan')):.2f}")
write_csv(f'exp5{SUFFIX}.csv', S)
if TABLE1: sys.exit()
B = 256; n = min(8, COUNT); labels = ('Full precision (FP16)', 'Full precision (FP32)', 'SageAttention', 'No smoothing')   # first n prompts side by side
grid = Image.new('RGB', (B*n, (B+22)*len(G)), 'white'); draw = ImageDraw.Draw(grid)
for s, (a, g) in enumerate(zip(labels, G.values())):
    draw.text((6, (B+22)*s+5), a, fill='black')
    for j in range(n): grid.paste(Image.fromarray((g[j].numpy()*255).round().astype('uint8')).resize((B, B)), (B*j, (B+22)*s+22))
grid.save(os.path.join(RESULTS, 'unidiffuser_comparison.png'))
