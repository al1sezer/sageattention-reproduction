# Generates the Colab notebooks: python make_notebooks.py
#   L4_our_env.ipynb        : all experiments still missing on the L4, in our environment (PyTorch 2.11) -> results/l4_our_env
#   L4_paper_env.ipynb      : the important experiments in the paper's environment (Python 3.11, PyTorch 2.4.0+cu121) -> results/l4_paper_env
#   L4_tables_2_3_17.ipynb  : data type choice (Tables 2, 3, 17), our environment -> results/l4_our_env
# When each experiment finishes it writes a marker file to Drive; if the session drops, "Run all" skips the finished ones and continues where it left off.
import json, os
# B: this folder; notebooks are written here, experiment code is read from ../experiments
B = os.path.dirname(os.path.abspath(__file__))
# experiment files copied into a notebook by default
CODE = ('common.py', 'exp1_kernel_error.py', 'exp2_speed.py', 'exp4_vit_imagenet.py', 'exp5_unidiffuser.py', 'exp6_llama2.py', 'exp7_llava.py', 'exp8_ultrapixel.py', 'exp9_data_types.py')

def notebook(name, title, folder, install, py, experiments, code_files=CODE):
    # H: cell list; md() and code() append a markdown or code cell
    H = []
    def md(t): H.append(dict(cell_type='markdown', metadata={}, source=t.strip().splitlines(True)))
    def code(t): H.append(dict(cell_type='code', metadata={}, source=t.strip('\n').splitlines(True), outputs=[], execution_count=None))
    md(title)
    # setup cell: GPU check, Drive mount, environment variables, run() helper that skips finished runs
    code(f'''
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
import os, subprocess, torch
assert torch.cuda.is_available() and 'L4' in torch.cuda.get_device_name(0), 'Select L4: all our Colab results must be on the same GPU'
from google.colab import drive; drive.mount('/content/drive'); RESULTS = '/content/drive/MyDrive/{folder}'
os.makedirs(RESULTS, exist_ok=True); os.makedirs('/content/code', exist_ok=True); os.makedirs('/content/data', exist_ok=True)
os.environ.update(RESULTS=RESULTS, PYTHONPATH='/content/sage_v1:/content/code', COOLDOWN_S='5', PYTHONWARNINGS='ignore', TOKENIZERS_PARALLELISM='false', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
try:
    from google.colab import userdata; os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN'); print('HF_TOKEN found')
except Exception as e: print('No HF_TOKEN, ImageNet will be skipped:', type(e).__name__)
PY = '{py}'
def run(name, cmd, marker=None):
    """Skip a finished experiment; leave a marker on Drive when it finishes."""
    i = f'{{RESULTS}}/.done_{{marker or name}}'
    if os.path.exists(i): print(name, 'already finished earlier, skipped'); return
    r = subprocess.run(['bash', '-c', f'set -o pipefail; cd /content/code && {{cmd}} 2>&1 | tee -a "{{RESULTS}}/{{name}}.log"'])
    if r.returncode == 0: open(i, 'w').close(); print(name, 'finished')
    else: print(name, 'FAILED; log:', f'{{RESULTS}}/{{name}}.log', '- the other experiments continue')
print(RESULTS)
''')
    code(install)  # install cell, differs per environment
    # clone the authors' v1 code at a fixed commit and print the library versions
    code('''
!test -d /content/sage_v1 || git clone -q -b sageattention-1 https://github.com/thu-ml/SageAttention.git /content/sage_v1
!cd /content/sage_v1 && git checkout -q 2bec28a19edaba8cddfba60c0ab87a0f7f9b58f6 && git log --oneline -1
r = subprocess.run([PY, '-c', 'import sys, torch, triton, torchvision, transformers, timm; print("python", sys.version.split()[0], "| torch", torch.__version__, "cuda", torch.version.cuda, "| triton", triton.__version__, "| transformers", transformers.__version__, "| timm", timm.__version__); assert torch.cuda.is_available()'], capture_output=True, text=True)
print(r.stdout, r.stderr[-1500:]); assert r.returncode == 0, 'Installation is broken: Runtime -> Restart session, then Run all.'
open(f'{RESULTS}/gpu_info.txt', 'w').write(subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader'], capture_output=True, text=True).stdout + r.stdout)
''')
    md('## Experiment code\nThese cells only write the files (a copy of the `reproduce/` folder on the computer).')
    # one %%writefile cell per experiment file, so the notebook is self-contained
    for f in code_files:
        code(f'%%writefile /content/code/{f}\n' + open(os.path.join(B, '..', 'experiments', f), encoding='utf8').read())
    # experiment cells, each with an optional markdown heading
    for title_, cell in experiments:
        if title_: md(title_)
        code(cell)
    md('## Download the results')
    # last cell: zip the Drive results folder and download it
    code(f'''
import shutil; shutil.make_archive('/content/{folder}', 'zip', RESULTS); print(sorted(os.listdir(RESULTS)))
try:
    from google.colab import files; files.download('/content/{folder}.zip')
except Exception as e: print(e)
''')
    # save as .ipynb (nbformat 4) with the L4 GPU preselected for Colab
    json.dump(dict(cells=H, metadata=dict(accelerator='GPU', colab=dict(gpuType='L4', provenance=[]), kernelspec=dict(name='python3', display_name='Python 3')), nbformat=4, nbformat_minor=0),
              open(os.path.join(B, name), 'w', encoding='utf8'), ensure_ascii=False, indent=1)
    print(name, len(H), 'cells')

# ---- shared data cells ----
# IN1K: ImageNet validation shards from Hugging Face; sets in1k=True only if all 14 arrived
IN1K = '''
# the 14 shards are downloaded one by one with Python (the hf command downloaded only 1 shard on the first try); if not all arrive, ImageNet is skipped
in1k = False
try:
    from huggingface_hub import hf_hub_download
    for p in range(14): hf_hub_download('ILSVRC/imagenet-1k', f'data/validation-{p:05d}-of-00014.parquet', repo_type='dataset', local_dir='/content/data/in1k', token=os.environ.get('HF_TOKEN'))
    import glob; n = len(glob.glob('/content/data/in1k/data/validation-*.parquet')); in1k = n == 14; print('ImageNet shards:', n, '/ 14')
except Exception as e: print('Could not download ImageNet (needs HF_TOKEN and dataset access), skipping:', type(e).__name__, str(e)[:200])
'''
# SKR: ImageNet-R and ImageNet-Sketch downloads, skipped if already done
SKR = '''
%%bash
cd /content/data
if [ ! -f r.done ]; then wget -q -O r.tar https://people.eecs.berkeley.edu/~hendrycks/imagenet-r.tar && tar -xf r.tar && rm r.tar && touch r.done; fi
if [ ! -f s.done ]; then wget -q -O s.zip https://huggingface.co/datasets/songweig/imagenet_sketch/resolve/main/data/ImageNet-Sketch.zip
  echo "4d3ce6b82a7c48aabf14aeac105eb533e75707f152cc858f55bfc022031a72ed  s.zip" | sha256sum -c && unzip -q -o s.zip && rm s.zip && touch s.done; fi
echo "R: $(find imagenet-r -name '*.jpg' | wc -l) (30000 expected)   Sketch: $(find sketch -iname '*.jpeg' | wc -l) (about 50900 expected)"
'''
# COCO: 2014 caption annotations, the prompts for Unidiffuser and UltraPixel
COCO = '''
%%bash
cd /content/data; [ -f annotations/captions_val2014.json ] || { wget -q -O a.zip http://images.cocodataset.org/annotations/annotations_trainval2014.zip && unzip -q -o a.zip annotations/captions_val2014.json && rm a.zip; }
ls -l annotations
'''

# ================= 1) Our environment =================
# INSTALL_OURS: pinned versions of our environment
INSTALL_OURS = '''
!pip install -q torch==2.11.0 torchvision==0.26.0 triton==3.6.0 transformers==5.27.1 timm==1.0.32 diffusers==0.43.0 accelerate datasets pyarrow einops munch ftfy "huggingface_hub[cli]"
!pip install -q --no-deps pytorch-fid "torchtools @ git+https://github.com/pabloppp/pytorch-tools"
'''
# ULTRA: clone UltraPixel at a fixed commit and download its model weights
ULTRA = '''
%%bash
set -e; cd /content
[ -d UltraPixel ] || git clone -q https://github.com/catcathh/UltraPixel.git; cd UltraPixel; git checkout -q e85d3bc9b0eaedbe1b5aea8a5c2624caab9df1f3
for f in stage_a previewer effnet_encoder stage_b_lite_bf16 stage_c_bf16; do hf download stabilityai/StableWurst $f.safetensors --local-dir models --quiet; done
hf download roubaofeipi/UltraPixel ultrapixel_t2i.safetensors --local-dir models --quiet; ls -lh models
'''
# notebook 1: remaining experiments in our environment
notebook('L4_our_env.ipynb', '''
# SageAttention: L4 + our environment (PyTorch 2.11) — all remaining experiments
Python: Colab's · PyTorch 2.11.0 · Triton 3.6.0 · transformers 5.27.1 (same versions as the environment on the computer).
Experiments that already finished on the L4 in this environment are not repeated here: kernel error, Llama2 Table 8, Sketch, ImageNet-R, CogVideoX, Llava1.6 and the first 3 UltraPixel images.

1. **Runtime → Change runtime type → L4 GPU**.
2. For ImageNet: the **key icon (Secrets)** on the left → add your Hugging Face token named `HF_TOKEN`, with "Notebook access" on. Without it only ImageNet is skipped.
3. **Run all**. About 8 hours in total (mostly Unidiffuser); if the Colab session drops, **Run all** again, finished experiments are skipped.
4. Results accumulate in the `sageattention_yeni` folder on Drive; at the end they are also downloaded as a zip.

| Experiment | Counterpart in the paper | Time |
|---|---|---|
| 2 Speed (causal kernel measurement added) | Figure 6–7, Table 7, 10 | 10 min |
| 4 ViT ImageNet (50,000) | Table 1, 4–5, 8 | 30 min |
| 6 Llama2 perplexity, Table 1 rows | Table 1 | 45 min |
| 5 Unidiffuser, 256 images | Table 1, 8, 18 | 4 hours |
| 8 UltraPixel, remaining 5 images | Table 8 | 1.5 hours |
''', 'sageattention_yeni', INSTALL_OURS, 'python', [  # Drive folder, install cell, python, then (heading, cell) pairs
    ('## Experiment 2: speed (paper Figure 6–7, Table 7, 10)', "run('exp2', f'{PY} exp2_speed.py')"),
    ('## Data: ImageNet validation set (6.4 GB, needs access)', IN1K),
    ('## Experiment 4: ViT, ImageNet 50,000 (paper Tables 1 and 8; Sketch and R already finished)',
     "if in1k: os.makedirs(RESULTS + '/imagenet', exist_ok=True); run('exp4_imagenet', f'RESULTS=\"{RESULTS}/imagenet\" {PY} exp4_vit_imagenet.py in1k=/content/data/in1k/data')"),
    ('## Experiment 6: Llama2 perplexity, the six rows of paper Table 1', "run('exp6_table1', f'{PY} exp6_llama2.py ppl table1')"),
    ('## Data: COCO 2014 captions (Experiments 5 and 8)', COCO),
    ('## Experiment 5: Unidiffuser, Table 8 rows (FP16, FP32, SageAttention, smoothing off)', "run('exp5', f'{PY} exp5_unidiffuser.py 256 25 coco=/content/data/annotations/captions_val2014.json')"),
    ('## Experiment 5b: Unidiffuser, the per-token and per-tensor rows of Table 1', "run('exp5_table1', f'{PY} exp5_unidiffuser.py 256 25 coco=/content/data/annotations/captions_val2014.json table1')"),
    ('## UltraPixel models (20 GB)', ULTRA),
    ('## Experiment 8: UltraPixel, images 4–8 (the first 3 already finished)', "run('exp8_resume', f'cd /content/UltraPixel && {PY} /content/code/exp8_ultrapixel.py 8 start=3 coco=/content/data/annotations/captions_val2014.json')"),
])

# ================= 2) The paper's environment =================
# INSTALL_PAPER: separate Python 3.11 venv with PyTorch 2.4; PY points to its python
INSTALL_PAPER = '''
%%bash
# Paper Appendix A.1: Python 3.11, torch 2.4.0+cu121, triton-nightly 20240816. The nightly can no longer be downloaded: torch 2.4.0's own Triton (3.0.0) is installed.
# The other libraries are not stated in the paper. timm is the same as ours; transformers 4.46.3 from the paper's time, because 5.x requires PyTorch >= 2.6.
# torch and torchvision are pinned on the second line too: otherwise transformers/timm upgrade PyTorch on their own.
set -e
pip install -q uv "huggingface_hub[cli]"
uv venv -q -p 3.11 --python-preference managed /content/py311
uv pip install -q -p /content/py311 torch==2.4.0 torchvision==0.19.0 "numpy<2" --index-url https://download.pytorch.org/whl/cu121 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
uv pip install -q -p /content/py311 torch==2.4.0 torchvision==0.19.0 "numpy<2" transformers==4.46.3 timm==1.0.32 setuptools accelerate datasets==3.0.1 pyarrow==17.0.0 pillow --index-url https://download.pytorch.org/whl/cu121 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
/content/py311/bin/python -c "import torch, torchvision, transformers; assert torch.__version__.startswith('2.4.0') and torchvision.__version__.startswith('0.19.0') and transformers.__version__ == '4.46.3', (torch.__version__, torchvision.__version__, transformers.__version__)"
'''
# notebook 2: the key experiments in the paper's software environment
notebook('L4_paper_env.ipynb', '''
# SageAttention: L4 + the paper's environment (Appendix A.1)
Python 3.11 · PyTorch 2.4.0+cu121 · Triton 3.0.0 (the closest version to the paper's nightly) · transformers 4.46.3 (5.x does not work with this PyTorch). GPU and experiment code are the same as in the our-environment notebook; only the environment changes.

1. **Runtime → Change runtime type → L4 GPU**.
2. For ImageNet: **Secrets** → `HF_TOKEN` (without it only ImageNet is skipped).
3. **Run all**. About 2.5 hours; if interrupted, **Run all** again.
4. Results go to the `sageattention_makale_ortami` folder on Drive; downloaded as a zip at the end.

| Experiment | Counterpart in the paper |
|---|---|
| 1 Kernel error | Table 9, 18 |
| 2 Speed | Figure 6–7, Table 7, 10 |
| 4 ViT ImageNet, Sketch, ImageNet-R | Table 1, 4–5, 8 |
| 6 Llama2 perplexity (FP16, SageAttention, the six rows of Table 1) | Table 1, 8, 13 |
''', 'sageattention_makale_ortami', INSTALL_PAPER, '/content/py311/bin/python', [
    ('## Experiment 1: kernel error', "run('exp1', f'{PY} exp1_kernel_error.py')"),
    ('## Experiment 2: speed', "run('exp2', f'{PY} exp2_speed.py')"),
    ('## Data: ImageNet, Sketch, ImageNet-R', IN1K),
    ('', SKR),
    ('## Experiment 4: ViT, three datasets (paper Tables 1 and 8)',
     "run('exp4', f'{PY} exp4_vit_imagenet.py ' + ('in1k=/content/data/in1k/data ' if in1k else '') + 'sketch=/content/data/sketch r=/content/data/imagenet-r')"),
    ('## Experiment 6: Llama2 perplexity (FP16, SageAttention and the six rows of Table 1)', "run('exp6_table1', f'{PY} exp6_llama2.py ppl table1')"),
# only the files these experiments need
], code_files=('common.py', 'exp1_kernel_error.py', 'exp2_speed.py', 'exp4_vit_imagenet.py', 'exp6_llama2.py'))

# ================= 3) Short notebook: data type choice (Tables 2, 3, 17) =================
# notebook 3: Q·K and P·V data type comparison (exp9)
notebook('L4_tables_2_3_17.ipynb', '''
# SageAttention: data type choice (paper Tables 2, 3 and 17), L4 + our environment
Question: why INT8 (not FP8) for Q, K? Why FP16 for P, V? With the real Q, K, V from all layers of Llama2-7B and Unidiffuser.

1. **Runtime → Change runtime type → L4 GPU**.
2. **Run all**. About 20–30 minutes (mostly the Llama2 download, 13 GB).
3. Results are added to the `sageattention_yeni` folder on Drive; downloaded as a zip at the end.
''', 'sageattention_yeni', INSTALL_OURS, 'python', [
    ('## Experiment 9: Llama2-7B, all layers', "run('exp9_llama', f'{PY} exp9_data_types.py llama')"),
    ('## Experiment 9: Unidiffuser, all layers', "run('exp9_unidiffuser', f'{PY} exp9_data_types.py unidiffuser')"),
], code_files=('common.py', 'exp9_data_types.py'))

# ================= 4) Short notebook: paper Table 7 with the paper's baseline in every row, both environments =================
# notebook 4: Table 7 in both environments in one session
notebook('L4_table7.ipynb', '''
# SageAttention: paper Table 7 with the paper's own baselines (L4, both environments)
Table 7 compares with each model's original attention: FlashAttention2 for CogVideoX, Llama2 and UltraPixel, xformers for Unidiffuser, Torch for TIMM.
As in the authors' `bench/bench_baseline.py`, these are PyTorch SDPA backends (flash / memory-efficient / math).

1. **Runtime → Change runtime type → L4 GPU**.
2. **Run all**. About 10 minutes (mostly installation).
3. Results go to the `sageattention_table7` folder on Drive (`l4_paper_env/` and `l4_our_env/`); downloaded as a zip at the end.
''', 'sageattention_table7', INSTALL_PAPER + 'pip install -q torch==2.11.0 torchvision==0.26.0 triton==3.6.0\n', '/content/py311/bin/python', [  # paper venv + PyTorch 2.11 in Colab's own python
    ("## Paper's environment (PyTorch 2.4)", "run('exp2_table7_paper_env', f'RESULTS=\"{RESULTS}/l4_paper_env\" {PY} exp2_table7.py')"),
    ('## Our environment (PyTorch 2.11)', "run('exp2_table7_our_env', f'RESULTS=\"{RESULTS}/l4_our_env\" python exp2_table7.py')"),
], code_files=('common.py', 'exp2_table7.py'))
