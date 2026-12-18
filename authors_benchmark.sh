# Runs the authors' own speed benchmark (main branch, commit eed55af, bench/) without touching their scripts. In WSL: bash authors_benchmark.sh
# Two preparations: only benchmark.py is taken from flash_attn; main's __init__ is emptied in the copy because it requires the compiled CUDA kernel.
set -eo pipefail
# B: this repo, D: work folder, P: venv python, O: log file
B=$(cd "$(dirname "$0")" && pwd); D=~/sage/authors; P=~/sage/.venv/bin/python; O=$B/results/rtx5060/authors_benchmark.log
mkdir -p $D/main $D/extra/flash_attn/utils
# copy bench/ and sageattention/ from the authors' repo at commit eed55af
git -c safe.directory='*' -C "$B/../refs/SageAttention" archive eed55af bench sageattention | tar x -C $D/main
: > $D/main/sageattention/__init__.py; touch $D/extra/flash_attn/__init__.py $D/extra/flash_attn/utils/__init__.py
# the benchmark scripts import flash_attn.utils.benchmark; take only that file
curl -fsSL https://raw.githubusercontent.com/Dao-AILab/flash-attention/v2.7.2/flash_attn/utils/benchmark.py -o $D/extra/flash_attn/utils/benchmark.py
test -d $D/extra/einops || $P -m pip install -q --target $D/extra --no-deps einops
export PYTHONPATH=$D/main:$D/extra; cd $D/main/bench; : > "$O"
# head dim 128 and 64: FlashAttention2 baseline, then the INT8 Q·K / FP16 P·V Triton kernel
for d in 128 64; do for s in "bench_baseline.py --method fa2" "bench_qk_int8_pv_fp16_triton.py"; do
  # 45 s pause before each run so the laptop GPU cools down
  sleep 45; echo "### python $s --head_dim $d" | tee -a "$O"; $P $s --head_dim $d 2>&1 | tee -a "$O"
done; done
