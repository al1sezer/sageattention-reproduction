# Sanity check: PyTorch simulation of the SageAttention quantization error (synthetic data, not the real kernel).
# Part 1: similar to Table 9/18. Part 2: when does K smoothing help?
import torch,time
import torch.nn.functional as F
torch.manual_seed(0)
def qz(x,mode,b):
    # x: H,N,D ; returns fake-quantized INT8
    N=x.shape[1]
    # INT8 scale = max|x| / 127 per token, per tensor, per channel, or per block of b tokens
    if mode=='token': s=x.abs().amax(2,keepdim=True)/127
    elif mode=='tensor': s=x.abs().amax((1,2),keepdim=True)/127
    elif mode=='channel': s=x.abs().amax(1,keepdim=True)/127
    else:
        # per-block: max over each block of b tokens, then repeat the scale for every token
        m=x.abs().amax(2); p=(-N)%b
        m=F.pad(m,(0,p)).view(x.shape[0],-1,b).amax(2)
        s=(m/127).repeat_interleave(b,1)[:,:N,None]
    return (x/s).round().clamp(-127,127)*s  # round to the INT8 grid, then dequantize
# attn: exact attention, or simulated SageAttention when g (granularity) is given
def attn(q,k,v,g=None,smooth=False,pv8=False):
    d=q.shape[-1]; q=q/d**.5
    if smooth: k=k-k.mean(1,keepdim=True)  # smoothing K: subtract the mean over tokens
    if g: q,k=qz(q,g,128),qz(k,g,64)  # Q blocks of 128 tokens, K blocks of 64
    s=q@k.transpose(1,2)
    if not pv8: return s.softmax(-1)@v
    # pv8: online softmax over K blocks of 64; P rounded to 1/127, V per-channel INT8
    v=qz(v,'channel',0); o=0;l=0;m=torch.full(s.shape[:2]+(1,),-float('inf'),device=s.device)
    for j in range(0,k.shape[1],64):
        sj=s[...,j:j+64]; mj=torch.maximum(m,sj.amax(-1,keepdim=True)); a=(m-mj).exp(); p=(sj-mj).exp()
        l=l*a+p.sum(-1,keepdim=True); o=o*a+((p*127).round()/127)@v[:,j:j+64]; m=mj
    return o/l
def met(a,b):
    a,b=a.double().flatten(),b.double().flatten()
    return f"cos={F.cosine_similarity(a,b,0).item()*100:7.3f}%  L1={((a-b).abs().sum()/b.abs().sum()).item():.4f}  RMSE={((a-b)**2).mean().sqrt().item():.2e}"
# Part 1: normal data and K with a bias on 4 channels; all granularities, smoothing off/on
H,N,D=8,4096,64
for name,bias in (('normal',0.),('K channel bias',8.)):
    q,k,v=(torch.randn(H,N,D,device='cuda') for _ in range(3))
    b=torch.zeros(D,device='cuda'); b[:4]=bias; k=k+b
    ref=attn(q,k,v); print('##',name)
    for g in('token','block','tensor'):
        for sm in(False,True): print(f'{g:7s} smooth={sm!s:5s}',met(attn(q,k,v,g,sm),ref))
    # v-token / v-block: also 8-bit P·V (SAGEAttn-vT / vB)
    for g in('token','block'): print(f'v-{g:5s} smooth=True ',met(attn(q,k,v,g,True,True),ref))
print('mem GB',torch.cuda.max_memory_allocated()/2**30)

print('\n## Smoothing sweep (per-block)')
# Part 2: per-block error without and with smoothing for different K biases
def run(label,f):
    torch.manual_seed(0); q,k,v=(torch.randn(H,N,D,device='cuda') for _ in range(3)); k=f(k)
    ref=attn(q,k,v); print(f'{label:34s} no-smooth {met(attn(q,k,v,"block"),ref)} | smooth {met(attn(q,k,v,"block",True),ref)}')
def bias(b):
    def f(k): k=k.clone(); k[...,:4]+=b; return k
    return f
for b in(0,4,16,64,256): run(f'shared bias={b}',bias(b))
# bias only on a random fraction of the tokens instead of all tokens
def tok(frac,b):
    def f(k):
        k=k.clone(); m=torch.rand(N,device='cuda')<frac; k[:,m,:4]+=b; return k
    return f
for fr in(.001,.01,.5): run(f'bias=64 only in {fr:.1%} of tokens',tok(fr,64))
