"""Layer-streamed CPU forward of Muse-Glimmer-1.5 UD-Q4_K_XL (exact dequantized weights, f32) with fake-quantized prefill GEMM operands:
the KL each candidate GEMM number format costs. usage: fwd.py OUT.json variant..."""
import re, sys, os, json, time, numpy as np, torch, mmap
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tensors import T   # name -> (offset, ne, type)
torch.set_num_threads(int(os.environ.get("NT","16"))); torch.set_grad_enabled(False)
G=np.memmap(os.environ["GGUF"],dtype=np.uint8,mode="r")
def f32(n):
    o,ne,t=T[n]; return torch.from_numpy(np.frombuffer(G[o:o+4*int(np.prod(ne))].tobytes(),np.float32).copy())
def q4k(n, rows=None):
    """[N, K] parts: d, dmin [N,SB,1,1]; ls, lm [N,SB,8,1]; q [N,SB,8,32]"""
    o,ne,t=T[n]; K,N=ne; sb=K//256
    a=torch.from_numpy(np.array(G[o:o+N*sb*144])).view(N,sb,144)
    if rows is not None: a=a[rows]
    N=a.shape[0]
    h=a[...,:4].contiguous().view(N,sb,2,2).numpy().view(np.float16)[...,0].astype(np.float32); h=torch.from_numpy(h)
    s=a[...,4:16].to(torch.uint8)
    b=s.view(N,sb,3,4)
    ls=torch.cat([b[:,:,0]&63, (b[:,:,2]&15)|((b[:,:,0]>>2)&48)],-1)
    lm=torch.cat([b[:,:,1]&63, (b[:,:,2]>>4)|((b[:,:,1]>>2)&48)],-1)
    c=a[...,16:].view(N,sb,4,32)
    q=torch.stack([c&15,c>>4],3).view(N,sb,8,32)
    return h[...,0].view(N,sb,1,1),h[...,1].view(N,sb,1,1),ls.float().unsqueeze(-1),lm.float().unsqueeze(-1),q.float()
def deq(p): d,m,ls,lm,q=p; return ((d*ls)*q-(m*lm)).flatten(1)
def fp8(x):  # e4m3 rounding, |x|<=448
    a=x.abs().clamp(max=448.); e=torch.floor(torch.log2(a.clamp(min=2.**-20))).clamp(min=-6); s=torch.exp2(e-3)
    return torch.sign(x)*torch.minimum(torch.round(a/s)*s,torch.tensor(448.))
def ablk(x,b,lv=127.):   # int8 per row and b-block
    y=x.reshape(*x.shape[:-1],-1,b); s=(y.abs().amax(-1,keepdim=True)/lv).clamp(min=1e-30); return (torch.round(y/s)*s).view_as(x)
def afp8(x):
    s=torch.exp2(7-torch.floor(torch.log2(x.abs().amax(-1,keepdim=True).clamp(min=1e-30)))); return fp8(x*s)/s
def af16(x):
    s=x.abs().amax(-1,keepdim=True).clamp(min=1e-30); return (x/s).half().float()*s
def wblk(w,b):
    y=w.reshape(w.shape[0],-1,b); s=(y.abs().amax(-1,keepdim=True)/127).clamp(min=1e-30); return (torch.round(y/s)*s).view_as(w)
def wfp8(w):
    s=torch.exp2(7-torch.floor(torch.log2(w.abs().amax(-1,keepdim=True).clamp(min=1e-30)))); return fp8(w*s)/s
I=lambda x:x
A={"x":I,"a32":lambda x:ablk(x,32),"a64":lambda x:ablk(x,64),"a128":lambda x:ablk(x,128),"a256":lambda x:ablk(x,256),"afp8":afp8,"arow":lambda x:ablk(x,x.shape[-1]),"af16":af16}
W={"x":I,"w256":lambda w:wblk(w,256),"w128":lambda w:wblk(w,128),"wfp8":wfp8,"wcol":lambda w:wblk(w,w.shape[-1])}
HD=int(T["blk.0.attn_k.weight"][1][1])//2
def norm(x,w,eps=1e-5): return x*torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+eps)*w
def rope(x,pos):  # x [B,H,S,D], norm pairs (2i,2i+1)
    D=x.shape[-1]; f=500000.0**(-torch.arange(0,D,2).float()/D); an=pos[:,None].float()*f; c,s=an.cos(),an.sin()
    a,b=x[...,0::2],x[...,1::2]; return torch.stack([a*c-b*s,a*s+b*c],-1).flatten(-2)
i_=[0]; CAL={}
def dynq(x,a):
    """a<b>d<S>: per 256-row tile and b-block, S extra int8 slots given greedily to the columns of largest amplitude; a<b>e<S>: one extra slot each for the S largest"""
    b,mode,Sx=re.fullmatch(r"a(\d+)([de])(\d+)",a).groups(); b=int(b); Sx=int(Sx); K=x.shape[-1]; o=[]
    for t in x.reshape(-1,K).split(256):
        c=t.abs().amax(0).view(-1,b); mm=torch.ones_like(c)
        if mode=="e": mm.scatter_(1,c.topk(Sx,-1).indices,2.)
        else:
            ar=torch.arange(c.shape[0])
            for _ in range(Sx):
                j=(c/mm).argmax(-1); mm[ar,j]+=1
        m=mm.view(-1); s=((t/m).abs().reshape(t.shape[0],-1,b).amax(-1,keepdim=True)/127).clamp(min=1e-30)
        o.append((torch.round(t.reshape(t.shape[0],-1,b)/s)*s).view_as(t))
    return torch.cat(o).view_as(x)
def topq(x,a):
    """a<b>t<S>: per 256-row tile and b-block, the S columns with the largest |x| over every 8th row stay f16 (row-scaled), the rest are int8 per (row, b)"""
    b,Sx=map(int,a[1:].split("t")); K=x.shape[-1]; o=[]
    for t in x.reshape(-1,K).split(256):
        c=t[::8].abs().amax(0).view(-1,b); mk=torch.zeros_like(c).scatter_(1,c.topk(Sx,-1).indices,1.).view(-1).bool()
        z=t.clone(); z[:,mk]=0; q=ablk(z,b); q[:,mk]=af16(t)[:,mk]; o.append(q)
    return torch.cat(o).view_as(x)
def slotq(x,a,key):
    if "t" in a[1:]: return topq(x,a)
    if re.fullmatch(r"a\d+[de]\d+",a): return dynq(x,a)
    b,Sx=map(int,a[1:].split("s")); inp={"g":"q","k":"q","v":"q","up":"gate"}.get(key[1],key[1])
    K=x.shape[-1]; k2=(key[0],inp,a)
    if k2 not in CAL:   # static slot table from the calibration texts (the first CALN rows of the batch, not scored)
        c=x[:CALN].reshape(-1,K).abs(); c=c.kthvalue(int(.99*c.shape[0]),0).values.view(-1,b); mm=torch.ones_like(c)
        for _ in range(Sx):
            j=(c/mm).argmax(-1); mm[torch.arange(c.shape[0]),j]+=1
        CAL[k2]=mm.view(-1)
    m=CAL[k2]; y=(x/m).reshape(*x.shape[:-1],-1,b); s=(y.abs().amax(-1,keepdim=True)/127).clamp(min=1e-30)
    return (torch.round(x.reshape(*x.shape[:-1],-1,b)/s)*s).view_as(x)
CALN=0
def main():
    out=sys.argv[1]; vs=sys.argv[2:]; tok=torch.from_numpy(np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),"tokens.npy"))); 
    if os.environ.get("CH"): tok=tok[:int(os.environ["CH"])]
    B,S=tok.shape; allv=["ref"]+vs
    e=deq(q4k("token_embd.weight",tok.flatten())).view(B,S,-1); e=e*torch.rsqrt(e.pow(2).mean(-1,keepdim=True)+1e-5)
    h={v:e.clone() for v in allv}; pos=torch.arange(S); mask=torch.full((S,S),float("-inf")).triu(1); t0=time.time(); snr={}
    L=int(os.environ.get("LAYERS","52"))
    def mm(v,x,wd,cache,nm):
        if v=="ref": a,w="x","x"
        elif ":" in v:
            d=dict(p.split(":") for p in v.split(",")); a,w=(d.get(nm) or d.get("*") or "x+x").split("+")
        else: a,w=v.split("+") if "+" in v else (v,"x")
        if w not in cache: cache[w]=W[w](wd)
        xa=slotq(x,a,(i_[0],nm)) if re.search('[sdet]',a[1:]) else A[a](x)
        if v!="ref" and nm not in ("k","v","g","up"):
            k=(a,nm); er=(xa-x).pow(2).sum()/x.pow(2).sum(); snr.setdefault(k,[]).append(float(er))
        return xa@cache[w].T
    for i in range(L):
        i_[0]=i
        p=f"blk.{i}."; ws={n:deq(q4k(p+n+".weight")) for n in ("attn_q","attn_k","attn_v","attn_gate","attn_output","ffn_gate","ffn_up","ffn_down")}
        ca={n:{} for n in ws}; no={n:f32(p+n+".weight") for n in ("attn_norm","ffn_norm","post_attention_norm","post_ffw_norm","attn_q_norm","attn_k_norm")}
        if i==0: print({n:(float(v.mean()),float(v.std())) for n,v in no.items()},flush=True)
        for v in allv:
            x=h[v]; y=norm(x,no["attn_norm"])
            q=mm(v,y,ws["attn_q"],ca["attn_q"],"q").view(B,S,32,HD).transpose(1,2); k=mm(v,y,ws["attn_k"],ca["attn_k"],"k").view(B,S,2,HD).transpose(1,2)
            vv=mm(v,y,ws["attn_v"],ca["attn_v"],"v").view(B,S,2,HD).transpose(1,2); g=mm(v,y,ws["attn_gate"],ca["attn_gate"],"g")
            q=norm(q,no["attn_q_norm"]); k=norm(k,no["attn_k_norm"])
            if i%4!=3: q,k=rope(q,pos),rope(k,pos)
            k=k.repeat_interleave(16,1); vv=vv.repeat_interleave(16,1)
            at=torch.softmax((q@k.transpose(2,3))*HD**-0.5+mask,-1)@vv
            o=at.transpose(1,2).reshape(B,S,-1)*torch.sigmoid(g)
            x=x+norm(mm(v,o,ws["attn_output"],ca["attn_output"],"o"),no["post_attention_norm"])
            y=norm(x,no["ffn_norm"]); f=mm(v,y,ws["ffn_gate"],ca["ffn_gate"],"gate"); f=torch.nn.functional.silu(f)*mm(v,y,ws["ffn_up"],ca["ffn_up"],"up")
            h[v]=x+norm(mm(v,f,ws["ffn_down"],ca["ffn_down"],"down"),no["post_ffw_norm"])
        if i%4==0: print(i,round(time.time()-t0),{v:float(10*torch.log10((h[v]-h['ref']).pow(2).sum()/h['ref'].pow(2).sum()+1e-20)) for v in vs},flush=True)
    hw=deq(q4k("output.weight")); on=f32("output_norm.weight"); res={}; st=S//4
    def lp(v): z=(norm(h[v][CALN:,st:-1].flatten(0,1),on)@hw.T)*0.1961161345243454; z=20*torch.tanh(z/20); return torch.log_softmax(z.double(),-1)
    r=lp("ref"); tg=tok[CALN:,st+1:].flatten(); print("ref ppl",float(torch.exp(-r.gather(1,tg[:,None]).mean())),flush=True); top=r.argmax(-1)
    for v in vs:
        l=lp(v); kl=(r.exp()*(r-l)).sum(-1); ks=kl.sort().values
        res[v]=dict(kl_mean=float(kl.mean()),kl_med=float(ks[len(ks)//2]),kl_p99=float(ks[int(.99*len(ks))]),top1=float((l.argmax(-1)!=top).double().mean()),n=len(ks),ppl=float(torch.exp(-l.gather(1,tg[:,None]).mean())))
        print(v,res[v],flush=True)
    print({k:round(float(-10*np.log10(np.mean(x))),1) for k,x in snr.items()})
    json.dump(res,open(out,"w"),indent=1)
main()
