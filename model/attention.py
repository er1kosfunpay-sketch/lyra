import torch
from torch import nn
import torch.nn.functional as F

def _rotate_half(x):
    a, b = x.chunk(2, dim=-1); return torch.cat((-b, a), dim=-1)

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__(); assert cfg.d_model % cfg.n_heads == 0
        self.n_heads, self.head_dim = cfg.n_heads, cfg.d_model // cfg.n_heads
        assert self.head_dim % 2 == 0, "RoPE requires even head dimension"
        self.qkv = nn.Linear(cfg.d_model, 3*cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False); self.dropout = cfg.dropout
        inv = 1.0 / (10000 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        self.register_buffer("inv_freq", inv, persistent=False)
    def forward(self, x):
        b,t,c=x.shape
        q,k,v=self.qkv(x).view(b,t,3,self.n_heads,self.head_dim).permute(2,0,3,1,4).unbind(0)
        pos=torch.arange(t,device=x.device,dtype=self.inv_freq.dtype)
        freqs=torch.outer(pos,self.inv_freq); emb=torch.cat((freqs,freqs),dim=-1)
        cos=emb.cos().to(x.dtype)[None,None,:,:]; sin=emb.sin().to(x.dtype)[None,None,:,:]
        q=q*cos+_rotate_half(q)*sin; k=k*cos+_rotate_half(k)*sin
        y=F.scaled_dot_product_attention(q,k,v,dropout_p=self.dropout if self.training else 0.0,is_causal=True)
        return self.out(y.transpose(1,2).contiguous().view(b,t,c))
