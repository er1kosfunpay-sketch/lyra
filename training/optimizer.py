import torch
def make_optimizer(model,lr=3e-4,weight_decay=0.1):
    if lr <= 0 or not torch.isfinite(torch.tensor(lr)):
        raise ValueError("lr must be finite and positive")
    if weight_decay < 0 or not torch.isfinite(torch.tensor(weight_decay)):
        raise ValueError("weight_decay must be finite and non-negative")
    decay=[]; no_decay=[]
    for n,p in model.named_parameters():
        if not p.requires_grad: continue
        (no_decay if p.ndim<2 or "norm" in n else decay).append(p)
    return torch.optim.AdamW([{"params":decay,"weight_decay":weight_decay},{"params":no_decay,"weight_decay":0.0}],lr=lr,betas=(0.9,0.95),eps=1e-8)
