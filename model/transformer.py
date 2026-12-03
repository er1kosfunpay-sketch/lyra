import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from .normalization import RMSNorm
from .attention import CausalSelfAttention

class SwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__(); f=cfg.d_ff
        self.gate=nn.Linear(cfg.d_model,f,bias=False); self.up=nn.Linear(cfg.d_model,f,bias=False); self.down=nn.Linear(f,cfg.d_model,bias=False)
    def forward(self,x): return self.down(torch.nn.functional.silu(self.gate(x))*self.up(x))

class Block(nn.Module):
    def __init__(self,cfg):
        super().__init__(); self.n1=RMSNorm(cfg.d_model); self.attn=CausalSelfAttention(cfg); self.n2=RMSNorm(cfg.d_model); self.ff=SwiGLU(cfg); self.drop=nn.Dropout(cfg.dropout)
    def forward(self,x): x=x+self.drop(self.attn(self.n1(x))); return x+self.drop(self.ff(self.n2(x)))

class LyraLM(nn.Module):
    def __init__(self,cfg):
        super().__init__(); self.cfg=cfg; self.embed=nn.Embedding(cfg.vocab_size,cfg.d_model); self.blocks=nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)]); self.norm=RMSNorm(cfg.d_model); self.lm_head=nn.Linear(cfg.d_model,cfg.vocab_size,bias=False)
        if cfg.tie_weights: self.lm_head.weight=self.embed.weight
        self.apply(self._init_weights)
        # scaled residual projection initialization
        for n,p in self.named_parameters():
            if n.endswith("out.weight") or n.endswith("down.weight"): nn.init.normal_(p,mean=0.0,std=0.02/(2*cfg.n_layers)**0.5)
    @staticmethod
    def _init_weights(m):
        if isinstance(m,nn.Linear): nn.init.normal_(m.weight,mean=0.0,std=0.02)
        elif isinstance(m,nn.Embedding): nn.init.normal_(m.weight,mean=0.0,std=0.02)
    def forward(self, input_ids, labels=None):
        if input_ids.ndim != 2 or input_ids.size(1) == 0:
            raise ValueError("input_ids must have shape [batch, non-empty sequence]")
        if input_ids.dtype != torch.long:
            raise TypeError("input_ids must use torch.long token ids")
        if labels is not None and labels.shape != input_ids.shape:
            raise ValueError("labels must have the same shape as input_ids")
        if labels is not None and labels.dtype != torch.long:
            raise TypeError("labels must use torch.long token ids with -100 for masked positions")
        x=self.embed(input_ids)
        for block in self.blocks:
            if self.cfg.gradient_checkpointing and self.training: x=checkpoint(block,x,use_reentrant=False)
            else: x=block(x)
        logits=self.lm_head(self.norm(x)); loss=None
        if labels is not None:
            targets = labels[:, 1:].reshape(-1)
            if torch.any(targets != -100):
                loss = torch.nn.functional.cross_entropy(
                    logits[:, :-1].reshape(-1, logits.size(-1)), targets, ignore_index=-100
                )
            else:
                # Keep a valid zero connected to the graph for batches that
                # contain only padding or masked prompt tokens.
                loss = logits.sum() * 0.0
        return {"logits":logits,"loss":loss}
    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=100, temperature=0.8, top_k=50,
                 top_p=1.0, repetition_penalty=1.0, eos_token_id=None,
                 pad_token_id=None):
        """Sample continuations with temperature, top-k/top-p and repetition control.

        Finished rows in a batch are padded while the remaining rows continue.
        The returned tensor includes the original prompt. Context is cropped to
        ``max_seq_len`` for each forward pass, while the full output is retained.
        """
        if input_ids.ndim != 2 or input_ids.size(1) == 0:
            raise ValueError("input_ids must have shape [batch, non-empty sequence]")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        if top_k < 0 or not 0 < top_p <= 1:
            raise ValueError("top_k must be non-negative and top_p must be in (0, 1]")
        if repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be positive")

        was_training = self.training
        self.eval()
        output = input_ids
        finished = torch.zeros(input_ids.size(0), dtype=torch.bool, device=input_ids.device)
        try:
            for _ in range(max_new_tokens):
                logits = self(output[:, -self.cfg.max_seq_len:])["logits"][:, -1, :].float()
                if repetition_penalty != 1.0:
                    # Apply the standard sign-aware penalty once per previously
                    # seen token in each row, without modifying model logits.
                    for row in range(output.size(0)):
                        seen = output[row].unique()
                        values = logits[row, seen]
                        logits[row, seen] = torch.where(values < 0,
                            values * repetition_penalty, values / repetition_penalty)

                if temperature == 0:
                    next_token = logits.argmax(dim=-1, keepdim=True)
                else:
                    logits /= temperature
                    if top_k:
                        k = min(top_k, logits.size(-1))
                        threshold = torch.topk(logits, k, dim=-1).values[:, -1:]
                        logits.masked_fill_(logits < threshold, -float("inf"))
                    if top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                        cumulative = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
                        remove = cumulative - torch.softmax(sorted_logits, dim=-1) >= top_p
                        sorted_logits.masked_fill_(remove, -float("inf"))
                        logits = torch.full_like(logits, -float("inf")).scatter(1, sorted_indices, sorted_logits)
                    next_token = torch.multinomial(torch.softmax(logits, dim=-1), 1)

                if eos_token_id is not None:
                    if pad_token_id is None:
                        pad_token_id = eos_token_id
                    next_token = torch.where(finished[:, None], pad_token_id, next_token)
                    finished |= next_token[:, 0].eq(eos_token_id)
                output = torch.cat((output, next_token), dim=1)
                if eos_token_id is not None and finished.all():
                    break
        finally:
            self.train(was_training)
        return output
