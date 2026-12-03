from dataclasses import dataclass
import math

@dataclass
class ModelConfig:
    vocab_size: int = 16000
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    max_seq_len: int = 1024
    dropout: float = 0.0
    ff_multiplier: float = 4.4453125
    tie_weights: bool = True
    gradient_checkpointing: bool = False

    def __post_init__(self):
        for name in ("vocab_size", "d_model", "n_layers", "n_heads", "max_seq_len"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if (self.d_model // self.n_heads) % 2:
            raise ValueError("each attention head must have an even width for RoPE")
        if not math.isfinite(self.dropout) or not 0 <= self.dropout < 1:
            raise ValueError("dropout must be finite and in [0, 1)")
        if not math.isfinite(self.ff_multiplier) or self.ff_multiplier <= 0:
            raise ValueError("ff_multiplier must be finite and positive")

    @property
    def d_ff(self):
        # SwiGLU hidden width is explicitly sized so reported model scales match
        # the requested parameter budgets at a 16k tied embedding vocabulary.
        return int(self.d_model * self.ff_multiplier)

    def parameter_count(self):
        # token embedding (tied to output), per block attention + SwiGLU + RMSNorm,
        # and final RMSNorm. QKV and output are bias-free.
        d, f = self.d_model, self.d_ff
        embedding_and_head = self.vocab_size * d * (2 if not self.tie_weights else 1)
        return embedding_and_head + self.n_layers*(4*d*d + 3*d*f + 2*d) + d

CONFIGS = {
    # A data-efficient scratch model for constrained single-GPU experiments.
    "20M": ModelConfig(vocab_size=16000, d_model=384, n_layers=6, n_heads=6,
                       max_seq_len=1024, ff_multiplier=4.0),
    "135M": ModelConfig(),
    "360M": ModelConfig(vocab_size=16000, d_model=1024, n_layers=18, n_heads=16, max_seq_len=1024, ff_multiplier=4.734375),
}
