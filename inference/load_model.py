import json,torch
from pathlib import Path
from model.config import ModelConfig
from model.transformer import LyraLM
from model.tokenizer import LyraTokenizer

def load_model(directory,device="cpu"):
    p=Path(directory); cfg=ModelConfig(**json.loads((p/"config.json").read_text(encoding="utf-8")))
    model=LyraLM(cfg); state=torch.load(p/"model.pt",map_location="cpu",weights_only=True); model.load_state_dict(state); model.to(device).eval()
    return model,LyraTokenizer(p/"tokenizer.model")
