import os,torch
from pathlib import Path

def save_checkpoint(path,model,optimizer,scheduler,step,scaler=None,extra=None):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_suffix(p.suffix+".tmp")
    state={"model":model.state_dict(),"optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict() if scheduler else None,"step":step,"scaler":scaler.state_dict() if scaler else None,"rng_cpu":torch.get_rng_state(),"rng_cuda":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,"extra":extra or {}}
    torch.save(state,tmp); os.replace(tmp,p)

def load_checkpoint(path,model,optimizer=None,scheduler=None,scaler=None,map_location="cpu",expected_extra=None):
    state=torch.load(path,map_location=map_location,weights_only=False)
    extra=state.get("extra",{})
    mismatches={key:(extra.get(key),value) for key,value in (expected_extra or {}).items() if extra.get(key)!=value}
    if mismatches:
        raise ValueError(f"checkpoint is incompatible with this run (stored, expected): {mismatches}")
    model.load_state_dict(state["model"])
    if optimizer and state.get("optimizer"): optimizer.load_state_dict(state["optimizer"])
    if scheduler and state.get("scheduler"): scheduler.load_state_dict(state["scheduler"])
    if scaler and state.get("scaler"): scaler.load_state_dict(state["scaler"])
    if state.get("rng_cpu") is not None: torch.set_rng_state(state["rng_cpu"])
    if torch.cuda.is_available() and state.get("rng_cuda"): torch.cuda.set_rng_state_all(state["rng_cuda"])
    return int(state.get("step",0)),extra
