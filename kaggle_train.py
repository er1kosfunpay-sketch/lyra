"""Notebook entry point. Full training starts only when called by the Kaggle notebook."""
import os,sys,json,shutil,random,math
from pathlib import Path
import torch
from torch.utils.data import DataLoader,random_split
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from lyra_data.prepare import prepare_pretraining,prepare_instructions
from lyra_data.pretraining import PackedTextDataset,tokenizer_fingerprint
from lyra_data.instruction import InstructionDataset
from model.config import CONFIGS
from model.transformer import LyraLM
from model.tokenizer import LyraTokenizer
from model.tokenizer import write_frequency_stats
from training.optimizer import make_optimizer
from training.scheduler import make_scheduler
from training.checkpoint import load_checkpoint,save_checkpoint
from training.trainer import run_training
from evaluation.evaluate import generate_samples

MODEL_SIZE=os.getenv("MODEL_SIZE","135M"); TRAIN_PRETRAINING=os.getenv("TRAIN_PRETRAINING","True")=="True"
TRAIN_INSTRUCTION=os.getenv("TRAIN_INSTRUCTION","True")=="True"; AUTO_RESUME=os.getenv("AUTO_RESUME","True")=="True"
DEFAULT_WORK=f"/kaggle/working/lyra_scratch_{MODEL_SIZE.lower()}"
WORK=Path(os.getenv("LYRA_WORKDIR",DEFAULT_WORK)); DATA=WORK/"data"; OUT=WORK/"output"; CK=WORK/"checkpoints"
WORK.mkdir(parents=True,exist_ok=True); OUT.mkdir(parents=True,exist_ok=True); CK.mkdir(parents=True,exist_ok=True)

def main():
    cfg=CONFIGS[MODEL_SIZE]; cfg.gradient_checkpointing=True; device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type=="cuda": print("GPU:",torch.cuda.get_device_name(0),"VRAM GiB:",round(torch.cuda.get_device_properties(0).total_memory/2**30,1))
    else: print("GPU unavailable; using CPU (full scale training is impractical on CPU).")
    raw=DATA/"pretraining.txt"
    if not raw.exists(): raw=prepare_pretraining(DATA,max_docs=int(os.getenv("LYRA_MAX_DOCS","100000")))
    tokpath=OUT/"tokenizer.model"
    if not tokpath.exists():
        LyraTokenizer.train(raw,OUT/"tokenizer",cfg.vocab_size)
    tokenizer=LyraTokenizer(tokpath); cfg.vocab_size=tokenizer.sp.get_piece_size(); print("vocab:",cfg.vocab_size,"parameters:",f"{cfg.parameter_count():,}")
    tokenizer_sha=tokenizer_fingerprint(tokenizer)
    write_frequency_stats(raw,tokenizer,OUT/"token_frequency_stats.json")
    valfile=DATA/"validation.txt"
    # If resuming from saved Kaggle Output, restore data and tokenizer there before Run All.
    seq=int(os.getenv("LYRA_SEQ_LEN","512")); batch=int(os.getenv("LYRA_BATCH_SIZE","1")); accum=int(os.getenv("LYRA_GRAD_ACCUM","16"))
    if seq <= 0 or batch <= 0 or accum <= 0: raise ValueError("sequence length, batch size and gradient accumulation must be positive")
    model=LyraLM(cfg)
    train_file=raw; val_text=valfile
    train_ds=PackedTextDataset(train_file,tokenizer,seq); val_ds=PackedTextDataset(val_text,tokenizer,seq)
    if not len(train_ds) or not len(val_ds): raise RuntimeError("Prepared corpus has too few tokens; raise LYRA_MAX_DOCS.")
    print(f"Available pretraining tokens: {len(train_ds)*seq:,}; validation tokens: {len(val_ds)*seq:,}")
    train_loader=DataLoader(train_ds,batch_size=batch,shuffle=True,pin_memory=device.type=="cuda",drop_last=True)
    val_loader=DataLoader(val_ds,batch_size=batch,shuffle=False)
    pretraining_step=0
    if TRAIN_PRETRAINING:
        phase=CK/"pretraining"; phase.mkdir(exist_ok=True); opt=make_optimizer(model,3e-4)
        target_tokens=int(os.getenv("LYRA_PRETRAIN_TOKENS","100000000"))
        default_steps=math.ceil(target_tokens/(seq*batch*accum))
        steps=int(os.getenv("LYRA_PRETRAIN_STEPS",str(default_steps)))
        if steps <= 0: raise ValueError("pretraining steps must be positive")
        print(f"Pretraining budget: {steps*seq*batch*accum:,} token positions ({steps} optimizer steps)")
        sch=make_scheduler(opt,steps,min(200,max(1,steps//20))); start=0
        bf16=device.type=="cuda" and torch.cuda.is_bf16_supported(); scaler=torch.amp.GradScaler("cuda",enabled=device.type=="cuda" and not bf16)
        expected={"phase":"pretraining","model_size":MODEL_SIZE,"tokenizer_sha256":tokenizer_sha}
        if AUTO_RESUME and (phase/"latest.pt").exists():
            try:
                start,_=load_checkpoint(phase/"latest.pt",model,opt,sch,scaler,map_location="cpu",expected_extra=expected)
                print("Resuming pretraining at",start)
            except ValueError as exc:
                print("Starting fresh because the pretraining checkpoint does not match:",exc)
        run_training(model,train_loader,val_loader,opt,sch,device,steps,accum,str(phase),start,save_every=100,scaler=scaler,checkpoint_extra=expected)
        pretraining_step=steps
    if TRAIN_INSTRUCTION:
        ipath=DATA/"instructions.jsonl"
        if not ipath.exists(): ipath=prepare_instructions(DATA)
        ids=InstructionDataset(ipath,tokenizer,seq); nval=max(1,len(ids)//20); tr,va=random_split(ids,[len(ids)-nval,nval],generator=torch.Generator().manual_seed(41))
        il=DataLoader(tr,batch_size=batch,shuffle=True); vl=DataLoader(va,batch_size=batch)
        phase=CK/"instruction"; phase.mkdir(exist_ok=True); opt=make_optimizer(model,1e-5,0.01); steps=int(os.getenv("LYRA_SFT_STEPS","1000")); sch=make_scheduler(opt,steps,min(50,max(1,steps//20))); start=0
        bf16=device.type=="cuda" and torch.cuda.is_bf16_supported(); scaler=torch.amp.GradScaler("cuda",enabled=device.type=="cuda" and not bf16)
        # Resume SFT from its own optimizer state; initialize from completed pretraining otherwise.
        expected={"phase":"instruction","model_size":MODEL_SIZE,"tokenizer_sha256":tokenizer_sha,"pretraining_step":pretraining_step}
        if AUTO_RESUME and (phase/"latest.pt").exists():
            try:
                start,_=load_checkpoint(phase/"latest.pt",model,opt,sch,scaler,map_location="cpu",expected_extra=expected)
                print("Resuming instruction tuning at",start)
            except ValueError as exc:
                print("Starting instruction tuning from the current pretrained model because its checkpoint is incompatible:",exc)
        run_training(model,il,vl,opt,sch,device,steps,accum,str(phase),start,save_every=50,scaler=scaler,checkpoint_extra=expected)
    # tokpath already points to OUT/tokenizer.model; copying it onto itself
    # raises SameFileError on Linux and aborts final artifact export.
    (OUT/"config.json").write_text(json.dumps(cfg.__dict__,indent=2),encoding="utf-8")
    torch.save(model.cpu().state_dict(),OUT/"model.pt"); shutil.copy2(DATA/"provenance.json",OUT/"provenance.json")
    samples=generate_samples(model,tokenizer,ROOT/"evaluation"/"samples.jsonl",device="cpu",max_new_tokens=40)
    (OUT/"generation_samples.json").write_text(json.dumps(samples,ensure_ascii=False,indent=2),encoding="utf-8")
    print("Saved final model and sample generations:",OUT)

if __name__=="__main__": main()
