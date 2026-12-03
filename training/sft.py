from .trainer import run_training
from .optimizer import make_optimizer
from .scheduler import make_scheduler
from .checkpoint import load_checkpoint

def train(model,train_loader,val_loader,device,steps,checkpoint_dir,resume=True,lr=1e-5,accum=4):
    opt=make_optimizer(model,lr,weight_decay=0.01); sch=make_scheduler(opt,steps,min(100,max(1,steps//20))); step=0
    if resume:
        try: step,_=load_checkpoint(checkpoint_dir+"/latest.pt",model,opt,sch,map_location="cpu")
        except FileNotFoundError: pass
    return run_training(model,train_loader,val_loader,opt,sch,device,steps,accum,checkpoint_dir,step,save_every=100),opt,sch
