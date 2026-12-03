import tempfile,unittest,torch
from model.config import ModelConfig
from model.transformer import LyraLM
from training.optimizer import make_optimizer
from training.scheduler import make_scheduler
from training.checkpoint import save_checkpoint,load_checkpoint

class CheckpointTests(unittest.TestCase):
    def test_round_trip(self):
        c=ModelConfig(vocab_size=32,d_model=16,n_layers=1,n_heads=2,ff_multiplier=1); m=LyraLM(c); opt=make_optimizer(m); sch=make_scheduler(opt,10,2); x=torch.randint(0,32,(1,8)); m(x,labels=x)["loss"].backward(); opt.step(); sch.step()
        with tempfile.TemporaryDirectory() as d:
            p=d+"/c.pt"; save_checkpoint(p,m,opt,sch,3); n=LyraLM(c); oo=make_optimizer(n); ss=make_scheduler(oo,10,2); step,_=load_checkpoint(p,n,oo,ss); self.assertEqual(step,3)
            for a,b in zip(m.parameters(),n.parameters()): self.assertTrue(torch.equal(a,b))
