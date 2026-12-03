import unittest,torch
from torch.utils.data import DataLoader,TensorDataset
from model.config import ModelConfig
from model.transformer import LyraLM
from training.optimizer import make_optimizer
from training.scheduler import make_scheduler
from training.trainer import run_training

class TrainingTests(unittest.TestCase):
    def test_optimizer_step_changes_weights(self):
        m=LyraLM(ModelConfig(vocab_size=32,d_model=16,n_layers=1,n_heads=2,ff_multiplier=1)); o=make_optimizer(m,1e-3); x=torch.randint(0,32,(2,8)); before=m.embed.weight.detach().clone(); m(x,labels=x)["loss"].backward(); o.step(); self.assertFalse(torch.equal(before,m.embed.weight))
    def test_cpu_training_loop_one_step(self):
        class TinySet(TensorDataset): seq_len=8
        x=torch.randint(0,32,(4,8)); loader=DataLoader(TinySet(x,x),batch_size=2)
        m=LyraLM(ModelConfig(vocab_size=32,d_model=16,n_layers=1,n_heads=2,ff_multiplier=1)); opt=make_optimizer(m); sch=make_scheduler(opt,1,1)
        import tempfile, pathlib
        with tempfile.TemporaryDirectory() as d:
            run_training(m,loader,loader,opt,sch,torch.device("cpu"),steps=1,accum=1,checkpoint_dir=d,save_every=1,log_every=1)
            self.assertTrue(pathlib.Path(d,"latest.pt").exists())
