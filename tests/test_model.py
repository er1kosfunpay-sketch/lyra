import unittest,torch
from model.config import ModelConfig
from model.transformer import LyraLM

class ModelTests(unittest.TestCase):
    def test_forward_backward_and_causality(self):
        torch.manual_seed(1); c=ModelConfig(vocab_size=64,d_model=32,n_layers=2,n_heads=4,max_seq_len=16,ff_multiplier=1,gradient_checkpointing=True)
        m=LyraLM(c); x=torch.randint(0,64,(2,8)); o=m(x,labels=x); self.assertTrue(torch.isfinite(o["loss"]))
        o["loss"].backward(); self.assertIsNotNone(m.embed.weight.grad)
        m.eval(); a=m(x)["logits"][:,:4]; changed=x.clone(); changed[:,5:]=(changed[:,5:]+1)%64; b=m(changed)["logits"][:,:4]
        self.assertTrue(torch.allclose(a,b,atol=1e-6))
        generated=m.generate(x[:1,:3],max_new_tokens=2,top_k=5); self.assertEqual(generated.shape[1],5)
    def test_weight_tying_and_count(self):
        c=ModelConfig(vocab_size=64,d_model=32,n_layers=1,n_heads=4,ff_multiplier=1)
        m=LyraLM(c); self.assertIs(m.embed.weight,m.lm_head.weight); self.assertEqual(c.parameter_count(),sum(p.numel() for p in m.parameters()))
