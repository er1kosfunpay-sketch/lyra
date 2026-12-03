import tempfile,unittest
from pathlib import Path
from model.tokenizer import LyraTokenizer

class TokenizerTests(unittest.TestCase):
    def test_train_roundtrip_special_tokens_and_unknown_unicode(self):
        with tempfile.TemporaryDirectory() as d:
            txt=Path(d)/"corpus.txt"; txt.write_text(("Привет мир. Русский язык и модели. English text.\n")*200,encoding="utf-8")
            t=LyraTokenizer.train(txt,Path(d)/"tok",vocab_size=512)
            text="Привет мир! Ёжик 🚀"
            ids=t.encode(text,bos=True,eos=True)
            self.assertEqual(t.decode(ids),text); self.assertEqual(ids[0],t.bos_id); self.assertEqual(ids[-1],t.eos_id)
            self.assertEqual((t.pad_id,t.unk_id,t.bos_id,t.eos_id),(0,1,2,3))
            for marker in ("<|system|>","<|user|>","<|assistant|>"):
                self.assertIn(t.sp.piece_to_id(marker),t.encode(marker))
