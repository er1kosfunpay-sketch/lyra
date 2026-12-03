import unittest
import json,tempfile
from pathlib import Path
from lyra_data.deduplicate import split_without_overlap
from lyra_data.clean import clean_text,acceptable
from lyra_data.instruction import InstructionDataset

class DataTests(unittest.TestCase):
    def test_clean_and_exact_split_leakage(self):
        self.assertEqual(clean_text("<p>Привет &amp; мир</p>"),"Привет & мир")
        train,val=split_without_overlap(["Одинаковый документ", "train"],["одинаковый документ", "validation"])
        self.assertEqual(val,["validation"])
        self.assertFalse(acceptable("коротко"))
    def test_instruction_loss_masks_prompt(self):
        class Tok:
            pad_id=0
            def encode(self,text,bos=False,eos=False):
                ids=[ord(c)%200+1 for c in text]
                return ([2] if bos else [])+ids+([3] if eos else [])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"i.jsonl"; p.write_text(json.dumps({"messages":[{"role":"user","content":"Привет"},{"role":"assistant","content":"Ответ"}]},ensure_ascii=False)+"\n",encoding="utf-8")
            x,y=InstructionDataset(p,Tok(),80)[0]
            self.assertEqual(x.shape,y.shape); self.assertTrue((y==-100).any()); self.assertTrue((y!=-100).any())
