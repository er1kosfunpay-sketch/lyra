import json,torch
from torch.utils.data import Dataset

class InstructionDataset(Dataset):
    def __init__(self,path,tokenizer,seq_len):
        if seq_len < 2: raise ValueError("seq_len must be at least 2")
        self.rows=[]; self.tok=tokenizer; self.seq_len=seq_len
        with open(path,encoding="utf-8") as f:
            for line in f:
                row=json.loads(line); prompt="<|system|>\nТы — Lyra, русскоязычный ИИ-ассистент.\n"
                for m in row["messages"]:
                    if m["role"]=="user": prompt += "<|user|>\n"+m["content"]+"\n"
                    elif m["role"]=="assistant":
                        pref="<|assistant|>\n"; p=self.tok.encode(prompt+pref); a=self.tok.encode(m["content"]+"\n",eos=True)
                        if len(p)>=seq_len: p=p[-(seq_len-1):]
                        ids=(p+a)[:seq_len+1]; labels=([-100]*len(p)+a)[:seq_len+1]
                        if len(ids)>1 and any(v!=-100 for v in labels[1:]): self.rows.append((ids,labels))
        self.pad=self.tok.pad_id
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        ids,labels=self.rows[i]; n=self.seq_len+1; ids=ids[:n]; labels=labels[:n]; pad=n-len(ids)
        ids=ids+[self.pad]*pad; labels=labels+[-100]*pad
        return torch.tensor(ids[:-1]),torch.tensor(labels[:-1])
