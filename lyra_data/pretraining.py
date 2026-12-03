import torch
from torch.utils.data import Dataset

class PackedTextDataset(Dataset):
    def __init__(self,path,tokenizer,seq_len):
        if seq_len <= 0: raise ValueError("seq_len must be positive")
        ids=[]
        with open(path,encoding="utf-8") as f:
            for line in f: ids.extend(tokenizer.encode(line.strip(),eos=True))
        self.data=torch.tensor(ids,dtype=torch.long); self.seq_len=seq_len
    def __len__(self): return max(0,(len(self.data)-1)//self.seq_len)
    def __getitem__(self,i):
        start=i*self.seq_len; x=self.data[start:start+self.seq_len]
        return x,x
