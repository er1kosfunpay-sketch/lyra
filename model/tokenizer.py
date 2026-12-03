from pathlib import Path
from collections import Counter
import json
import sentencepiece as spm

class LyraTokenizer:
    def __init__(self, model_file):
        self.sp = spm.SentencePieceProcessor(model_file=str(model_file))
        if self.sp.get_piece_size() == 0 or self.sp.unk_id() < 0:
            raise ValueError(f"Invalid or empty SentencePiece model: {model_file}")

    @property
    def vocab_size(self): return self.sp.get_piece_size()
    @property
    def unk_id(self): return self.sp.unk_id()
    @property
    def pad_id(self): return self.sp.pad_id()
    @property
    def eos_id(self): return self.sp.eos_id()
    @property
    def bos_id(self): return self.sp.bos_id()
    def encode(self,text,bos=False,eos=False):
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        ids = self.sp.encode(text, out_type=int)
        if bos:
            if self.bos_id < 0: raise ValueError("tokenizer has no BOS token")
            ids.insert(0, self.bos_id)
        if eos:
            if self.eos_id < 0: raise ValueError("tokenizer has no EOS token")
            ids.append(self.eos_id)
        return ids
    def decode(self,ids):
        ids = list(map(int, ids))
        if any(token_id < 0 or token_id >= self.vocab_size for token_id in ids):
            raise ValueError("token id is outside this tokenizer's vocabulary")
        return self.sp.decode(ids)
    @classmethod
    def train(cls, text_file, output_prefix, vocab_size=16000):
        text_file = Path(text_file)
        output_prefix = Path(output_prefix)
        if not text_file.is_file():
            raise FileNotFoundError(f"Tokenizer training corpus not found: {text_file}")
        if vocab_size < 16:
            raise ValueError("vocab_size must be at least 16 to fit special tokens")
        output_prefix.parent.mkdir(parents=True, exist_ok=True)
        spm.SentencePieceTrainer.train(
            input=str(text_file), model_prefix=str(output_prefix),
            vocab_size=vocab_size, model_type="bpe", character_coverage=1.0,
            max_sentence_length=200000,
            pad_id=0, unk_id=1, bos_id=2, eos_id=3,
            user_defined_symbols=["<|system|>", "<|user|>", "<|assistant|>"],
            # Byte fallback preserves rare and unseen Unicode characters. Tiny
            # vocabularies used for smoke tests cannot reserve all 256 byte IDs.
            byte_fallback=vocab_size >= 300, hard_vocab_limit=False,
        )
        return cls(Path(str(output_prefix) + ".model"))

def write_frequency_stats(text_file,tokenizer,output_file,max_lines=100000):
    counts=Counter(); lines=0
    with open(text_file,encoding="utf-8") as f:
        for line in f:
            counts.update(tokenizer.encode(line)); lines+=1
            if lines>=max_lines: break
    Path(output_file).write_text(json.dumps({"lines_counted":lines,"tokens_counted":sum(counts.values()),"top_tokens":[{"id":i,"piece":tokenizer.sp.id_to_piece(i),"count":n} for i,n in counts.most_common(100)]},ensure_ascii=False,indent=2),encoding="utf-8")
    return counts
