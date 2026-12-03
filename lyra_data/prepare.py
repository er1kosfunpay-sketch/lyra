"""Bounded streaming acquisition with provenance. Set LYRA_MAX_DOCS to control cost."""
import os,json
from pathlib import Path
from datasets import load_dataset
from .clean import clean_text,acceptable,fingerprint,is_mostly_russian

SOURCES=[{"id":"deepvk/cultura_ru_edu","config":None,"license":"Apache-2.0 (dataset card)","use":"bounded educational Russian pretraining sample"}]

def prepare_pretraining(output_dir, max_docs=None):
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True); max_docs=int(max_docs if max_docs is not None else os.getenv("LYRA_MAX_DOCS","100000"))
    if max_docs <= 0: raise ValueError("max_docs must be positive")
    # The dataset card defines train/validation separately; take only train stream.
    stream=load_dataset(SOURCES[0]["id"],split="train",streaming=True)
    seen=set(); count=0; path=out/"pretraining.txt"
    with path.open("w",encoding="utf-8") as f:
        for row in stream:
            text=clean_text(row.get("text",""))
            if not acceptable(text) or not is_mostly_russian(text): continue
            key=fingerprint(text)
            if key in seen: continue
            seen.add(key); f.write(text.replace("\n"," ")+"\n"); count+=1
            if count>=max_docs: break
    # Use the dataset publisher's independent validation split and reject exact
    # overlap with the sampled training text.
    val_stream=load_dataset(SOURCES[0]["id"],split="validation",streaming=True)
    val_path=out/"validation.txt"; val_seen=set(); val_count=0
    with val_path.open("w",encoding="utf-8") as f:
        for row in val_stream:
            text=clean_text(row.get("text",""))
            if not acceptable(text) or not is_mostly_russian(text): continue
            key=fingerprint(text)
            if key in seen or key in val_seen: continue
            val_seen.add(key); f.write(text.replace("\n"," ")+"\n"); val_count+=1
            if val_count>=min(5000,max(500,max_docs//20)): break
    (out/"provenance.json").write_text(json.dumps({"sources":SOURCES,"train_split":"train","validation_split":"publisher validation","documents_written":count,"validation_documents_written":val_count,"exact_hash_overlap_removed":True,"max_docs":max_docs},ensure_ascii=False,indent=2),encoding="utf-8")
    return path

def prepare_instructions(output_dir,max_rows=50000):
    if max_rows <= 0: raise ValueError("max_rows must be positive")
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    # Apache-2.0 dataset card and compact download; normalize into user/assistant pairs.
    ds=load_dataset("attn-signs/russian-easy-instructions",split="train")
    source={"id":"attn-signs/russian-easy-instructions","split":"train","license":"Apache-2.0 (dataset card)","use":"bounded Russian instruction tuning"}
    path=out/"instructions.jsonl"; n=0; seen_pairs=set(); seen_prompts=set()
    with path.open("w",encoding="utf-8") as f:
        for r in ds:
            if n>=max_rows: break
            instruction=r.get("instruction") or r.get("question") or r.get("prompt")
            answer=r.get("output") or r.get("answer") or r.get("response")
            conversation=r.get("conversation")
            if isinstance(conversation,list):
                user=next((m.get("content") for m in conversation if m.get("role")=="user"),None)
                assistant=next((m.get("content") for m in conversation if m.get("role")=="assistant"),None)
                instruction=instruction or user; answer=answer or assistant
            if not isinstance(instruction,str) or not isinstance(answer,str): continue
            instruction=clean_text(instruction); answer=clean_text(answer)
            if not instruction or not answer: continue
            prompt_key=fingerprint(instruction)
            pair=fingerprint(instruction+"\n"+answer)
            if pair in seen_pairs or prompt_key in seen_prompts: continue
            seen_pairs.add(pair); seen_prompts.add(prompt_key)
            f.write(json.dumps({"messages":[{"role":"user","content":instruction},{"role":"assistant","content":answer}]},ensure_ascii=False)+"\n"); n+=1
    provenance_path=out/"provenance.json"
    provenance=json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.exists() else {"sources":[]}
    provenance.setdefault("sources",[]).append(source); provenance["instruction_rows_written"]=n
    provenance["instruction_exact_duplicate_prompts_removed"]=True
    provenance_path.write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding="utf-8")
    return path
