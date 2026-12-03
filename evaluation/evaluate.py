import json,torch

@torch.no_grad()
def generate_samples(model,tokenizer,path,device="cpu",max_new_tokens=80):
    model.eval(); results=[]
    for line in open(path,encoding="utf-8"):
        prompt=json.loads(line)["prompt"]; ids=tokenizer.encode("<|system|>\nТы — Lyra, русскоязычный ИИ-ассистент.\n<|user|>\n"+prompt+"\n<|assistant|>\n")
        out=model.generate(torch.tensor([ids],device=device),max_new_tokens=max_new_tokens,eos_token_id=tokenizer.eos_id)
        results.append({"prompt":prompt,"answer":tokenizer.decode(out[0,len(ids):].tolist())})
    return results
