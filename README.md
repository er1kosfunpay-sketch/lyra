# Lyra

Lyra is a decoder-only Russian-first language model project implemented from random initialization. It contains its own RMSNorm, RoPE causal attention, SwiGLU blocks, tied embeddings, SentencePiece BPE training, pretraining, assistant-only instruction tuning, evaluation prompts, and resumable optimizer/scheduler checkpoints. Model settings and training inputs are validated early, and checkpoints can resume optimizer, scheduler, AMP scaler, and RNG state. No pretrained model weights are loaded.

## Important size check

The project has 20M, 135M, and 360M scratch configurations. With a 16,000-token vocabulary and tied embeddings, the 135M and 360M configurations contain exactly 135,009,024 and 359,994,368 parameters. Run `python -c "from model.config import CONFIGS; print({k:v.parameter_count() for k,v in CONFIGS.items()})"` to reproduce the counts.

## Run on Kaggle

1. Open `notebooks/Lyra_Train_Kaggle.ipynb` as a Kaggle Notebook.
2. In Notebook settings, select a GPU and turn Internet on (needed for public Hugging Face datasets and package installation).
3. Run All. No Hugging Face token is needed for the configured public datasets.

The notebook embeds all project source files, so it does not require uploading the repository as a Kaggle Dataset. A fresh run defaults to the 20M scratch configuration, streams up to 100,000 documents from `deepvk/cultura_ru_edu`, trains BPE on long lines (up to 200,000 characters), then caches token IDs on disk using memory mapping. Defaults are a 100M-token pretraining budget and 1,000 instruction-tuning steps. Change `MODEL_SIZE`, `LYRA_PRETRAIN_TOKENS`, `LYRA_SFT_STEPS`, `LYRA_MAX_DOCS`, `LYRA_SEQ_LEN`, or `LYRA_GRAD_ACCUM` in the settings cell as needed. This is still an experiment and cannot promise human-level responses. Each model size uses a separate working directory (for example, `/kaggle/working/lyra_scratch_20m`) so a fresh model cannot accidentally load older tokenizer/checkpoints.

All output is under `/kaggle/working/lyra_scratch_<model_size>`, which Kaggle can publish as Notebook Output. Checkpoints are split into `checkpoints/pretraining/latest.pt` and `checkpoints/instruction/latest.pt`. To resume, attach the prior matching output; the restore cell copies checkpoints, data, and tokenizer before training. The token cache is keyed by source text and tokenizer vocabulary, so stale token IDs are not reused with a different tokenizer. The checkpoint contains model, optimizer, scheduler, AMP scaler, step, and RNG states.

## Data and provenance

- `deepvk/cultura_ru_edu`: dataset card declares Apache-2.0, Russian educational web text, `text` column, 142,178,930 train rows and 71,208 validation rows. This is a filtered derivative of CulturaX/Common Crawl; upstream copyright and personal-data concerns still apply. The pipeline only streams a bounded subset and records source/split/count in `data/provenance.json`.
- `attn-signs/russian-easy-instructions`: Hugging Face card declares Apache-2.0, Russian, 32.6K rows and `instruction`, `answer`, `conversation` fields. A bounded subset is normalized to user/assistant messages. These records are synthetic-style instruction data; inspect the sample and source card before redistribution.
- CulturaX is documented in `datasets/SOURCES.md` as an alternative source only. Its license follows upstream mC4/OSCAR terms, and the dataset is multi-terabyte and may require authentication, so it is deliberately not the default download.

The pipeline removes HTML, empty/short/noisy text, URLs, duplicate exact normalized documents, and exact train/validation overlaps. It applies a simple Cyrillic-letter ratio filter, not a general-purpose language classifier. Instruction records with duplicate prompts are removed before the fixed-seed train/validation split. Evaluation prompts are separate from training.

## Generation controls

`LyraLM.generate` supports greedy decoding (`temperature=0`), temperature sampling,
top-k and nucleus/top-p filtering, plus a repetition penalty. For example:

```python
tokens = model.generate(prompt_ids, max_new_tokens=120, temperature=0.7,
                        top_k=40, top_p=0.9, repetition_penalty=1.1,
                        eos_token_id=tokenizer.eos_id,
                        pad_token_id=tokenizer.pad_id)
```

Prompts may be batched. Rows that generate EOS are padded while other rows finish;
the model restores its prior train/eval mode after generation. Each decoding step
currently recomputes the prompt context, so long generations can be slow.

## Local checks

Install `requirements.txt`, then run `python -m unittest discover -s tests -v`. This tests model forward/backward and causal behavior, parameter counting and tying, one optimizer update, checkpoint round-trip, and SentencePiece encode/decode. `python kaggle_train.py` is a real training entry point and is intentionally not run during local smoke tests.

## Limitations

Scratch initialization means the model begins without learned language knowledge. A small model trained on a bounded corpus and a few free GPU sessions is an experiment, not a ChatGPT replacement. Pretraining and SFT quality depend on the actual data, time, GPU, and validation results. Kaggle output storage is session-scoped unless saved as Notebook Output; preserve outputs between sessions to resume.
