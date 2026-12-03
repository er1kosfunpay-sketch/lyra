# Verified candidate sources

- `deepvk/cultura_ru_edu` — https://huggingface.co/datasets/deepvk/cultura_ru_edu . Card reports Apache-2.0; Russian educational content; `text` column; 142,178,930 train rows and a 71,208-row publisher validation split. It derives from CulturaX, based on mC4 and OSCAR/Common Crawl. Public card checked 2026-12-03. Dataset content may still include personal/sensitive data and upstream web material; the card warns users to consider this.
- `uonlp/CulturaX` — https://huggingface.co/datasets/uonlp/CulturaX . Card reports Russian (`ru`) with about 799M documents and 737B tokens, `text`, `timestamp`, `url`, `source` fields, and terms following upstream mC4 and OSCAR licenses. Total corpus is 16 TB; it is not suitable as an automatic Kaggle download and can require HF authentication. Not used by default.
- `attn-signs/russian-easy-instructions` — https://huggingface.co/datasets/attn-signs/russian-easy-instructions . Card reports Apache-2.0, Russian, 32.6K train records, and `instruction`, `answer`, `conversation` fields. Used for bounded SFT. The dataset card's license is its publisher's declaration; review content and upstream provenance.
- `ru-dataset/ru-dataset-small` — Apache-2.0 per card, Russian chat/instruction data; candidate only, not in the default pipeline because the published file layout is multi-part and less straightforward to bound robustly.

No authentication is expected for the two configured defaults. Kaggle Internet access is required.
