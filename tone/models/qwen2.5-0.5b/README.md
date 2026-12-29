---
base_model: Qwen/Qwen2.5-0.5B-Instruct
library_name: peft
license: cc-by-nc-sa-3.0
language: en
tags: [lora, sentiment, finance]
---
# Tone of company news

A small LoRA addition (540,672 numbers) for Qwen2.5 0.5B that reads whether a sentence is good, bad or neutral news for a
company. Made with `tone/train.py`. Results: `tone/results/qwen2.5-0.5b.json`.

Training data: Financial PhraseBank (Malo et al., 2014), CC BY-NC-SA 3.0, so only for non-commercial use.
