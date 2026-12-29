---
base_model: HuggingFaceTB/SmolLM2-135M-Instruct
library_name: peft
license: cc-by-nc-sa-3.0
language: en
tags: [lora, sentiment, finance]
---
# Tone of company news

A small LoRA addition (460,800 numbers, 1.9 MB) for SmolLM2 135M that reads whether a sentence is good, bad or neutral news for a
company. Made with `tone/train.py`, used by `tone/read.py`. Results: `tone/results/smollm2-135m.json`.

Training data: Financial PhraseBank (Malo et al., 2014), CC BY-NC-SA 3.0, so only for non-commercial use.
