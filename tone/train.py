"""
Teach a small language model to read the tone of company news, with LoRA.

    python tone/train.py --model HuggingFaceTB/SmolLM2-135M-Instruct --out part/small.json

Training data: Financial PhraseBank (Malo et al., 2014), sentences from company news with a tone agreed on by
at least two thirds of the annotators. It is downloaded, not stored here (licence CC BY-NC-SA 3.0).
Final check: BMW headlines from this project, never used for training or for any choice.
"""
import argparse
import io
import json
import math
import random
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TONES = ("negative", "neutral", "positive")
QUESTION = "News: {}\nTone for the company (negative, neutral or positive):"


# ---------------------------------------------------------------- data
def parse(raw):
    rows = {}
    for line in raw.splitlines():
        text, _, tone = line.strip().rpartition("@")
        if tone in TONES:
            rows.setdefault(" ".join(text.split()), tone)      # the same sentence only once
    return [{"text": t, "tone": y} for t, y in rows.items()]


def split(rows, seed=0):
    """70 % to learn, 10 % to choose, 20 % for the final test, with the same mix of tones."""
    parts = ([], [], [])
    for tone in TONES:
        mine = sorted((r for r in rows if r["tone"] == tone), key=lambda r: r["text"])
        random.Random(seed).shuffle(mine)
        a, b = round(len(mine) * 0.7), round(len(mine) * 0.8)
        for part, piece in zip(parts, (mine[:a], mine[a:b], mine[b:])):
            part.extend(piece)
    for part in parts:
        random.Random(seed).shuffle(part)
    return parts


def phrasebank():
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("takala/financial_phrasebank", "data/FinancialPhraseBank-v1.0.zip", repo_type="dataset")
    with zipfile.ZipFile(io.BytesIO(Path(path).read_bytes())) as z:
        name = next(n for n in z.namelist() if n.endswith("Sentences_66Agree.txt") and "__MACOSX" not in n)
        return parse(z.read(name).decode("latin-1"))


# ------------------------------------------------------------- measure
def macro_f1(truth, guess):
    scores = []
    for tone in TONES:
        hit = sum(t == g == tone for t, g in zip(truth, guess))
        total = truth.count(tone) + guess.count(tone)
        scores.append(2 * hit / total if total else 0.0)
    return sum(scores) / len(scores)


def report(truth, guess, rounds=1000):
    rng, n = np.random.default_rng(0), len(truth)
    draws = []
    for _ in range(rounds):
        pick = rng.integers(0, n, n)
        draws.append(macro_f1([truth[i] for i in pick], [guess[i] for i in pick]))
    return {"n": n, "accuracy": round(sum(t == g for t, g in zip(truth, guess)) / n, 3), "f1": round(macro_f1(truth, guess), 3),
            "f1_range": [round(float(x), 3) for x in np.quantile(draws, (0.025, 0.975))]}


def word_list(texts):
    from src.sentiment import score_text
    return ["positive" if s > 0.1 else "negative" if s < -0.1 else "neutral" for s in map(score_text, texts)]


def simple_model(train, texts):
    """The classic way: which words and word pairs go with which tone."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(C=10, class_weight="balanced", max_iter=2000))
    return list(model.fit([r["text"] for r in train], [r["tone"] for r in train]).predict(texts))


# --------------------------------------------------------------- model
class Reader:
    """Asks the model for the next word and compares only the three possible answers."""

    def __init__(self, name):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.words = AutoTokenizer.from_pretrained(name)
        self.words.pad_token = self.words.pad_token or self.words.eos_token
        self.words.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)
        self.answers = [self.words(" " + t, add_special_tokens=False)["input_ids"][0] for t in TONES]
        assert len(set(self.answers)) == 3

    def scores(self, texts):
        batch = self.words([QUESTION.format(t) for t in texts], return_tensors="pt", padding=True, truncation=True, max_length=128)
        body = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        last = body.model(**batch).last_hidden_state[:, -1]
        return body.lm_head(last)[:, self.answers]

    def predict(self, texts, size=32):
        self.model.eval()
        order, out = sorted(range(len(texts)), key=lambda i: len(texts[i])), [None] * len(texts)
        with self.torch.no_grad():
            for i in range(0, len(order), size):
                ids = order[i:i + size]
                for j, k in zip(ids, self.scores([texts[j] for j in ids]).argmax(1).tolist()):
                    out[j] = TONES[k]
        return out

    def learn(self, train, choose, epochs, rate=2e-4, size=16):
        """LoRA: the model stays frozen, only small extra matrices learn."""
        from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
        torch = self.torch
        torch.manual_seed(0)
        self.model = get_peft_model(self.model, LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
        learned = [p for p in self.model.parameters() if p.requires_grad]
        size_all = sum(p.numel() for p in self.model.parameters())
        optimiser = torch.optim.AdamW(learned, lr=rate)
        steps = math.ceil(len(train) / size) * epochs
        plan = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: min((s + 1) / 20, max(0.05, 1 - s / steps)))
        count = [sum(r["tone"] == t for r in train) for t in TONES]
        weight = torch.tensor([(len(train) / (3 * c)) ** 0.5 for c in count])        # rare tones count a little more
        best, kept, history = -1, None, []
        for epoch in range(epochs):
            self.model.train()
            rows, start = train[:], time.time()
            random.Random(epoch).shuffle(rows)
            for i in range(0, len(rows), size):
                part = rows[i:i + size]
                loss = torch.nn.functional.cross_entropy(
                    self.scores([r["text"] for r in part]), torch.tensor([TONES.index(r["tone"]) for r in part]), weight=weight)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(learned, 1.0)
                optimiser.step(), plan.step(), optimiser.zero_grad()
                if i // size % 25 == 0:
                    print(f"round {epoch + 1}, {i}/{len(rows)}, loss {loss.item():.3f}, {time.time() - start:.0f} s", flush=True)
            f1 = macro_f1([r["tone"] for r in choose], self.predict([r["text"] for r in choose]))
            history.append(round(f1, 3))
            print("chosen on the middle part:", history, flush=True)
            if f1 > best:
                best, kept = f1, {k: v.clone() for k, v in get_peft_model_state_dict(self.model).items()}
        set_peft_model_state_dict(self.model, kept)
        return {"learned_numbers": sum(p.numel() for p in learned), "all_numbers": size_all, "f1_per_round": history}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--limit", type=int, help="only a few examples, to try the script")
    p.add_argument("--save", help="folder for the small learned part")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    train, choose, test = split(phrasebank())
    own = json.loads((ROOT / "tone" / "bmw_headlines.json").read_text())
    if args.limit:
        train, choose, test, own = (x[:args.limit] for x in (train, choose, test, own))
    sets = {"test": test, "bmw": own}
    guesses = {}
    for name, rows in sets.items():
        texts = [r["text"] for r in rows]
        guesses["word list", name] = word_list(texts)
        guesses["TF-IDF and logistic regression", name] = simple_model(train, texts)
    reader = Reader(args.model)
    short = args.model.split("/")[-1]
    for name, rows in sets.items():
        guesses[f"{short}, untrained", name] = reader.predict([r["text"] for r in rows])
    start = time.time()
    info = reader.learn(train, choose, args.epochs)
    info["minutes"] = round((time.time() - start) / 60, 1)
    for name, rows in sets.items():
        start = time.time()
        guesses[f"{short}, LoRA", name] = reader.predict([r["text"] for r in rows])
        info["ms_per_text"] = round(1000 * (time.time() - start) / len(rows), 1)
    if args.save:
        reader.model.save_pretrained(args.save)
    result = {"model": args.model, "sizes": [len(train), len(choose), len(test)], "training": info, "results": {}, "guesses": {}}
    for (method, name), guess in guesses.items():
        result["results"].setdefault(method, {})[name] = report([r["tone"] for r in sets[name]], guess)
        result["guesses"].setdefault(method, {})[name] = guess
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "guesses"}, indent=1))


if __name__ == "__main__":
    main()
