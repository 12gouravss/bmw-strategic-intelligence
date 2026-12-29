"""
Read the tone of news with the trained model.

    pip install torch transformers peft
    python tone/read.py "BMW profit down by a quarter in Q1"
"""
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tone.train import Reader  # noqa: E402

FOLDER = Path(__file__).parent / "models" / "smollm2-135m"
BASE = "HuggingFaceTB/SmolLM2-135M-Instruct"


@lru_cache
def reader():
    from peft import PeftModel
    r = Reader(BASE)
    r.model = PeftModel.from_pretrained(r.model, FOLDER).merge_and_unload()
    r.model.eval()
    return r


def scores(texts, size=32):
    """From -1 (bad for the company) to 1 (good): the chance of positive minus the chance of negative."""
    r, out = reader(), []
    with r.torch.no_grad():
        for i in range(0, len(texts), size):
            negative, _, positive = r.scores(texts[i:i + size]).softmax(1).T
            out += (positive - negative).tolist()
    return out


if __name__ == "__main__":
    for text, score in zip(sys.argv[1:], scores(sys.argv[1:])):
        print(f"{score:+.2f}  {text}")
