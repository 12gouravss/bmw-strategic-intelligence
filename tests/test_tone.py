import json
from pathlib import Path

from tone import train as t


def rows(n):
    return [{"text": f"news {i}", "tone": t.TONES[i % 3]} for i in range(n)]


def test_sentences_are_read_once_with_their_tone():
    raw = "Profit rose by 5 % .@positive\nProfit rose  by 5 % .@neutral\nmail a@b.com closed .@negative\nbroken line\n"
    assert t.parse(raw) == [{"text": "Profit rose by 5 % .", "tone": "positive"}, {"text": "mail a@b.com closed .", "tone": "negative"}]


def test_no_sentence_is_in_two_parts():
    parts = t.split(rows(300))
    texts = [r["text"] for p in parts for r in p]
    assert [len(p) for p in parts] == [210, 30, 60] and len(set(texts)) == 300
    assert parts == t.split(rows(300))


def test_scores_count_every_tone_the_same():
    truth = ["neutral"] * 8 + ["positive", "negative"]
    assert t.macro_f1(truth, truth) == 1
    assert t.macro_f1(truth, ["neutral"] * 10) < 0.35       # 80 % right, but two tones never found


def test_bmw_headlines_belong_to_articles():
    own = json.loads(Path("tone/bmw_headlines.json").read_text())
    known = {a["id"] for a in json.loads(Path("data/articles.json").read_text())}
    assert len({r["text"] for r in own}) == len(own) >= 90
    assert all(r["article_id"] in known and r["tone"] in t.TONES for r in own)
