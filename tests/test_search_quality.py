import json
from pathlib import Path

from evaluation import evaluate
from src.ranking import KeywordIndex, clean_words, fuse, plain_words

CHUNKS = json.loads(Path("data/chunks.json").read_text())
QUESTIONS = json.loads(Path("evaluation/questions.json").read_text())


def test_words_are_cleaned():
    assert clean_words("China’s batteries, the EVs!") == ["china", "battery", "ev"]
    assert clean_words("a 1.5 margin") == ["1.5", "margin"]


def test_fusion_prefers_what_both_lists_found():
    a, b, c = ({"id": i} for i in "abc")
    assert fuse([a, b], [c, b])[0] is b


def test_scores():
    assert evaluate.score(["x", "right"], {"right"})["mrr"] == 0.5
    assert evaluate.score(["right"], {"right"})["ndcg"] == 1
    assert evaluate.score(["x"], {"right"})["hit"] == 0
    assert evaluate.articles([{"article_id": "a"}, {"article_id": "a"}, {"article_id": "b"}]) == ["a", "b"]


def test_every_expected_article_exists():
    known = {c["article_id"] for c in CHUNKS}
    assert all(a["article_id"] in known for q in QUESTIONS for a in q["answers"])
    assert len({q["question"] for q in QUESTIONS}) == len(QUESTIONS)


def test_keyword_search_does_not_get_worse():
    """Fails the build when a change makes the search clearly worse than today."""
    def mrr(words):
        rows = evaluate.run(QUESTIONS, {"m": lambda q, i=KeywordIndex(CHUNKS, words): (i.search(q), None)})
        return evaluate.summary(rows, "test")["m"]["mrr"]
    assert mrr(clean_words) >= 0.60
    assert mrr(clean_words) > mrr(plain_words)


def test_parts_can_be_joined(tmp_path):
    """Each machine writes its own part. All parts together give the comparisons."""
    names = [n for part in evaluate.PARTS.values() for n in part]
    index = KeywordIndex(CHUNKS)
    files = []
    for name in names:
        rows = evaluate.run(QUESTIONS, {name: lambda q: (index.search(q), len(q))})
        files.append(tmp_path / f"{len(files)}.json")
        evaluate.finish(rows, CHUNKS, files[-1])
        assert "comparisons" not in json.loads(files[-1].read_text())
    rows = [r for f in files for r in json.loads(f.read_text())["rows"]]
    evaluate.finish(rows, CHUNKS, tmp_path / "all.json")
    result = json.loads((tmp_path / "all.json").read_text())
    assert result["comparisons"][2]["mrr"] == 0
    assert evaluate.choose({"a": {"mrr": .9, "ms_median": 50}, "b": {"mrr": .895, "ms_median": 5}, "c": {"mrr": .5, "ms_median": 1}}) == "b"
    assert 0 <= result["no_answer"]["unanswerable_refused"] <= 1
