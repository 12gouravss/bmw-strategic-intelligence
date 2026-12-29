"""Keyword search and rank fusion. No model is needed, so the API can use it too."""
import re

from rank_bm25 import BM25Okapi

STOP = set(
    "a an and are as at be by can did do does for from get gets has have how i in is it its "
    "many much my of on or that the their this to was what when where which who why will with".split()
)


def plain_words(text):
    """Split at spaces only. "China," and "China" count as different words."""
    return text.lower().split()


def clean_words(text):
    """Drop punctuation, filler words and simple endings, so "China's" finds "China"."""
    text = text.lower().replace("’", "'").replace("&nbsp;", " ")
    out = []
    for word in re.findall(r"[^\W_]+(?:[.,]\d+)*", re.sub(r"'s\b", "", text)):
        if word in STOP:
            continue
        if len(word) > 4 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 2 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
            word = word[:-1]
        out.append(word)
    return out


class KeywordIndex:
    def __init__(self, chunks, words=clean_words):
        self.chunks, self.words = chunks, words
        self.bm25 = BM25Okapi([words(c["text"]) or [""] for c in chunks])

    def search(self, query, top_k=10):
        scores = self.bm25.get_scores(self.words(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [self.chunks[i] for i in order if scores[i] > 0]


def fuse(*rankings, k=60):
    """Reciprocal Rank Fusion: each list gives a chunk 1 / (k + its position)."""
    score, chunk = {}, {}
    for ranking in rankings:
        for position, c in enumerate(ranking, 1):
            chunk[c["id"]] = c
            score[c["id"]] = score.get(c["id"], 0) + 1 / (k + position)
    return [chunk[i] for i in sorted(score, key=score.get, reverse=True)]
