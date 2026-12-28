"""BM25 keyword vectors.

BM25 scores a document with:  sum over query words of  IDF(word) * TF part.
We compute the TF part here. Qdrant computes IDF itself, live, because the
collection is created with Modifier.IDF. So adding documents never requires
re-indexing the old ones.
"""

import re
import threading
import zlib
from collections import Counter
from functools import lru_cache

import snowballstemmer

K1 = 1.2  # how fast repeating a word stops helping
B = 0.75  # how strongly long chunks are penalised
AVG_LEN = 80  # typical number of indexed terms in one chunk

STOPWORDS = frozenset(
    "a an and any are as at be been but by can could did do does for from had has have "
    "how i if in into is it its me my of on or our should so that the their them then "
    "there these they this to was we were what when where which who why will with would "
    "you your".split()
)
_stemmer = snowballstemmer.stemmer("english")
_stemmer_lock = threading.Lock()


@lru_cache(maxsize=50_000)
def _stem(word: str) -> str:
    """'renewed' -> 'renew'. The stemmer keeps state, so only one thread at a time."""
    with _stemmer_lock:
        return _stemmer.stemWord(word)


def tokenize(text: str) -> list[str]:
    """'Reset the ERR-4012 tokens' -> ['reset', 'err-4012', 'err', '4012', 'token']"""
    terms: list[str] = []
    for word in re.findall(r"[^\W_]+(?:[-_./][^\W_]+)*", text.lower()):
        parts = re.split(r"[-_./]", word)
        if len(parts) > 1:
            terms.append(word)  # keep identifiers whole as well as in parts
        terms += [_stem(p) for p in parts if p not in STOPWORDS]
    return terms


def _term_id(term: str) -> int:
    return zlib.crc32(term.encode())  # stable 32-bit id, same on every machine


def encode_document(text: str) -> tuple[list[int], list[float]]:
    terms = tokenize(text)
    norm = K1 * (1 - B + B * len(terms) / AVG_LEN)
    counts = Counter(_term_id(t) for t in terms)
    return list(counts), [tf * (K1 + 1) / (tf + norm) for tf in counts.values()]


def encode_query(text: str) -> tuple[list[int], list[float]]:
    ids = sorted({_term_id(t) for t in tokenize(text)})
    return ids, [1.0] * len(ids)
