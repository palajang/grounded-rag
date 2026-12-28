"""Citation verification: plain code that checks the LLM's work.

The LLM must back each claim with a quote copied from a source. We then check:
  1. the quote really appears in a chunk we gave it, and
  2. every number in the claim also appears in that quote (or its heading).
A claim that fails either check is never shown as part of the answer.
"""

import re
import unicodedata

from pydantic import BaseModel, Field

from app.chunking import Chunk

MIN_QUOTE_WORDS = 3


class Claim(BaseModel):
    text: str = Field(description="One factual sentence that helps answer the question")
    source: int = Field(description="Number of the source that supports it")
    quote: str = Field(description="Exact words copied from that source")


class CheckedClaim(Claim):
    verified: bool
    problem: str = ""


def _normalize(text: str) -> str:
    """Ignore case, spacing, punctuation and markdown; keep every word and number."""
    text = unicodedata.normalize("NFKC", text).lower()
    return " ".join(re.findall(r"\d+(?:[.,]\d+)*|[^\W\d_]+", text))


def _numbers(text: str) -> set[str]:
    found = re.findall(r"\d+(?:[.,]\d+)*", unicodedata.normalize("NFKC", text))
    return {n.replace(",", "") for n in found}


def _contains(chunk: Chunk, quote: str) -> bool:
    return f" {_normalize(quote)} " in f" {_normalize(chunk.text)} "


def check_claim(claim: Claim, sources: list[Chunk]) -> CheckedClaim:
    """`sources` is the list shown to the LLM; source 1 is sources[0]."""

    def failed(problem: str) -> CheckedClaim:
        return CheckedClaim(**claim.model_dump(), verified=False, problem=problem)

    if len(_normalize(claim.quote).split()) < MIN_QUOTE_WORDS:
        return failed("quote is too short to prove anything")

    # Small models sometimes copy the right words but give the wrong number.
    # The quote is the evidence, so look for it in the cited source first and
    # then in the others.
    order = sorted(range(1, len(sources) + 1), key=lambda n: n != claim.source)
    source = next((n for n in order if _contains(sources[n - 1], claim.quote)), None)
    if source is None:
        return failed("quote does not appear in any source")

    evidence = f"{claim.quote} {sources[source - 1].heading}"
    invented = _numbers(claim.text) - _numbers(evidence)
    if invented:
        return failed(f"number not in the quote: {', '.join(sorted(invented))}")

    return CheckedClaim(text=claim.text, source=source, quote=claim.quote, verified=True)
