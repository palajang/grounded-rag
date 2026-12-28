"""Measure the system instead of guessing.

python -m eval.run             # retrieval only, compares all four modes
python -m eval.run --answers   # also runs the LLM on every question
"""

import argparse
import json
from pathlib import Path

from app.config import get_settings
from app.retrieval import MODES
from app.services import Services

GOLDEN = Path(__file__).parent / "golden.jsonl"
K = 5


def load(path: Path = GOLDEN) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def is_right(case: dict, chunk) -> bool:
    text = " ".join(chunk.text.split())
    return chunk.doc == case["doc"] and case["contains"] in text


def evaluate_retrieval(services: Services, cases: list[dict]) -> dict[str, dict]:
    results = {}
    for mode in MODES:
        ranks = []  # position of the first right chunk, or None
        for case in cases:
            hits = services.retriever.search(case["question"], mode, K)
            ranks.append(
                next((n for n, h in enumerate(hits, 1) if is_right(case, h.chunk)), None)
            )
        total = len(ranks)
        results[mode] = {
            "hit@1": sum(r == 1 for r in ranks) / total,
            "hit@3": sum(r is not None and r <= 3 for r in ranks) / total,
            "hit@5": sum(r is not None for r in ranks) / total,
            "mrr": sum(1 / r for r in ranks if r) / total,
        }
    return results


def evaluate_answers(services: Services, cases: list[dict]) -> None:
    right_source = abstained = rejected = 0
    answerable = [c for c in cases if c["doc"]]
    unanswerable = [c for c in cases if not c["doc"]]
    for case in cases:
        result = services.answerer.ask(case["question"])
        rejected += len(result.rejected)
        if case["doc"]:
            cited = {result.sources[c.source - 1]["doc"] for c in result.claims}
            ok = case["doc"] in cited
            right_source += ok
        else:
            ok = not result.answered
            abstained += ok
        print(f"{'ok  ' if ok else 'MISS'} {case['question']}\n       {result.answer}")
    print(f"\nAnswered from the right document: {right_source}/{len(answerable)}")
    print(f"Correctly declined to answer:     {abstained}/{len(unanswerable)}")
    print(f"Claims rejected by verification:  {rejected}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", action="store_true")
    parser.add_argument("--file", type=Path, default=GOLDEN)
    args = parser.parse_args()
    services = Services(get_settings())
    try:
        services.sync()
        cases = load(args.file)
        table = evaluate_retrieval(services, [c for c in cases if c["doc"]])
        print(f"{'mode':<15}{'hit@1':>8}{'hit@3':>8}{'hit@5':>8}{'MRR':>8}")
        for mode, m in table.items():
            print(f"{mode:<15}" + "".join(f"{v:>8.2f}" for v in m.values()))
        if args.answers:
            print()
            evaluate_answers(services, cases)
    finally:
        services.close()


if __name__ == "__main__":
    main()
