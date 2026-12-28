"""Try each stage from the terminal.

python -m app.cli chunks travel-and-expenses.md   # no models needed
python -m app.cli sync
python -m app.cli search "VPN error ERR-4012" --mode bm25
python -m app.cli ask "How much can I spend on a hotel?"
"""

import argparse
import json

from app.chunking import chunk_sections
from app.config import get_settings
from app.parsers import parse_file
from app.retrieval import MODES


def main() -> None:
    parser = argparse.ArgumentParser(description="Grounded RAG command line")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("chunks", help="show how a file is split").add_argument("file")
    commands.add_parser("sync", help="index the docs folder")
    find = commands.add_parser("search", help="retrieval only, no LLM")
    find.add_argument("question")
    find.add_argument("--mode", choices=MODES, default="hybrid+rerank")
    commands.add_parser("ask", help="full answer").add_argument("question")
    args = parser.parse_args()
    settings = get_settings()

    if args.command == "chunks":
        sections = parse_file(settings.docs_dir / args.file)
        for c in chunk_sections(
            args.file, sections, settings.chunk_words, settings.overlap_words
        ):
            print(f"--- {c.index} | {c.location} | {len(c.text.split())} words\n{c.text}\n")
        return

    from app.services import Services

    try:
        services = Services(settings)
    except RuntimeError as error:
        if "already accessed" in str(error):
            raise SystemExit("The API is using the embedded database. Stop it first.") from error
        raise
    try:
        if args.command == "sync":
            print(json.dumps(services.sync(), indent=2))
        elif args.command == "search":
            for n, hit in enumerate(services.retriever.search(args.question, args.mode), 1):
                print(f"{n}. {hit.score:.3f}  {hit.chunk.location}")
                print(f"   {' '.join(hit.chunk.text.split())[:140]}")
        else:
            result = services.answerer.ask(args.question)
            print(result.answer)
            for claim in result.claims:
                print(f'  [{claim.source}] {result.sources[claim.source - 1]["location"]}')
                print(f'      "{claim.quote}"')
            for claim in result.rejected:
                print(f"  rejected: {claim.text} ({claim.problem})")
    finally:
        services.close()


if __name__ == "__main__":
    main()
