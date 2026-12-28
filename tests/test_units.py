import sys
from concurrent.futures import ThreadPoolExecutor

import docx
import pytest

from app.chunking import Chunk, chunk_sections
from app.citations import Claim, check_claim
from app.parsers import Section, parse_docx, parse_markdown
from app.sparse import _stem, encode_document, encode_query, tokenize


def test_markdown_keeps_heading_path_and_ignores_code_comments(tmp_path):
    file = tmp_path / "a.md"
    file.write_text("# A\nintro\n## B\ntext\n```\n# not a heading\n```\n# C\nend")
    sections = parse_markdown(file)
    assert [s.heading for s in sections] == ["A", "A > B", "C"]
    assert "# not a heading" in sections[1].text


def test_docx_reads_headings_and_tables(tmp_path):
    file = tmp_path / "a.docx"
    d = docx.Document()
    d.add_heading("Warranty", 1)
    d.add_paragraph("Cover lasts two years.")
    table = d.add_table(rows=1, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Motor", "5 years"
    d.save(file)
    (section,) = parse_docx(file)
    assert section.heading == "Warranty"
    assert "Motor | 5 years" in section.text


def test_chunks_respect_limit_overlap_and_section_borders():
    long = " ".join(f"Sentence number {i} has exactly seven words." for i in range(60))
    chunks = chunk_sections("d", [Section(long, "One"), Section("Short.", "Two")], 50, 10)
    assert all(len(c.text.split()) <= 50 for c in chunks)
    assert chunks[-1].text == "Short." and chunks[-1].heading == "Two"
    assert [c.index for c in chunks] == list(range(len(chunks)))
    for i in range(60):  # nothing is lost
        assert any(f"number {i} has" in c.text for c in chunks)
    last_sentence = chunks[0].text.split(". ")[-1]
    assert chunks[1].text.startswith(last_sentence)  # overlap


def test_one_giant_word_run_is_still_split():
    chunks = chunk_sections("d", [Section("word " * 500)], 50, 10)
    assert all(len(c.text.split()) <= 50 for c in chunks)


def test_tokenizer_keeps_identifiers_and_stems_words():
    assert tokenize("Reset the ERR-4012 tokens") == ["reset", "err-4012", "err", "4012", "token"]


def test_tokenizer_is_safe_with_parallel_requests():
    texts = [f"{w}ization{'s' * (i % 2)} {w}fulness running" for i, w in
             enumerate("nation organ real author modern local vocal central".split() * 40)]
    expected = [tokenize(t) for t in texts]
    _stem.cache_clear()
    normal = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # switch threads constantly to provoke clashes
    try:
        with ThreadPoolExecutor(8) as pool:
            for _ in range(20):
                _stem.cache_clear()
                assert list(pool.map(tokenize, texts)) == expected
    finally:
        sys.setswitchinterval(normal)


def test_bm25_rewards_repeats_but_with_diminishing_returns():
    word = encode_query("robot")[0][0]

    def weight(text):
        ids, values = encode_document(text)
        return values[ids.index(word)]

    once, twice, thrice = (weight("robot " * n + "x " * (20 - n)) for n in (1, 2, 3))
    assert once < twice < thrice
    assert twice - once > thrice - twice


SOURCES = [
    Chunk("hotel.md", 0, "The limit is **$220** per night in most cities.", "Hotels"),
    Chunk("leave.md", 0, "Parents receive 18 weeks of fully paid leave.", "Leave"),
]


@pytest.mark.parametrize(
    "text, source, quote, verified, cited",
    [
        # formatting differences are fine
        ("The limit is $220.", 1, "the limit is $220 per night", True, 1),
        # right quote, wrong source number: corrected
        ("Leave is 18 weeks.", 1, "receive 18 weeks of fully paid leave", True, 2),
        # source number that does not exist, but real quote
        ("Leave is 18 weeks.", 9, "receive 18 weeks of fully paid leave", True, 2),
        # invented quote
        ("The limit is $220.", 1, "hotels cost up to $220 nightly", False, 1),
        # one word changed inside the quote
        ("The limit is $220.", 1, "the limit is $200 per night", False, 1),
        # real quote, wrong number in the claim
        ("The limit is $250.", 1, "the limit is $220 per night", False, 1),
        # partial words must not match
        ("Limits apply.", 1, "imit is 220 per", False, 1),
        # empty or trivial quotes prove nothing
        ("The limit is high.", 1, "", False, 1),
        ("The limit is high.", 1, "the limit", False, 1),
    ],
)
def test_citation_check(text, source, quote, verified, cited):
    result = check_claim(Claim(text=text, source=source, quote=quote), SOURCES)
    assert result.verified is verified
    assert result.source == cited
    assert bool(result.problem) is not verified
