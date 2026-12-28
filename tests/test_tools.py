"""The three text checks, on inputs whose right answer is known before they run.

Pass criteria: the linter reports exactly the two planted faults; the snippet check accepts a block that is in its file
and rejects a changed one; the citation check accepts a quote on its page and rejects a wrong quote, a wrong page and an
unknown key. The last test reads Sutton & Barto itself, where the text layer prints "different" as "di↵erent"; it is
skipped where refs/ is absent, as in CI."""
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import check_citations  # noqa: E402
import check_snippets  # noqa: E402
import lint_prose  # noqa: E402


def test_lint_reports_the_planted_faults_only(tmp_path, capsys):
    page = tmp_path / "page.qmd"
    page.write_text("# Title\n\nA value — and a state.\n\n- ends with a full stop.\n- does not\n\n```python\nx = '—'\n```\n")
    assert lint_prose.main([str(page)]) == 1
    assert "2 finding(s)" in capsys.readouterr().out


@pytest.mark.parametrize("shown, status", [("    return r + gamma * v", 0), ("    return r + v", 1)])
def test_snippet_must_be_in_its_file(tmp_path, monkeypatch, shown, status):
    monkeypatch.setattr(check_snippets, "ROOT", tmp_path)
    (tmp_path / "scratch.py").write_text("def target(r, v, gamma):\n    return r + gamma * v\n")
    page = tmp_path / "index.qmd"
    page.write_text(f'```{{.python filename="scratch.py"}}\ndef target(r, v, gamma):\n{shown}\n```\n')
    assert check_snippets.main([str(page)]) == status


QUOTE = "a policy is a mapping"


@pytest.mark.parametrize("key, page, quote, failures", [
    ("sb", 59, QUOTE, 0),
    ("sb", 59, "a policy is never a mapping", 1),
    ("sb", 60, QUOTE, 1),          # the text cites p. 59, the row says 60
    ("nobody", 59, QUOTE, 1),
])
def test_citation_row(tmp_path, monkeypatch, key, page, quote, failures):
    source = tmp_path / "source.md"
    source.write_text("Formally, a policy is a map-\nping from states.")
    monkeypatch.setattr(check_citations, "ROOT", tmp_path)
    monkeypatch.setattr(check_citations, "sources", lambda: {"src": (source, 0, None)})
    (tmp_path / "references.bib").write_text("@book{sb,\n}\n")
    (tmp_path / "index.qmd").write_text(f"A policy [@{key}, p. 59].\n")
    (tmp_path / "citations.tsv").write_text(f"{key}\tsrc\t{page}\t{quote}\tpolicy\n")
    assert check_citations.main([tmp_path]) == failures


@pytest.mark.skipif(not ((ROOT / "refs/text/RLbook2020trimmed.pdf").exists() and shutil.which("pdftotext")),
                    reason="needs refs/ and pdftotext")
def test_printed_page_of_the_real_book():
    quote = "choosing different actions in different situations"
    row = ["sutton2018reinforcement", "sb", "47", quote, "claim"]
    keys = {row[0]}
    assert check_citations.check(row, f"[@{row[0]}, p. 47]", keys) == ""
    row[2] = "46"
    assert "quote not on page" in check_citations.check(row, f"[@{row[0]}, p. 46]", keys)
