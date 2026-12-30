"""The three text checks, on inputs whose right answer is known before they run.

Pass criteria: the linter reports exactly the two planted faults; the snippet check accepts a block that is in its file
and rejects a changed one; the citation check accepts a quote on its page and rejects a wrong quote, a wrong page and an
unknown key. The last test reads Sutton & Barto itself, where the text layer prints "different" as "di↵erent"; it is
skipped where refs/ is absent, as in CI."""
import json
import re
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


def test_reference_pages_agree_with_the_chapters():
    """run.qmd, symbols.qmd and index.qmd are written by hand. Their links, counts and list of failures must be those of the chapters."""
    book = re.findall(r"^ +- chapters/([\w-]+)/index\.qmd", (ROOT / "_quarto.yml").read_text(encoding="utf-8"), re.M)      # a folder that is not listed is work in progress
    names = {name: (ROOT / f"chapters/{name}/index.qmd").read_text(encoding="utf-8") for name in book}
    pages = {n: (ROOT / n).read_text(encoding="utf-8") for n in ("index.qmd", "run.qmd", "symbols.qmd")}
    links = [m for t in pages.values() for m in re.findall(r"\[(?:[Cc]hapter )?(\d\d)\]\(chapters/([\w-]+)/index\.qmd(?:#([\w-]+))?\)", t)]
    assert len(links) > 100
    for label, folder, anchor in links:
        assert folder.startswith(label) and (not anchor or f"{{#{anchor}" in names[folder]), (label, folder, anchor)
    failed = []
    guesses = 0
    came_true = {}
    for folder in names:
        checks = json.loads((ROOT / f"chapters/{folder}/results.json").read_text(encoding="utf-8"))["checks"]
        more = ROOT / f"chapters/{folder}/results.open.json"                # chapter 51 has a second program, and its predictions are called O1, O2, ...
        if more.exists():
            checks = checks + [c | {"kind": "prediction" if "-O" in c["id"] else "correctness"} for c in json.loads(more.read_text(encoding="utf-8"))["checks"]]
        exact, guess = ([c["pass"] for c in checks if c["kind"] == kind] for kind in ("correctness", "prediction"))
        row = next(line for line in pages["run.qmd"].splitlines() if line.startswith(f"| [{folder[:2]}]")).replace("&nbsp;", " ")
        assert f"| {sum(exact)} of {len(exact)} | {f'{sum(guess)} of {len(guess)}' if guess else 'none'} |" in row, row
        failed += [folder[:2]] * guess.count(False)
        guesses += len(guess)
        came_true |= {c["id"] if c["id"].startswith(folder[:2]) else f"{folder[:2]}-{c['id']}": c["pass"] for c in checks if c["kind"] == "prediction"}
    listed = re.findall(r"^\| \[(\d\d)\]", pages["run.qmd"].split("{#sec-failed")[1], re.M)
    assert sorted(listed) == sorted(failed)
    assert all(f"Of {guesses} predictions {len(failed)} were wrong" in pages[p] for p in ("index.qmd", "run.qmd"))
    known = dict(line.split("\t")[:2] for line in (ROOT / "kb/predictions.tsv").read_text(encoding="utf-8").splitlines()[1:])      # new, or known from a trial
    assert known.keys() == came_true.keys()
    new, trial = ([came_true[i] for i in known if known[i] == kind] for kind in ("new", "trial"))
    assert f"it was {new.count(False)} of {len(new)}, and after a trial {trial.count(False)} of {len(trial)}" in pages["index.qmd"]
    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    assert f"Of {guesses} predictions {len(failed)} were wrong: {new.count(False)} of the {len(new)} written before any trial run, and {trial.count(False)} of the {len(trial)} written after one" in readme
    for kind, words in ((new, "no result of this comparison"), (trial, "a trial had shown one, or the notes leave it open")):
        assert f"| {words} | {len(kind)} | {kind.count(False)} | {100 * kind.count(False) / len(kind):.0f} % |" in pages["run.qmd"]
