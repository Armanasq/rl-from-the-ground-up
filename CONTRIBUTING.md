# Contributing

Corrections are welcome. For an error in the text, name the section and, if you have one, the source and its page.

## Set up and render

You need Python 3.10 or later, [uv](https://docs.astral.sh/uv/) and [Quarto](https://quarto.org). CI uses the Quarto
version named in `.github/coursebook.yml`.

```bash
uv sync --extra dev
uv run pytest
uv run python tools/lint_prose.py
uv run python tools/check_snippets.py
uv run --extra dev python tools/check_citations.py    # needs refs/ and pdftotext
quarto render                                         # the book, in _book/
pytest tests/test_browser.py                          # the interactive parts, after rendering; needs playwright and Chrome
```

## A chapter

```text
chapters/NN-name/
  index.qmd      the text
  scratch.py     the method, written from an empty file
  figures.py     makes the figures and media
  validate.py    the checks and experiments
  exercise.py    the reader's exercise
  solutions.py   its solution, checked by validate.py and printed in the text
  world.js       the interactive parts, if any; they read data/ and hold no rules of their own
  results.json   what validate.py measured
  data/          small files the page reads, if any
  figures/
  media/
```

A chapter is complete when it has

- learning objectives and prerequisites
- the idea explained and the mathematics derived
- literature with inline citations
- an implementation built step by step
- figures and demonstrations
- verification of the code and experiments that can be run again
- limitations, trade-offs and failure cases
- exercises and references
- its row in `run.qmd`, its failed predictions there, and its terms in `symbols.qmd`

## Checks

Each check in `validate.py` is registered as one of two kinds.

| Kind | Meaning | When it fails |
|---|---|---|
| `correctness` | the code computes what it claims | `validate.py` exits with status 1 and CI stops |
| `prediction` | what we expected an experiment to show | exit status stays 0 and the failure stays on the page |

- a correctness check compares with a value our code did not produce, such as a hand calculation or $v=(I-\gamma P)^{-1}r$
- it tests a part (a target, an advantage, a gradient, a table). A training return is not evidence that code is right
- write the threshold and its reason before the run. It does not change after the result is known
- a smoke run uses the same code and data in a small amount and comes before the full run

## Citations

- cite a claim, equation or result where it appears, as `[@key, p. 59]`, with the printed page
- add the entry to `references.bib`, the only bibliography
- open the passage before citing it. A search result only says where to look
- record a citation you added or re-read in the chapter's `citations.tsv` (format in `tools/check_citations.py`)
- say which statements are established, which come from a paper and which are ours

## Reused material

- MIT and Apache code may be reused, with its copyright and licence notice
- copy nothing from a source without a licence, or with a non-commercial or share-alike licence
- do not copy figures from books or papers. Draw your own and cite the source of the data or idea
- list any file with other terms in [LICENSE-docs.md](LICENSE-docs.md)

## Writing

- plain and specific, no filler or praise words
- no full stop at the end of a list item
- few dashes and colons

`tools/lint_prose.py` catches part of this.

## The theme

Never edit `_extensions/coursebook/`, which an update replaces. Changes of look go in a `course.css` listed in `_quarto.yml`.
