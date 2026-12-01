"""Generate the book's Colab notebooks. Run with --pilots, --all, or chapter paths."""

import argparse
import hashlib
import json
from pathlib import Path

from colab_ctr import port_ctr
from colab_markdown import Book
from colab_mf import port_matrix_factorization
from colab_recommender import port_recommender
from colab_runtime import prepare_runtime


ROOT = Path(__file__).resolve().parents[1]
REPO = "baixiaokuang/d2l-en"
BRANCH = "master"
PILOTS = (
    Path("chapter_preliminaries/index.md"),
    Path("chapter_preliminaries/ndarray.md"),
    Path("chapter_recommender-systems/mf.md"),
)


def lesson_cells(book, source):
    if source.parent.name != "chapter_recommender-systems" or book.framework(source) != "mxnet":
        return book.cells(source)
    original = (ROOT / source).read_text(encoding="utf-8")
    if source.stem == "mf":
        text = port_matrix_factorization(original)
    elif source.stem in {"ctr", "fm", "deepfm"}:
        text = port_ctr(original, source.stem)
    else:
        text = port_recommender(original, source.stem)
    return book.cells(source, text=text, framework="pytorch")


def notebook(book, source):
    cells = [{"cell_type": kind, "source": text} for kind, text in lesson_cells(book, source)]
    cells = prepare_runtime(source, cells)
    url = f"https://colab.research.google.com/github/{REPO}/blob/{BRANCH}/{source.with_suffix('.ipynb').as_posix()}"
    badge = f"[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)]({url})"
    cells.insert(0, {"cell_type": "markdown", "source": badge})
    seen = set()
    for index, cell in enumerate(cells):
        content = cell["source"]
        if isinstance(content, list):
            content = "".join(content)
        anchor = book.anchor_id(content) if cell["cell_type"] == "markdown" else None
        key = f"{source.as_posix()}:{index}"
        cell_id = anchor or hashlib.sha256(key.encode()).hexdigest()[:16]
        if cell_id in seen:
            raise ValueError(f"Duplicate cell ID {cell_id} in {source}")
        seen.add(cell_id)
        cell.update(id=cell_id, metadata={**cell.get("metadata", {}), "id": cell_id},
                    source=content.strip().splitlines(keepends=True))
        if cell["cell_type"] == "code":
            cell.update(execution_count=None, outputs=[])
    return {
        "cells": cells,
        "metadata": {
            "colab": {"name": source.with_suffix(".ipynb").name},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--pilots", action="store_true", help="Generate the three pilot notebooks")
    modes.add_argument("--all", action="store_true", help="Generate all chapter notebooks and their index")
    parser.add_argument("sources", nargs="*", type=Path, help="Specific chapter Markdown paths")
    parser.add_argument("--check", action="store_true", help="Report stale notebooks without modifying them")
    args = parser.parse_args()
    if args.sources and (args.all or args.pilots):
        parser.error("Choose chapter paths or one generation mode.")
    if not args.sources and not args.all and not args.pilots:
        parser.error("Specify --pilots, --all, or chapter Markdown paths.")
    all_sources = sorted(path.relative_to(ROOT) for path in ROOT.glob("chapter_*/*.md"))
    if args.all:
        sources = all_sources
    elif args.pilots:
        sources = PILOTS
    else:
        sources = [path.resolve().relative_to(ROOT) for path in args.sources]
    book = Book(ROOT, repo=REPO, branch=BRANCH)
    changes = {}
    for source in sources:
        if source not in all_sources:
            parser.error(f"Unknown chapter Markdown file: {source}")
        destination = ROOT / source.with_suffix(".ipynb")
        content = json.dumps(notebook(book, source), indent=1, ensure_ascii=False) + "\n"
        if destination.is_file() and destination.read_text(encoding="utf-8") == content:
            continue
        changes[destination] = content
    if args.all:
        index = ROOT / "notebook-index.md"
        content = book.notebook_index()
        if not index.is_file() or index.read_text(encoding="utf-8") != content:
            changes[index] = content
    if args.all and args.check:
        expected = {ROOT / source.with_suffix(".ipynb") for source in sources}
        extra = sorted(set(ROOT.glob("chapter_*/*.ipynb")) - expected)
        if extra:
            names = "\n".join(str(path.relative_to(ROOT)) for path in extra)
            parser.exit(1, f"Notebooks without a chapter Markdown source:\n{names}\n")
    if args.check and changes:
        names = "\n".join(str(path.relative_to(ROOT)) for path in changes)
        parser.exit(1, f"Stale generated files:\n{names}\n")
    for path, content in changes.items():
        path.write_text(content, encoding="utf-8")
    print(f"{'Checked' if args.check else 'Generated'} {len(sources)} notebooks"
          + (" and their index." if args.all else "."))


if __name__ == "__main__":
    main()
