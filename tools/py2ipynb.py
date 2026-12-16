"""Минимальный конвертер percent-скриптов (jupytext `py:percent`) в .ipynb.

Полноценный jupytext в образе есть, но этот скрипт нужен на хосте: он не требует
зависимостей, кроме стандартной библиотеки, и позволяет держать ноутбук в git
в текстовом виде.

Использование:
    python tools/py2ipynb.py labs/notebooks/lab_01_environment_check.py
    python tools/py2ipynb.py labs/notebooks/*.py --check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

MARKER = "# %%"
MARKDOWN = "# %% [markdown]"


def _split_cells(text: str) -> list[tuple[str, str]]:
    """Делит текст на ячейки по маркерам `# %%`. Возвращает [(kind, source), ...]."""
    cells: list[tuple[str, list[str]]] = []
    kind, buffer = "code", []

    for line in text.splitlines():
        if line.startswith(MARKER):
            if buffer:
                cells.append((kind, buffer))
            kind = "markdown" if line.strip() == MARKDOWN else "code"
            buffer = []
        else:
            buffer.append(line)
    if buffer:
        cells.append((kind, buffer))

    result = []
    for kind, lines in cells:
        source = "\n".join(lines).strip("\n")
        if kind == "markdown":
            cleaned = []
            for line in source.splitlines():
                if line.startswith("# "):
                    cleaned.append(line[2:])
                elif line.strip() == "#":
                    cleaned.append("")
                else:
                    cleaned.append(line.lstrip("#").lstrip())
            source = "\n".join(cleaned).strip("\n")
        if source:
            result.append((kind, source))
    return result


def build_notebook(py_path: Path) -> dict:
    cells = []
    for index, (kind, source) in enumerate(_split_cells(py_path.read_text(encoding="utf-8"))):
        cell = {
            "cell_type": kind,
            "id": f"cell-{index:02d}",
            "metadata": {},
            "source": source.splitlines(keepends=True),
        }
        if kind == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        cells.append(cell)

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.13"},
            "jupytext": {"formats": "ipynb,py:percent"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="percent-скрипты (.py)")
    parser.add_argument("--check", action="store_true", help="только проверить, без записи")
    args = parser.parse_args(argv)

    for raw in args.paths:
        py_path = Path(raw)
        notebook = build_notebook(py_path)
        payload = json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"
        if args.check:
            json.loads(payload)
            print(f"{py_path}: OK, ячеек {len(notebook['cells'])}")
            continue
        ipynb_path = py_path.with_suffix(".ipynb")
        ipynb_path.write_text(payload, encoding="utf-8")
        print(f"{py_path} -> {ipynb_path} (ячеек {len(notebook['cells'])})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
