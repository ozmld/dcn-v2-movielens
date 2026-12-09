"""Check the selected read-only notebook structure, syntax and saved errors."""

from __future__ import annotations

import ast
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]


def main():
    paths = sorted((ROOT / "notebooks").rglob("*.ipynb"))
    if [path.relative_to(ROOT / "notebooks").as_posix() for path in paths] != [
        "results_review.ipynb"
    ]:
        raise ValueError("Only the selected results notebook belongs in this tree")
    code_cells = 0
    for path in paths:
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type != "code":
                continue
            ast.parse(cell.source, filename=f"{path.name}:cell-{index}")
            if any(output.output_type == "error" for output in cell.get("outputs", [])):
                raise ValueError(f"Saved error in {path.name} cell {index}")
            code_cells += 1
    print(f"Validated one selected read-only notebook, {code_cells} Python cells.")


if __name__ == "__main__":
    main()
