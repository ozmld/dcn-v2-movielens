"""Validate notebook structure and Python syntax without rerunning historical experiments."""

from __future__ import annotations

from pathlib import Path
import ast

import nbformat

ROOT = Path(__file__).resolve().parents[1]


def main():
    paths = sorted((ROOT / "notebooks").rglob("*.ipynb"))
    if not paths:
        raise ValueError("No notebooks found")
    cells_checked = 0
    for path in paths:
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type != "code":
                continue
            # Historical notebooks use ordinary Python plus occasional IPython commands.
            source = cell.source
            if any(line.lstrip().startswith(("%", "!")) for line in source.splitlines()):
                continue
            ast.parse(source, filename=f"{path.relative_to(ROOT)}:cell-{index}")
            cells_checked += 1
            if any(output.output_type == "error" for output in cell.get("outputs", [])):
                raise ValueError(f"Saved error output in {path.relative_to(ROOT)} cell {index}")
    print(f"Validated {len(paths)} notebooks; parsed {cells_checked} Python cells.")
    print("Historical notebooks were not re-executed.")


if __name__ == "__main__":
    main()
