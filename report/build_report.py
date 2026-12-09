"""Compile the LaTeX report with Tectonic."""

import argparse
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE / "report.tex")
    parser.add_argument("--output", type=Path, default=HERE / "dcn_v2_report.pdf")
    args = parser.parse_args()
    engine = shutil.which("tectonic")
    if engine is None:
        parser.error("Tectonic is required: https://tectonic-typesetting.github.io/")
    source = args.source.resolve()
    build = HERE / ".build"
    build.mkdir(exist_ok=True)
    subprocess.run(
        [engine, "--keep-logs", "--outdir", str(build), str(source)],
        check=True,
        cwd=source.parent,
    )
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(build / source.with_suffix(".pdf").name, output)
    print(output)


if __name__ == "__main__":
    main()
