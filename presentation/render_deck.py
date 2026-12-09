"""Render the local deck offline with WeasyPrint; no browser or JavaScript."""

import argparse
import json
import logging
from pathlib import Path
import subprocess

from pypdf import PdfReader
from weasyprint import CSS, HTML, default_url_fetcher
from weasyprint.text.fonts import FontConfiguration


def embedded_only(url, *args, **kwargs):
    if not url.startswith("data:"):
        raise ValueError("Only embedded data assets are allowed during rendering")
    return default_url_fetcher(url, *args, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("qa_directory", type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    output = source.with_suffix(".pdf")
    qa = args.qa_directory.resolve()
    qa.mkdir(parents=True, exist_ok=True)
    logging.getLogger("weasyprint").setLevel(logging.ERROR)
    css = CSS(string=".reveal{opacity:1!important;transition:none!important}")
    doc = HTML(filename=str(source), url_fetcher=embedded_only).render(
        stylesheets=[css], font_config=FontConfiguration()
    )
    doc.write_pdf(output)
    expected = source.read_text().count('<section class="slide')
    assert len(doc.pages) == expected, (len(doc.pages), expected)
    assert len(PdfReader(output).pages) == expected
    subprocess.run(
        ["pdftoppm", "-scale-to", "1440", "-png", str(output), str(qa / "slide")],
        check=True,
    )
    result = {
        "slides": expected,
        "renderer": "WeasyPrint69/Pango + Poppler",
        "network_requests": "disabled; embedded assets only",
        "javascript_execution": False,
        "html_runtime_verification": "separate static controller test; no browser used",
    }
    (qa / "layout.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
