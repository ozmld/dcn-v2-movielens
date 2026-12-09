"""Build the team's self-contained HTML deck from the supplied design system."""

import base64
import html
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent


def data_url(path: Path, mime: str) -> str:
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{payload}"


def inline_css(path: Path) -> str:
    def replace(match: re.Match) -> str:
        asset = path.parent / match[1]
        mime = "font/woff2" if asset.suffix == ".woff2" else "font/otf"
        return f'url("{data_url(asset, mime)}")'

    return re.sub(r'url\("([^"]+)"\)', replace, path.read_text())


def build() -> Path:
    source = (ROOT / "src/slides.html").read_text()
    slides = re.findall(r'<section\b.*?</section>', source, re.S)
    assert len(slides) == 10
    output = []
    for index, slide in enumerate(slides, 1):
        opening = slide[:slide.index(">") + 1]
        attrs = dict(re.findall(r'([\w-]+)="([^"]*)"', opening))
        header = ""
        if "title" not in attrs.get("class", "").split():
            header = '<header class="top"><span class="mg">С/М</span>'
            header += f'<span class="eyebrow">{html.escape(attrs.get("data-part", ""))}</span>'
            if attrs.get("data-tag"):
                header += f'<span class="self">{html.escape(attrs["data-tag"])}</span>'
            header += "</header>"
        footer = '<footer class="foot"><span>DCN V2 · MovieLens-1M</span>'
        footer += f'<span class="pg">{index:02} / {len(slides):02}</span></footer>'
        slide = slide.replace(opening, opening + header, 1)
        slide = slide.replace("</section>", footer + "</section>")
        slide = re.sub(
            r'src="(assets/[^"]+)"',
            lambda m: f'src="{data_url(ROOT / m[1], "image/svg+xml")}"',
            slide,
        )
        output.append(slide)
    css = inline_css(ROOT / "theme/deck.css") + inline_css(ROOT / "src/recsys.css")
    title = "DCN V2 — Авербух, Эйдлин"
    document = f'<!doctype html><html lang="ru"><head><meta charset="utf-8"><title>{title}</title><style>{css}</style></head><body>'
    document += "\n".join(output) + "</body></html>"
    target = ROOT / "DCN_V2_moskovka.html"
    target.write_text(document)
    return target


if __name__ == "__main__":
    print(build())
