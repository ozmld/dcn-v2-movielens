"""Build a self-contained research presentation from its text and saved results."""

import base64
import csv
import html
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / "results"
INK, MUTED, ACCENT, LINE = "#252126", "#817777", "#7A1C34", "#DAD2CB"


def rows(family, filename):
    with (RESULTS / family / filename).open(newline="") as source:
        return list(csv.DictReader(source))


def number(value, digits=6, signed=False):
    spec = f"{'+' if signed else ''}.{digits}f"
    return format(float(value), spec).replace("-", "−").replace(".", ",")


def text(x, y, value, size=30, color=INK, anchor="start", weight=400):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{html.escape(str(value))}</text>'


def line(x1, y1, x2, y2, color=LINE, width=2):
    return (
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>'
    )


def circle(x, y, radius=12, color=ACCENT):
    return f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{color}"/>'


def svg(content, label):
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1728 580" role="img" aria-label="'
        + html.escape(label)
        + '">'
        + "".join(content)
        + "</svg>"
    )


def axes(content, minimum, maximum, ticks, label, left=530, right=1460):
    def position(value):
        return left + (float(value) - minimum) / (maximum - minimum) * (right - left)

    for value in ticks:
        x = position(value)
        content.append(line(x, 68, x, 485, INK if value == 0 else LINE, 2 if value == 0 else 1))
        content.append(
            text(
                x,
                535,
                number(
                    value, 4 if any(abs(t * 1000 - round(t * 1000)) > 1e-8 for t in ticks) else 3
                ),
                27,
                MUTED,
                "middle",
            )
        )
    content.append(text(left, 28, label, 25, MUTED))
    return position


def architectures():
    family = "replication_ema"
    summaries = {r["name"]: r for r in rows(family, "summary.csv") if r["group"] == "all"}
    seeds = rows(family, "per_seed.csv")
    content = []
    x = axes(
        content,
        0.3058,
        0.3140,
        [0.306, 0.308, 0.310, 0.312, 0.314],
        "LogLoss, меньше лучше",
        530,
        1450,
    )
    labels = [
        ("MLP", "mlp_ema"),
        ("DCN V1", "dcn_v1_ema"),
        ("DCN V2", "v2_ema"),
        ("DCN-Mix", "mix_ema"),
    ]
    for index, (label, name) in enumerate(labels):
        y = 110 + index * 110
        color = ACCENT if name == "v2_ema" else INK
        content.append(text(0, y + 13, label, 45, color, weight=500))
        seed_rows = sorted(
            (r for r in seeds if r["name"] == name and r["group"] == "all"),
            key=lambda r: int(r["seed"]),
        )
        for offset, row in zip([-13, 0, 13], seed_rows):
            content.append(circle(x(row["logloss"]), y + offset, 6, "#B5A7A5"))
        content.append(circle(x(summaries[name]["logloss_mean"]), y, 14, color))
        content.append(
            text(1720, y + 12, number(summaries[name]["logloss_mean"]), 40, color, "end", 500)
        )
    content.append(text(0, 577, "Малые точки: отдельные запуски. Крупные: среднее", 23, MUTED))
    return svg(content, "Test LogLoss четырёх архитектур с EMA, отдельные сиды и среднее")


def forest(family, baseline, variants, minimum, maximum, ticks, label):
    comparisons = rows(family, "comparisons.csv")
    content = []
    x = axes(content, minimum, maximum, ticks, label)
    points = [(baseline, 0.0, None, None, False)]
    for name, model, highlight in variants:
        row = next(r for r in comparisons if r["model_a"] == model)
        low, high = (
            (row["adjusted_low"], row["adjusted_high"])
            if row["adjusted_low"]
            else (row["ci95_low"], row["ci95_high"])
        )
        points.append((name, float(row["mean_logloss_delta"]), float(low), float(high), highlight))
    for index, (name, mean, low, high, highlight) in enumerate(points):
        y = 115 + index * 145
        color = ACCENT if highlight else (MUTED if index == 0 else INK)
        content.append(text(0, y + 12, name, 39, color, weight=500 if highlight else 400))
        if low is not None:
            content.append(line(x(low), y, x(high), y, color, 4))
            for edge in [low, high]:
                content.append(line(x(edge), y - 10, x(edge), y + 10, color, 3))
        content.append(circle(x(mean), y, 14, color))
        content.append(
            text(
                1720,
                y + 12,
                "Контроль" if index == 0 else number(mean, signed=True),
                37 if index else 29,
                color,
                "end",
                500 if highlight else 400,
            )
        )
    correction = (
        "Номинальные 95% ДИ" if family == "layer_ranks" else "ДИ с поправкой на 3 сравнения"
    )
    content.append(text(1720, 577, correction, 23, MUTED, "end"))
    return svg(content, label + ". Точки: средняя разница. Отрезки: доверительные интервалы.")


def splits():
    content = []
    x = axes(
        content,
        0.3057,
        0.3143,
        [0.306, 0.308, 0.310, 0.312, 0.314],
        "Test LogLoss, меньше лучше",
        500,
        1670,
    )
    data = rows("dropout_splitcheck", "per_seed.csv")
    content += [
        circle(500, 573, 7, MUTED),
        text(518, 580, "Без dropout", 24, MUTED),
        circle(800, 573, 7, ACCENT),
        text(818, 580, "С dropout", 24, ACCENT),
    ]
    for group_index, split in enumerate([2027, 2028]):
        content.append(text(0, 170 + group_index * 245, split, 58, INK, weight=500))
        for seed_index, seed in enumerate([42, 43, 44]):
            y = 105 + group_index * 245 + seed_index * 61
            # Each segment is one paired training seed, without averaging.
            selected = {
                r["name"]: float(r["logloss"])
                for r in data
                if int(r["split_seed"]) == split and int(r["seed"]) == seed and r["group"] == "all"
            }
            left, right = x(selected["element_0.1_ema"]), x(selected["v2_ema"])
            content.append(text(270, y + 9, f"seed {seed}", 27, MUTED))
            content += [
                line(left, y, right, y, "#B5A7A5", 3),
                circle(right, y, 9, MUTED),
                circle(left, y, 12, ACCENT),
            ]
    return svg(content, "Шесть парных сравнений LogLoss на разбиениях 2027 и 2028")


def inline_css(path):
    def replace(match):
        asset = path.parent / match[1]
        mime = "font/woff2" if asset.suffix == ".woff2" else "font/otf"
        payload = base64.b64encode(asset.read_bytes()).decode("ascii")
        return f'url("data:{mime};base64,{payload}")'

    return re.sub(r'url\("([^"]+)"\)', replace, path.read_text())


def build():
    charts = {
        "architectures": architectures(),
        "layers": forest(
            "layer_ranks",
            "32 / 32",
            [("48 / 16", "rank_48_16", False), ("16 / 48", "rank_16_48", False)],
            -0.001,
            0.001,
            [-0.001, 0, 0.001],
            "ΔLogLoss к 32/32, меньше лучше",
        ),
        "experts": forest(
            "expert_ranks",
            "16 / 16 / 16 / 16",
            [
                ("8 / 8 / 24 / 24", "hetero_8_8_24_24", True),
                ("8 / 8 / 16 / 32", "hetero_8_8_16_32", False),
            ],
            -0.0016,
            0.00085,
            [-0.0015, -0.001, -0.0005, 0, 0.0005],
            "ΔLogLoss к равномерному Mix, меньше лучше",
        ),
        "dropout": forest(
            "embedding_dropout",
            "Без dropout",
            [("Координаты", "element_0.1_ema", True), ("Целые поля", "field_0.05_ema", False)],
            -0.00245,
            0.0009,
            [-0.002, -0.001, 0],
            "ΔLogLoss к V2 с EMA, меньше лучше",
        ),
        "splits": splits(),
    }
    source = (ROOT / "src/slides.html").read_text()
    for name, chart in charts.items():
        source = source.replace(
            f'<div class="chart" data-chart="{name}"></div>',
            f'<div class="chart" data-chart="{name}">{chart}</div>',
        )
    slides = re.findall(r"<section\b.*?</section>", source, re.S)
    assert len(slides) == 10
    for index, slide in enumerate(slides):
        slides[index] = slide.replace(
            "</section>", '<footer class="foot">DCN V2 · MovieLens-1M</footer></section>'
        )
    document = (
        '<!doctype html><html lang="ru"><head><meta charset="utf-8"><title>DCN V2 — Авербух, Эйдлин</title><style>'
        + inline_css(ROOT / "src/recsys.css")
        + "</style></head><body>"
        + "\n".join(slides)
        + "</body></html>"
    )
    target = ROOT / "DCN_V2.html"
    target.write_text(document)
    return target


if __name__ == "__main__":
    print(build())
