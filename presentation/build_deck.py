"""Build the self-contained C-direction deck from saved experimental results."""

import base64
import csv
import html
import json
import math
from pathlib import Path
import random
import re

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / "results"
FG, MUTED, ACCENT, LINE = "#E3F3EB", "#A8CDCB", "#C2F2DB", "#37666B"
LIGHT = {"fg": "#052B31", "muted": "#3F6667", "accent": "#0B6A71", "line": "#A0C2BC"}
DARK = {"fg": FG, "muted": MUTED, "accent": ACCENT, "line": LINE}


def rows(family, filename):
    with (RESULTS / family / filename).open(newline="") as source:
        return list(csv.DictReader(source))


def summary(family, name, split=2026):
    return next(
        r
        for r in rows(family, "summary.csv")
        if r["name"] == name and r["group"] == "all" and int(r["split_seed"]) == split
    )


def comparison(family, name, split=2026):
    return next(
        r
        for r in rows(family, "comparisons.csv")
        if r["model_a"] == name and int(r["split_seed"]) == split
    )


def number(value, digits=6, signed=False):
    return (
        format(float(value), f"{'+' if signed else ''}.{digits}f")
        .replace("-", "−")
        .replace(".", ",")
    )


def text(x, y, value, size=32, color=FG, weight=400, anchor="start", font="Manrope"):
    return f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{html.escape(str(value))}</text>'


def line(x1, y1, x2, y2, color=LINE, width=2):
    return (
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>'
    )


def rect(x, y, width, height, color, radius=0):
    return f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{color}" rx="{radius}"/>'


def dot(x, y, color=ACCENT, radius=13):
    return f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{color}"/>'


def svg(elements, label, width=1728, height=600):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(label)}">'
        + "".join(elements)
        + "</svg>"
    )


def interval(elements, x, y, row, color=ACCENT):
    low = row["adjusted_low"] or row["ci95_low"]
    high = row["adjusted_high"] or row["ci95_high"]
    left, right = x(float(low)), x(float(high))
    elements.append(line(left, y, right, y, color, 5))
    elements.extend(line(edge, y - 10, edge, y + 10, color, 3) for edge in [left, right])
    elements.append(dot(x(float(row["mean_logloss_delta"])), y, color))


def axis(elements, left, right, top, bottom, minimum, maximum, ticks, palette=DARK):
    def position(value):
        return left + (float(value) - minimum) / (maximum - minimum) * (right - left)

    digits = 4 if any(abs(t * 1000 - round(t * 1000)) > 1e-8 for t in ticks) else 3
    for value in ticks:
        px = position(value)
        elements.append(
            line(
                px,
                top,
                px,
                bottom,
                palette["muted"] if value == 0 else palette["line"],
                2 if value == 0 else 1,
            )
        )
        elements.append(
            text(px, bottom + 48, number(value, digits), 26, palette["muted"], anchor="middle")
        )
    return position


def cover_matrix():
    values = json.loads((ROOT / "assets/cross_blocks.json").read_text())["values"]
    low, high = min(map(min, values)), max(map(max, values))
    content = []
    angle = math.radians(-8)

    def rotate(x, y):
        return (
            350 + (x - 350) * math.cos(angle) - (y - 350) * math.sin(angle),
            350 + (x - 350) * math.sin(angle) + (y - 350) * math.cos(angle),
        )

    for i, row in enumerate(values):
        for j, value in enumerate(row):
            shade = ((value - low) / (high - low)) ** 0.52
            color = (
                "rgb("
                + ",".join(
                    str(round(a + (b - a) * shade)) for a, b in zip((11, 65, 73), (194, 242, 219))
                )
                + ")"
            )
            x, y = 60 + j * 98, 60 + i * 98
            points = [rotate(x, y), rotate(x + 88, y), rotate(x + 88, y + 88), rotate(x, y + 88)]
            path = "M " + " L ".join(f"{a:.3f} {b:.3f}" for a, b in points) + " Z"
            content.append(f'<path d="{path}" fill="{color}"/>')
    return svg(content, "Средние модули весов первого cross-слоя, блоки 30 на 30", 700, 700)


def ranking():
    content = []
    p = LIGHT
    paper = {"MLP": 0.3201, "V1": 0.3197, "V2": 0.3170, "Mix": 0.3160}
    mapping = [("MLP", "mlp_ema"), ("V1", "dcn_v1_ema"), ("V2", "v2_ema"), ("Mix", "mix_ema")]
    actual = {
        label: float(summary("replication_ema", name)["logloss_mean"]) for label, name in mapping
    }
    for column, (title, data, winner) in enumerate(
        [("Статья", paper, "Mix"), ("Наша реализация", actual, "V2")]
    ):
        offset = column * 890
        content.append(text(offset, 34, title, 43, p["fg"], 500))
        x = axis(
            content, offset + 190, offset + 540, 96, 460, -0.0012, 0.0064, [0, 0.003, 0.006], p
        )
        for index, (label, _) in enumerate(mapping):
            y = 135 + index * 99
            value = data[label] - data["V2"]
            color = p["accent"] if label == winner else p["muted"]
            content.extend(
                [
                    text(offset, y + 12, label, 39, color, 600 if label == winner else 400),
                    dot(x(value), y, color, 15 if label == winner else 10),
                    text(
                        offset + 800,
                        y + 12,
                        number(value, 4 if column == 0 else 6, signed=True),
                        31,
                        color,
                        anchor="end",
                    ),
                ]
            )
    content.append(text(0, 583, "Разница LogLoss со своей V2. Меньше лучше", 28, p["muted"]))
    return svg(
        content, "Порядок архитектур в статье и нашей реализации относительно собственной V2"
    )


def protocol():
    c = [
        text(0, 90, "739 012", 106, FG, 500),
        text(0, 143, "взаимодействий после фильтрации", 31, MUTED),
        text(1260, 74, "Сиды обучения", 29, MUTED),
        text(1260, 132, "42 / 43 / 44", 48, FG, 500),
    ]
    x = 0
    for width, color, title, part in [
        (1280, ACCENT, "80%", "train"),
        (160, "#79B2B4", "10%", "validation"),
        (160, "#36717A", "10%", "test"),
    ]:
        c.append(rect(x, 235, width, 145, color))
        ink = "#052B31" if color != "#36717A" else FG
        c.extend([text(x + 24, 296, title, 48, ink, 500), text(x + 24, 344, part, 23, ink)])
        x += width
    for xpos, title, body in [
        (0, "Adam", "lr 0,001, batch 128"),
        (610, "До 20 эпох", "early stopping по validation"),
        (1210, "EMA 0,9999", "ранги слоёв без EMA"),
    ]:
        c.extend([text(xpos, 485, title, 37, FG, 500), text(xpos, 537, body, 27, MUTED)])
    return svg(c, "Данные и общий протокол экспериментов: 80/10/10 и три сида")


def layers():
    c = [
        text(0, 28, "Ранги двух слоёв", 28, MUTED),
        text(790, 28, "Разница LogLoss к 32/32", 28, MUTED),
    ]
    x = axis(c, 790, 1460, 80, 480, -0.001, 0.001, [-0.001, 0, 0.001])
    for i, (first, second, name) in enumerate(
        [(32, 32, "rank_32_32"), (48, 16, "rank_48_16"), (16, 48, "rank_16_48")]
    ):
        y = 140 + i * 145
        width = 540
        one = width * first / 64
        c.extend(
            [
                rect(0, y - 38, one, 76, "#79B2B4", 8),
                rect(one + 5, y - 38, width - one, 76, "#C2F2DB", 8),
                text(one / 2, y + 12, first, 36, "#052B31", 500, "middle"),
                text(one + 5 + (width - one) / 2, y + 12, second, 36, "#052B31", 500, "middle"),
            ]
        )
        if i == 0:
            c.extend([dot(x(0), y, MUTED), text(1715, y + 10, "Контроль", 28, MUTED, anchor="end")])
        else:
            row = comparison("layer_ranks", name)
            interval(c, x, y, row, FG)
            c.append(
                text(
                    1715,
                    y + 10,
                    number(row["mean_logloss_delta"], signed=True),
                    31,
                    FG,
                    anchor="end",
                )
            )
    c.append(text(1715, 590, "Номинальные 95% интервалы", 24, MUTED, anchor="end"))
    return svg(c, "Три перераспределения ранга при одинаковом числе параметров")


def experts():
    c = [
        text(0, 28, "Внутренняя ширина четырёх экспертов", 29, MUTED),
        text(1715, 28, "Test LogLoss", 29, MUTED, anchor="end"),
    ]
    colors = ["#487F85", "#79B2B4", "#9BCCCA", "#C2F2DB"]
    variants = [
        ([16, 16, 16, 16], "mix_ema"),
        ([8, 8, 24, 24], "hetero_8_8_24_24"),
        ([8, 8, 16, 32], "hetero_8_8_16_32"),
    ]
    for i, (widths, name) in enumerate(variants):
        y = 145 + i * 135
        x = 0
        for width, color in zip(widths, colors):
            w = 1000 * width / 64
            c.extend(
                [
                    rect(x, y - 42, w - 7, 84, color, 8),
                    text(x + (w - 7) / 2, y + 12, width, 37, "#052B31", 500, "middle"),
                ]
            )
            x += w
        value = summary("expert_ranks", name)["logloss_mean"]
        c.append(text(1715, y + 18, number(value), 59, ACCENT if i == 1 else MUTED, 500, "end"))
    row = comparison("expert_ranks", "hetero_8_8_24_24")
    c.extend(
        [
            text(0, 570, "8/8/24/24 лучше на трёх сидах", 35, ACCENT, 500),
            text(
                1715,
                570,
                "Разница " + number(row["mean_logloss_delta"], signed=True),
                31,
                ACCENT,
                anchor="end",
            ),
        ]
    )
    return svg(c, "Сравнение трёх распределений внутренней ширины экспертов Mix")


def dropout():
    c = [
        text(0, 28, "Схема обнуления 30-мерного эмбеддинга", 27, MUTED),
        text(870, 28, "Разница LogLoss к V2 с EMA", 27, MUTED),
    ]
    x = axis(c, 870, 1500, 90, 480, -0.0025, 0.001, [-0.002, -0.001, 0])
    masked = set(random.Random(42).sample(range(30), 3))
    for i, (label, name) in enumerate(
        [("Координаты, p = 0,1", "element_0.1_ema"), ("Целое поле, p = 0,05", "field_0.05_ema")]
    ):
        y = 170 + i * 230
        c.append(text(0, y - 60, label, 37, FG, 500))
        for j in range(30):
            off = i == 1 or j in masked
            c.append(rect(j * 24, y - 22.5, 19, 45, "#17464D" if off else ACCENT, 3))
        row = comparison("embedding_dropout", name)
        interval(c, x, y, row, ACCENT if i == 0 else MUTED)
        c.append(
            text(
                1715,
                y + 12,
                number(row["mean_logloss_delta"], signed=True),
                37,
                ACCENT if i == 0 else MUTED,
                500,
                "end",
            )
        )
    c.append(text(0, 562, "Во втором случае показано отключённое поле", 25, MUTED))
    c.append(text(1715, 590, "ДИ с поправкой на 3 сравнения", 24, MUTED, anchor="end"))
    return svg(c, "Поэлементный dropout и dropout поля: операция и измеренная разница качества")


def stability():
    c = [
        text(0, 205, "9/9", 137, ACCENT, 500),
        text(0, 275, "пар сидов улучшили", 32, FG),
        text(0, 319, "LogLoss", 32, FG),
        text(650, 28, "Разница LogLoss к контролю", 28, MUTED),
    ]
    x = axis(c, 800, 1500, 90, 480, -0.0025, 0, [-0.002, -0.001, 0])
    for i, split in enumerate([2026, 2027, 2028]):
        y = 140 + i * 145
        family = "embedding_dropout" if split == 2026 else "dropout_splitcheck"
        row = comparison(family, "element_0.1_ema", split)
        c.extend([text(580, y + 12, split, 42, FG, 500)])
        interval(c, x, y, row, ACCENT)
        c.append(
            text(
                1715,
                y + 12,
                number(row["mean_logloss_delta"], signed=True),
                29,
                MUTED,
                anchor="end",
            )
        )
    c.append(text(1715, 590, "ДИ: поправки внутри каждой серии", 24, MUTED, anchor="end"))
    return svg(c, "Сохранение выигрыша по LogLoss на трёх разбиениях MovieLens")


def inline_css(path):
    def replace(match):
        asset = path.parent / match[1]
        mime = "font/ttf" if asset.suffix == ".ttf" else "font/otf"
        payload = base64.b64encode(asset.read_bytes()).decode("ascii")
        return f'url("data:{mime};base64,{payload}")'

    return re.sub(r'url\("([^"]+)"\)', replace, path.read_text())


def build():
    visuals = {
        "cover_matrix": cover_matrix(),
        "ranking": ranking(),
        "protocol": protocol(),
        "layers": layers(),
        "experts": experts(),
        "dropout": dropout(),
        "stability": stability(),
    }
    for name in ["mechanism", "architecture"]:
        visuals[name] = (ROOT / "assets" / f"{name}.svg").read_text()
    source = (ROOT / "src/slides.html").read_text()
    for key, value in visuals.items():
        source = source.replace("{{" + key + "}}", value)
    assert len(re.findall(r"<section\b", source)) == 10
    assert not re.search(r"\{\{\w+\}\}", source)
    styles = (ROOT / "src/viewport-base.css").read_text() + inline_css(ROOT / "src/recsys.css")
    runtime = (ROOT / "src/runtime.js").read_text()
    controls = '<nav class="deck-controls" aria-label="Номер слайда"></nav><div class="edit-hotzone"></div><button class="edit-toggle" title="Править текст (E)">Править</button><aside class="notes-panel" aria-live="polite"></aside>'
    document = (
        '<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DCN V2 — Авербух, Эйдлин</title><style>'
        + styles
        + '</style></head><body><div class="deck-viewport"><main class="deck-stage">'
        + source
        + "</main></div>"
        + controls
        + "<script>"
        + runtime
        + "</script></body></html>"
    )
    target = ROOT / "DCN_V2.html"
    target.write_text(document)
    return target


if __name__ == "__main__":
    print(build())
