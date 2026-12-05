"""Формирование отчёта. Запуск из main.py с параметром --report."""

from io import BytesIO
from math import ceil, floor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)


INK = colors.HexColor("#212832")
ACCENT = colors.HexColor("#244463")
MUTED = colors.HexColor("#4A5564")
LINE = colors.HexColor("#D4DBE3")
WIDTH = A4[0] - 100


def register_fonts():
    font_manager = matplotlib.font_manager
    for name, weight in (("Lab", "normal"), ("LabBold", "bold")):
        font = font_manager.FontProperties(family="DejaVu Sans", weight=weight)
        pdfmetrics.registerFont(TTFont(name, font_manager.findfont(font)))
    pdfmetrics.registerFontFamily("Lab", normal="Lab", bold="LabBold")


def page_number(canvas, doc):
    canvas.setStrokeColor(LINE)
    canvas.line(50, 42, A4[0] - 50, 42)
    canvas.setFillColor(MUTED)
    canvas.setFont("Lab", 8)
    canvas.drawString(50, 29, "Вычислительная математика · Лабораторная работа № 3")
    canvas.drawRightString(A4[0] - 50, 29, str(doc.page))


def make_table(rows, widths, padding=4, highlight_methods=False):
    table = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Lab"),
        ("FONTNAME", (0, 0), (-1, 0), "LabBold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("TEXTCOLOR", (0, 0), (-1, -1), INK),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DEE8F1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F6F9")]),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, LINE),
        ("LINEBELOW", (0, -1), (-1, -1), 0.6, LINE),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), padding),
        ("BOTTOMPADDING", (0, 0), (-1, -1), padding),
    ]))
    if highlight_methods:
        table.setStyle(TableStyle([
            ("FONTNAME", (0, 1), (0, -1), "LabBold"),
            ("TEXTCOLOR", (0, 1), (0, -1), ACCENT),
        ]))
    return table


def figure_image(fig, height):
    buffer = BytesIO()
    fig.savefig(buffer, dpi=190)
    plt.close(fig)
    buffer.seek(0)
    return Image(buffer, width=WIDTH, height=height)


def intersections_figure(entries):
    fig, ax = plt.subplots(figsize=(7.1, 2.9), layout="constrained")
    xlim, ylim = (-3.35, 2.55), (-5.65, 6.55)
    xx, yy = np.meshgrid(np.linspace(*xlim, 850), np.linspace(*ylim, 850))
    first = ax.contour(xx, yy, xx**7 - 5*xx**2*yy**4 + 1510,
                       levels=[0], colors=["#21619b"], linewidths=1.3)
    second = ax.contour(xx, yy, yy**3 - 3*xx**4*yy - 105,
                        levels=[0], colors=["#ae641b"], linewidths=1.3)
    points = np.array([ref for _, _, ref in entries])
    crossings = ax.scatter(*points.T, color="#9b2451", s=65,
                           edgecolors="white", linewidths=1.1, zorder=5)
    offsets = [(12, 14), (3, -18), (-14, 14), (14, 14), (-19, -15)]
    for i, (point, offset) in enumerate(zip(points, offsets), 1):
        ax.annotate(f"P{i}", point, xytext=offset, textcoords="offset points",
                    ha="center", va="center", fontsize=9, fontweight="bold", color="#6b1a3b",
                    bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#dabcc9"},
                    arrowprops={"arrowstyle": "-", "color": "#9b2451", "lw": 0.9},
                    zorder=6)
    ax.legend([first.legend_elements()[0][0], second.legend_elements()[0][0], crossings],
              ["Первое уравнение", "Второе уравнение", "Точки пересечения"],
              loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=8,
              frameon=False)
    ax.set(xlim=xlim, ylim=ylim, xlabel="x", ylabel="y")
    ax.tick_params(labelsize=8)
    ax.grid(True, alpha=0.25)
    return figure_image(fig, WIDTH * 2.9 / 7.1)


def convergence_figure(all_results):
    fig, axes = plt.subplots(4, 2, figsize=(7.1, 8.6), layout="constrained")
    palette = ("#526277", "#ae641b", "#21619b", "#7346a4", "#237353", "#a53752")
    linestyles = ("-", "-", "-", "--", "-.", ":")
    markers = ("o", "s", "^", "v", "D", "x")
    for ax, (problem, results, _) in zip(axes.flat, all_results):
        for i, (name, result) in enumerate(results.items()):
            n = range(1, result.iterations + 1) if i == 0 else range(result.iterations + 1)
            ax.semilogy(n, np.maximum(result.residuals, 1e-16), marker=markers[i],
                        markersize=2.8, markerfacecolor="none", linewidth=1.05, color=palette[i],
                        linestyle=linestyles[i], label=name)
        ax.axhline(problem.eps, color="#aaa", linestyle="--", linewidth=0.8)
        ax.set_title(problem.name, fontsize=9)
        ax.tick_params(labelsize=7)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.grid(True, alpha=0.22, linewidth=0.6)

    for ax in axes[-1]:
        ax.set_xlabel("Номер итерации", fontsize=8)
    fig.supylabel("Невязка, ‖F‖∞", fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False,
               prop={"size": 7.6, "weight": "bold"}, labelcolor="#244463")
    return figure_image(fig, WIDTH * 8.6 / 7.1)


def save_report(output, all_results, infinity, intervals):
    register_fonts()
    doc = SimpleDocTemplate(str(output), pagesize=A4, leftMargin=44, rightMargin=44,
                            topMargin=46, bottomMargin=58,
                            title="Лабораторная работа № 3. Нелинейные уравнения и системы")
    styles = {
        "title": ParagraphStyle("title", fontName="LabBold", fontSize=22, leading=28,
                                textColor=INK, spaceAfter=12),
        "heading": ParagraphStyle("heading", fontName="LabBold", fontSize=15, leading=20,
                                  textColor=ACCENT, spaceAfter=9, spaceBefore=5),
        "sub": ParagraphStyle("sub", fontName="LabBold", fontSize=11, leading=15,
                              textColor=ACCENT, spaceBefore=7, spaceAfter=5),
        "body": ParagraphStyle("body", fontName="Lab", fontSize=10.4, leading=15.3,
                               textColor=INK, spaceAfter=7),
        "math": ParagraphStyle("math", fontName="Lab", fontSize=10.3, leading=16.5,
                               textColor=INK, leftIndent=16, spaceAfter=7),
        "note": ParagraphStyle("note", fontName="Lab", fontSize=8.8, leading=12,
                               textColor=MUTED, spaceAfter=5),
        "caption": ParagraphStyle("caption", fontName="Lab", fontSize=9, leading=13,
                                  textColor=MUTED, spaceBefore=4, alignment=TA_CENTER),
    }
    story = []

    def p(value, style="body"):
        story.append(Paragraph(value, styles[style]))

    def table(rows, widths, padding=4, highlight_methods=False):
        story.append(make_table(rows, widths, padding, highlight_methods))
        story.append(Spacer(1, 7))

    def method(name, explanation):
        p(f'<font name="LabBold" color="#244463">{name}.</font> {explanation}')

    def scalar_results(entry, padding=4):
        _, results, ref = entry
        is_scalar = np.ndim(ref) == 0
        rows = [("Метод", "Ит.", "x" if is_scalar else "(x; y)", "Невязка")]
        for method, result in results.items():
            coordinates = "; ".join(f"{c:.9f}" for c in np.atleast_1d(result.value))
            if not is_scalar:
                coordinates = f"({coordinates})"
            rows.append((method, str(result.iterations), coordinates, f"{result.residuals[-1]:.2e}"))
        table(rows, [163, 40, 190, WIDTH - 393], padding, highlight_methods=True)

    p("Лабораторная работа № 3", "title")
    p("Нелинейные уравнения и системы", "heading")
    p("1. Численные методы", "heading")
    method("Половинное деление", "Сохраняем половину интервала со сменой знака.")
    method("Простая итерация", "Повторяем x<sub>n+1</sub> = φ(x<sub>n</sub>). "
           "Сходимость обосновываем тем, что φ сохраняет интервал и |φ′| ≤ q &lt; 1.")
    method("Ньютон и модифицированный Ньютон", "Для уравнения используем поправку "
           "−f(x)/f′(x), для системы решаем J(z) Δz = −F(z). Модифицированный метод "
           "фиксирует f′ или J в стартовой точке.")
    method("Хорды и параболы", "Ищем пересечение с осью x у прямой через a и текущее "
           "приближение либо у параболы через три последние точки.")
    p("Начальный x₀ — середина [a, b]. Для хорд фиксируем a, для парабол "
      "начинаем с a, b и x₀. В системах скалярные методы используют подстановку "
      "y = g(x), а Ньютон стартует из (x₀, g(x₀)).")
    p("Для всех методов проверяем невязку ≤ ε. Для половинного деления "
      "контролируем полуширину интервала, для остальных — шаг. При скалярном "
      "решении системы умножаем эту величину на L ≥ max(1, sup|g′|), "
      "чтобы учесть обе координаты.")

    p("2. Уравнения IV.12.3", "heading")
    p("IV.12.3(к). Логарифмическое уравнение", "sub")
    p("Отделить действительные корни ln x + (x − 1)³ = 0 и уточнить один из них. "
      "Для сравнения методов выбрана точность ε = 10⁻⁸.")
    method("Половинное деление", "На концах [0,5; 1,25] значения f равны "
           "примерно −0,818 и +0,239. Так как f′(x) &gt; 0 при x &gt; 0, "
           "на этом интервале находится единственный корень.")
    method("Простая итерация", "Функция φ(x) = x − f(x)/3 сохраняет интервал. "
           "Из 0,8 ≤ f′(x) ≤ 2,75 следует |φ′| ≤ 0,734.")
    scalar_results(all_results[0], padding=2)

    story.append(PageBreak())
    p("IV.12.3(м). Уравнение с квадратным корнем", "sub")
    p("Отделить действительные корни √(x + 1) = 1/x и уточнить один из них. "
      "Для сравнения методов выбрана точность ε = 10⁻⁸.")
    method("Половинное деление", "Решение возможно при x &gt; 0. На этой области "
           "f′(x) &gt; 0, а на концах [0,5; 1] значения f близки к −0,775 и +0,414. "
           "Интервал содержит единственный корень.")
    method("Простая итерация", "Функция φ(x) = 1/√(x + 1) сохраняет [0,5; 1] "
           "и имеет |φ′| &lt; 0,273.")
    scalar_results(all_results[1], padding=2)

    p("3. Система IV.12.4(г)", "heading")
    p("Найти координаты точек пересечения кривых с точностью ε = 10⁻³.")
    p("sin(x + 2) − y = 1,5,<br/>x + cos(y − 2) = 0,5.", "math")
    method("Половинное деление", "Подставляем g(x) = sin(x + 2) − 1,5 во второе "
           "уравнение. Остаток h(x) = x + cos(g(x) − 2) − 0,5 возрастает на всей "
           "области возможных x ∈ [−0,5; 1,5] и меняет знак на [1,3; 1,4]. "
           "Отсюда получаем одну точку пересечения.")
    method("Простая итерация", "Функция φ(x) = 0,5 − cos(g(x) − 2) сохраняет "
           "[1,3; 1,4] и имеет |φ′| &lt; 0,978. Для оценки изменения y берём L = 1, "
           "так как |g′| ≤ 1.")
    method("Ньютон и модифицированный Ньютон", "Стартуем из x₀ = 1,35 и "
           "y₀ = g(x₀) ≈ −1,70690.")
    scalar_results(all_results[2], padding=2)

    story.append(PageBreak())
    p("4. Система IV.12.6(д)", "heading")
    p("Найти все точки пересечения кривых с точностью ε = 10⁻⁵.")
    p("x⁷ − 5x²y⁴ + 1510 = 0,<br/>y³ − 3x⁴y − 105 = 0.", "math")
    entries = all_results[3:]
    rows = [("Точка", "Область по x ¹", "Область по y ¹", "Уточнённые координаты (x, y)")]

    def format_interval(left, right):
        return f"[{left:g}; {right:g}]".replace("-", "−").replace(".", ",")

    for i, (problem, _, (x, y)) in enumerate(entries, 1):
        a, b = problem.bracket
        y_low, y_high = sorted(problem.lift(t)[1] for t in (a, b))
        y_interval = format_interval(floor(100*y_low)/100, ceil(100*y_high)/100)
        coordinates = f"({x:.9f}; {y:.9f})".replace("-", "−").replace(".", ",")
        rows.append((f"P{i}", format_interval(a, b), y_interval, coordinates))
    table(rows, [45, 114, 110, WIDTH - 269], padding=2)
    p("Координаты получены контрольным половинным делением. "
      "В таблице ниже для каждого метода указано число шагов и итоговая невязка.",
      "note")
    rows = [("Метод", "P1", "P2", "P3", "P4", "P5")]
    for name in entries[0][1]:
        cells = []
        for _, results, _ in entries:
            result = results[name]
            cells.append(f"{result.iterations} / {result.residuals[-1]:.1e}")
        rows.append((name, *cells))
    table(rows, [137] + [(WIDTH - 137) / 5] * 5, padding=2, highlight_methods=True)
    p("¹ <b>Как получены области.</b> Подставили ветви "
      "g(x) = ±((x⁷ + 1510)/(5x²))<super>1/4</super> во второе уравнение. "
      "Пять интервалов по x со сменой знака служат входом для половинного деления. "
      "Границы по y получены из значений монотонной ветви на концах интервала "
      "с округлением наружу.", "note")
    counts = ", ".join(str(left - right) for left, right in intervals)
    p(f"<b>Проверка полноты.</b> Для P = x⁷ + 1510, D = 5x² и A = 3x⁴ исключение y "
      f"даёт R = D(11025D + 2AP)² − P(P + A²D)². Каждое решение даёт свой x-корень R. "
      f"По Штурму получаем {infinity[0]} − {infinity[1]} = 5 корней всего, "
      f"по интервалам — {counts}.", "note")
    p("<b>Простая итерация.</b> Границы производной остатка h′ ∈ [l; u] задают "
      "φ(x) = x − 2h(x)/(l + u). Эта функция сохраняет интервалы и имеет "
      "|φ′| &lt; 1. Оценка L по |g′| нужна "
      "для контроля обеих координат.", "note")
    story.append(intersections_figure(entries))
    p("Рис. 1. Все пять пересечений P1–P5 из таблицы.", "caption")

    story.append(PageBreak())
    p("5. Сходимость методов", "heading")
    story.append(convergence_figure(all_results))
    p("Рис. 2. Невязка по итерациям. Серая линия соответствует ε. "
      "Значения ниже 10⁻¹⁶ показаны на уровне 10⁻¹⁶.", "caption")
    p("Каждый метод достиг заданной точности по координатам и невязке. "
      "Обычному Ньютону потребовалось 2–4 шага, модифицированному — 2–10. "
      "Половинное деление дало оценку погрешности по ширине интервала.",
      "note")
    doc.build(story, onFirstPage=page_number, onLaterPages=page_number)
