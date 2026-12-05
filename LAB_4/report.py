"""PDF-отчёт. Запускается через main.py --report."""

from io import BytesIO
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image, PageBreak, Paragraph, SimpleDocTemplate, Table, TableStyle,
)

from main import METHODS, MILLION, format_people


INK = colors.HexColor("#212832")
ACCENT = colors.HexColor("#244463")
MUTED = colors.HexColor("#4A5564")
LINE = colors.HexColor("#D4DBE3")
WIDTH = A4[0] - 100


def register_fonts():
    for name, weight in (("Lab", "normal"), ("LabBold", "bold")):
        font = font_manager.FontProperties(family="DejaVu Sans", weight=weight)
        pdfmetrics.registerFont(TTFont(name, font_manager.findfont(font)))
    pdfmetrics.registerFontFamily("Lab", normal="Lab", bold="LabBold")


def footer(canvas, doc):
    canvas.setStrokeColor(LINE)
    canvas.line(50, 42, A4[0] - 50, 42)
    canvas.setFillColor(MUTED)
    canvas.setFont("Lab", 8)
    canvas.drawString(50, 29, "Вычислительная математика · Лабораторная работа № 4")
    canvas.drawRightString(A4[0] - 50, 29, str(doc.page))


def make_table(rows, widths, *, bold_first=False, padding=4):
    table = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT", spaceAfter=8)
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Lab"),
        ("FONTNAME", (0, 0), (-1, 0), "LabBold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("TEXTCOLOR", (0, 0), (-1, -1), INK),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DEE8F1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F6F9")]),
        ("LINEBELOW", (0, -1), (-1, -1), 0.6, LINE),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), padding),
        ("BOTTOMPADDING", (0, 0), (-1, -1), padding),
    ]))
    if bold_first:
        table.setStyle(TableStyle([
            ("FONTNAME", (0, 1), (0, -1), "LabBold"),
            ("TEXTCOLOR", (0, 1), (0, -1), ACCENT),
        ]))
    return table


def population_table(observations):
    pairs = [(f"{year:g}", format_people(population)) for year, population in observations]
    groups = 3 if len(pairs) > 20 else 2
    height = (len(pairs) + groups - 1) // groups
    pairs += [("", "")] * (height * groups - len(pairs))
    rows = [("Год", "Население, чел.") * groups]
    for row in range(height):
        rows.append(tuple(cell for pair in pairs[row::height] for cell in pair))
    padding = 2 if groups == 3 else 4
    return make_table(rows, [62, WIDTH / groups - 62] * groups, padding=padding)


def model_chart(models, year, reference):
    first, last = models.years[[0, -1]]
    left, right = min(first, year), max(last, year)
    # На правом графике окружаем целевой год ближайшими узлами.
    i = int(np.clip(np.searchsorted(models.years, year), 1, len(models.years) - 1))
    detail_left = min(year, models.years[max(0, i - 2)])
    detail_right = max(year, models.years[min(i + 1, len(models.years) - 1)])
    palette = ("#8a3455", "#236094", "#287050")
    target_values = models.predict_population(year)
    local_newton = len(models.newton_years) < len(models.years)
    newton_left = min(models.newton_years[0], year)
    newton_right = max(models.newton_years[-1], year)
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.5), layout="constrained")
    for ax, (a, b), title in zip(axes, [(left, right), (detail_left, detail_right)],
                                 ["Весь ряд", "Участок около целевого года"]):
        x = np.linspace(a, b, 650)
        predictions = models.predict_population(x)
        for (name, values), color, line in zip(predictions.items(), palette, ("-", "-", "--")):
            if name == METHODS[0] and local_newton:
                mask = (x >= newton_left) & (x <= newton_right)
                ax.plot(x[mask], values[mask], color=color, linestyle=line,
                        linewidth=1.5, label=name)
            else:
                ax.plot(x, values, color=color, linestyle=line, linewidth=1.5, label=name)
        data_mask = (models.years >= a) & (models.years <= b)
        ax.scatter(models.years[data_mask], models.values[data_mask], s=18, zorder=4,
                   color="#28333e", edgecolors="white", linewidths=0.5, label="Наблюдения")
        for value, color in zip(target_values.values(), palette):
            ax.scatter(year, value, color=color, marker="o", s=30, zorder=5,
                       edgecolors="white", linewidths=0.6)
        if reference is not None:
            ax.scatter(year, reference / MILLION, marker="*", color="#111827", s=80,
                       edgecolors="white", linewidths=0.5, zorder=6, label="Факт")
        if a < first:
            ax.axvspan(a, first, color="#e5e9ef", alpha=0.65)
        if last < b:
            ax.axvspan(last, b, color="#e5e9ef", alpha=0.65)
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.set_xlabel("Год", fontsize=8)
        dx = (b - a) * 0.04
        ax.set_xlim(a - dx, b + dx)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10], integer=True))
        ax.ticklabel_format(axis="x", useOffset=False)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.2, linewidth=0.6)

    detail_curves = [predictions[METHODS[1]], predictions[METHODS[2]], models.values[data_mask]]
    if local_newton:
        detail_curves.append(predictions[METHODS[0]][(x >= newton_left) & (x <= newton_right)])
    detail_values = np.concatenate(detail_curves)
    if reference is not None:
        detail_values = np.append(detail_values, reference / MILLION)
    low, high = float(np.min(detail_values)), float(np.max(detail_values))
    padding = max((high - low) * 0.09, abs(high) * 0.002, 0.001)
    axes[-1].set_ylim(low - padding, high + padding)
    axes[0].set_ylabel("Население, млн человек", fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=7.6, frameon=False)
    buffer = BytesIO()
    fig.savefig(buffer, dpi=190)
    plt.close(fig)
    buffer.seek(0)
    return Image(buffer, width=WIDTH, height=WIDTH * 3.5 / 7.1)


def save_report(output, models, predictions, year, reference, source):
    register_fonts()
    doc = SimpleDocTemplate(str(output), pagesize=A4, leftMargin=44, rightMargin=44,
                            topMargin=46, bottomMargin=58,
                            title="Лабораторная работа № 4. Приближение функций")
    styles = {
        "title": ParagraphStyle("title", fontName="LabBold", fontSize=22, leading=28,
                                textColor=INK, spaceAfter=8),
        "heading": ParagraphStyle("heading", fontName="LabBold", fontSize=15, leading=20,
                                  textColor=ACCENT, spaceBefore=5, spaceAfter=8),
        "method": ParagraphStyle("method", fontName="LabBold", fontSize=11, leading=15,
                                 textColor=ACCENT, spaceBefore=4, spaceAfter=4),
        "body": ParagraphStyle("body", fontName="Lab", fontSize=10.4, leading=15,
                               textColor=INK, spaceAfter=7),
        "math": ParagraphStyle("math", fontName="Lab", fontSize=10.1, leading=15,
                               leftIndent=13, textColor=INK, spaceAfter=7),
        "note": ParagraphStyle("note", fontName="Lab", fontSize=9, leading=13,
                               textColor=MUTED, spaceBefore=4, spaceAfter=7),
    }
    story = []

    def p(value, style="body"):
        story.append(Paragraph(value, styles[style]))

    p("Лабораторная работа № 4", "title")
    p("Приближение функций · Экстраполяция населения", "heading")
    p(f"По исходному ряду оценить население в {year:g} году полиномом Ньютона, "
      "свободным кубическим сплайном и методом наименьших квадратов.")
    p(f"Источник ряда — {escape(source)}.", "note")
    story.append(population_table(zip(models.years, models.values * MILLION)))
    p(f"В формулах население измеряется в миллионах человек, "
      f"t = (год − {models.years[0]:g})/10.")

    p("1. Полиномиальная интерполяция Ньютона", "method")
    local_newton = len(models.newton_years) < len(models.years)
    points = len(models.newton_years)
    if local_newton:
        p(f"Берём локальное окно из {points} узлов "
          f"({models.newton_years[0]:g}–{models.newton_years[-1]:g}) "
          f"и строим полином степени {points - 1}. Через весь ряд получился бы полином "
          f"степени {len(models.years) - 1}, чувствительный к экстраполяции.")
    else:
        p(f"Из {points} узлов строим интерполяционный полином степени {points - 1}.")
    p("Коэффициенты a<sub>k</sub> вычисляем последовательными "
      "разделёнными разностями. Для целевого года используем вложенное умножение "
      "в форме Ньютона.")
    p("P(t) = a₀ + (t − t₀)[a₁ + (t − t₁)[a₂ + …]], "
      "где t₀, t₁, … — выбранные узлы.", "math")

    p("2. Свободный кубический сплайн", "method")
    p("Сплайн проходит через все узлы, его первая и вторая производные непрерывны "
      "на стыках. Дополнительные граничные условия — S″(t₀) = S″(t<sub>n</sub>) = 0. "
      "Они замыкают систему для моментов M<sub>i</sub> = S″(t<sub>i</sub>) без задания "
      "скорости роста населения на концах ряда.")
    p("h<sub>i</sub> = t<sub>i+1</sub> − t<sub>i</sub>, "
      "s<sub>i</sub> = (y<sub>i+1</sub> − y<sub>i</sub>)/h<sub>i</sub>.<br/>"
      "(h<sub>i−1</sub>/6)M<sub>i−1</sub> + ((h<sub>i−1</sub> + h<sub>i</sub>)/3)M<sub>i</sub> "
      "+ (h<sub>i</sub>/6)M<sub>i+1</sub> = s<sub>i</sub> − s<sub>i−1</sub>.", "math")
    p("Систему AM = F для внутренних моментов решаем собственной прогонкой. Прямой ход "
      "исключает нижнюю диагональ, обратный восстанавливает моменты справа налево. "
      "Для экстраполяции продолжаем ближайший крайний кубический полином.")

    p("3. Метод наименьших квадратов", "method")
    degree = len(models.ls_coeffs) - 1
    center_year = models.years[0] + 10*models.center
    scale_year = 10*models.scale
    p(f"Подбираем полином степени {degree} по всем наблюдениям. Он минимизирует "
      f"сумму квадратов отклонений от переписей. Используем масштаб времени "
      f"u = (год − {center_year:g})/{scale_year:g} и решаем МНК для столбцов "
      f"1, u, …, u<super>{degree}</super>.")
    if degree == 2:
        a, b, c = models.ls_coeffs
        p(f"Q(u) = {a:.6f} {b:+.6f}u {c:+.6f}u², млн человек.".replace("-", "−"), "math")

    story.append(PageBreak())
    p("4. Результаты", "heading")
    if reference is not None:
        p(f"Фактическое население в {year:g} году — {format_people(reference)} человек.")
        rows = [("Метод", "Оценка, чел.", "Абс. ошибка, чел.", "Отн. ошибка")]
        for name, value in predictions.items():
            error = abs(value - reference)
            rows.append((name, format_people(value), format_people(error),
                         f"{100*error/reference:.3f} %".replace(".", ",")))
        story.append(make_table(rows, [163, 109, 125, WIDTH - 397], bold_first=True))
    else:
        p(f"Расчётное население в {year:g} году.")
        rows = [("Метод", "Оценка, чел.")]
        rows.extend((name, format_people(value)) for name, value in predictions.items())
        story.append(make_table(rows, [240, WIDTH - 240], bold_first=True))
    story.append(model_chart(models, year, reference))
    caption = "Рис. 1. Аппроксимации и прогнозы. Серым выделен участок вне исходного ряда. "
    if local_newton:
        caption += "Локальный полином Ньютона показан на своём окне и до целевого года."
    else:
        caption += "Справа увеличен диапазон оценок сплайна и МНК."
    p(caption, "note")

    if reference is not None:
        best = min(predictions, key=lambda name: abs(predictions[name] - reference))
        interpolation_best = min(METHODS[:2], key=lambda name: abs(predictions[name] - reference))
        error = abs(predictions[best] - reference)
        relative = f"{100*error/reference:.3f}".replace(".", ",")
        p("5. Сравнение точности", "heading")
        p(f"Из двух интерполяционных методов точнее «{interpolation_best}». "
          f"Среди всех трёх наименьшая ошибка у метода «{best}» — "
          f"{format_people(error)} человек ({relative} %).")
    if not local_newton and source.startswith("США") and year == 2010 and reference is not None:
        p("Полином Ньютона проходит через все переписи. За пределами ряда "
          "слагаемые высоких степеней быстро растут. На графике это видно по резкому "
          "отклонению прогноза после 2000 года. Сплайн продолжает только последний "
          "кубический участок, а квадратичный МНК описывает общий тренд ряда.")
    elif reference is not None and abs(predictions[METHODS[0]] - reference) > reference:
        p(f"Полином Ньютона степени {points - 1} даёт большую ошибку. "
          "При экстраполяции произведения в слагаемых высоких степеней быстро растут, "
          "поэтому совпадение в узлах может сопровождаться резким отклонением прогноза.")

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
