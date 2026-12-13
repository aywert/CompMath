"""PDF-отчёт по задаче VII.9.2."""

from io import BytesIO

import numpy as np
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.mathtext import math_to_image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable, Image, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Table, TableStyle,
)

from experiments import X, Y, local_parabola
from quadrature import GAUSS


WIDTH = A4[0] - 100
INK = colors.HexColor("#212832")
ACCENT = colors.HexColor("#244463")
MUTED = colors.HexColor("#4A5564")
LINE = colors.HexColor("#D4DBE3")
BLUE = "#205F99"
ORANGE = "#B55718"
GREEN = "#197264"


def register_fonts():
    for name, weight in (("Lab", "normal"), ("LabBold", "bold")):
        font = font_manager.FontProperties(family="DejaVu Sans", weight=weight)
        pdfmetrics.registerFont(TTFont(name, font_manager.findfont(font)))
    mono = font_manager.FontProperties(family="DejaVu Sans Mono")
    pdfmetrics.registerFont(TTFont("LabMono", font_manager.findfont(mono)))
    pdfmetrics.registerFontFamily("Lab", normal="Lab", bold="LabBold")


def footer(canvas, doc):
    canvas.setStrokeColor(LINE)
    canvas.line(50, 42, A4[0] - 50, 42)
    canvas.setFillColor(MUTED)
    canvas.setFont("Lab", 8)
    canvas.drawString(50, 29, "Вычислительная математика · Лабораторная работа № 5")
    canvas.drawRightString(A4[0] - 50, 29, str(doc.page))


def make_table(rows, widths, font_size=8.7):
    table = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT", spaceAfter=6)
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Lab"),
        ("FONTNAME", (0, 0), (-1, 0), "LabBold"),
        ("FONTNAME", (0, 1), (0, -1), "LabBold"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("TEXTCOLOR", (0, 0), (-1, -1), INK),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DEE8F1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F6F9")]),
        ("LINEBELOW", (0, -1), (-1, -1), 0.6, LINE),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return table


def fixed(value, places):
    return f"{value:.{places}f}".replace(".", ",")


def plot_image(fig):
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=240)
    buffer.seek(0)
    return Image(buffer, width=WIDTH, height=WIDTH * fig.get_figheight() / fig.get_figwidth())


def setup_axes(ax, ticks):
    ax.set_xticks(ticks)
    ax.set_xlim(ticks[0] - 0.02, ticks[-1] + 0.02)
    ax.set_ylim(-0.006, 0.335)
    ax.set_yticks([0, 0.1, 0.2, 0.3])
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(lambda x, _: f"{x:g}".replace(".", ","))
    ax.tick_params(labelsize=8, length=0, pad=4, colors="#34475A")
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color="#DFE6EC", lw=0.6)
    ax.set_xlabel("x", fontsize=9, labelpad=1)


def simpson_plot():
    fig = Figure(figsize=(7.1, 2.68), layout="constrained")
    ax = fig.subplots()
    setup_axes(ax, X)
    ax.set_ylabel("f(x)", fontsize=9)
    for stride, color, line, marker, label in [
        (1, BLUE, "-", "o", "Шаг 0,25"),
        (2, ORANGE, "--", "s", "Шаг 0,50"),
        (4, GREEN, ":", "^", "Шаг 1,00"),
    ]:
        for i in range(0, len(X) - 1, 2 * stride):
            x = np.linspace(X[i], X[i + 2 * stride], 121)
            y = local_parabola(i, stride)(x)
            ax.plot(x, y, line, color=color, lw=1.6, marker=marker,
                    markevery=[0, 60, 120], ms=5 if stride == 1 else 4,
                    markerfacecolor="white" if stride == 2 else color,
                    label=label if i == 0 else None)
    ax.annotate("Пропущенный узел (1,75; 0,30)", xy=(1.75, 0.3), xytext=(0.79, 0.27),
                fontsize=8.5, color=BLUE, arrowprops=dict(arrowstyle="->", color=BLUE))
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    return plot_image(fig)


def area_plots():
    fig = Figure(figsize=(7.1, 1.99), layout="constrained")
    left, middle, right = fig.subplots(1, 3, sharey=True)
    for ax, title in zip((left, middle, right), ("Левые прямоугольники", "Средние прямоугольники", "Трапеции")):
        setup_axes(ax, X[::2])
        ax.set_title(title, fontsize=8.6, weight="bold", color="#244463")
    left.set_ylabel("f(x)", fontsize=9)
    left.bar(X[:-1], Y[:-1], width=X[1] - X[0], align='edge', edgecolor=BLUE, color="#DFEDF9")
    left.scatter(X[:-1], Y[:-1], color=BLUE, s=22, zorder=3)
    middle.bar(X[1::2], Y[1::2], width=X[2] - X[0], edgecolor=ORANGE, color="#FCE9D6")
    middle.scatter(X[1::2], Y[1::2], color=ORANGE, s=22, zorder=3)
    right.fill_between(X, Y, color="#D8EFE8")
    right.vlines(X, 0, Y, color=GREEN, lw=1)
    right.plot(X, Y, "o-", color=GREEN, ms=4, lw=1.4)
    return plot_image(fig)


def gauss_plots():
    fig = Figure(figsize=(7.1, 1.87), layout="constrained")
    axes = fig.subplots(1, 3, sharey=True)
    a, center, b = X[-3:]
    parabola = local_parabola(len(X) - 3)
    x = np.linspace(a, b, 101)
    for ax, (m, pairs) in zip(axes, GAUSS.items()):
        setup_axes(ax, X[-3:])
        ax.set_ylim(0.10, 0.33)
        ax.set_title(f"{m} узла", fontsize=10, weight="bold", color="#244463")
        ax.plot(x, parabola(x), color=BLUE, lw=1.5)
        ax.scatter(X[-3:], Y[-3:], s=45, facecolor="white", edgecolor=BLUE, zorder=3)
        nodes = np.array([center + (b - center) * t for t, _ in pairs])
        ax.vlines(nodes, 0.10, parabola(nodes), color=ORANGE, lw=1, ls="--")
        ax.scatter(nodes, parabola(nodes), marker="D", s=18, color=ORANGE, zorder=4)
    axes[0].set_ylabel("P(x)", fontsize=9)
    return plot_image(fig)


def save_report(output, values):
    register_fonts()
    doc = SimpleDocTemplate(str(output), pagesize=A4, leftMargin=44, rightMargin=44,
                            topMargin=35, bottomMargin=58,
                            title="Лабораторная работа № 5. Численное интегрирование")
    styles = {
        "title": ParagraphStyle("title", fontName="LabBold", fontSize=22, leading=28,
                                textColor=INK, spaceAfter=5),
        "heading": ParagraphStyle("heading", fontName="LabBold", fontSize=14, leading=18,
                                  textColor=ACCENT, spaceBefore=5, spaceAfter=5),
        "body": ParagraphStyle("body", fontName="Lab", fontSize=10.0, leading=13.7,
                               textColor=INK, spaceAfter=5),
        "code": ParagraphStyle("code", fontName="LabMono", fontSize=8.7, leading=11,
                               textColor=ACCENT),
        "note": ParagraphStyle("note", fontName="Lab", fontSize=8.7, leading=11.8,
                               textColor=MUTED, spaceAfter=5),
    }
    story = []

    def p(value, style="body"):
        story.append(Paragraph(value, styles[style]))

    def formula(expression, size=11.6):
        """Выводим математические знаки, дроби и пределы сумм в масштабе текста."""
        buffer = BytesIO()
        font = font_manager.FontProperties(size=size)
        math_to_image(f"$ {expression} $", buffer, prop=font, format="png", dpi=300)
        buffer.seek(0)
        image = Image(buffer)
        scale = min(72 / 300, WIDTH / image.imageWidth)
        image.drawWidth = image.imageWidth * scale
        image.drawHeight = image.imageHeight * scale
        image.spaceBefore = 2
        image.spaceAfter = 7
        story.append(image)

    def footnote(text, expression):
        story.append(HRFlowable(width="100%", thickness=0.6, color=LINE,
                                spaceBefore=5, spaceAfter=5))
        p(text, "note")
        formula(expression, size=10.5)

    def code(source):
        block = Table([[Preformatted(source, styles["code"])]], colWidths=[WIDTH],
                      spaceAfter=6)
        block.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
            ("LINEBEFORE", (0, 0), (0, -1), 2, ACCENT),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(block)

    p("Лабораторная работа № 5", "title")
    p("Численное интегрирование", "heading")
    p("<b>Задача VII.9.2.</b> По таблице вычислить интеграл на [0, 2] методом Симпсона. "
      "Для сравнения применим и другие квадратуры.")
    story.append(make_table([
        ("xᵢ", *(fixed(x, 2) for x in X)),
        ("fᵢ", *(fixed(y, 3) for y in Y)),
    ], [41] + [(WIDTH - 41) / 9] * 9, 9.5))
    p("1. Квадратурные формулы Ньютона – Котеса", "heading")
    p("Разобьём [a, b] точками a = x₀ &lt; x₁ &lt; … &lt; xₙ = b. Обозначим hₖ = xₖ₊₁ − xₖ, "
      "fₖ = f(xₖ). Выберем на каждом отрезке точку ξₖ и составим интегральную сумму.")
    formula(r"I=\int_a^b f(x)\,dx\approx\sum_{k=0}^{n-1}h_k f(\xi_k),"
            r"\qquad x_k\leq\xi_k\leq x_{k+1}.")
    p("В этой сумме ξₖ — узлы квадратуры, а hₖ — веса. "
      "Для равномерной сетки hₖ = h = (b − a)/n.")

    p("Формула прямоугольников", "heading")
    p("Заменим функцию константой f(ξₖ). При ξₖ = xₖ получаем "
      "левые прямоугольники. При ξₖ = (xₖ + xₖ₊₁)/2 получаем средние. "
      "Для линейной функции средние прямоугольники точны, так как отклонения "
      "по обе стороны от середины компенсируются.")
    formula(r"L(h)=h\sum_{k=0}^{n-1}f(x_k),\qquad"
            r"M(h)=h\sum_{k=0}^{n-1}f\left(x_k+\frac{h}{2}\right).")
    p("Для левых прямоугольников берём шаг 0,25. Для средних объединяем соседние "
      "отрезки попарно. Тогда их середины 0,25, 0,75, 1,25 и 1,75 присутствуют в таблице.")
    p(f"L(0,25) = 0,25 · {fixed(sum(Y[:-1]), 3)} = <b>{fixed(values['left'], 4)}</b>.<br/>"
      f"M(0,50) = 0,50 · (0,004 + 0,034 + 0,089 + 0,300) = <b>{fixed(values['midpoint'], 4)}</b>.")

    p("Формула трапеций", "heading")
    p("Заменим функцию на каждом отрезке прямой через его концы. Интеграл от прямой "
      "равен произведению ширины отрезка на среднее двух высот. На равномерной сетке "
      "каждый внутренний узел входит в сумму дважды с весом h/2.")
    formula(r"T(h)=\sum_{k=0}^{n-1}\frac{h_k}{2}(f_k+f_{k+1})"
            r"=h\left(\frac{f_0+f_n}{2}+\sum_{k=1}^{n-1}f_k\right).")
    p(f"T(0,25) = 0,25 · [(0 + 0,2)/2 + {fixed(sum(Y[1:-1]), 3)}] "
      f"= <b>{fixed(values['trapezoid'], 4)}</b>.")
    story.append(area_plots())
    p("Рис. 1. В методе средних прямоугольников значение f(1,75) = 0,3 задаёт высоту на всём отрезке [1,5; 2].", "note")

    story.append(PageBreak())
    p("2. Формула Симпсона", "heading")
    p("На отрезке [xₖ, xₖ₊₁] длины H обозначим середину через z = xₖ + H/2. "
      "Запишем полином Ньютона по трём узлам в порядке xₖ, xₖ₊₁, z.")
    formula(r"P_2(x)=f_k+f[x_k,x_{k+1}](x-x_k)"
            r"+f[x_k,x_{k+1},z](x-x_k)(x-x_{k+1}).")
    p("Коэффициенты в квадратных скобках — разделённые разности. Первая равна "
      "(fₖ₊₁ − fₖ)/H. Вторую можно найти, подставив в полином значение P₂(z) = f(z). "
      "Обозначим её через D.")
    formula(r"D=\frac{2}{H^2}\left(f_k-2f(z)+f_{k+1}\right),\qquad"
            r"\int_{x_k}^{x_{k+1}}(x-x_k)(x-x_{k+1})\,dx=-\frac{H^3}{6}.")
    p("Первые два слагаемых дают площадь трапеции. Прибавим интеграл от третьего "
      "слагаемого и подставим D. Получим формулу Симпсона для одного отрезка.")
    formula(r"\int_{x_k}^{x_{k+1}}P_2(x)\,dx"
            r"=\frac{H}{2}(f_k+f_{k+1})-\frac{H^3}{6}D"
            r"=\frac{H}{6}\left(f_k+4f(z)+f_{k+1}\right).")
    p("<b>Сдвоенные отрезки.</b> В нашей таблице h = 0,25. Объединяем по два соседних "
      "отрезка, чтобы середина совпала с табличной точкой. Ширина пары H = 2h, "
      "поэтому H/6 = h/3. При чётном n суммируем вклады всех пар.")
    formula(r"S(h)=\frac{h}{3}\sum_{k=0}^{n/2-1}"
            r"\left(f_{2k}+4f_{2k+1}+f_{2k+2}\right).")
    p("Нечётные узлы получают вес 4, общие концы двух пар — вес 2, а крайние точки — 1.")
    code("odd = fsum(f(a + i * h) for i in range(1, n, 2))\n"
         "even = fsum(f(a + i * h) for i in range(2, n, 2))\n"
         "return h / 3 * (f(a) + 4 * odd + 2 * even + f(b))")
    p(f"S(0,25) = (0,25 / 3) · (0,200 + 4 · 0,427 + 2 · 0,197) ≈ <b>{fixed(values['fine'], 10)}</b>.")

    p("Оценки погрешности", "heading")
    p("Пусть Mᵣ — максимум модуля непрерывной производной порядка r на [a, b]. "
      "В таблице приведены оценки для равномерной сетки с шагом h.")
    story.append(make_table([
        ("Квадратура", "На одном отрезке или паре", "На всём [a, b]", "Порядок"),
        ("Левые прямоугольники", "M₁h² / 2", "(b − a)M₁h / 2", "1"),
        ("Средние прямоугольники", "M₂h³ / 24", "(b − a)M₂h² / 24", "2"),
        ("Трапеции", "M₂h³ / 12", "(b − a)M₂h² / 12", "2"),
        ("Симпсон¹, пара H = 2h", "M₄H⁵ / 2880", "(b − a)M₄h⁴ / 180", "4"),
    ], [141, 160, 126, WIDTH - 427], 8.7))
    p("<b>Почему у Симпсона четвёртый порядок?</b> Любой кубический полином, "
      "совпадающий с P₂ в трёх узлах, отличается от него на слагаемое, которое "
      "обращается в нуль во всех этих узлах. Положим t = x − z.")
    formula(r"P_3(x)-P_2(x)=C(x-x_k)(x-z)(x-x_{k+1})=Ct\left(t^2-\frac{H^2}{4}\right).")
    p("Это нечётная функция t. Её интеграл от −H/2 до H/2 равен нулю. Поэтому "
      "Симпсон точно интегрирует и кубические полиномы. Для гладкой функции "
      "первый возможный вклад в ошибку даёт член четвёртой степени.")
    p("По девяти значениям функции определить M₄ нельзя. Численную границу ошибки из этой таблицы получить нельзя.")
    footnote(
        "<b>¹ Откуда берётся коэффициент 1/180.</b> Складываем оценки для (b − a)/H пар и подставляем H = 2h.",
        r"|I-S(h)|\leq\frac{b-a}{H}\cdot\frac{M_4 H^5}{2880}"
        r"=\frac{(b-a)M_4(2h)^4}{2880}=\frac{(b-a)M_4h^4}{180}.",
    )

    story.append(PageBreak())
    p("3. Как работает формула Симпсона", "heading")
    p("Через три соседние точки проводим параболу. Интеграл от неё даёт приближённую "
      "площадь под графиком на двух отрезках. Затем сдвигаемся на два шага. "
      "Конец первой пары становится началом следующей.")
    p("<b>Первая пара.</b> На [0, 0,5] берём значения 0, 0,004 и 0,015. "
      "Умножаем значение в середине на 4 и прибавляем значения на концах. "
      "Полученную сумму умножаем на ширину пары, делённую на 6.")
    formula(r"S_1=\frac{0{,}5}{6}(0+4\cdot 0{,}004+0{,}015)\approx 0{,}00258333.")
    rows = [("Пара", "Левый узел", "Середина", "Правый узел", "Вклад в интеграл")]
    for i in range(0, len(X)-1, 2):
        part = (X[i+2]-X[i]) / 6 * (Y[i]+4*Y[i+1]+Y[i+2])
        rows.append((f"[{fixed(X[i], 1)}; {fixed(X[i+2], 1)}]",
                     *(fixed(y, 3) for y in Y[i:i+3]), fixed(part, 8)))
    story.append(make_table(rows, [83, 91, 83, 95, WIDTH-352], 9))
    p(f"<b>Сумма четырёх вкладов равна {fixed(values['fine'], 8)}.</b> "
      "Больше половины суммы даёт последняя пара. В её середине функция достигает "
      "наибольшего табличного значения 0,3.")
    p("Почему важен выбор шага", "heading")
    p("Сравним параболы для трёх сеток. При шаге 0,25 используем все девять точек. "
      "При шаге 0,5 берём каждую вторую точку, а при шаге 1 — каждую четвёртую.")
    story.append(simpson_plot())
    p("Рис. 2. Обе более редкие сетки пропускают точку при x = 1,75. Поэтому последние "
      "участки их графиков проходят заметно ниже синей кривой.", "note")
    p(f"При шаге 0,5 получаем {fixed(values['coarse'], 8)}, а при шаге 1 — "
      f"{fixed(values['coarsest'], 8)}. Эти значения близки друг к другу, поскольку "
      "обе сетки пропускают один и тот же пик.")

    story.append(PageBreak())
    p("4. Квадратурные формулы Гаусса", "heading")
    p("На [−1, 1] возьмём q корней полинома Лежандра степени q. Веса в этих узлах равны "
      "интегралам базисных полиномов Лагранжа. Такая квадратура точна для полиномов "
      "степени до 2q − 1 включительно.")
    formula(r"\int_{-1}^{1}f(t)\,dt\approx\sum_{i=1}^{q} c_i f(t_i),\qquad"
            r"c_i=\int_{-1}^{1}\prod_{j\ne i}\frac{t-t_j}{t_i-t_j}\,dt.")
    p("<b>Два узла.</b> Корни (3t² − 1)/2 равны ±1/√3. У базисных полиномов (1 ± √3·t)/2 "
      "нечётная часть даёт нулевой интеграл, поэтому оба веса равны 1.")
    rows = [("Узлов q", "Узлы tᵢ", "Веса cᵢ", "Степень точности")]
    for q, pairs in GAUSS.items():
        positive = [(t, w) for t, w in pairs if t >= 0]
        nodes = "\n".join("±" + fixed(t, 7) if t else "0" for t, _ in positive)
        weights = "\n".join(fixed(w, 7) for _, w in positive)
        rows.append((str(q), nodes, weights, str(2 * q - 1)))
    story.append(make_table(rows, [90, 136, 128, WIDTH - 354], 9.2))
    p("Для ±t указан вес каждого узла. Программа интегрирует полиномы по степеням. "
      "На [−1, 1] интеграл от tᵏ равен нулю при нечётном k и 2/(k + 1) при чётном.", "note")
    p("<b>Переход к таблице.</b> На каждой паре [u, v] восстановим значения в узлах Гаусса "
      "по параболе Симпсона. Обозначим середину пары через c, полуширину через r.")
    formula(r"x=c+rt,\quad c=\frac{u+v}{2},\quad r=\frac{v-u}{2},\quad"
            r"Q_q=r\sum_{i=1}^q c_i P_2(c+rt_i).")
    story.append(gauss_plots())
    p("Рис. 3. На последней паре [1,5; 2] кружки показывают исходные значения, "
      "ромбы — точки вычисления параболы в узлах Гаусса.", "note")
    story.append(make_table([
        ("Левые", "Средние", "Трапеции", "Симпсон", "Гаусс (2–4 узла)"),
        (fixed(values["left"], 4), fixed(values["midpoint"], 4), fixed(values["trapezoid"], 4),
         fixed(values["fine"], 8), fixed(values["gauss"][2], 8)),
    ], [85, 89, 92, 102, WIDTH - 368], 9.2))
    p("Все три квадратуры Гаусса точно интегрируют параболу² и дают тот же результат, "
      "что и Симпсон. Ошибка восстановления функции между узлами остаётся неизвестной.")
    p(f"<b>Ответ. По формуле Симпсона I ≈ {fixed(values['fine'], 8)}.</b>")
    footnote(
        "<b>² Остаточный член квадратуры Гаусса.</b> Для g = P₂ при q ≥ 2 производная порядка 2q равна нулю.",
        r"\int_u^v g(x)\,dx-Q_q[g]="
        r"\frac{(v-u)^{2q+1}(q!)^4}{(2q+1)[(2q)!]^3}\,g^{(2q)}(\xi),\qquad \xi\in(u,v).",
    )
    p("Е. Н. Аристова, Н. А. Завьялова, А. И. Лобанов. Практические занятия по вычислительной математике "
      "в МФТИ. Ч. I. МФТИ, 2014. Глава VII, с. 181–189, задача VII.9.2, с. 207.", "note")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
