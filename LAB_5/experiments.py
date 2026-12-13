"""VII.9.2. Интегрирование функции по девяти табличным значениям."""

from math import fsum

from quadrature import (
    gauss, left_rectangles, midpoint, runge_check, runge_error, simpson, trapezoid,
)


X = (0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2)
Y = (0, 0.004, 0.015, 0.034, 0.059, 0.089, 0.123, 0.3, 0.2)


def table_value(x):
    """Для Ньютона — Котеса все нужные точки уже есть в таблице."""
    return Y[X.index(x)]


def local_parabola(i, stride=1):
    """Полином Ньютона. Порядок узлов — левый, правый, средний."""
    left, center, right = X[i], X[i + stride], X[i + 2 * stride]
    y0, y1, y2 = Y[i], Y[i + stride], Y[i + 2 * stride]
    first = (y2 - y0) / (right - left)
    second = ((y2 - y1) / (right - center) - first) / (center - left)

    def parabola(x):
        return y0 + first * (x - left) + second * (x - left) * (x - right)

    return parabola


def gauss_for_table(points):
    """На каждой паре отрезков восстанавливаем значения в узлах Гаусса по параболе."""
    return fsum(gauss(local_parabola(i), X[i], X[i + 2], 1, points)
                for i in range(0, len(X) - 1, 2))


def table_results():
    a, b = X[0], X[-1]
    n = len(X) - 1
    fine = simpson(table_value, a, b, n)
    # На грубой сетке берём узлы с индексами 0, 2, 4, 6, 8.
    coarse = simpson(table_value, a, b, n // 2)
    # Для проверки правила Рунге берём третью сетку с индексами 0, 4, 8.
    coarsest = simpson(table_value, a, b, n // 4)
    return {
        "fine": fine,
        "coarse": coarse,
        "coarsest": coarsest,
        "error": runge_error(coarse, fine, order=4),
        "check": runge_check(coarsest, coarse, fine, order=4),
        "left": left_rectangles(table_value, a, b, n),
        "midpoint": midpoint(table_value, a, b, n // 2),
        "coarse_trapezoid": trapezoid(table_value, a, b, n // 2),
        "trapezoid": trapezoid(table_value, a, b, n),
        "gauss": {m: gauss_for_table(m) for m in (2, 3, 4)},
    }
