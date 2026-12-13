"""Составные квадратуры на [a, b]. n — число равных отрезков."""

from math import fsum, isfinite, sqrt


def step(a, b, n):
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError("Число отрезков должно быть положительным целым.")
    if not isfinite(a) or not isfinite(b):
        raise ValueError("Нужны конечные границы интегрирования.")
    return (b - a) / n


def left_rectangles(f, a, b, n):
    """На [x_i, x_{i+1}] заменяем функцию константой f(x_i)."""
    h = step(a, b, n)
    return h * fsum(f(a + i * h) for i in range(n))


def midpoint(f, a, b, n):
    """Центральная точка отрезка даёт точность и для линейной функции."""
    h = step(a, b, n)
    return h * fsum(f(a + (i + 0.5) * h) for i in range(n))


def trapezoid(f, a, b, n):
    h = step(a, b, n)
    # Каждый внутренний узел принадлежит двум соседним трапециям.
    interior = fsum(f(a + i * h) for i in range(1, n))
    return h * ((f(a) + f(b)) / 2 + interior)


def simpson(f, a, b, n):
    h = step(a, b, n)
    if n % 2:
        raise ValueError("Для формулы Симпсона нужно чётное число отрезков.")
    # На каждой паре отрезков интегрируем параболу с весами 1, 4, 1.
    odd = fsum(f(a + i * h) for i in range(1, n, 2))
    even = fsum(f(a + i * h) for i in range(2, n, 2))
    return h / 3 * (f(a) + 4 * odd + 2 * even + f(b))


def lagrange_weight(nodes, i):
    """Интеграл i-го базисного полинома Лагранжа на [-1, 1]."""
    # Коэффициенты по возрастанию степени. Начинаем с полинома 1.
    coefficients = [1.0]
    for j, t in enumerate(nodes):
        if j == i:
            continue
        # Умножаем текущий полином на (x - t_j) / (t_i - t_j).
        product = [0.0] * (len(coefficients) + 1)
        for k, c in enumerate(coefficients):
            product[k] -= t * c / (nodes[i] - t)
            product[k + 1] += c / (nodes[i] - t)
        coefficients = product
    # Интеграл нечётной степени равен нулю, чётной — 2/(k+1).
    return fsum(2 * coefficients[k] / (k + 1) for k in range(0, len(coefficients), 2))


def gauss_rule(points):
    """Узлы — корни полинома Лежандра, веса — интегралы базисных полиномов."""
    if points == 2:
        # L₂(t) = (3t² − 1)/2.
        nodes = (-1 / sqrt(3), 1 / sqrt(3))
    elif points == 3:
        # L₃(t) = (5t³ − 3t)/2.
        nodes = (-sqrt(3 / 5), 0.0, sqrt(3 / 5))
    elif points == 4:
        # L₄(t) = (35t⁴ − 30t² + 3)/8. Решаем квадратное уравнение для t².
        inner = sqrt((15 - 2 * sqrt(30)) / 35)
        outer = sqrt((15 + 2 * sqrt(30)) / 35)
        nodes = (-outer, -inner, inner, outer)
    else:
        raise ValueError("Поддерживаются 2, 3 или 4 узла Гаусса.")

    return tuple((t, lagrange_weight(nodes, i)) for i, t in enumerate(nodes))


GAUSS = {n: gauss_rule(n) for n in (2, 3, 4)}


def gauss(f, a, b, n, points=2):
    """Квадратура Гаусса — Лежандра с 2, 3 или 4 узлами на каждом отрезке."""
    h = step(a, b, n)
    if points not in GAUSS:
        raise ValueError("Поддерживаются 2, 3 или 4 узла Гаусса.")
    # x = середина + (h/2)t, поэтому dx = (h/2)dt.
    return h / 2 * fsum(
        weight * f(a + (i + 0.5) * h + h / 2 * t)
        for i in range(n) for t, weight in GAUSS[points]
    )


def runge_error(coarse, fine, order):
    """Оценка абсолютной погрешности на мелкой сетке при удвоении числа отрезков."""
    return abs(fine - coarse) / (2 ** order - 1)


def runge_check(coarsest, coarse, fine, order):
    """Для проверки правила Рунге сравниваем отношение разностей с 2⁻ᵖ."""
    if coarse == coarsest:
        return None  # Отношение разностей не определено.
    return abs(2 ** order * (fine - coarse) / (coarse - coarsest) - 1)
