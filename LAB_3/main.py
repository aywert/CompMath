import argparse
from dataclasses import dataclass
from fractions import Fraction
from math import copysign, cos, gcd, isfinite, lcm, log, sin, sqrt
from pathlib import Path
from typing import Callable

import numpy as np
from numpy.polynomial import Polynomial


DIRECTORY = Path(__file__).resolve().parent
MAX_ITERATIONS = 1000
METHODS = (
    "Половинное деление",
    "Простая итерация",
    "Ньютон",
    "Модиф. Ньютон",
    "Хорды",
    "Параболы",
)


@dataclass(frozen=True)
class Problem:
    name: str
    bracket: tuple[float, float]
    eps: float
    f: Callable
    phi: Callable
    F: Callable
    J: Callable
    lift: Callable
    lipschitz: float = 1.0


@dataclass
class Result:
    value: object
    residuals: list[float]
    iterations: int


def norm_inf(value):
    return float(np.max(np.abs(value)))


def identity(x):
    return x


def bisection(f, bracket, acceptable):
    a, b = bracket
    fa, fb = f(a), f(b)
    if fa == 0:
        return [a]
    if fb == 0:
        return [b]
    if fa * fb > 0:
        raise ValueError(f"На концах {bracket} требуется смена знака")

    history = []
    for _ in range(MAX_ITERATIONS):
        x = (a + b) / 2
        fx = f(x)
        history.append(x)
        if fx == 0 or acceptable(x, (b - a) / 2):
            return history
        if fa * fx < 0:
            b = x
        else:
            a, fa = x, fx
    raise ArithmeticError("Половинное деление не достигло заданной точности")


def iterate(initial, step, residual, eps, *, step_scale=1.0):
    history = [initial]
    for _ in range(MAX_ITERATIONS):
        previous = history[-1]
        current = step(previous)
        history.append(current)
        error = residual(current)
        if not isfinite(error):
            raise ArithmeticError("Получена неконечная невязка")
        if step_scale * norm_inf(current - previous) <= eps and error <= eps:
            return history
    raise ArithmeticError("Итерационный метод не достиг заданной точности")


def newton_step(problem, x, jacobian):
    residual = problem.F(x)
    if np.ndim(jacobian) == 0:
        return x - residual / jacobian
    return x - np.linalg.solve(jacobian, residual)


def chord_step(f, a, fa, x):
    fx = f(x)
    return x - fx * (x - a) / (fx - fa)


def parabola_step(f, a, b):
    # Храним две предыдущие точки интерполяции. Третья — текущая итерация.
    fa, fb = f(a), f(b)

    def step(x):
        nonlocal a, b, fa, fb
        fx = f(x)
        if fx == 0:
            return x
        first = (fb - fa) / (b - a)
        second = (fx - fb) / (x - b)
        quadratic = (second - first) / (x - a)
        linear = second + (x - b) * quadratic
        discriminant = linear**2 - 4 * quadratic * fx
        if discriminant < 0:
            raise ArithmeticError("Интерполяционная парабола без вещественных корней")
        denominator = linear + copysign(sqrt(discriminant), linear)
        a, b, fa, fb = b, x, fb, fx
        return x - 2 * fx / denominator

    return step


def solve(problem):
    def residual(value):
        return norm_inf(problem.F(value))

    def reduced_residual(x):
        return residual(problem.lift(x))

    def acceptable(x, half_width):
        return (half_width * problem.lipschitz <= problem.eps
                and reduced_residual(x) <= problem.eps)

    a, b = problem.bracket
    x0 = (a + b) / 2
    initial = problem.lift(x0)
    jacobian0 = problem.J(initial)
    fa = problem.f(a)

    # Скалярные методы для систем используют точное выражение y = g(x).
    reduced_histories = {
        METHODS[0]: bisection(problem.f, problem.bracket, acceptable),
        METHODS[1]: iterate(x0, problem.phi, reduced_residual, problem.eps,
                            step_scale=problem.lipschitz),
        METHODS[4]: iterate(x0, lambda x: chord_step(problem.f, a, fa, x),
                            reduced_residual, problem.eps, step_scale=problem.lipschitz),
        METHODS[5]: iterate(x0, parabola_step(problem.f, a, b), reduced_residual,
                            problem.eps, step_scale=problem.lipschitz),
    }
    histories = {
        name: [problem.lift(x) for x in history]
        for name, history in reduced_histories.items()
    }
    histories[METHODS[2]] = iterate(
        initial, lambda x: newton_step(problem, x, problem.J(x)), residual, problem.eps
    )
    histories[METHODS[3]] = iterate(
        initial, lambda x: newton_step(problem, x, jacobian0), residual, problem.eps
    )
    results = {}
    for method in METHODS:
        history = histories[method]
        # При делении каждый вычисленный центр считается одной итерацией.
        iterations = len(history) if method == METHODS[0] else len(history) - 1
        results[method] = Result(history[-1], [residual(value) for value in history], iterations)
    return results


def equation_k(x):
    return log(x) + (x - 1)**3


def equation_m(x):
    return sqrt(x + 1) - 1 / x


def system_g(point):
    x, y = point
    return np.array([sin(x + 2) - y - 1.5, x + cos(y - 2) - 0.5])


def jacobian_g(point):
    x, y = point
    return np.array([[cos(x + 2), -1], [1, -sin(y - 2)]])


def lift_g(x):
    return np.array([x, sin(x + 2) - 1.5])


def system_d(point):
    x, y = point
    return np.array([x**7 - 5*x**2*y**4 + 1510, y**3 - 3*x**4*y - 105])


def jacobian_d(point):
    x, y = point
    return np.array([
        [7*x**6 - 10*x*y**4, -20*x**2*y**3],
        [-12*x**3*y, 3*y**2 - 3*x**4],
    ])


def make_problem_d(number, bracket, sign, derivative_bounds, lipschitz):
    def lift(x):
        y = sign * ((x**7 + 1510) / (5*x**2))**0.25
        return np.array([x, y])

    def f(x):
        return float(system_d(lift(x))[1])

    # Для m <= |f′| <= M берём τ = 2·sign(f′)/(m + M).
    tau = 2 / sum(derivative_bounds)
    return Problem(
        f"IV.12.6(д), точка {number}", bracket, 1e-5, f, lambda x: x - tau*f(x),
        system_d, jacobian_d, lift, lipschitz,
    )


# Интервалы в порядке возрастания x, знак y, границы h′ и L >= max(1, |y′|).
BRANCHES_D = (
    ((-2.8447, -2.8443), -1, (22500, 40500), 208),
    ((-1.97, -1.95), -1, (-253, -239), 1),
    ((-0.77, -0.75), 1, (229, 247), 3.3),
    ((0.75, 0.77), 1, (-247, -229), 3.3),
    ((1.95, 1.97), -1, (258, 270), 1),
)


def problems():
    def phi_g(x):
        return 0.5 - cos(lift_g(x)[1] - 2)

    return [
        Problem("IV.12.3(к)", (0.5, 1.25), 1e-8, equation_k,
                lambda x: x - equation_k(x) / 3, equation_k,
                lambda x: 1 / x + 3*(x - 1)**2, identity),
        Problem("IV.12.3(м)", (0.5, 1.0), 1e-8, equation_m,
                lambda x: 1 / sqrt(x + 1), equation_m,
                lambda x: 0.5 / sqrt(x + 1) + 1 / x**2, identity),
        Problem("IV.12.4(г)", (1.3, 1.4), 1e-3, lambda x: x - phi_g(x),
                phi_g, system_g, jacobian_g, lift_g),
        *(make_problem_d(i, *branch) for i, branch in enumerate(BRANCHES_D, 1)),
    ]


def sturm_chain(coefficients):
    derivative = [i*c for i, c in enumerate(coefficients[1:], 1)]
    chain = [coefficients, derivative]

    while True:
        remainder = list(map(Fraction, chain[-2]))
        divisor = chain[-1]
        while remainder and len(remainder) >= len(divisor):
            shift = len(remainder) - len(divisor)
            factor = remainder[-1] / divisor[-1]
            for i, coefficient in enumerate(divisor):
                remainder[i + shift] -= factor * coefficient
            while remainder and remainder[-1] == 0:
                remainder.pop()

        if not remainder:
            return chain

        # Умножаем на положительный множитель для целых коэффициентов,
        # сохраняя знак отрицательного остатка.
        scale = lcm(*(coefficient.denominator for coefficient in remainder))
        integers = [-int(scale * coefficient) for coefficient in remainder]
        content = gcd(*integers)
        chain.append([coefficient // content for coefficient in integers])


def sign_variations(chain, point):
    signs = []
    for polynomial in chain:
        value = polynomial[-1]
        if point == "-∞":
            value *= (-1)**(len(polynomial) - 1)
        elif point != "+∞":
            x = Fraction(str(point))
            for coefficient in reversed(polynomial[:-1]):
                value = value * x + coefficient
        if value:
            signs.append(value > 0)
    return sum(left != right for left, right in zip(signs, signs[1:]))


def verify_root_count_d():
    # Точные целые коэффициенты исключающего многочлена степени 27.
    x = Polynomial(np.array([0, 1], dtype=object))
    P, D, A = x**7 + 1510, 5*x**2, 3*x**4
    R = D*(11025*D + 2*A*P)**2 - P*(P + A**2*D)**2
    chain = sturm_chain(R.coef.tolist())
    infinity = (sign_variations(chain, "-∞"), sign_variations(chain, "+∞"))
    intervals = [(sign_variations(chain, a), sign_variations(chain, b))
                 for (a, b), *_ in BRANCHES_D]
    if infinity[0] - infinity[1] != len(intervals) or any(
        left - right != 1 for left, right in intervals
    ):
        raise ArithmeticError("Изолирующие интервалы не согласованы с подсчётом Штурма")
    return infinity, intervals


def reference(problem):
    # Независимый от шагов Ньютона контроль координат узким интервалом.
    history = bisection(
        problem.f, problem.bracket,
        lambda x, width: width * problem.lipschitz <= 1e-12,
    )
    return problem.lift(history[-1])


def main():
    parser = argparse.ArgumentParser(description="Лабораторная работа № 3")
    parser.add_argument("--report", action="store_true", help="сохранить PDF-отчёт")
    args = parser.parse_args()

    infinity, intervals = verify_root_count_d()
    print(f"IV.12.6(д): Штурм даёт {infinity[0] - infinity[1]} действительных корней")
    all_results = []
    for problem in problems():
        results = solve(problem)
        target = reference(problem)
        all_results.append((problem, results, target))
        print(f"\n{problem.name} | ε = {problem.eps:g} | x ∈ {problem.bracket}")
        print(f"{'Метод':<22} {'Ит.':>3}  {'Решение':<30} {'Невязка':>11} {'Отклонение':>11}")
        for name, result in results.items():
            residual = result.residuals[-1]
            error = norm_inf(result.value - target)
            if residual > problem.eps or error + 2e-12 > problem.eps:
                raise ArithmeticError(f"{problem.name}: {name} не прошёл контроль точности")
            value = ", ".join(f"{coordinate:.10f}" for coordinate in np.atleast_1d(result.value))
            print(f"{name:<22} {result.iterations:>3}  {value:<30} {residual:>11.3e} {error:>11.3e}")

    if args.report:
        from report import save_report

        output = DIRECTORY / "ВычМаты_лаба_3.pdf"
        save_report(output, all_results, infinity, intervals)
        print(f"\nОтчёт сохранён в {output}")


if __name__ == "__main__":
    main()
