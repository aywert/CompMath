import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np


DIRECTORY = Path(__file__).resolve().parent
DEFAULT_YEAR = 2010
DEFAULT_REFERENCE = 308_745_538
DEFAULT_DATA = (
    (1910, 92_228_496),
    (1920, 106_021_537),
    (1930, 123_202_624),
    (1940, 132_164_569),
    (1950, 151_325_798),
    (1960, 179_323_175),
    (1970, 203_211_926),
    (1980, 226_545_805),
    (1990, 248_709_873),
    (2000, 281_421_906),
)
MILLION = 1_000_000
METHODS = ("Интерполяция Ньютона", "Свободный кубический сплайн", "МНК")


def newton_coefficients(t, values):
    """Коэффициенты формы Ньютона через разделённые разности."""
    coefficients = values.copy()
    for order in range(1, len(t)):
        coefficients[order:] = (
            (coefficients[order:] - coefficients[order - 1:-1])
            / (t[order:] - t[:-order])
        )
    return coefficients


def newton_value(t, coefficients, query):
    result = np.full_like(query, coefficients[-1], dtype=float)
    for i in range(len(t) - 2, -1, -1):
        result = coefficients[i] + (query - t[i]) * result
    return result


def tridiagonal_solve(lower, diagonal, upper, rhs):
    """Метод прогонки. Боковые диагонали имеют длину n − 1."""
    lower, diagonal, upper, rhs = [np.asarray(row, dtype=float)
                                  for row in (lower, diagonal, upper, rhs)]
    n = len(diagonal)
    if n == 0 or len(rhs) != n or len(lower) != n - 1 or len(upper) != n - 1:
        raise ValueError("Несогласованные размеры трёхдиагональной системы")

    diagonal = diagonal.copy()
    rhs = rhs.copy()
    for i in range(1, n):
        if diagonal[i - 1] == 0:
            raise ArithmeticError("Нулевой ведущий элемент при прямой прогонке")
        factor = lower[i - 1] / diagonal[i - 1]
        diagonal[i] -= factor * upper[i - 1]
        rhs[i] -= factor * rhs[i - 1]

    solution = np.empty(n)
    if diagonal[-1] == 0:
        raise ArithmeticError("Нулевой ведущий элемент при обратной прогонке")
    solution[-1] = rhs[-1] / diagonal[-1]
    for i in range(n - 2, -1, -1):
        solution[i] = (rhs[i] - upper[i] * solution[i + 1]) / diagonal[i]
    return solution


def free_spline_moments(t, values):
    """Моменты свободного сплайна M_i = S''(t_i), где M_0 = M_{n−1} = 0."""
    h = np.diff(t)
    slopes = np.diff(values) / h
    diagonal = (h[:-1] + h[1:]) / 3
    off_diagonal = h[1:-1] / 6
    rhs = np.diff(slopes)

    moments = np.zeros(len(t))
    moments[1:-1] = tridiagonal_solve(off_diagonal, diagonal, off_diagonal, rhs)
    return moments


def spline_value(t, values, moments, query):
    # Вне узлового диапазона продолжаем ближайший крайний кубический полином.
    i = np.clip(np.searchsorted(t, query, side="right") - 1, 0, len(t) - 2)
    h = t[i + 1] - t[i]
    dx = query - t[i]
    b = (values[i + 1] - values[i]) / h - h * (2*moments[i] + moments[i + 1]) / 6
    c = moments[i] / 2
    d = (moments[i + 1] - moments[i]) / (6*h)
    return values[i] + dx * (b + dx * (c + dx * d))


@dataclass(frozen=True)
class PopulationModels:
    years: np.ndarray
    values: np.ndarray  # млн человек
    t: np.ndarray
    newton_window: slice
    newton_coeffs: np.ndarray
    moments: np.ndarray
    ls_coeffs: np.ndarray
    center: float
    scale: float

    @classmethod
    def fit(cls, data, degree=2, *, newton_points=None, target_year=None):
        pairs = np.asarray(data, dtype=float)
        if pairs.ndim != 2 or pairs.shape[1] != 2 or len(pairs) < 3:
            raise ValueError("Нужны минимум три строки с двумя числами: год и население")
        if not np.all(np.isfinite(pairs)) or np.any(pairs[:, 1] < 0):
            raise ValueError("Годы и население должны быть конечными, население — неотрицательным")
        if not 0 <= degree < len(pairs):
            raise ValueError("Степень МНК должна быть от 0 до числа наблюдений минус 1")
        pairs = pairs[np.argsort(pairs[:, 0])]
        years = pairs[:, 0]
        if np.any(np.diff(years) <= 0):
            raise ValueError("Годы наблюдений должны быть различны")
        count = len(years) if newton_points is None else newton_points
        if not 2 <= count <= len(years):
            raise ValueError("Число узлов Ньютона должно быть от 2 до числа наблюдений")
        target_year = years[-1] if target_year is None else target_year
        position = int(np.searchsorted(years, target_year))
        start = min(max(position - count // 2, 0), len(years) - count)
        newton_window = slice(start, start + count)
        values = pairs[:, 1] / MILLION
        t = (years - years[0]) / 10
        scale = t[-1] / 2
        center = scale
        u = (t - center) / scale
        design = np.column_stack([u**power for power in range(degree + 1)])
        ls_coeffs, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
        if rank != degree + 1:
            raise ValueError("Матрица МНК потеряла ранг, уменьшите степень полинома")
        return cls(years, values, t, newton_window,
                   newton_coefficients(t[newton_window], values[newton_window]),
                   free_spline_moments(t, values), ls_coeffs, center, scale)

    @property
    def newton_years(self):
        return self.years[self.newton_window]

    def predict_population(self, years):
        """Вычисляет население тремя методами, в миллионах человек."""
        query = (np.asarray(years, dtype=float) - self.years[0]) / 10
        u = (query - self.center) / self.scale
        return {
            METHODS[0]: newton_value(self.t[self.newton_window], self.newton_coeffs, query),
            METHODS[1]: spline_value(self.t, self.values, self.moments, query),
            METHODS[2]: np.polynomial.polynomial.polyval(u, self.ls_coeffs),
        }


def format_people(value):
    return f"{value:,.0f}".replace(",", " ")


def main():
    parser = argparse.ArgumentParser(description="Лабораторная № 4. Экстраполяция населения")
    parser.add_argument("--data", type=Path, help="текстовый файл со строками «год население»")
    parser.add_argument("--year", type=float, default=DEFAULT_YEAR, help="целевой год")
    parser.add_argument("--reference", type=float, help="фактическое население в целевом году")
    parser.add_argument("--degree", type=int, default=2, help="степень полинома МНК (по умолчанию 2)")
    parser.add_argument("--newton-points", type=int,
                        help="число узлов Ньютона (свой ряд: до 4, VI.9.29: все узлы)")
    parser.add_argument("--report", nargs="?", const=DIRECTORY / "ВычМаты_лаба_4.pdf",
                        type=Path, help="сохранить PDF, при необходимости указать путь")
    args = parser.parse_args()

    reference = args.reference
    if reference is None and args.data is None and args.year == DEFAULT_YEAR:
        reference = DEFAULT_REFERENCE
    if not np.isfinite(args.year):
        parser.error("Целевой год должен быть конечным числом")
    if reference is not None and (not np.isfinite(reference) or reference <= 0):
        parser.error("Фактическое население должно быть положительным конечным числом")
    try:
        data = np.loadtxt(args.data, ndmin=2) if args.data else DEFAULT_DATA
        newton_points = args.newton_points
        if newton_points is None and args.data is not None:
            newton_points = min(4, len(data))
        models = PopulationModels.fit(data, args.degree, newton_points=newton_points,
                                      target_year=args.year)
        predictions = {name: float(value) * MILLION
                       for name, value in models.predict_population(args.year).items()}
        if not all(np.isfinite(value) for value in predictions.values()):
            raise ValueError("Приближение в целевом году вышло за численный диапазон")
    except (OSError, ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
        parser.error(str(error))

    print(f"Население в {args.year:g} году, человек")
    if len(models.newton_years) < len(models.years):
        print(f"Полином Ньютона: {models.newton_years[0]:g}–{models.newton_years[-1]:g}, "
              f"степень {len(models.newton_coeffs) - 1}")
    if reference is not None:
        print(f"Фактическое значение: {format_people(reference)}")
    method_width = max(map(len, predictions))
    for name, value in predictions.items():
        line = f"{name:<{method_width}} {format_people(value):>15}"
        if reference is not None:
            error = abs(value - reference)
            line += f"  |  ошибка {format_people(error):>12} ({100*error/reference:.3f} %)"
        print(line)
    if reference is not None:
        best = min(predictions, key=lambda name: abs(predictions[name] - reference))
        print(f"Наименьшая абсолютная ошибка: {best}")

    if args.report:
        from report import save_report

        source = str(args.data) if args.data else "США, данные из условия VI.9.29"
        save_report(args.report, models, predictions, args.year, reference, source)
        print(f"Отчёт сохранён в {args.report.resolve()}")


if __name__ == "__main__":
    main()
