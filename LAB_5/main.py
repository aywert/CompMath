"""Лабораторная работа № 5. Численное интегрирование, VII.9.2."""

import argparse
from pathlib import Path

from experiments import table_results


REPORT_PATH = Path(__file__).with_name("ВычМаты_лаба_5.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", nargs="?", const=REPORT_PATH, type=Path,
                        help="сохранить PDF, при необходимости указать путь")
    args = parser.parse_args()
    values = table_results()

    print("VII.9.2. Интеграл на [0, 2]")
    print(f"Симпсон, h = 0.25             {values['fine']:.10f}")
    print(f"Симпсон, h = 0.50             {values['coarse']:.10f}")
    print(f"Симпсон, h = 1.00             {values['coarsest']:.10f}")
    print(f"Рунге, |S(h/2) − S(h)| / 15   {values['error']:.10f}")
    print("K = |16 · (S(h/2) − S(h)) / (S(h) − S(2h)) − 1|")
    check = values["check"]
    if check is None:
        print("Знаменатель равен нулю. Проверить оценку Рунге нельзя.")
    elif check >= 0.1:
        print(f"K ≈ {check:.6g} ≥ 0.1. Оценка Рунге ненадёжна.")
    else:
        print(f"K ≈ {check:.6g} < 0.1. Условие выполнено.")
    print("\nСравнение методов")
    print(f"Левые прямоугольники          {values['left']:.10f}")
    print(f"Средние прямоугольники        {values['midpoint']:.10f}")
    print(f"Трапеции, h = 0.50            {values['coarse_trapezoid']:.10f}")
    print(f"Трапеции, h = 0.25            {values['trapezoid']:.10f}")
    for m, result in values["gauss"].items():
        print(f"Гаусс, {m} узла на параболу     {result:.10f}")

    if args.report is not None:
        from report import save_report

        save_report(args.report, values)
        print(f"\nОтчёт сохранён в {args.report.resolve()}")


if __name__ == "__main__":
    main()
