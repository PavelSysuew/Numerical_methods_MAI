import numpy as np
from src.functions import get_step, find_node
from src.functions import first_derivative_3, second_derivative_3
from src.functions import first_derivative_5, second_derivative_5


def main():
    print("Лабораторная работа № 3.4. Вариант 19")
    x = np.array([-1.0, 0.0, 1.0, 2.0, 3.0])
    y = np.array([-1.7854, 0.0, 1.7854, 3.1071, 4.2490])
    x_star = 1.0

    h = get_step(x)
    i = find_node(x, x_star)

    print("Исходная таблица")
    print(f"{'i':>3} {'x_i':>8} {'y_i':>10}")
    for k in range(len(x)):
        print(f"{k:3} {x[k]:8.1f} {y[k]:10.4f}")

    print(f"\nТочка вычисления x* = {x_star}")
    print(f"Индекс узла i = {i}")
    print(f"Шаг сетки h = {h}")

    first_3 = first_derivative_3(y, i, h)
    second_3 = second_derivative_3(y, i, h)

    print("\nМетод по трём узлам, порядок O(h^2)")
    print("Использованные узлы:", x[i - 1:i + 2])
    print(f"Первая производная = {first_3:.8f}")
    print(f"Вторая производная = {second_3:.8f}")

    first_5 = first_derivative_5(y, i, h)
    second_5 = second_derivative_5(y, i, h)

    print("\nМетод по пяти узлам (основной), порядок O(h^4)")
    print("Использованные узлы:", x[i - 2:i + 3])
    print(f"Первая производная = {first_5:.8f}")
    print(f"Вторая производная = {second_5:.8f}")

    print("\nАбсолютная разность результатов двух методов")
    print(f"Первая производная = {abs(first_5 - first_3):.8f}")
    print(f"Вторая производная = {abs(second_5 - second_3):.8f}")


if __name__ == "__main__":
    main()
