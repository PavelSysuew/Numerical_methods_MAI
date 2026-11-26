import numpy as np


# Вычисляет шаг по первым двум узлам.
def get_step(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size < 2 or not np.all(np.isfinite(x)):
        raise ValueError("Сетка должна содержать как минимум два конечных числа.")

    h = float(x[1]) - float(x[0])
    if not np.isfinite(h) or h <= 0:
        raise ValueError("Шаг сетки должен быть конечным и положительным.")
    return h


# Проверяет, что узлы возрастают с одинаковым шагом.
def is_uniform_grid(x):
    try:
        x = np.asarray(x, dtype=float)
        h = get_step(x)
    except (ValueError, TypeError, OverflowError):
        return False

    steps = np.diff(x)
    return np.allclose(steps, h, rtol=1e-9, atol=0.0)



# Находит индекс узла, совпадающего с x*.
def find_node(x, x_star):
    x = np.asarray(x, dtype=float)
    h = get_step(x)
    if not np.isfinite(x_star):
        raise ValueError("Точка вычисления должна быть конечным числом.")

    # Допуск зависит от шага сетки, а не от величины координаты.
    distances = np.abs(x - x_star)
    i = int(np.argmin(distances))
    if distances[i] > 1e-9 * h:
        raise ValueError(f"Точка x* = {x_star:g} не совпадает ни с одним узлом сетки.")
    return i


# Проверяет шаг и наличие соседних узлов для шаблона.
def check_stencil(y, i, h, radius):
    if not np.isfinite(h) or h <= 0:
        raise ValueError("Шаг сетки должен быть конечным и положительным.")
    if not isinstance(i, (int, np.integer)) or not radius <= i < len(y) - radius:
        raise ValueError(f"Для шаблона из {2 * radius + 1} узлов недостаточно соседних узлов.")


# Вычисляет первую производную по трём узлам.
def first_derivative_3(y, i, h):
    check_stencil(y, i, h, 1)
    return (y[i + 1] - y[i - 1]) / (2 * h)


# Вычисляет вторую производную по трём узлам.
def second_derivative_3(y, i, h):
    check_stencil(y, i, h, 1)
    return (y[i - 1] - 2 * y[i] + y[i + 1]) / h**2


# Вычисляет первую производную по пяти узлам.
def first_derivative_5(y, i, h):
    check_stencil(y, i, h, 2)
    return (y[i - 2] - 8 * y[i - 1] + 8 * y[i + 1] - y[i + 2]) / (12 * h)


# Вычисляет вторую производную по пяти узлам.
def second_derivative_5(y, i, h):
    check_stencil(y, i, h, 2)
    numerator = -y[i - 2] + 16 * y[i - 1] - 30 * y[i] + 16 * y[i + 1] - y[i + 2]
    return numerator / (12 * h**2)
