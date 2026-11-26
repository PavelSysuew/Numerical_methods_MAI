import tkinter as tk
from tkinter import scrolledtext, ttk
import numpy as np
from src.functions import get_step, find_node
from src.functions import first_derivative_3, second_derivative_3
from src.functions import first_derivative_5, second_derivative_5
from src.functions import is_uniform_grid


def show_result(text):
    output.configure(state="normal")
    output.delete("1.0", tk.END)
    output.insert("1.0", text)
    output.configure(state="disabled")


def on_click():
    x_text = x_entry.get().replace(",", ".")
    y_text = y_entry.get().replace(",", ".")
    x_star_text = x_star_entry.get().replace(",", ".")
    try:
        x = np.array(x_text.split(), dtype=float)
        y = np.array(y_text.split(), dtype=float)
        x_star = float(x_star_text)
    except ValueError:
        show_result("Введите узлы и значения числами через пробел, а в поле x* — одно число.")
        return

    if x.size != y.size:
        show_result("Введите одномерные списки x и y одинаковой длины.")
        return
    if x.size < 3:
        show_result("Для центральных формул нужны как минимум три узла.")
        return
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)) or not np.isfinite(x_star):
        show_result("Значения x, y и x* должны быть конечными числами.")
        return
    if not is_uniform_grid(x):
        show_result("Сетка должна быть равномерной и строго возрастающей.")
        return

    h = get_step(x)
    try:
        i = find_node(x, x_star)
    except ValueError as error:
        show_result(str(error))
        return

    text = "Исходная таблица\n"
    text += f"{'i':>3} {'x_i':>12} {'y_i':>12}\n"
    for k in range(len(x)):
        text += f"{k:3} {x[k]:12.8g} {y[k]:12.8g}\n"

    text += (
        "\n"
        f"Точка вычисления x* = {x_star:g}\n"
        f"Индекс узла i = {i}\n"
        f"Шаг сетки h = {h:g}"
    )

    if i == 0 or i == len(y) - 1:
        show_result(text + "\n\nДля центральной формулы нужен хотя бы один узел с каждой стороны от x*.")
        return

    first_3 = first_derivative_3(y, i, h)
    second_3 = second_derivative_3(y, i, h)
    text += (
        "\n\nМетод по трём узлам, порядок O(h^2)\n"
        f"Использованные узлы: {x[i - 1:i + 2]}\n"
        f"Первая производная  f'(x*) = {first_3:.8f}\n"
        f"Вторая производная f''(x*) = {second_3:.8f}"
    )

    if i < 2 or i >= len(y) - 2:
        show_result(text + "\n\nПятиузловый метод требует по два узла с каждой стороны от x*.")
        return

    first_5 = first_derivative_5(y, i, h)
    second_5 = second_derivative_5(y, i, h)
    text += (
        "\n\nМетод по пяти узлам (основной), порядок O(h^4)\n"
        f"Использованные узлы: {x[i - 2:i + 3]}\n"
        f"Первая производная  f'(x*) = {first_5:.8f}\n"
        f"Вторая производная f''(x*) = {second_5:.8f}\n"
        "\nАбсолютная разность результатов двух методов\n"
        f"Первая производная  {abs(first_5 - first_3):.8f}\n"
        f"Вторая производная {abs(second_5 - second_3):.8f}"
    )
    show_result(text)


if __name__ == "__main__":
    window = tk.Tk()
    window.title("ЛР № 3.4 — Численное дифференцирование")

    ttk.Label(window, text="Узлы x через пробел").pack()
    x_entry = ttk.Entry(window, width=45)
    x_entry.insert(0, "-1 0 1 2 3")
    x_entry.pack()

    ttk.Label(window, text="Значения y через пробел").pack()
    y_entry = ttk.Entry(window, width=45)
    y_entry.insert(0, "-1.7854 0 1.7854 3.1071 4.2490")
    y_entry.pack()

    ttk.Label(window, text="Точка вычисления x*").pack()
    x_star_entry = ttk.Entry(window, width=45)
    x_star_entry.insert(0, "1")
    x_star_entry.pack()

    ttk.Button(window, text="Рассчитать", command=on_click).pack(pady=8)
    output = scrolledtext.ScrolledText(window, width=66, height=30, state="disabled")
    output.pack(fill="both", expand=True, padx=8, pady=(0, 8))
    on_click()
    window.mainloop()
