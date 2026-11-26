import tkinter as tk
from tkinter import ttk
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from src.functions import least_squares_method, polynomial


def on_click():
    x_text = x_entry.get()
    y_text = y_entry.get()

    x_parts = x_text.split()
    y_parts = y_text.split()

    try:
        x = np.array(x_parts, dtype=float)
        y = np.array(y_parts, dtype=float)
    except ValueError:
        result.config(text="Введи числа через пробел. Например: 1.5 2 3")
        return

    if x.size == 0 or y.size == 0:
        result.config(text="Заполни оба поля.")
        return

    if x.size != y.size:
        result.config(text=f"Количество значений должно совпадать: x — {x.size}, y — {y.size}.")
        return

    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        result.config(text="Введи конечные числа.")
        return

    if np.unique(x).size < 4:
        result.config(text="Для многочлена третьей степени нужны 4 разных узла x.")
        return

    try:
        a1, SSE1, MSE1, r1 = least_squares_method(x, y, 1)
        a2, SSE2, MSE2, r2 = least_squares_method(x, y, 2)
        a3, SSE3, MSE3, r3 = least_squares_method(x, y, 3)
    except ValueError as error:
        result.config(text=f"Ошибка расчёта: {error}")
        return

    min_mse = min(MSE1, MSE2, MSE3)

    if min_mse == MSE1:
        best = "P1(x)"
    elif min_mse == MSE2:
        best = "P2(x)"
    else:
        best = "P3(x)"

    result.config(
        text=(
            "Многочлен первой степени\n"
            f"Коэффициенты: {a1}\n"
            f"P1(x) = {a1[0]:.8f} + {a1[1]:.8f}*x\n"
            f"MSE1 = {MSE1:.12f}\n"
            f"SSE1 = {SSE1:.12f}\n"
            
            "\nМногочлен второй степени\n"
            f"Коэффициенты: {a2}\n"
            f"P2(x) = {a2[0]:.8f} + {a2[1]:.8f}*x + {a2[2]:.8f}*x^2\n"
            f"MSE2 = {MSE2:.12f}\n"
            f"SSE2 = {SSE2:.12f}\n"
            
            "\nМногочлен третьей степени\n"
            f"Коэффициенты: {a3}\n"
            f"P3(x) = {a3[0]:.8f} + {a3[1]:.8f}*x + {a3[2]:.8f}*x^2 + {a3[3]:.8f}*x^3\n"
            f"MSE3 = {MSE3:.12f}\n"
            f"SSE3 = {SSE3:.12f}\n"

            f"\nВыбранный многочлен по минимуму MSE: {best}\n"
        )
    )


    draw_graphs(x, y, a1, a2, a3)
    draw_errors(x, r1, r2, r3)


def draw_graphs(x, y, a1, a2, a3):
    x_plot = np.linspace(x.min(), x.max(), 300)

    ax.clear()

    ax.plot(x_plot, polynomial(x_plot, a1), label="P1(x)")
    ax.plot(x_plot, polynomial(x_plot, a2), label="P2(x)")
    ax.plot(x_plot, polynomial(x_plot, a3), label="P3(x)")
    ax.scatter(x, y, color="black", label="Исходные точки", zorder=3)

    ax.set_title("Аппроксимация методом наименьших квадратов")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True)
    ax.legend()

    canvas.draw()


def draw_errors(x, r1, r2, r3):
    order = np.argsort(x, kind="stable")
    x_sorted = x[order]

    error_ax.clear()
    error_ax.axhline(0, color="gray", linestyle="--")

    error_ax.plot(x_sorted, r1[order] ** 2, label="P1(x)", marker="o")
    error_ax.plot(x_sorted, r2[order] ** 2, label="P2(x)", marker="s")
    error_ax.plot(x_sorted, r3[order] ** 2, label="P3(x)", marker="x")

    error_ax.set_title("Квадраты ошибок в исходных узлах")
    error_ax.set_xlabel("x")
    error_ax.set_ylabel("r² = (y - P(x))²")
    error_ax.grid(True)
    error_ax.legend()

    error_canvas.draw()


window = tk.Tk()
window.title("ЛР № 3.3 - метод наименьших квадратов")

tk.Label(window, text="Узлы x через пробел").pack()
x_entry = tk.Entry(window, width=45)
x_entry.insert(0, "-0.7 -0.4 -0.1 0.2 0.5 0.8")
x_entry.pack()

tk.Label(window, text="Значения y через пробел").pack()
y_entry = tk.Entry(window, width=45)
y_entry.insert(0, "-1.4754 -0.81152 -0.20017 0.40136 1.0236 1.7273")
y_entry.pack()

button = tk.Button(window, text="Расчитать", command=on_click)
button.pack(pady=8)

tabs = ttk.Notebook(window)
tabs.pack(fill="both", expand=True, padx=8, pady=8)

result_tab = ttk.Frame(tabs)
graphs_tab = ttk.Frame(tabs)
errors_tab = ttk.Frame(tabs)

tabs.add(result_tab, text="Результаты")
tabs.add(graphs_tab, text="Графики")
tabs.add(errors_tab, text="Ошибки")

result = tk.Label(result_tab, text="Нажми кнопку «Рассчитать»", justify="left")
result.pack(anchor="nw", padx=8, pady=8)

figure = Figure(figsize=(8, 5))
ax = figure.subplots()

canvas = FigureCanvasTkAgg(figure, master=graphs_tab)
canvas.get_tk_widget().pack(fill="both", expand=True)

error_figure = Figure(figsize=(8, 5))
error_ax = error_figure.subplots()
error_canvas = FigureCanvasTkAgg(error_figure, master=errors_tab)
error_canvas.get_tk_widget().pack(fill="both", expand=True)

window.mainloop()
