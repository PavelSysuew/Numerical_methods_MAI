import numpy as np
from src.functions import gauss
from src.functions import polynomial
from src.functions import least_squares_method
import matplotlib.pyplot as plt



def main():
    print("Вариант 19")
    x = np.array([-0.7, -0.4, -0.1, 0.2, 0.5, 0.8])
    y = np.array([-1.4754, -0.81152, -0.20017, 0.40136, 1.0236, 1.7273])

   

    a1, SSE1, MSE1, _ = least_squares_method(x, y, 1)
    a2, SSE2, MSE2, _ = least_squares_method(x, y, 2)
    a3, SSE3, MSE3, _ = least_squares_method(x, y, 3)


    print("\nМногочлен первой степени")
    print("Коэффициенты:", a1)
    print(f"P1(x) = {a1[0]:.2f} + {a1[1]:.2f}*x")
    print(f"MSE1 = {MSE1:.12f}")

    print("\nМногочлен второй степени")
    print("Коэффициенты:", a2)
    print(f"P2(x) = {a2[0]:.2f} + {a2[1]:.2f}*x + {a2[2]:.2f}*x^2")
    print(f"MSE2 = {MSE2:.12f}")

    print("\nМногочлен третьей степени")
    print("Коэффициенты:", a3)
    print(f"P3(x) = {a3[0]:.2f} + {a3[1]:.2f}*x + {a3[2]:.2f}*x^2 + {a3[3]:.2f}*x^3")
    print(f"MSE3 = {MSE3:.12f}")

    min_mse = min(MSE1, MSE2, MSE3)

    if min_mse == MSE1:
        print("\nЛучше всего приближает исходные точки P1(x).")
    elif min_mse == MSE2:
        print("\nЛучше всего приближает исходные точки P2(x).")
    else:
        print("\nЛучше всего приближает исходные точки P3(x).")

    # Все точки на оси абсцис. 
    x_plot = np.linspace(x.min(), x.max(), 300)

    # Точки уже известных полиномов
    y_plot1 = polynomial(x_plot, a1)
    y_plot2 = polynomial(x_plot, a2)
    y_plot3 = polynomial(x_plot, a3)

    plt.figure(figsize=(12, 8))
    plt.plot(x_plot, y_plot1, label="P1(x)")
    plt.plot(x_plot, y_plot2, label="P2(x)")
    plt.plot(x_plot, y_plot3, label="P3(x)")
    plt.scatter(x, y, color="black", label="Исходные точки", zorder=3)

    plt.title("Аппроксимация методом наименьших квадратов")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(True)
    plt.legend()
    plt.show()


    

if __name__ == "__main__":
    main()