import numpy as np


def gauss(A, b):
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)

    N = len(b)

    # Формирование расширенной матрицы
    M = np.column_stack((A, b))

    # Порог для проверки ведущих элементов
    eps = 1e-12 * np.max(np.abs(A))

    # Прямой ход
    for k in range(N - 1):

        # Выбор главного элемента
        p = k + np.argmax(np.abs(M[k:, k]))

        if abs(M[p, k]) <= eps:
            raise ValueError("Матрица вырождена или близка к вырожденной")

        # Перестановка строк
        M[[k, p]] = M[[p, k]]

        # Обнуление элементов под диагональю
        for i in range(k + 1, N):
            mu = M[i, k] / M[k, k]

            M[i, k:] -= mu * M[k, k:]

            M[i, k] = 0.0

    # Обратный ход
    a = np.zeros(N)

    for i in range(N - 1, -1, -1):

        if abs(M[i, i]) <= eps:
            raise ValueError("Матрица вырождена или близка к вырожденной")

        s = np.sum(M[i, i + 1:N] * a[i + 1:N])

        a[i] = (M[i, N] - s) / M[i, i]

    return a




def polynomial(x, a):
    m = len(a) - 1
    p = a[m]

    for i in range(m - 1, -1, -1):
        p = p * x + a[i]

    return p


def least_squares_method(x, y, m):
    # Составим массив с вспомогательными суммами
        s = np.zeros(2*m + 1)
        for l in range(2*m + 1):
            s[l] = np.sum(x**l)
    
        # Правая часть в СЛАУ
        b = np.zeros([m + 1])
        for k in range(m + 1):
            b[k] = np.sum(x**k * y)
    
        # Составим матрицу A в СЛАУ
        A = np.zeros((m + 1, m + 1))
        for k in range(m + 1):
            for j in range(m + 1):
                A[k, j] = s[k + j]
    
        # С помощью метода Гаусса найдём a
        a = gauss(A, b)
    
        # Вычислим значение многочлена с помощью схемы Горнера
        y_pred = polynomial(x, a)
    
        # Вектор ошибок 
        r = y - y_pred
    
        # Сумма квадратов ошибок
        SSE = np.sum(r ** 2)
        
        # Средняя квадратичная ошибка
        MSE = SSE / y.size
    
    
        return a, SSE, MSE, r