import numpy as np
from scipy.optimize import linprog

def solve_minimax_lp(C):
    """
    Solves min_x max_k C[k] @ x
    s.t. sum(x) = 1, 0 <= x_i <= 1

    Parameters
    ----------
    C : array-like, shape (m, n)
        Each row is the coefficient vector of one linear expression.

    Returns
    -------
    x_opt : optimal x
    t_opt : optimal value of the max
    """
    C = np.array(C)
    m, n = C.shape

    # Decision variables: [x_1, ..., x_n, t]
    num_vars = n + 1

    # Objective: minimize t
    c = np.zeros(num_vars)
    c[-1] = 1

    # Inequality constraints: C[k] @ x - t <= 0
    A_ub = np.zeros((m, num_vars))
    A_ub[:, :n] = C
    A_ub[:, -1] = -1
    b_ub = np.zeros(m)

    # Equality constraint: sum(x) = 1
    A_eq = np.zeros((1, num_vars))
    A_eq[0, :n] = 1
    b_eq = np.array([1])

    # Bounds: 0 <= x_i <= 1, t free
    bounds = [(0, 1)] * n + [(None, None)]

    res = linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs"
    )

    if not res.success:
        raise RuntimeError(res.message)

    x_opt = res.x[:n]
    t_opt = res.x[-1]

    return x_opt, t_opt


C_2 = [
    [0.746, 0.941, 0.8719, 0.819, 0.721, 0.7, 0.7],
    [0.746, 0.71,  0.919, 0.857, 0.738, 0.71, 0.71],
    [0.746, 0.71,  0.657,   0.92, 0.768, 0.725, 0.725],
    [0.746, 0.71, 0.657, 0.6, 0.7806, 0.74, 0.74],
    [0.746, 0.71, 0.657, 0.6, 0.416, 0.83, 0.8],
    [0.746, 0.71, 0.657, 0.6, 0.416, 0.28, 0.85],
]

C_3 = [
    [0.746, 0.941, 0.8719, 0.819, 0.76,  0.721, 0.7],
    [0.746, 0.71,  0.919, 0.857, 0.786, 0.738, 0.71],
    [0.746, 0.71,  0.657, 0.92, 0.829,  0.768, 0.725],
    [0.746, 0.71, 0.657, 0.6, 0.884, 0.7806, 0.74],
    [0.746, 0.71, 0.657, 0.6, 0.507, 0.886, 0.77],
    [0.746, 0.71, 0.657, 0.6, 0.507, 0.416, 0.8],
]


x, val = solve_minimax_lp(C_3)

print("x =", x)
print("min max value =", val)
