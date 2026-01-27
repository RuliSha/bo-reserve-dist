import numpy as np
from scipy.optimize import linprog
from scipy.optimize import minimize_scalar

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
        method="highs",
        options={'tol': 1e-12}
    )

    if not res.success:
        raise RuntimeError(res.message)

    x_opt = res.x[:n]
    t_opt = res.x[-1]

    return x_opt, t_opt


def compute_l_p(r):
    """
    Compute l_p from r_p by minimizing
    (r - x) / (r - (r-1)/ln(x)) over x in (0, r)
    """
    def objective(x):
        return (r - x) / (r - (r - 1) / np.log(x))

    res = minimize_scalar(
        objective,
        bounds=(1e-12, r - 1e-12),
        method="bounded"
    )

    if not res.success:
        raise RuntimeError("Failed to compute l_p")

    return res.fun

def compute_d_ij(a_i, a_j):
    """
    Compute d_{i,j} given a_i and a_j
    """
    a_ij = a_j * (1 - a_i) / (a_i * (1 - a_j))

    def objective(x):
        return 1 + x * (1 - a_ij) * np.log(x)

    res = minimize_scalar(
        objective,
        bounds=(1e-12, 1 - 1e-12),
        method="bounded"
    )

    if not res.success:
        raise RuntimeError("Failed to compute d_ij")

    return res.fun

def build_C(r_values):
    """
    Build the matrix C from an array of r_p values.

    Parameters
    ----------
    r_values : array-like, length R

    Returns
    -------
    C : ndarray, shape (R, R+1)
    l_vals : ndarray, length R
    """
    r_values = np.array(r_values)
    R = len(r_values)

    # Step 1: compute l_p values
    l_vals = np.array([compute_l_p(r) for r in r_values])

    # Step 2: build C
    C = np.zeros((R, R + 1))

    for i in range(R):
        for j in range(R):
            if j <= i:
                C[i, j] = l_vals[j]
            else:
                d_ij = compute_d_ij(l_vals[i], l_vals[j])
                C[i, j] = max(d_ij, r_values[i])

        # Special last column: j = R
        C[i, R] = r_values[i]

    return C, l_vals



# def generate_rp_grid(eps=1e-6):
#     part1 = np.arange(0.7, 0.8 + 1e-12, 0.005)
#     part2 = np.arange(0.8 + 0.01, 1.0 - eps + 1e-12, 0.01)
#     return np.concatenate([part1, part2])
#
# r_vals = generate_rp_grid()
# print(r_vals)


r_vals = [0.7, 0.705, 0.71, 0.717, 0.725, 0.732, 0.74, 0.75, 0.77, 0.785, 0.8, 0.9]
#
C, l_vals = build_C(r_vals)

print("l_p values:", l_vals)
print("C matrix:\n", C)
#
#
# C_2 = [
#     [0.746, 0.941, 0.8719, 0.819, 0.721, 0.7, 0.7],
#     [0.746, 0.71,  0.919, 0.857, 0.738, 0.71, 0.71],
#     [0.746, 0.71,  0.657,   0.92, 0.768, 0.725, 0.725],
#     [0.746, 0.71, 0.657, 0.6, 0.7806, 0.74, 0.74],
#     [0.746, 0.71, 0.657, 0.6, 0.416, 0.83, 0.8],
#     [0.746, 0.71, 0.657, 0.6, 0.416, 0.28, 0.85],
# ]
#
# C_3 = [
#     [0.746, 0.941, 0.8719, 0.819, 0.76,  0.721, 0.7],
#     [0.746, 0.71,  0.919, 0.857, 0.786, 0.738, 0.71],
#     [0.746, 0.71,  0.657, 0.92, 0.829,  0.768, 0.725],
#     [0.746, 0.71, 0.657, 0.6, 0.884, 0.7806, 0.74],
#     [0.746, 0.71, 0.657, 0.6, 0.507, 0.886, 0.77],
#     [0.746, 0.71, 0.657, 0.6, 0.507, 0.416, 0.8],
# ]
#
#
x, val = solve_minimax_lp(C)

print("x =", x)
print("min max value =", val)




