import numpy as np
from scipy.optimize import minimize_scalar, linprog

# --------------------------------------------------
# 1. Compute l_p from r_p
# --------------------------------------------------

def compute_l_p(r):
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


# --------------------------------------------------
# 2. Compute d_{i,j}
# --------------------------------------------------

def compute_d_ij(a_i, a_j):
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


# --------------------------------------------------
# 3. Build matrix C
# --------------------------------------------------

def build_C(r_values):
    r_values = np.array(r_values)
    R = len(r_values)

    l_vals = np.array([compute_l_p(r) for r in r_values])
    C = np.zeros((R, R + 1))

    for i in range(R):
        for j in range(R):
            if j <= i:
                C[i, j] = l_vals[j]
            else:
                d_ij = compute_d_ij(l_vals[i], l_vals[j])
                C[i, j] = max(d_ij, r_values[i])

        # last column
        C[i, R] = r_values[i]

    return C


# --------------------------------------------------
# 4. Solve min_x max_k C[k] @ x
# --------------------------------------------------

def solve_minimax_lp(C):
    C = np.asarray(C)
    m, n = C.shape

    # variables: x_1,...,x_n, t
    c = np.zeros(n + 1)
    c[-1] = 1

    A_ub = np.zeros((m, n + 1))
    A_ub[:, :n] = C
    A_ub[:, -1] = -1
    b_ub = np.zeros(m)

    A_eq = np.zeros((1, n + 1))
    A_eq[0, :n] = 1
    b_eq = np.array([1])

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

    return res.x[:-1], res.x[-1]


# --------------------------------------------------
# 5. Adaptive refinement
# --------------------------------------------------

def adaptive_r_vals(
    r_init,
    max_iter=10,
    weight_tol=1e-4,
    gap_tol=1e-3
):
    r_vals = np.array(r_init)

    for it in range(max_iter):
        C = build_C(r_vals)
        x, val = solve_minimax_lp(C)

        intervals = set()

        # weight-based refinement
        active = np.where(x > weight_tol)[0]
        for j in active:
            if j < len(r_vals) - 1:
                intervals.add((j, j + 1))

        # gap-based refinement
        for j in range(len(r_vals) - 1):
            if np.max(np.abs(C[:, j + 1] - C[:, j])) > gap_tol:
                intervals.add((j, j + 1))

        if not intervals:
            print(f"Converged after {it} iterations")
            break

        new_points = [(r_vals[i] + r_vals[j]) / 2 for i, j in intervals]
        r_vals = np.unique(np.sort(np.concatenate([r_vals, new_points])))

        print(f"Iteration {it}: grid size = {len(r_vals)}, value = {val:.6f}")

    return r_vals, val


# --------------------------------------------------
# 6. Run everything
# --------------------------------------------------

if __name__ == "__main__":
    r_init = [
        0.746,
        0.8,
        0.9,
        0.97,
        1 - 1e-6
    ]

    r_vals, val = adaptive_r_vals(r_init)

    print("\nFinal result")
    print("Grid size:", len(r_vals))
    print("r values:")
    print(r_vals)
    print("LP value:", val)
