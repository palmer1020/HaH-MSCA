from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, FrozenSet, List, Sequence, Tuple, Optional, Dict, Any
import math
import random
import time


# -------------------------
# Types
# -------------------------
Element = int
SetT = FrozenSet[Element]
Vector = List[float]          # length n
Matrix = List[List[float]]    # shape k x n

SubmodularFn = Callable[[SetT], float]


# -------------------------
# Result container
# -------------------------
@dataclass
class LeRelSolveResult:
    X: Matrix                               # k x n feasible assignment (columns sum to 1)
    history: List[Dict[str, Any]]           # per logging step: iter, obj, eta, time_sec
    best_obj: float                         # best (lowest) seen objective
    best_X: Matrix                          # snapshot of best X
    meta: Dict[str, Any]                    # misc info


# ============================================================
# Part 1. Lovasz extension: value + one subgradient
# ============================================================
def lovasz_value_and_subgrad(
    f: SubmodularFn,
    x: Sequence[float],
    ground_elems: Sequence[Element],
) -> Tuple[float, Vector]:
    """
    Compute Lovasz extension value and one subgradient 
s.
    """
    n = len(ground_elems)
    if len(x) != n:
        raise ValueError("lovasz_value_and_subgrad: x length mismatch with ground_elems.")

    # stable tie-break by element id to keep deterministic
    order = sorted(range(n), key=lambda idx: (-x[idx], ground_elems[idx]))

    S = set()
    prev_val = 0.0
    g: Vector = [0.0] * n
    val = 0.0

    for t, pos in enumerate(order):
        S.add(ground_elems[pos])
        cur_val = float(f(frozenset(S)))
        m = cur_val - prev_val
        prev_val = cur_val

        g[pos] = m
        val += x[pos] * m

    return val, g


def le_rel_objective(
    f_list: Sequence[SubmodularFn],
    X: Matrix,
    ground_elems: Sequence[Element],
) -> float:
    """
    Compute sum_i \hat f_i(x_i) using Lovasz expansion (and oracle calls).
    """
    if len(f_list) != len(X):
        raise ValueError("le_rel_objective: f_list length must match number of rows in X.")
    obj = 0.0
    for i in range(len(f_list)):
        val_i, _ = lovasz_value_and_subgrad(f_list[i], X[i], ground_elems)
        obj += val_i
    return obj


# ============================================================
# Part 2. Simplex projection (per element column)
# ============================================================
def project_to_simplex(v: Sequence[float], z: float = 1.0) -> Vector:
    """
    Euclidean projection onto simplex:
      {x >= 0, sum x = z}
    O(k log k).

    Reference: standard "sorting threshold" algorithm.
    """
    if z <= 0:
        raise ValueError("project_to_simplex: z must be > 0.")
    k = len(v)
    if k == 0:
        return []

    u = sorted(v, reverse=True)
    cssv = 0.0
    rho = -1
    theta = 0.0
    for j in range(k):
        cssv += u[j]
        t = (cssv - z) / (j + 1)
        if u[j] - t > 0:
            rho = j
            theta = t

    if rho == -1:
        # All projected to 0 would violate sum=z; fallback to uniform
        return [z / k] * k

    return [max(vi - theta, 0.0) for vi in v]


def project_columns_to_simplex(X: Matrix, z: float = 1.0) -> Matrix:
    """
    Project each column of X (k x n) onto simplex sum=z.
    Ensures feasibility: for every element j, sum_i X[i][j] = z and X[i][j] >= 0.
    """
    k = len(X)
    if k == 0:
        return X
    n = len(X[0])
    for i in range(1, k):
        if len(X[i]) != n:
            raise ValueError("project_columns_to_simplex: X must be rectangular.")

    for j in range(n):
        col = [X[i][j] for i in range(k)]
        col_p = project_to_simplex(col, z=z)
        for i in range(k):
            X[i][j] = col_p[i]
    return X


# ============================================================
# Part 3. Initialization helpers
# ============================================================
def init_random_feasible_X(k: int, n: int, seed: int = 0) -> Matrix:
    """
    Random feasible initialization: each column is a random simplex point.
    """
    rng = random.Random(seed)
    X: Matrix = [[0.0 for _ in range(n)] for _ in range(k)]
    for j in range(n):
        r = [rng.random() for _ in range(k)]
        s = sum(r)
        if s <= 0:
            for i in range(k):
                X[i][j] = 1.0 / k
        else:
            for i in range(k):
                X[i][j] = r[i] / s
    return X


def init_uniform_feasible_X(k: int, n: int) -> Matrix:
    """
    Uniform feasible initialization: X[i][j] = 1/k for all i,j.
    """
    val = 1.0 / k
    return [[val for _ in range(n)] for _ in range(k)]


# ============================================================
# Part 4. Projected subgradient solver for LE-REL
# ============================================================
def solve_le_rel_projected_subgradient(
    f_list: Sequence[SubmodularFn],
    ground_set: SetT,
    *,
    max_iters: int = 2000,
    step0: float = 0.5,
    step_decay: float = 0.5,
    step_min: float = 1e-6,
    log_every: int = 200,
    seed_init: int = 0,
    init: str = "random",             # "random" | "uniform" | "custom"
    X0: Optional[Matrix] = None,      # used if init="custom"
    track_best: bool = True,
    plateau_window: Optional[int] = None,   # W: check over last W iters. None = disabled
    plateau_eps: float = 1e-4,        # epsilon: |best(t)-best(t-W)|/max(1,|best(t-W)|) < eps
    plateau_patience: int = 2,        # stop after this many consecutive windows satisfy
) -> LeRelSolveResult:
    """
    Solve LE-REL approximately via projected subgradient.

    Update rule:
      X <- Proj( X - eta_t * G )
    where G[i] is a subgradient of \hat f_i at x_i.

    Step schedule:
      eta_t = max(step_min, step0 / t^{step_decay})

    Notes:
      - This is an oracle-first-order method (engineering-friendly).
      - For theory-grade polytime, paper references ellipsoid; we do not implement it here.
      - Objective evaluations require O(k*n) oracle calls each logged iteration;
        each gradient step uses O(k*n) oracle calls (n per i).
    """
    k = len(f_list)
    if k < 2:
        raise ValueError("solve_le_rel_projected_subgradient: k must be >= 2.")
    elems = sorted(list(ground_set))
    n = len(elems)
    if n == 0:
        raise ValueError("solve_le_rel_projected_subgradient: ground_set is empty.")

    # init X
    if init == "random":
        X = init_random_feasible_X(k, n, seed=seed_init)
    elif init == "uniform":
        X = init_uniform_feasible_X(k, n)
    elif init == "custom":
        if X0 is None:
            raise ValueError("init='custom' requires X0.")
        X = [row[:] for row in X0]
        if len(X) != k or any(len(row) != n for row in X):
            raise ValueError("X0 must have shape (k x n).")
        # project to be safe
        project_columns_to_simplex(X, z=1.0)
    else:
        raise ValueError("init must be one of {'random','uniform','custom'}.")

    history: List[Dict[str, Any]] = []
    best_obj = float("inf")
    best_X = [row[:] for row in X]
    best_obj_history: List[float] = []  # best_obj at end of each iter (for plateau check)
    plateau_count = 0
    meta: Dict[str, Any] = {
        "k": k, "n": n, "max_iters": max_iters,
        "step0": step0, "step_decay": step_decay, "step_min": step_min,
        "init": init, "seed_init": seed_init, "track_best": track_best,
        "plateau_window": plateau_window, "plateau_eps": plateau_eps,
        "plateau_patience": plateau_patience,
        "plateau_stopped": False, "plateau_at_iter": None,
    }

    t0 = time.time()

    for t in range(1, max_iters + 1):
        # compute subgradients and objective
        obj = 0.0
        G: Matrix = [[0.0 for _ in range(n)] for _ in range(k)]
        for i in range(k):
            val_i, g_i = lovasz_value_and_subgrad(f_list[i], X[i], elems)
            obj += val_i
            G[i] = g_i

        if track_best and obj < best_obj:
            best_obj = obj
            best_X = [row[:] for row in X]

        cur_best = best_obj if track_best else obj
        best_obj_history.append(cur_best)

        # plateau judgment: |best(t) - best(t-W)| / max(1, |best(t-W)|) < eps
        if plateau_window is not None and t > plateau_window and len(best_obj_history) > plateau_window:
            ref = best_obj_history[t - 1 - plateau_window]
            denom = max(1.0, abs(ref))
            rel_change = abs(cur_best - ref) / denom
            if rel_change < plateau_eps:
                plateau_count += 1
                if plateau_count >= plateau_patience:
                    eta_t = max(step_min, step0 / (t ** step_decay))
                    meta["plateau_stopped"] = True
                    meta["plateau_at_iter"] = int(t)
                    if log_every > 0 and t % log_every != 0:
                        history.append({
                            "iter": t,
                            "obj": float(obj),
                            "eta": float(eta_t),
                            "time_sec": float(time.time() - t0),
                        })
                    break
            else:
                plateau_count = 0

        # step size
        eta = step0 / (t ** step_decay)
        if eta < step_min:
            eta = step_min

        # gradient step
        for i in range(k):
            Xi = X[i]
            Gi = G[i]
            for j in range(n):
                Xi[j] -= eta * Gi[j]

        # projection back to feasible set (column-wise simplex)
        project_columns_to_simplex(X, z=1.0)

        # logging
        if log_every > 0 and (t % log_every == 0 or t == 1 or t == max_iters):
            history.append({
                "iter": t,
                "obj": float(obj),
                "eta": float(eta),
                "time_sec": float(time.time() - t0),
            })

    # if not tracking best, best = last
    if not track_best:
        best_obj = le_rel_objective(f_list, X, elems)
        best_X = [row[:] for row in X]

    return LeRelSolveResult(
        X=X,
        history=history,
        best_obj=float(best_obj),
        best_X=best_X,
        meta=meta,
    )


# ============================================================
# Part 5. Sanity checks
# ============================================================
def check_feasible_columns_simplex(X: Matrix, tol: float = 1e-6) -> Tuple[bool, str]:
    """
    Verify feasibility: X[i][j] >= 0 and sum_i X[i][j] == 1 for all columns j.
    """
    k = len(X)
    if k == 0:
        return False, "X has zero rows."
    n = len(X[0])
    for i in range(k):
        if len(X[i]) != n:
            return False, "X is not rectangular."
    for j in range(n):
        s = 0.0
        for i in range(k):
            if X[i][j] < -tol:
                return False, f"Negative entry at (i={i}, j={j}): {X[i][j]}"
            s += X[i][j]
        if abs(s - 1.0) > 10 * tol:
            return False, f"Column sum not 1 at j={j}: sum={s}"
    return True, "OK"


# ============================================================
# Part 6. Optional: finite-difference debug (slow)
# ============================================================
def debug_check_subgradient(
    f: SubmodularFn,
    x: Sequence[float],
    ground_elems: Sequence[Element],
    eps: float = 1e-5,
    num_coords: int = 5,
    seed: int = 0,
) -> Dict[str, Any]:
    """
    Debug utility: compare Lovasz subgradient directional behavior
    with finite-difference estimates on a few random coordinates.

    Not for production use (calls f many times).
    """
    rng = random.Random(seed)
    n = len(ground_elems)
    val, g = lovasz_value_and_subgrad(f, x, ground_elems)

    coords = [rng.randrange(n) for _ in range(min(num_coords, n))]
    approx = {}
    for c in coords:
        x2 = list(x)
        x2[c] += eps
        v2, _ = lovasz_value_and_subgrad(f, x2, ground_elems)
        fd = (v2 - val) / eps
        approx[c] = {"finite_diff": fd, "subgrad": g[c]}
    return {"val": val, "checks": approx}
