"""The noise of the estimates of chapters 21 and 22, computed from the table of the world by linear equations, without a single run.

A run from state s is one step and then a run from the next state s'. So every average over runs from s is an average over
the first step plus something about the run from s'. For the squares we need the averages of
G * G, G * X and X * X, where G is the return and X the estimate. They follow one after the other.
In the names below, a result with first axis s belongs to runs that start in s.
"""
import numpy as np


def _parts(P, R, policy, gamma):
    n, k = policy.shape
    chain = np.einsum("sa,san->sn", policy, P)[:, :n]
    psi = np.eye(k)[None] - policy[:, None]                          # [s, a, b]: slope of ln pi(a|s) for the preference of b
    solve = lambda right, g: np.linalg.solve(np.eye(n) - g * chain, right.reshape(n, -1)).reshape(right.shape)
    after = lambda x: np.concatenate([x, np.zeros((P.shape[2] - n, *x.shape[1:]))])          # after an end everything is 0
    return n, k, np.einsum("sa,san->san", policy, P), psi, solve, after


def to_go(P, R, policy, b, gamma=1):
    """X = sum over t of (G_t - b(S_t)) times the slope of ln pi(A_t|S_t). Returns its mean [s, j, b] and the mean square [s, j] of the part of state j."""
    n, k, w, psi, solve, after = _parts(P, R, policy, gamma)
    v = after(solve((w * R).sum((1, 2)), gamma))
    square = after(solve((w * (R ** 2 + 2 * gamma * R * v)).sum((1, 2)), gamma ** 2))
    b_ = np.asarray(b, float)[:, None, None]
    D1, D2 = R + gamma * v, R ** 2 + 2 * gamma * R * v + gamma ** 2 * square             # averages of G and G * G after a first step to s'
    own = np.eye(n)
    e = after(solve(np.einsum("san,san,sab,sj->sjb", w, D1 - b_, psi, own), 1))
    c = after(solve(np.einsum("san,san,sab,sj->sjb", w, D2 - b_ * D1, psi, own) + np.einsum("san,san,njb->sjb", w, R, e), gamma))
    size = (psi ** 2).sum(2)
    f = np.einsum("san,san,sa,sj->sj", w, D2 - 2 * b_ * D1 + b_ ** 2, size, own)
    f += 2 * np.einsum("san,sab,sj,san,njb->sj", w, psi, own, R - b_, e) + 2 * gamma * np.einsum("san,sab,sj,njb->sj", w, psi, own, c)
    return e[:n], solve(f, 1)


def whole(P, R, policy, gamma=1):
    """Y = sum of the slopes of ln pi, G the return of the whole run. Returns the averages of |Y|^2, G |Y|^2 and G^2 |Y|^2 for runs from state 0."""
    n, k, w, psi, solve, after = _parts(P, R, policy, gamma)
    own, size = np.eye(n), (psi ** 2).sum(2)
    term = lambda i, j: [[1], [1, 1], [1, 2, 1]][i][j] * w * R ** (i - j) * gamma ** j       # the term with G'^j in (r + gamma G')^i
    U, V, F = [np.ones(P.shape[2])], [], []                          # averages of G^i, G^i Y and G^i |Y|^2
    for i in (1, 2):
        U.append(after(solve(sum(np.einsum("san,n->s", term(i, j), U[j]) for j in range(i)), gamma ** i)))
    for i in range(3):
        y = sum(np.einsum("san,n,sab,sj->sjb", term(i, j), U[j], psi, own) for j in range(i + 1))
        V.append(after(solve(y + sum(np.einsum("san,njb->sjb", term(i, j), V[j]) for j in range(i)), gamma ** i)))
    for i in range(3):
        f = sum(np.einsum("san,n,sa->s", term(i, j), U[j], size) + 2 * np.einsum("san,sab,nsb->s", term(i, j), psi, V[j]) for j in range(i + 1))
        F.append(after(solve(f + sum(np.einsum("san,n->s", term(i, j), F[j]) for j in range(i)), gamma ** i)))
    return [x[0] for x in F]


def one_step(P, R, policy, V, gamma=1):
    """X = sum over t of (R + gamma V(S') - V(S)) times the slope of ln pi, for chapter 22. Returns its mean [j, b] and the average of |X|^2 for runs from state 0."""
    n, k, w, psi, solve, after = _parts(P, R, policy, gamma)
    own, error = np.eye(n), R + gamma * after(np.asarray(V, float)) - np.asarray(V, float)[:, None, None]
    e = after(solve(np.einsum("san,san,sab,sj->sjb", w, error, psi, own), 1))
    f = np.einsum("san,san,sa->s", w, error ** 2, (psi ** 2).sum(2)) + 2 * np.einsum("san,san,sab,nsb->s", w, error, psi, e)
    return e[0], solve(f, 1)[0]
