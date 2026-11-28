"""Método de Newton-Raphson aplicado al mecanismo de cuatro barras (solo NumPy).

Contenido
---------
* newton_raphson: resuelve sistemas de ecuaciones no lineales F(x) = 0.
* lazo_cuatro_barras: ecuaciones de cierre del lazo y su Jacobiano.
* cuatro_barras_analitica: solución geométrica (referencia y estimado inicial).
* barrido_cuatro_barras: resuelve el mecanismo para muchos ángulos de entrada.

Notación del mecanismo:
    r1 = bancada (O2-O4, sobre el eje x), r2 = manivela (entrada),
    r3 = acoplador, r4 = balancín.
    Incógnitas: theta3 (acoplador) y theta4 (balancín), dado theta2.
"""
import numpy as np


# ---------------------------------------------------------------------------
# 1. Newton-Raphson para sistemas  F(x) = 0
# ---------------------------------------------------------------------------
def newton_raphson(F, J, x0, tol=1e-8, max_iter=50):
    """Resuelve F(x) = 0 con Newton-Raphson.

    Devuelve (x, historial, convergio) donde historial es una lista de
    tuplas (iteración, x, ||F(x)||).
    """
    x = np.array(x0, dtype=float)
    res = np.linalg.norm(F(x))
    historial = [(0, x.copy(), res)]
    if res < tol:
        return x, historial, True
    for k in range(1, max_iter + 1):
        try:
            dx = np.linalg.solve(J(x), -F(x))
        except np.linalg.LinAlgError:  # Jacobiano singular
            return x, historial, False
        x = x + dx
        res = np.linalg.norm(F(x))
        historial.append((k, x.copy(), res))
        if not np.isfinite(res):
            return x, historial, False
        if res < tol:
            return x, historial, True
    return x, historial, False


# ---------------------------------------------------------------------------
# 2. Mecanismo de cuatro barras
# ---------------------------------------------------------------------------
def lazo_cuatro_barras(theta2, r1, r2, r3, r4):
    """Devuelve F(x) y su Jacobiano J(x) para x = [theta3, theta4]."""

    def F(x):
        th3, th4 = x
        return np.array(
            [
                r2 * np.cos(theta2) + r3 * np.cos(th3) - r4 * np.cos(th4) - r1,
                r2 * np.sin(theta2) + r3 * np.sin(th3) - r4 * np.sin(th4),
            ]
        )

    def J(x):
        th3, th4 = x
        return np.array(
            [
                [-r3 * np.sin(th3), r4 * np.sin(th4)],
                [r3 * np.cos(th3), -r4 * np.cos(th4)],
            ]
        )

    return F, J


def cuatro_barras_analitica(theta2, r1, r2, r3, r4, signo=1):
    """Solución cerrada (intersección de dos circunferencias).

    Sirve como estimado inicial y como referencia para validar Newton-Raphson.
    Devuelve None si el mecanismo no se puede ensamblar con ese theta2.
    """
    A = np.array([r2 * np.cos(theta2), r2 * np.sin(theta2)])
    O4 = np.array([r1, 0.0])
    v = O4 - A
    d = float(np.hypot(v[0], v[1]))
    if d < 1e-12 or d > r3 + r4 or d < abs(r3 - r4):
        return None
    a = (r3**2 - r4**2 + d**2) / (2 * d)
    hh = np.sqrt(max(r3**2 - a**2, 0.0))
    M = A + a * v / d
    perp = np.array([-v[1], v[0]]) / d
    B = M + signo * hh * perp
    th3 = np.arctan2(B[1] - A[1], B[0] - A[0])
    th4 = np.arctan2(B[1], B[0] - r1)
    return np.array([th3, th4])


def barrido_cuatro_barras(thetas2, r1, r2, r3, r4, signo=1, tol=1e-10):
    """Resuelve el mecanismo para muchos theta2 usando continuación:
    la solución anterior es el estimado inicial del siguiente punto.

    Devuelve un arreglo (n, 2) con [theta3, theta4]; NaN donde no hay solución.
    """
    sol = np.full((len(thetas2), 2), np.nan)
    previo = None
    for i, t2 in enumerate(thetas2):
        if previo is None:
            previo = cuatro_barras_analitica(t2, r1, r2, r3, r4, signo)
            if previo is None:
                continue
        F, J = lazo_cuatro_barras(t2, r1, r2, r3, r4)
        x, _, ok = newton_raphson(F, J, previo, tol)
        if ok:
            sol[i] = x
            previo = x
        else:
            previo = None
    return sol
