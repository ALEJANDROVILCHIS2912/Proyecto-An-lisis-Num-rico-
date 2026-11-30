import numpy as np

# Metodo de Newton-Raphson para resolver sistemas F(x) = 0
def newton_raphson(F, J, x0, tol=1e-8, max_iter=50):
    x = np.array(x0, dtype=float)
    error = np.linalg.norm(F(x))
    historial = [(0, x.copy(), error)]  # guarda (iteracion, vector x, norma del error)

    if error < tol:
        return x, historial, True

    for it in range(1, max_iter + 1):
        try:
            # Resolvemos el sistema lineal J * dx = -F
            dx = np.linalg.solve(J(x), -F(x))
        except np.linalg.LinAlgError:
            # Si el Jacobiano es singular (ej. puntos muertos), cortamos aqui
            return x, historial, False

        x = x + dx
        error = np.linalg.norm(F(x))
        historial.append((it, x.copy(), error))

        if error < tol:
            return x, historial, True

    return x, historial, False


# Define las funciones F(x) y J(x) del lazo vectorial para un angulo theta2 fijo
def lazo_cuatro_barras(theta2, r1, r2, r3, r4):
    # x = [theta3, theta4]
    def F(x):
        th3, th4 = x
        f1 = r2 * np.cos(theta2) + r3 * np.cos(th3) - r4 * np.cos(th4) - r1
        f2 = r2 * np.sin(theta2) + r3 * np.sin(th3) - r4 * np.sin(th4)
        return np.array([f1, f2])

    # Derivadas parciales respecto a theta3 y theta4
    def J(x):
        th3, th4 = x
        return np.array([
            [-r3 * np.sin(th3),  r4 * np.sin(th4)],
            [ r3 * np.cos(th3), -r4 * np.cos(th4)],
        ])

    return F, J


# Solucion geometrica exacta (interseccion de circulos entre A y O4)
# La usamos como referencia para comparar y como valor inicial
def cuatro_barras_analitica(theta2, r1, r2, r3, r4, signo=1):
    A = np.array([r2 * np.cos(theta2), r2 * np.sin(theta2)])
    O4 = np.array([r1, 0.0])
    
    vec = O4 - A
    d = np.linalg.norm(vec)  # distancia entre los nodos A y O4

    # Revisamos desigualdad del triangulo para ver si el mecanismo alcanza a cerrar
    if d == 0 or d > r3 + r4 or d < abs(r3 - r4):
        return None

    # Formulas geometricas para encontrar el punto B (union acoplador-balancin)
    a = (r3**2 - r4**2 + d**2) / (2 * d)
    h = np.sqrt(max(r3**2 - a**2, 0.0))
    
    punto_medio = A + a * (vec / d)
    perp = np.array([-vec[1], vec[0]]) / d  # vector perpendicular unitario
    B = punto_medio + signo * h * perp

    # Sacamos los angulos respecto a la horizontal
    th3 = np.arctan2(B[1] - A[1], B[0] - A[0])
    th4 = np.arctan2(B[1], B[0] - r1)
    return np.array([th3, th4])


# Resuelve para todo el arreglo de angulos de entrada (0 a 360)
def barrido_cuatro_barras(thetas2, r1, r2, r3, r4, signo=1, tol=1e-10):
    sol = np.full((len(thetas2), 2), np.nan)  # matriz llena de NaN por defecto
    semilla = None

    for i, t2 in enumerate(thetas2):
        # Si venimos de un angulo donde no cerraba, arrancamos con la analitica
        if semilla is None:
            semilla = cuatro_barras_analitica(t2, r1, r2, r3, r4, signo)
            if semilla is None:
                continue

        F, J = lazo_cuatro_barras(t2, r1, r2, r3, r4)
        x, _, convergio = newton_raphson(F, J, semilla, tol)

        if convergio:
            sol[i] = x
            semilla = x  # usamos esta solucion como semilla para el siguiente angulo
        else:
            semilla = None

    return sol