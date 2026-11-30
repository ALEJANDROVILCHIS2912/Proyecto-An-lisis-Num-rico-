import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import time

# Funciones del archivo metodos.py donde viene la matematica del lazo y Newton
from metodos import (
    barrido_cuatro_barras,
    cuatro_barras_analitica,
    lazo_cuatro_barras,
    newton_raphson,
)

# Configuracion basica de la pagina en ancho completo
st.set_page_config(
    page_title="Mecanismo de cuatro barras - Newton-Raphson",
    layout="wide",
)

st.title("Mecanismo de cuatro barras")
st.write("Proyecto de Análisis Numérico - Análisis de posición con Newton-Raphson")

# Actualiza la grafica en el mismo espacio de la pantalla para poder animar
def mostrar_grafica(espacio, fig):
    espacio.pyplot(fig)
    plt.close(fig)

# Guarda en cache el barrido de 0 a 360 para no recalcularlo cada que mueves un slider
@st.cache_data(show_spinner=False)
def calcular_barrido(r1, r2, r3, r4, signo, n=181):
    th2 = np.radians(np.linspace(0, 360, n))
    return th2, barrido_cuatro_barras(th2, r1, r2, r3, r4, signo)

# Saca las coordenadas (x, y) de los nodos A, B y el punto acoplador P
def calcular_puntos(t2, t3, r2, r3, p, alpha):
    A = r2 * np.array([np.cos(t2), np.sin(t2)])
    B = A + r3 * np.array([np.cos(t3), np.sin(t3)])
    P = A + p * np.array([np.cos(t3 + alpha), np.sin(t3 + alpha)])
    return A, B, P

# Arma la figura del mecanismo en una posicion dada
def dibujar_mecanismo(r1, r2, r3, p, alpha, t2, t3, limites, trayectoria=None):
    fig, ax = plt.subplots(figsize=(6, 5))
    A, B, P = calcular_puntos(t2, t3, r2, r3, p, alpha)
    O4 = np.array([r1, 0.0])  # pivote fijo derecho

    # Dibuja la curva punteada que sigue P si el barrido funciono
    if trayectoria is not None:
        ax.plot(trayectoria[0], trayectoria[1], color="green", lw=1, label="Trayectoria de P")

    # Lineas de cada eslabon
    ax.plot([0, r1], [0, 0], "k--", lw=1)  # bancada
    ax.plot([0, A[0]], [0, A[1]], "o-", color="blue", lw=3, label="Manivela")
    ax.plot([A[0], B[0]], [A[1], B[1]], "o-", color="orange", lw=3, label="Acoplador")
    ax.plot([O4[0], B[0]], [O4[1], B[1]], "o-", color="red", lw=3, label="Balancín")
    
    # Triangulo sombreado del acoplador hacia el punto P
    ax.fill([A[0], B[0], P[0]], [A[1], B[1], P[1]], color="orange", alpha=0.2)
    ax.plot(P[0], P[1], "s", color="green")

    ax.set_xlim(limites[0], limites[1])
    ax.set_ylim(limites[2], limites[3])
    ax.set_aspect("equal")  # para que no se deforme el dibujo
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    return fig


# Dividimos la pantalla en controles (izq) y resultados/grafica (der)
col_izq, col_der = st.columns([1, 2])

with col_izq:
    st.subheader("Parámetros")
    r1 = st.slider("Bancada r1", 1.0, 10.0, 4.0, 0.1)
    r2 = st.slider("Manivela r2", 0.5, 5.0, 1.5, 0.1)
    r3 = st.slider("Acoplador r3", 1.0, 10.0, 4.0, 0.1)
    r4 = st.slider("Balancín r4", 1.0, 10.0, 3.5, 0.1)
    p = st.slider("Punto P: distancia desde A", 0.0, 10.0, 2.0, 0.1)
    alpha = np.radians(st.slider("Punto P: ángulo sobre el acoplador (°)", -90, 90, 30))
    
    # Configuracion abierta o cruzada del mecanismo
    signo = 1 if st.radio("Configuración", ["A", "B"], horizontal=True) == "A" else -1
    t2_deg = st.slider("Ángulo de entrada θ2 (°)", 0, 360, 60)

    tol = st.select_slider(
        "Tolerancia",
        options=[1e-2, 1e-4, 1e-8, 1e-12],
        value=1e-8,
        format_func=lambda v: f"{v:.0e}",
    )

    # Por si queremos probar valores semilla malos y ver si diverge o cambia de rama
    manual = st.checkbox("Elegir estimado inicial manualmente")
    if manual:
        g3 = st.slider("θ3 inicial (°)", -180, 360, 0)
        g4 = st.slider("θ4 inicial (°)", -180, 360, 0)

    # Condicion de Grashof: s + l <= p + q
    eslabones = sorted([r1, r2, r3, r4])
    if eslabones[0] + eslabones[3] <= eslabones[1] + eslabones[2]:
        st.info("Cumple Grashof: al menos una barra da la vuelta completa.")
    else:
        st.warning("No cumple Grashof: ninguna barra gira completa (solo oscila).")

# Calculamos toda la vuelta antes de dibujar para fijar el tamano de los ejes
th2s, sol = calcular_barrido(r1, r2, r3, r4, signo)
validos = ~np.isnan(sol[:, 0])  # filtra los angulos donde si se pudo armar

if validos.any():
    A_s, B_s, P_s = calcular_puntos(th2s[validos], sol[validos, 0], r2, r3, p, alpha)
    pts = np.hstack([A_s, B_s, P_s, np.array([[0, r1], [0, 0]])])
    min_xy = pts.min(axis=1) - 0.7
    max_xy = pts.max(axis=1) + 0.7
    limites = (min_xy[0], max_xy[0], min_xy[1], max_xy[1])
    trayectoria = P_s
else:
    # Limites de respaldo por si ningun angulo cerro
    limites = (-r2 - r3, r1 + r4, -r2 - r3, r2 + r3)
    trayectoria = None

# Resolvemos para el angulo especifico del slider
t2 = np.radians(t2_deg)
xa = cuatro_barras_analitica(t2, r1, r2, r3, r4, signo)

with col_der:
    st.subheader("Solución con Newton-Raphson")
    if xa is None:
        st.error("No se puede armar el mecanismo con estas medidas para este ángulo.")
    else:
        # Si no es manual, usamos la analitica como semilla
        x0 = np.radians([g3, g4]) if manual else xa
        F, J = lazo_cuatro_barras(t2, r1, r2, r3, r4)
        x, hist, conv = newton_raphson(F, J, x0, tol=tol)

        if conv:
            st.success(f"Convergió en {len(hist) - 1} iteraciones.")
        else:
            st.warning("No convergió con ese valor inicial (mostrando solución analítica).")

        x_graf = x if conv else xa

        # Tarjetas con los resultados finales
        met1, met2, met3 = st.columns(3)
        met1.metric("θ3 (°)", f"{np.degrees(x_graf[0]) % 360:.4f}")
        met2.metric("θ4 (°)", f"{np.degrees(x_graf[1]) % 360:.4f}")
        met3.metric("Error ||F||", f"{hist[-1][2]:.2e}")

        # Comparamos contra la analitica ajustando vueltas de 360
        dif = np.abs(np.degrees(x_graf - xa)) % 360
        dif = np.minimum(dif, 360 - dif)
        texto_dif = f"Diferencia vs analítica: Δθ3 = {dif[0]:.1e}°, Δθ4 = {dif[1]:.1e}°."
        if conv and dif.max() > 1e-3:
            texto_dif += " (Convergió a la otra rama del mecanismo)."
        st.write(texto_dif)

        # Contenedor vacio donde se va actualizando el dibujo
        espacio_fig = st.empty()
        mostrar_grafica(espacio_fig, dibujar_mecanismo(r1, r2, r3, p, alpha, t2, x_graf[0], limites, trayectoria))

        # Animacion recorriendo los angulos validos de 2 en 2
        if st.button("Reproducir giro") and validos.any():
            for i in range(0, len(th2s), 2):
                if validos[i]:
                    fig_anim = dibujar_mecanismo(r1, r2, r3, p, alpha, th2s[i], sol[i, 0], limites, trayectoria)
                    mostrar_grafica(espacio_fig, fig_anim)
                    time.sleep(0.02)

        # Armamos la tabla paso a paso con el historial de Newton
        st.subheader("Tabla de iteraciones")
        filas = []
        for it, xx, res in hist:
            filas.append({
                "Iteración": it,
                "θ3 (°)": round(float(np.degrees(xx[0])), 6),
                "θ4 (°)": round(float(np.degrees(xx[1])), 6),
                "||F||": f"{res:.3e}",
            })
        st.dataframe(pd.DataFrame(filas), hide_index=True)

# Graficas inferiores de analisis
if xa is not None:
    graf1, graf2 = st.columns(2)
    
    # Grafica 1: como cae el error en escala logaritmica
    with graf1:
        fig1, ax1 = plt.subplots(figsize=(5, 3.5))
        ax1.semilogy([item[0] for item in hist], [max(item[2], 1e-17) for item in hist], "o-")
        ax1.axhline(tol, color="black", ls="--", alpha=0.4, label="Tolerancia")
        ax1.set(xlabel="Iteración", ylabel="||F(x)||", title="Convergencia")
        ax1.grid(alpha=0.3, which="both")
        ax1.legend()
        st.pyplot(fig1)
        plt.close(fig1)

    # Grafica 2: comportamiento de theta3 y theta4 en toda la vuelta
    with graf2:
        fig2, ax2 = plt.subplots(figsize=(5, 3.5))
        ax2.plot(np.degrees(th2s), np.degrees(sol[:, 0]), label="θ3 (acoplador)")
        ax2.plot(np.degrees(th2s), np.degrees(sol[:, 1]), label="θ4 (balancín)")
        ax2.axvline(t2_deg, color="black", ls=":", alpha=0.5)
        ax2.set(xlabel="θ2 (°)", ylabel="Ángulo (°)", title="Barrido completo")
        ax2.grid(alpha=0.3)
        ax2.legend()
        st.pyplot(fig2)
        plt.close(fig2)

# Resumen de ecuaciones hasta abajo
st.subheader("Ecuaciones del sistema")
st.write("Cierre del lazo vectorial para θ3 y θ4:")
st.latex(
    r"\mathbf{F}(\theta_3,\theta_4)=\begin{bmatrix}"
    r"r_2\cos\theta_2+r_3\cos\theta_3-r_4\cos\theta_4-r_1\\"
    r"r_2\sin\theta_2+r_3\sin\theta_3-r_4\sin\theta_4\end{bmatrix}=\mathbf{0}"
)
st.latex(
    r"\mathbf{J}\,\Delta\mathbf{x}=-\mathbf{F}(\mathbf{x}_k),\qquad "
    r"\mathbf{x}_{k+1}=\mathbf{x}_k+\Delta\mathbf{x}"
)