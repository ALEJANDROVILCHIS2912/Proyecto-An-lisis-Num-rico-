import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from metodos import (
    barrido_cuatro_barras,
    cuatro_barras_analitica,
    lazo_cuatro_barras,
    newton_raphson,
)

st.set_page_config(
    page_title="Mecanismo de cuatro barras · Newton-Raphson",
    page_icon="⚙️",
    layout="wide",
)
st.title("⚙️ Mecanismo de cuatro barras")
st.caption(
    "Proyecto de Análisis Numérico · Análisis de posición con el método de Newton-Raphson"
)


# ---------------------------------------------------------------------------
# Funciones de apoyo
# ---------------------------------------------------------------------------
def mostrar(placeholder, fig):
    placeholder.pyplot(fig)
    plt.close(fig)


@st.cache_data(show_spinner=False)
def barrido(r1, r2, r3, r4, signo, n=181):
    th2 = np.radians(np.linspace(0, 360, n))
    return th2, barrido_cuatro_barras(th2, r1, r2, r3, r4, signo)


def geometria(t2, t3, r2, r3, p, alpha):
    A = r2 * np.array([np.cos(t2), np.sin(t2)])
    B = A + r3 * np.array([np.cos(t3), np.sin(t3)])
    P = A + p * np.array([np.cos(t3 + alpha), np.sin(t3 + alpha)])
    return A, B, P


def fig_mecanismo(r1, r2, r3, p, alpha, t2, t3, lims, tray=None):
    fig, ax = plt.subplots(figsize=(6, 5))
    A, B, P = geometria(t2, t3, r2, r3, p, alpha)
    O4 = np.array([r1, 0.0])
    if tray is not None:
        ax.plot(tray[0], tray[1], color="tab:green", lw=1, label="Trayectoria de P")
    ax.plot([0, r1], [0, 0], "k--", lw=1)
    ax.plot([0, A[0]], [0, A[1]], "o-", color="tab:blue", lw=3, label="Manivela")
    ax.plot([A[0], B[0]], [A[1], B[1]], "o-", color="tab:orange", lw=3, label="Acoplador")
    ax.plot([O4[0], B[0]], [O4[1], B[1]], "o-", color="tab:red", lw=3, label="Balancín")
    ax.fill([A[0], B[0], P[0]], [A[1], B[1], P[1]], color="tab:orange", alpha=0.2)
    ax.plot(P[0], P[1], "s", color="tab:green")
    ax.set_xlim(lims[0], lims[1])
    ax.set_ylim(lims[2], lims[3])
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    return fig


# ---------------------------------------------------------------------------
# Interfaz
# ---------------------------------------------------------------------------
c1, c2 = st.columns([1, 2])

with c1:
    st.subheader("Parámetros")
    r1 = st.slider("Bancada r₁", 1.0, 10.0, 4.0, 0.1)
    r2 = st.slider("Manivela r₂", 0.5, 5.0, 1.5, 0.1)
    r3 = st.slider("Acoplador r₃", 1.0, 10.0, 4.0, 0.1)
    r4 = st.slider("Balancín r₄", 1.0, 10.0, 3.5, 0.1)
    p = st.slider("Punto P: distancia desde A", 0.0, 10.0, 2.0, 0.1)
    alpha = np.radians(st.slider("Punto P: ángulo sobre el acoplador (°)", -90, 90, 30))
    signo = 1 if st.radio("Configuración", ["A", "B"], horizontal=True) == "A" else -1
    t2_deg = st.slider("Ángulo de entrada θ₂ (°)", 0, 360, 60)
    tol = st.select_slider(
        "Tolerancia de Newton",
        options=[1e-2, 1e-4, 1e-8, 1e-12],
        value=1e-8,
        format_func=lambda v: f"{v:.0e}",
    )
    manual = st.checkbox("Elegir estimado inicial manualmente")
    if manual:
        g3 = st.slider("θ₃ inicial (°)", -180, 360, 0)
        g4 = st.slider("θ₄ inicial (°)", -180, 360, 0)

    L = sorted([r1, r2, r3, r4])
    if L[0] + L[3] <= L[1] + L[2]:
        st.info("✅ Cumple Grashof: al menos una barra puede girar completa.")
    else:
        st.warning("⚠️ No cumple Grashof: ninguna barra gira completa (solo oscila).")

# Barrido completo de θ₂ (para la trayectoria y los límites del dibujo)
th2s, sol = barrido(r1, r2, r3, r4, signo)
ok = ~np.isnan(sol[:, 0])
if ok.any():
    A_s, B_s, P_s = geometria(th2s[ok], sol[ok, 0], r2, r3, p, alpha)
    pts = np.hstack([A_s, B_s, P_s, np.array([[0, r1], [0, 0]])])
    mn, mx = pts.min(axis=1) - 0.7, pts.max(axis=1) + 0.7
    lims = (mn[0], mx[0], mn[1], mx[1])
    tray = P_s
else:
    lims = (-r2 - r3, r1 + r4, -r2 - r3, r2 + r3)
    tray = None

t2 = np.radians(t2_deg)
xa = cuatro_barras_analitica(t2, r1, r2, r3, r4, signo)

with c2:
    st.subheader("Solución con Newton-Raphson")
    if xa is None:
        st.error(
            "El mecanismo no se puede ensamblar con estas longitudes para este θ₂. "
            "Cambia θ₂ o las dimensiones."
        )
    else:
        x0 = np.radians([g3, g4]) if manual else xa
        F, J = lazo_cuatro_barras(t2, r1, r2, r3, r4)
        x, hist, conv = newton_raphson(F, J, x0, tol=tol)

        if conv:
            st.success(f"Convergió en {len(hist) - 1} iteraciones.")
        else:
            st.warning("No convergió con ese estimado inicial (se muestra la solución analítica).")
        x_dib = x if conv else xa

        m1_, m2_, m3_ = st.columns(3)
        m1_.metric("θ₃ (°)", f"{np.degrees(x_dib[0]) % 360:.4f}")
        m2_.metric("θ₄ (°)", f"{np.degrees(x_dib[1]) % 360:.4f}")
        m3_.metric("‖F‖ final", f"{hist[-1][2]:.2e}")

        dif = np.degrees(np.abs(np.angle(np.exp(1j * (x_dib - xa)))))
        msg = f"Diferencia vs solución analítica: Δθ₃ = {dif[0]:.1e}°, Δθ₄ = {dif[1]:.1e}°."
        if conv and dif.max() > 1e-3:
            msg += " ⚠️ Newton convergió a otra configuración del mecanismo."
        st.caption(msg)

        placeholder = st.empty()
        mostrar(placeholder, fig_mecanismo(r1, r2, r3, p, alpha, t2, x_dib[0], lims, tray))
        if st.button("▶ Reproducir giro de la manivela") and ok.any():
            for i in range(0, len(th2s), 2):
                if ok[i]:
                    mostrar(
                        placeholder,
                        fig_mecanismo(r1, r2, r3, p, alpha, th2s[i], sol[i, 0], lims, tray),
                    )
                    time.sleep(0.02)

        st.markdown("**Iteraciones de Newton-Raphson**")
        tabla = pd.DataFrame(
            [
                {
                    "Iteración": k_,
                    "θ₃ (°)": round(float(np.degrees(xx[0])), 6),
                    "θ₄ (°)": round(float(np.degrees(xx[1])), 6),
                    "‖F‖": f"{res:.3e}",
                }
                for k_, xx, res in hist
            ]
        )
        st.dataframe(tabla, hide_index=True)

if xa is not None:
    g1, g2 = st.columns(2)
    with g1:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.semilogy([h_[0] for h_ in hist], [max(h_[2], 1e-17) for h_ in hist], "o-")
        ax.axhline(tol, color="k", ls="--", alpha=0.4, label="tolerancia")
        ax.set(xlabel="iteración", ylabel="‖F(x)‖", title="Convergencia (cuadrática)")
        ax.grid(alpha=0.3, which="both")
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)
    with g2:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.plot(np.degrees(th2s), np.degrees(sol[:, 0]), label="θ₃ (acoplador)")
        ax.plot(np.degrees(th2s), np.degrees(sol[:, 1]), label="θ₄ (balancín)")
        ax.axvline(t2_deg, color="k", ls=":", alpha=0.5)
        ax.set(xlabel="θ₂ (°)", ylabel="ángulo (°)", title="Análisis de posición completo")
        ax.grid(alpha=0.3)
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)

with st.expander("📐 Fundamento matemático"):
    st.markdown("Ecuación de cierre del lazo vectorial, con incógnitas $\\theta_3$ y $\\theta_4$:")
    st.latex(
        r"\mathbf{F}(\theta_3,\theta_4)=\begin{bmatrix}"
        r"r_2\cos\theta_2+r_3\cos\theta_3-r_4\cos\theta_4-r_1\\"
        r"r_2\sin\theta_2+r_3\sin\theta_3-r_4\sin\theta_4\end{bmatrix}=\mathbf{0}"
    )
    st.latex(
        r"\mathbf{J}\,\Delta\mathbf{x}=-\mathbf{F}(\mathbf{x}_k),\qquad "
        r"\mathbf{x}_{k+1}=\mathbf{x}_k+\Delta\mathbf{x}"
    )
    st.markdown(
        "Para el barrido completo se usa **continuación**: la solución de un ángulo es "
        "el estimado inicial del siguiente. Con un mal estimado, Newton puede converger "
        "a la otra configuración o no converger; pruébalo con la opción manual."
    )
