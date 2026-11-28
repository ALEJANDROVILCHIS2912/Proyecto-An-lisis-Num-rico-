# Mecanismo de cuatro barras con Newton-Raphson

Proyecto de Análisis Numérico. App interactiva en Streamlit que resuelve el
**análisis de posición de un mecanismo de cuatro barras** con el método de
**Newton-Raphson**:

- Tabla de iteraciones y gráfica de convergencia cuadrática.
- Animación del giro de la manivela y trayectoria del punto del acoplador.
- Comparación con la solución analítica (intersección de circunferencias).
- Sensibilidad al estimado inicial (opción manual) y condición de Grashof.

El método está implementado desde cero con NumPy en `metodos.py`.

## Ejecutar en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Desplegar gratis (Streamlit Community Cloud)

1. Sube estos archivos a un repositorio de GitHub.
2. Entra a https://share.streamlit.io e inicia sesión con GitHub.
3. Elige "New app", selecciona el repositorio y la rama, y como archivo principal `app.py`.
4. Pulsa "Deploy" y comparte el enlace.

## Estructura

```
├── app.py            # interfaz de Streamlit
├── metodos.py        # Newton-Raphson y mecanismo de cuatro barras
├── requirements.txt  # dependencias
├── README.md
└── .gitignore
```
