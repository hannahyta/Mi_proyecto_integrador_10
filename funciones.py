"""Funciones del proyecto integrador: atlas de cónicas rotadas."""
import numpy as np
import sympy as sp

x, y, u, v = sp.symbols("x y u v", real=True)


def _validar(A, B, C):
    """Convierte A, B, C a números de SymPy y valida que sean reales.

    Lanza TypeError si algún coeficiente no es un número real.
    """
    valores = []
    for c in (A, B, C):
        try:
            c = sp.sympify(c)
        except (sp.SympifyError, TypeError):
            raise TypeError("A, B y C deben ser números reales.")
        if c.is_real is not True:
            raise TypeError("A, B y C deben ser números reales.")
        valores.append(c)
    return valores


def coeficientes(expresion):
    """Regresa los coeficientes [A, B, C, D, E, F] de Ax² + Bxy + Cy² + Dx + Ey + F."""
    P = sp.Poly(expresion, x, y)
    monomios = [x**2, x*y, y**2, x, y, sp.Integer(1)]  # Lista de los monomios
    return [P.coeff_monomial(m) for m in monomios]


def clasificar_conica(A, B, C):
    """Clasifica la cónica según el discriminante B² - 4AC.

    Regresa "elipse", "parábola" o "hipérbola". Lanza ValueError si
    A, B y C son todos cero (no es de segundo grado) y TypeError si no son números.
    """
    A, B, C = _validar(A, B, C)
    if A == 0 and B == 0 and C == 0:
        raise ValueError("No es una ecuación de segundo grado: A, B y C son cero.")
    discriminante = B**2 - 4*A*C
    if discriminante < 0:
        return "elipse"
    elif discriminante == 0:
        return "parábola"
    else:
        return "hipérbola"


def es_degenerada(A, B, C, D, E, F):
    """Regresa True si la cónica es degenerada (rectas o un punto).

    Una cónica es degenerada si el determinante de su matriz asociada es cero.
    """
    M = sp.Matrix([[A, sp.Rational(1, 2)*B, sp.Rational(1, 2)*D],
                   [sp.Rational(1, 2)*B, C, sp.Rational(1, 2)*E],
                   [sp.Rational(1, 2)*D, sp.Rational(1, 2)*E, F]])
    return sp.simplify(M.det()) == 0


def angulo_rotacion(A, B, C):
    """Ángulo θ (en radianes) que elimina el término xy: tan(2θ) = B / (A - C).

    Si B = 0 no hay que rotar (θ = 0). Si A = C, entonces 2θ = π/2 y θ = π/4.
    """
    A, B, C = _validar(A, B, C)
    if B == 0:
        return sp.Integer(0)  # Sin término xy no se rota
    if A == C:
        return sp.pi / 4  # 2θ = π/2, entonces θ = π/4
    return sp.atan(B / (A - C)) / 2


def matriz_rotacion(theta):
    """Matriz de rotación de NumPy (2 × 2) para un ángulo theta en radianes."""
    t = float(theta)  # NumPy necesita un número decimal, no uno simbólico
    return np.array([[np.cos(t), -np.sin(t)],
                     [np.sin(t),  np.cos(t)]])


def plano_cartesiano(ax, lim=6):
    """Prepara unos ejes de Matplotlib: misma escala, cuadrícula y ejes en cero."""
    ax.set_aspect("equal")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.axvline(0, color="gray", linewidth=0.8)
    ax.grid(alpha=0.3)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
