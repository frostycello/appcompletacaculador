from __future__ import annotations

import os
import re
from flask import Flask, render_template, request
import sympy as sp
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
    convert_xor,
    function_exponentiation,
)

app = Flask(__name__)

# Símbolos
x, y = sp.symbols("x y", real=True)
C = sp.Symbol("C")  # constante de integración (mostrada)

TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,  # permite 2x, xsin(y), 300x^2y, etc.
    convert_xor,                          # permite usar ^ como potencia
    function_exponentiation,
)

SAFE_LOCALS = {
    "x": x,
    "y": y,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "exp": sp.exp,
    "ln": sp.log,
    "log": sp.log,
    "sqrt": sp.sqrt,
    "pi": sp.pi,
    "E": sp.E,
    "Abs": sp.Abs,
}

class ExactnessError(Exception):
    def __init__(self, message: str, dM_dy: sp.Expr, dN_dx: sp.Expr):
        super().__init__(message)
        self.dM_dy = dM_dy
        self.dN_dx = dN_dx

def latex(expr: sp.Expr) -> str:
    return sp.latex(sp.simplify(expr))

def parse(user_text: str) -> sp.Expr:
    """
    Parser amigable (para estudiantes):
    - Multiplicación implícita: 300x^2y, xcos(y), ysen(x)
    - 'sen(...)' -> 'sin(...)'
    - 'e^x' o 'e^(x+1)' -> 'exp(x)' / 'exp(x+1)'
    - Potencias: ^ (recomendado). También acepta **.
    """
    txt = (user_text or "").strip()
    if not txt:
        raise ValueError("Entrada vacía.")

    txt = txt.replace(" ", "")
    txt = txt.replace("**", "^")

    # trig en español
    txt = re.sub(r"(?i)sen(?=\()", "sin", txt)

    # e^(...) -> exp(...)
    txt = re.sub(r"(?i)e\^\(([^)]+)\)", r"exp(\1)", txt)
    # e^x -> exp(x)
    txt = re.sub(r"(?i)e\^([A-Za-z0-9_]+)", r"exp(\1)", txt)

    try:
        return sp.simplify(
            parse_expr(txt, local_dict=SAFE_LOCALS, transformations=TRANSFORMS, evaluate=True)
        )
    except Exception as e:
        raise ValueError(f"No se pudo interpretar la expresión: {e}")

def normalize_constant(expr: sp.Expr) -> sp.Expr:
    """
    Heurística: absorbe constantes para mostrar y = C e^{...} en lugar de y = e^{C+...}.
    """
    expr = sp.simplify(expr)
    try:
        expr = sp.simplify(sp.factor(expr))
    except Exception:
        pass
    expr = expr.replace(sp.exp(C), C).replace(sp.E**C, C)
    return sp.simplify(expr)

def prefer_explicit_y(implicit_eq: sp.Equality) -> sp.Equality:
    """Intenta despejar y para mostrar una forma más común."""
    try:
        sols = sp.solve(implicit_eq, y)
    except Exception:
        return implicit_eq
    if not sols:
        return implicit_eq
    return sp.Eq(y, normalize_constant(sols[0]))

# ---------------- Routes ----------------
@app.get("/")
def index():
    return render_template("index.html")

@app.route("/separacion", methods=["GET", "POST"])
def separacion():
    resultado_latex = None
    pasos = None
    error = None

    if request.method == "POST":
        try:
            rhs = parse(request.form.get("rhs", ""))
            resultado_latex, pasos = resolver_separacion(rhs)
        except Exception as e:
            error = str(e)

    return render_template(
        "separacion.html",
        resultado_latex=resultado_latex,
        pasos=pasos,
        error=error,
    )

@app.route("/exactas", methods=["GET", "POST"])
def exactas():
    resultado_latex = None
    pasos = None
    error = None
    validacion = None

    if request.method == "POST":
        try:
            M = parse(request.form.get("M", ""))
            N = parse(request.form.get("N", ""))
            resultado_latex, pasos = resolver_exacta(M, N)
        except ExactnessError as ex:
            error = str(ex)
            validacion = {
                "dM_dy": latex(ex.dM_dy),
                "dN_dx": latex(ex.dN_dx),
                "diff": latex(sp.simplify(ex.dM_dy - ex.dN_dx)),
            }
        except Exception as e:
            error = str(e)

    return render_template(
        "exactas.html",
        resultado_latex=resultado_latex,
        pasos=pasos,
        error=error,
        validacion=validacion,
    )

# ---------------- Solvers ----------------
def resolver_separacion(rhs: sp.Expr):
    """
    Resuelve dy/dx = rhs(x,y) por separación cuando rhs = f(x)*g(y).
    Muestra una forma explícita si es posible.
    """
    rhs = sp.simplify(rhs)

    fx, gy = sp.factor_terms(rhs).as_independent(y, as_Add=False)
    fx = sp.simplify(fx)
    gy = sp.simplify(gy)

    if fx.has(y) or gy.has(x):
        fact = sp.factor(rhs)
        fx, gy = sp.factor_terms(fact).as_independent(y, as_Add=False)
        fx = sp.simplify(fx)
        gy = sp.simplify(gy)

    if fx.has(y) or gy.has(x):
        raise ValueError(
            "Esta ecuación no se pudo separar como f(x)·g(y) con el formato actual.\n"
            "Tip: escribe dy/dx = f(x)*g(y) (ej. x*(y+1), (x^2+1)/y, exp(x)*sin(y))."
        )

    if sp.simplify(gy) == 0:
        raise ValueError("La parte g(y) quedó en 0. Revisa la ecuación.")

    lhs_int = sp.integrate(sp.simplify(1 / gy), y)
    rhs_int = sp.integrate(fx, x)

    implicit = sp.Eq(lhs_int, rhs_int + C)
    displayed = prefer_explicit_y(implicit)

    steps = [
        {"t": "Entrada", "m": sp.latex(sp.Eq(sp.Derivative(y, x), rhs))},
        {"t": "Identificar", "m": sp.latex(sp.Eq(sp.Symbol("f(x)"), fx)) + r"\\quad " + sp.latex(sp.Eq(sp.Symbol("g(y)"), gy))},
        {"t": "Separar variables", "m": sp.latex(sp.Eq(sp.Mul(1 / gy, sp.Symbol("dy")), sp.Mul(fx, sp.Symbol("dx"))))},
        {"t": "Integrar", "m": sp.latex(sp.Eq(sp.Integral(1 / gy, y), sp.Integral(fx, x)))},
        {"t": "Resultado (implícito)", "m": sp.latex(implicit)},
    ]
    if displayed != implicit:
        steps.append({"t": "Forma equivalente (más común)", "m": sp.latex(displayed)})

    return sp.latex(displayed), steps

def resolver_exacta(M: sp.Expr, N: sp.Expr):
    """Resuelve M dx + N dy = 0 si es exacta."""
    M = sp.simplify(M)
    N = sp.simplify(N)

    dM_dy = sp.diff(M, y)
    dN_dx = sp.diff(N, x)

    if sp.simplify(dM_dy - dN_dx) != 0:
        raise ExactnessError(
            "La ecuación NO es exacta porque \\(\\partial M/\\partial y \\neq \\partial N/\\partial x\\).",
            dM_dy=dM_dy,
            dN_dx=dN_dx,
        )

    psi_partial = sp.integrate(M, x)
    hprime = sp.simplify(N - sp.diff(psi_partial, y))
    h = sp.integrate(hprime, y)

    psi = sp.simplify(psi_partial + h)
    sol = sp.Eq(psi, C)

    steps = [
        {"t": "Entrada", "m": sp.latex(sp.Eq(M * sp.Symbol("dx") + N * sp.Symbol("dy"), 0))},
        {"t": "Verificar exactitud", "m": sp.latex(sp.Eq(sp.diff(M, y), dM_dy)) + r"\\quad " + sp.latex(sp.Eq(sp.diff(N, x), dN_dx))},
        {"t": "Integrar M en x", "m": r"\Psi(x,y)=\int M\,dx=" + sp.latex(psi_partial) + r"+h(y)"},
        {"t": "Encontrar h'(y)", "m": r"h'(y)=N-\frac{\partial}{\partial y}\left(\int M\,dx\right)=" + sp.latex(hprime)},
        {"t": "Integrar h'(y)", "m": r"h(y)=\int h'(y)\,dy=" + sp.latex(h)},
        {"t": "Solución", "m": sp.latex(sol)},
    ]
    return sp.latex(sol), steps

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
