"""Checked optional CAS expansion for bounded univariate rational polynomials."""

from importlib.metadata import version
import re
import shutil
import subprocess

import sympy as sp


def checked_expansion(ir, variable, backend):
    from .engines import SymPyEngine
    from .parser import parse_math

    codec = SymPyEngine()
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", variable):
        raise ValueError("Invalid variable")

    # Bound degree before expansion. Both native engines receive only generated
    # arithmetic over a private variable and exact rational literals.
    def encode(node, depth=0):
        if depth > 64:
            raise ValueError("Polynomial nesting exceeds 64")
        kind = node.kind
        if kind == "symbol" and node.name == variable:
            return "mkx", 1
        if kind in {"integer", "rational"}:
            values = (
                [node.value]
                if kind == "integer"
                else [node.numerator, node.denominator]
            )
            if any(not re.fullmatch(r"-?[0-9]{1,128}", value) for value in values):
                raise ValueError("Expected a bounded integer")
            return "(" + "/".join(values) + ")", 0
        if kind == "neg":
            text, degree = encode(node.arg, depth + 1)
            return "(-" + text + ")", degree
        if (
            kind == "pow"
            and node.right.kind == "integer"
            and len(node.right.value) <= 2
        ):
            text, degree = encode(node.left, depth + 1)
            exponent = int(node.right.value)
            if 0 <= exponent <= 32 and degree * exponent <= 32:
                return f"({text}^{exponent})", degree * exponent
        if kind in {"mul", "add"}:
            terms = [encode(a, depth + 1) for a in node.args]
            degree = (
                sum(d for _, d in terms) if kind == "mul" else max(d for _, d in terms)
            )
            if degree <= 32:
                return "(" + ("*" if kind == "mul" else "+").join(
                    t for t, _ in terms
                ) + ")", degree
        raise ValueError(
            "Supported fragment is one rational polynomial of degree at most 32"
        )

    expr, degree = encode(ir)
    if len(expr) > 4096:
        raise ValueError("Polynomial input exceeds the backend budget")
    certificate = None
    x = sp.Symbol("mkx")
    if backend == "alkahest":
        try:
            import alkahest
        except ImportError as exc:
            raise ValueError("Install mathkernel[alkahest] for this backend") from exc
        derived = alkahest.simplify_expanded(alkahest.parse(expr))
        answer = str(derived.value)
        certificate = derived.certificate
        value = codec.to_sympy(parse_math(answer))
        backend_version = version("alkahest")
    elif backend == "woxi":
        path = shutil.which("woxi")
        if not path:
            raise ValueError("Install the Woxi CLI and add it to PATH")
        proc = subprocess.run(
            [path, "eval", f"CoefficientList[Expand[{expr}],mkx]"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        text = proc.stdout.strip()
        if not (text.startswith("{") and text.endswith("}")):
            raise ValueError("Woxi did not return a coefficient list")
        values = (
            [v.strip() for v in text[1:-1].split(",")] if text[1:-1].strip() else []
        )
        if len(values) > degree + 1 or any(
            not re.fullmatch(r"-?\d+(?:/\d+)?", v) for v in values
        ):
            raise ValueError("Unsupported Woxi coefficient output")
        value = sum((sp.Rational(v) * x**i for i, v in enumerate(values)), sp.S.Zero)
        backend_version = subprocess.check_output(
            [path, "--version"], text=True, timeout=3
        ).strip()
    else:
        raise ValueError("Select alkahest or woxi")
    expected = codec.to_sympy(ir, {variable: x})
    if sp.Poly(value, x, domain=sp.QQ) != sp.Poly(expected, x, domain=sp.QQ):
        raise ValueError("Independent rational-polynomial comparison failed")
    return value.xreplace({x: sp.Symbol(variable)}), backend_version, certificate
