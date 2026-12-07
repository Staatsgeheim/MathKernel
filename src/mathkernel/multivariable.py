"""Cartesian derivatives over an ordered coordinate basis."""

import sympy as sp


def components(operation, values, coordinates, parameters=None):
    n = len(coordinates)
    parameters = parameters or {}
    if operation == "joint_limit" and len(values) == 1:
        return joint_rational_limit(values[0], coordinates, parameters.get("point", []))
    if operation in {
        "line_integral",
        "line_density",
        "surface_density",
        "surface_flux",
        "affine_change_integral",
        "curve_derivative",
    }:
        return parametric_integral(operation, values, coordinates, parameters)
    if operation in {
        "mixed_partial",
        "iterated_integral",
        "directional",
        "taylor",
        "iterated_limit",
    }:
        if len(values) != 1:
            raise ValueError(f"{operation} requires one scalar expression")
        value = values[0]
        if operation == "mixed_partial":
            orders = parameters.get("orders", [1] * n)
            if (
                len(orders) != n
                or any(type(v) is not int or v < 0 for v in orders)
                or sum(orders) > 32
            ):
                raise ValueError("Provide nonnegative orders totaling at most 32")
            for x, order in zip(coordinates, orders):
                value = sp.diff(value, x, order)
        elif operation == "iterated_integral":
            bounds = parameters.get("bounds", [])
            if len(bounds) != n:
                raise ValueError(
                    "Provide one [lower, upper] pair per integration variable, innermost first"
                )
            for i, (x, pair) in enumerate(zip(coordinates, bounds)):
                if len(pair) != 2 or any(
                    v.free_symbols.intersection(coordinates[: i + 1]) for v in pair
                ):
                    raise ValueError(
                        "Bounds can refer only to outer variables or free parameters"
                    )
                value = sp.integrate(value, (x, *pair))
        elif operation == "directional":
            direction = parameters.get("direction", [])
            if len(direction) != n:
                raise ValueError(
                    "Provide an unnormalized direction vector of the coordinate dimension"
                )
            value = sum(v * sp.diff(value, x) for v, x in zip(direction, coordinates))
        else:
            point = parameters.get("point", [])
            if len(point) != n or any(
                v.free_symbols.intersection(coordinates) for v in point
            ):
                raise ValueError(
                    "Provide an independent expansion or limit point per variable"
                )
            if operation == "iterated_limit":
                directions = parameters.get("directions", ["+-"] * n)
                if len(directions) != n or any(
                    d not in ("+", "-", "+-") for d in directions
                ):
                    raise ValueError("Invalid one-sided or two-sided limit directions")
                for x, v, d in zip(coordinates, point, directions):
                    value = sp.limit(value, x, v, dir=d)
            else:
                degree = parameters.get("degree", 2)
                if type(degree) is not int or not 0 <= degree <= 12:
                    raise ValueError("Taylor degree must be between 0 and 12")
                import math

                if math.comb(n + degree, degree) > 2048:
                    raise ValueError("Taylor term budget exceeded")

                def entire(expr):
                    if expr.is_Atom:
                        return expr.is_Symbol or expr.is_finite is True
                    if expr.func in (
                        sp.sin,
                        sp.cos,
                        sp.exp,
                        sp.sinh,
                        sp.cosh,
                        sp.Add,
                        sp.Mul,
                    ):
                        return all(entire(a) for a in expr.args)
                    return (
                        expr.is_Pow
                        and expr.exp.is_Integer
                        and expr.exp >= 0
                        and entire(expr.base)
                    )

                if not value.is_polynomial(*coordinates) and not entire(value):
                    raise ValueError(
                        "Unsupported local analyticity conditions for Taylor expansion"
                    )
                t = sp.Dummy("t")
                radial = value.xreplace(
                    {x: a + t * (x - a) for x, a in zip(coordinates, point)}
                )
                value = (
                    sp.series(radial, t, 0, degree + 1).removeO().subs(t, 1).expand()
                )
        return [[value]]
    if (
        operation in ("gradient", "total_differential", "hessian", "laplacian")
        and len(values) != 1
    ):
        raise ValueError(f"{operation} requires one scalar expression")
    if operation in ("gradient", "total_differential"):
        return [[sp.diff(values[0], x) for x in coordinates]]
    if operation == "hessian":
        return sp.hessian(values[0], coordinates).tolist()
    if operation == "jacobian":
        return sp.Matrix(values).jacobian(coordinates).tolist()
    if operation == "laplacian":
        return [[sum(sp.diff(values[0], x, 2) for x in coordinates)]]
    if operation == "divergence" and len(values) == n:
        return [[sum(sp.diff(v, x) for v, x in zip(values, coordinates))]]
    if operation == "curl" and len(values) == n == 3:
        a, b, c = values
        x, y, z = coordinates
        return [
            [
                sp.diff(c, y) - sp.diff(b, z),
                sp.diff(a, z) - sp.diff(c, x),
                sp.diff(b, x) - sp.diff(a, y),
            ]
        ]
    raise ValueError(f"Unsupported operation or incompatible dimensions: {operation}")


from pydantic import BaseModel, ConfigDict, Field, field_validator


class CalculusProblem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expr_ids: list[str] = Field(min_length=1, max_length=16)
    variables: list[str] = Field(min_length=1, max_length=16)
    context_id: str | None = None

    @field_validator("variables")
    @classmethod
    def validate_basis(cls, values):
        import re

        if len(set(values)) != len(values) or any(
            not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", v) for v in values
        ):
            raise ValueError("Variables must be unique identifiers")
        return values


OPERATIONS = {
    "gradient": {},
    "total_differential": {},
    "hessian": {},
    "jacobian": {},
    "curl": {},
    "laplacian": {},
    "divergence": {},
    "joint_limit": {"point": "expression[]"},
    **{
        op: {
            "parameter_names": "string[]",
            "map": "expression[]",
            "bounds": "[lower, upper][]",
        }
        for op in (
            "line_integral",
            "line_density",
            "surface_density",
            "surface_flux",
            "affine_change_integral",
            "curve_derivative",
        )
    },
    "mixed_partial": {"orders": "integer[]"},
    "directional": {"direction": "expression[]"},
    "iterated_limit": {"point": "expression[]", "directions": "string[]?"},
    "iterated_integral": {"bounds": "[lower, upper][]"},
    "taylor": {"point": "expression[]", "degree": "integer?"},
}


def joint_rational_limit(value, coords, point):
    """Continuity or unequal exact path witnesses on a full real neighborhood."""
    if (
        len(point) != len(coords)
        or not all(v.is_Rational for v in point)
        or not value.is_rational_function(*coords)
        or value.free_symbols - set(coords)
    ):
        raise ValueError(
            "Joint limit requires a rational function and an exact rational point"
        )
    numerator, denominator = value.as_numer_denom()
    substitutions = dict(zip(coords, point))
    den = denominator.subs(substitutions, simultaneous=True)
    if den.is_zero is False:
        return [[value.subs(substitutions, simultaneous=True)]]
    t = sp.Dummy("t", positive=True)
    directions = [[int(i == j) for i in range(len(coords))] for j in range(len(coords))]
    directions.append([1] * len(coords))
    witnesses = []
    for direction in directions:
        path = {x: a + t * d for x, a, d in zip(coords, point, direction)}
        if denominator.xreplace(path).expand() == 0:
            continue
        limit = sp.limit(value.xreplace(path), t, 0, dir="+")
        if not limit.is_Rational:
            continue
        witnesses.append({"direction": direction, "limit": str(limit)})
        if limit != sp.Rational(witnesses[0]["limit"]):
            return {"outcome": "does_not_exist", "paths": witnesses}
    return {"outcome": "unknown", "paths": witnesses}


def parametric_integral(operation, values, coords, params):
    names = params.get("parameter_names", [])
    import re

    if not isinstance(names, list) or any(
        not isinstance(n, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", n)
        for n in names
    ):
        raise ValueError("Provide parameter names as distinct identifiers")
    if len(set(names)) != len(names) or set(names) & {str(x) for x in coords}:
        raise ValueError("Parameters must be distinct from the original coordinates")
    mapping = params.get("map", [])
    bounds = params.get("bounds", [])
    if (
        len(mapping) != len(coords)
        or (operation != "curve_derivative" and len(bounds) != len(names))
        or any(len(b) != 2 for b in bounds)
    ):
        raise ValueError(
            "Provide one map component per coordinate and one bound pair per parameter"
        )
    symbols = [sp.Symbol(n) for n in names]
    if any(v.free_symbols - set(symbols) for v in mapping):
        raise ValueError("Map components can only contain parameter variables")
    if any(not v.is_Rational for b in bounds for v in b):
        raise ValueError(
            "Parametric integration currently requires concrete rational bounds"
        )
    if any(lo >= hi for lo, hi in bounds):
        raise ValueError(
            "Provide increasing parameter bounds; orient the parametrization explicitly"
        )
    mapped = sp.Matrix([v.xreplace(dict(zip(coords, mapping))) for v in values])
    jac = sp.Matrix(mapping).jacobian(symbols)
    if (
        operation == "curve_derivative"
        and len(names) == 1
        and len(values) == 1
        and not bounds
    ):
        return [[sp.diff(mapped[0], symbols[0])]]
    if operation == "line_density" and len(names) == 1 and len(values) == 1:
        integrand = mapped[0] * sp.sqrt(jac[:, 0].dot(jac[:, 0]))
    elif (
        operation == "surface_density"
        and len(names) == 2
        and len(coords) == 3
        and len(values) == 1
    ):
        normal = jac[:, 0].cross(jac[:, 1])
        integrand = mapped[0] * sp.sqrt(normal.dot(normal))
    elif (
        operation == "line_integral" and len(names) == 1 and len(values) == len(coords)
    ):
        integrand = mapped.dot(jac[:, 0])
    elif (
        operation == "surface_flux"
        and len(names) == 2
        and len(coords) == len(values) == 3
    ):
        integrand = mapped.dot(jac[:, 0].cross(jac[:, 1]))
    elif (
        operation == "affine_change_integral"
        and len(names) == len(coords)
        and len(values) == 1
    ):
        determinant = jac.det()
        if any(v.free_symbols for v in jac) or determinant.is_zero is not False:
            raise ValueError("Require a nonsingular affine coordinate map")
        integrand = mapped[0] * abs(determinant)
    else:
        raise ValueError(
            "Input and parameter dimensions do not match the requested integral"
        )
    return [[sp.integrate(integrand, *[(t, *b) for t, b in zip(symbols, bounds)])]]
