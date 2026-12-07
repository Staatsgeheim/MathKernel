"""Public symbolic call vocabulary shared by the parser and SymPy codec."""

import sympy as sp

ALIASES = {"ln": "log", "arcsin": "asin", "arccos": "acos", "arctan": "atan"}
FUNCTIONS = {
    name: getattr(sp, name)
    for name in (
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "atan2",
        "sinh",
        "cosh",
        "tanh",
        "exp",
        "log",
        "factorial",
        "gamma",
        "binomial",
        "erf",
        "erfc",
        "erfi",
        "Ei",
        "expint",
        "Si",
        "Ci",
        "besselj",
        "bessely",
        "besseli",
        "besselk",
        "hyper",
        "LambertW",
        "sign",
        "conjugate",
        "re",
        "im",
    )
}
FUNCTIONS.update({"abs": sp.Abs, "sqrt": sp.sqrt, "tuple": sp.Tuple})
CANONICAL = {fn: name for name, fn in FUNCTIONS.items()}
CONSTANTS = {
    "posinf": sp.oo,
    "neginf": -sp.oo,
    "complexinf": sp.zoo,
    "nan": sp.nan,
    "imaginary_unit": sp.I,
    "true": sp.true,
    "false": sp.false,
}

# Each binder stores its original ordered argument groups using tuple nodes.
OPERATORS = {
    "integral": sp.Integral,
    "derivative": sp.Derivative,
    "sum": sp.Sum,
    "product": sp.Product,
    "limit": sp.Limit,
    "order": sp.Order,
    "lambda": sp.Lambda,
    "condition_set": sp.ConditionSet,
    "image_set": sp.ImageSet,
}
OPERATOR_NAMES = {head: name for name, head in OPERATORS.items()}
