"""Run a fixed integral-to-derivative corpus and emit per-case JSON Lines."""

import argparse
import json
import platform
import sys
import time
from importlib.metadata import version

from mathkernel import MathKernel

CASES = ("exp(-x^2)", "1/(1+x^2)", "sin(x)", "x^3", "exp(x)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    kernel = MathKernel()
    ok = True
    for run in range(args.runs):
        for source in CASES:
            start = time.perf_counter()
            expr = kernel.parse(source).data["expr_id"]
            anti = kernel.integrate(expr, "x")
            handle = anti.data.get("result_expr_id")
            derivative = kernel.differentiate(handle, "x") if handle else None
            out = derivative.data.get("result_expr_id") if derivative else None
            recovered = bool(
                out
                and kernel.sympy.to_sympy(kernel.expressions[out]).equals(
                    kernel.sympy.to_sympy(kernel.expressions[expr])
                )
            )
            print(
                json.dumps(
                    {
                        "case": source,
                        "run": run,
                        "handle": bool(handle),
                        "recovered": recovered,
                        "seconds": time.perf_counter() - start,
                        "oracle": "SymPy derivative equality",
                        "platform": platform.platform(),
                        "python": sys.version.split()[0],
                        "sympy": version("sympy"),
                        "mathkernel": version("mathkernel"),
                    }
                )
            )
            ok &= recovered
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
