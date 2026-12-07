"""Conservative applicability checks for identity substitution between contexts."""

from .assumption_constraints import domain_set
from .models import (
    BinaryNode,
    IntegerNode,
    NaryNode,
    RationalNode,
    RelationNode,
    SymbolNode,
    UnaryNode,
)
from .rendering import render_expr


def polynomial_relation(node):
    def total(n):
        if isinstance(n, (IntegerNode, RationalNode, SymbolNode)):
            return True
        if isinstance(n, UnaryNode):
            return total(n.arg)
        if isinstance(n, NaryNode):
            return all(total(t) for t in n.args)
        return (
            isinstance(n, BinaryNode)
            and n.kind == "pow"
            and total(n.left)
            and isinstance(n.right, IntegerNode)
            and n.right.value in {str(i) for i in range(1, 9)}
        )

    return isinstance(node, RelationNode) and total(node.left) and total(node.right)


def context_transfer(kernel, source, target):
    obligations = []
    for name, domain in source.domains.items():
        required = domain_set(domain)[1]
        offered = domain_set(target.domains.get(name, "complex"))[1]
        obligations.append(
            {
                "condition": f"{name} in {domain}",
                "discharged": offered.is_subset(required) is True,
                "method": "domain_inclusion",
            }
        )
    for name, props in source.symbol_properties.items():
        required = set(props) - set(target.symbol_properties.get(name, []))
        # Properties inferred from an asserted relation are already checked by
        # the entailment step below; additional persisted properties need their own evidence.
        from .context import infer_context

        implied = infer_context(
            source.model_copy(update={"symbol_properties": {}}, deep=True)
        )
        for prop in sorted(required - set(implied.symbol_properties.get(name, []))):
            obligations.append(
                {
                    "condition": f"{name} is {prop}",
                    "discharged": False,
                    "method": "unresolved",
                }
            )
    target_facts = [a.expression for a in target.assumptions]
    common = {render_expr(fact) for fact in target_facts}
    for item in source.assumptions:
        condition = render_expr(item.expression)
        discharged = condition in common
        method = "matching_hypothesis" if discharged else "unresolved"
        facts = [*target_facts, item.expression]
        if not discharged and all(polynomial_relation(f) for f in facts):
            from .kernel import _symbol_names

            names = _symbol_names(*facts)
            if (
                all(target.domains.get(n) in ("integer", "real") for n in names)
                and kernel.z3.available
            ):
                opposite = {
                    "eq": "ne",
                    "ne": "eq",
                    "ge": "lt",
                    "gt": "le",
                    "lt": "ge",
                    "le": "gt",
                }
                negated = item.expression.model_copy(
                    update={"kind": opposite[item.expression.kind]}
                )
                # Keep solver work in the existing bounded process runner.
                from .engines import Z3Engine, run_with_timeout

                # Avoid capturing the kernel (which owns a pool and SQLite handle).
                timeout = kernel.settings.z3_timeout_ms

                def implies(facts, domains, negative, timeout):
                    engine = Z3Engine(timeout_ms=timeout)
                    return (
                        engine.check_context(facts, domains) == "consistent"
                        and engine.check_relation(negative, facts, domains)[0]
                        == "unsat"
                    )

                discharged = run_with_timeout(
                    implies,
                    kernel.settings.solver_timeout_seconds,
                    target_facts,
                    target.domains,
                    negated,
                    timeout,
                )
                method = "z3_entailment" if discharged else "unresolved"
        obligations.append(
            {"condition": condition, "discharged": discharged, "method": method}
        )
    return obligations


def denominator_conditions(node):
    """Preserve division-domain restrictions across algebraic cancellation."""
    from .models import BinaryNode, CallNode

    conditions = []

    def visit(value):
        if isinstance(value, BinaryNode):
            divisor = None
            if value.kind == "div":
                divisor = value.right
            elif (
                value.kind == "pow"
                and isinstance(value.right, UnaryNode)
                and isinstance(value.right.arg, IntegerNode)
                and int(value.right.arg.value) > 0
            ):
                divisor = value.left
            if divisor is not None and not isinstance(
                divisor, (IntegerNode, RationalNode)
            ):
                conditions.append(f"({render_expr(divisor)}) != 0")
            visit(value.left)
            visit(value.right)
        elif isinstance(value, NaryNode):
            for arg in value.args:
                visit(arg)
        elif isinstance(value, UnaryNode):
            visit(value.arg)
        elif isinstance(value, CallNode) and value.name not in {
            "piecewise",
            "integral",
            "sum",
            "product",
            "limit",
            "derivative",
        }:
            for arg in value.args:
                visit(arg)

    visit(node)
    return list(dict.fromkeys(conditions))
