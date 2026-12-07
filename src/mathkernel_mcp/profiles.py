"""Startup tool catalog selections for a single-owner server process."""

CORE = {
    "math_tool_profile",
    "math_parse",
    "math_get",
    "math_simplify",
    "math_substitute",
    "math_solve",
    "math_context_create",
    "math_derivation_trace",
    "math_result_resource_get",
    "math_capabilities",
    "math_capability_query",
}
PROFILES = {
    "full": None,
    "core": CORE,
    "symbolic": CORE
    | {
        "math_alternate_expand",
        "math_differentiate",
        "math_integrate",
        "math_parse_latex",
        "math_solve_system",
    },
    "calculus": CORE
    | {
        "math_differentiate",
        "math_integrate",
        "math_calculus",
        "math_object_create",
        "math_object_get",
        "math_apply",
        "math_limit",
        "math_series",
    },
    "probability": CORE | {"math_object_create", "math_object_get", "math_apply"},
    "verification": CORE
    | {
        "math_prove",
        "math_context_applicability",
        "math_prove_replay",
        "math_reason",
        "math_counterexample",
        "math_prove_equivalence",
        "math_plan",
        "math_execute_plan",
    },
}


def apply_profile(server, name):
    server._mathkernel_profile = name
    allowed = PROFILES[name]
    if allowed is not None:
        server.disable(components={"tool"})
        server.enable(names=allowed, components={"tool"})


DOMAINS = {
    "calculus": ("calculus",),
    "probability": ("probability",),
    "verification": ("core", "formal_project"),
    "core": ("core",),
    "symbolic": ("core", "calculus"),
}


async def selected_profile(ctx, server):
    return await ctx.get_state("mathkernel_tool_profile") or getattr(
        server, "_mathkernel_profile", "full"
    )


def object_allowed(profile, name):
    if profile == "full":
        return True
    key = name.lower().replace("_", "")
    if profile == "calculus":
        return key == "calculusproblem"
    return profile == "probability" and key in {
        "distribution",
        "jointdistribution",
        "conditionaldistribution",
        "randomvariable",
    }
