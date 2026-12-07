"""Cross-layer regressions for the packaged symbolic and transport release."""

import asyncio
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

import pytest
import sympy as sp

from mathkernel import MathKernel
from mathkernel.engines import SymPyEngine


def test_chain_and_serialize():
    k = MathKernel()
    assert k.parse("ln(x)").ok and not k.parse("ln(x,2)").ok
    for source in ("exp(-x^2)", "1/(1+x^2)"):
        eid = k.parse(source).data["expr_id"]
        anti = k.integrate(eid, "x").data["result_expr_id"]
        derivative = k.differentiate(anti, "x").data["result_expr_id"]
        assert k.sympy.to_sympy(k.expressions[derivative]).equals(
            k.sympy.to_sympy(k.expressions[eid])
        )
    x, y = sp.symbols("x y")
    engine = SymPyEngine()
    for expr in (
        sp.Piecewise((x, x > 0), (0, True)),
        sp.Derivative(sp.sin(x), x, evaluate=False),
        sp.Integral(x * y, (x, 0, y)),
        sp.hyper([1, 2], [3], x),
        sp.LambertW(x, -1),
        sp.Interval.open(-sp.oo, 1),
        sp.Float("1.234567890123456789123456789", 80),
    ):
        assert engine.to_sympy(engine.from_sympy(expr)) == expr


@pytest.mark.parametrize("mode", ["stdio", "streamable-http", "sse"])
def test_installed_transport(mode, tmp_path, monkeypatch):
    pytest.importorskip("fastmcp")
    from fastmcp import Client
    from fastmcp.client.transports import (
        StdioTransport,
        StreamableHttpTransport,
        SSETransport,
    )

    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MATHKERNEL_SKIP_LEAN_INSTALL", "1")
    launcher = shutil.which("mathkernel-mcp", path=str(Path(sys.executable).parent))
    if not launcher:
        pytest.skip("install the wheel or editable project to test its command")

    async def workflow(client):
        async with client:
            tools = {t.name for t in await client.list_tools()}
            assert "math_calculus" in tools
            parsed = await client.call_tool("math_parse", {"expression": "ln(x)+x*y"})
            eid = parsed.data["data"]["expr_id"]
            grad = await client.call_tool(
                "math_calculus",
                {"operation": "gradient", "expr_ids": [eid], "variables": ["x", "y"]},
            )
            assert grad.data["data"]["values"][0][1] == "x"
            return eid

    if mode == "stdio":
        asyncio.run(workflow(Client(StdioTransport(launcher, []))))
        return
    config = tmp_path / "workspaces.json"
    config.write_text(
        '{"workspaces":{"alpha":{"token_env":"MK_TEST_A"},"beta":{"token_env":"MK_TEST_B"}}}'
    )
    monkeypatch.setenv("MK_TEST_A", "a" * 48)
    monkeypatch.setenv("MK_TEST_B", "b" * 48)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [
        launcher,
        "--transport",
        mode,
        "--port",
        str(port),
        "--workspace-config",
        str(config),
    ]
    process = subprocess.Popen(command)
    try:
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline:
            assert process.poll() is None
            try:
                with socket.create_connection(("127.0.0.1", port), 0.25):
                    break
            except OSError:
                time.sleep(0.1)
        endpoint = "/mcp" if mode == "streamable-http" else "/sse"
        transport = (
            StreamableHttpTransport if mode == "streamable-http" else SSETransport
        )

        def client(letter):
            return Client(
                transport(
                    f"http://127.0.0.1:{port}{endpoint}",
                    headers={"Authorization": "Bearer " + letter * 48},
                )
            )

        async def isolation():
            eid = await workflow(client("a"))
            async with client("b") as second:
                assert "math_yolo_settings" not in {
                    t.name for t in await second.list_tools()
                }
                result = await second.call_tool("math_get", {"expr_id": eid})
                assert result.data["ok"] is False

        asyncio.run(isolation())
    finally:
        process.terminate()
        try:
            process.wait(10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def test_typed_calculus_and_context_applicability(tmp_path):
    k = MathKernel()
    p = k.parse("1").data["expr_id"]
    obj = k.object_create("CalculusProblem", {"expr_ids": [p], "variables": ["x", "y"]})
    assert obj.ok, obj.errors
    result = k.apply(
        obj.data["object_id"], "iterated_integral", {"bounds": [["0", "y"], ["0", "1"]]}
    )
    assert result.ok, result.errors
    assert result.data["values"] == [["1/2"]]
    weak = k.create_context({"x": "real"}, ["x>=0"])
    strong = k.create_context({"x": "real"}, ["x>1"])
    assert k.context_applicability(weak.context_id, strong.context_id).data[
        "applicable"
    ]
    assert not k.context_applicability(strong.context_id, weak.context_id).data[
        "applicable"
    ]


@pytest.mark.parametrize("backend", ["alkahest", "woxi"])
def test_optional_expansion(backend):
    if backend == "alkahest":
        pytest.importorskip("alkahest")
    elif not shutil.which("woxi"):
        pytest.skip("optional executable unavailable")
    k = MathKernel()
    eid = k.parse("(x+1/3)^2").data["expr_id"]
    result = k.alternate_expand(eid, "x", backend)
    assert result.ok, result.errors
    assert result.data["verification_method"] == "rational_polynomial_coefficients"


def test_dynamic_profile_is_per_session():
    pytest.importorskip("fastmcp")
    from fastmcp import Client
    from mathkernel_mcp.server import create_server

    app = create_server(MathKernel())

    async def run():
        async with Client(app) as first, Client(app) as other:
            await first.call_tool("math_tool_profile", {"profile": "core"})
            assert "math_calculus" not in {t.name for t in await first.list_tools()}
            assert "math_calculus" in {t.name for t in await other.list_tools()}
            await first.call_tool("math_tool_profile", {"profile": "calculus"})
            assert "math_calculus" in {t.name for t in await first.list_tools()}

    asyncio.run(run())


def test_limits_flux_and_definedness():
    k = MathKernel()

    def eid(s):
        return k.parse(s).data["expr_id"]

    result = k.calculus(
        "joint_limit",
        [eid("x*y/(x^2+y^2)")],
        ["x", "y"],
        parameters={"point": ["0", "0"]},
    )
    assert result.data["outcome"] == "does_not_exist"
    result = k.calculus(
        "surface_flux",
        [eid("0"), eid("0"), eid("1")],
        ["x", "y", "z"],
        parameters={
            "parameter_names": ["u", "v"],
            "map": ["u", "v", "0"],
            "bounds": [["0", "1"], ["0", "1"]],
        },
    )
    assert result.data["values"] == [["1"]]
    cancelled = k.simplify(eid("x/x"))
    assert not k.substitute(cancelled.data["result_expr_id"], {"x": "0"}).ok
    assert k.substitute(cancelled.data["result_expr_id"], {"x": "2"}).ok


def test_persist_calculus_object(tmp_path):
    from dataclasses import replace
    from mathkernel import Settings

    settings = replace(Settings.from_env(), store_path=str(tmp_path / "data.sqlite"))
    first = MathKernel(settings)
    eid = first.parse("x^2*y").data["expr_id"]
    obj = first.object_create(
        "CalculusProblem", {"variables": ["x", "y"], "expr_ids": [eid]}
    )
    assert obj.ok, obj.errors
    second = MathKernel(settings)
    result = second.apply(obj.data["object_id"], "gradient")
    assert result.ok, result.errors


def test_uninterpreted_derivative_codec():
    x = sp.Symbol("x")
    expr = sp.Derivative(sp.Function("f")(x), x, evaluate=False)
    engine = SymPyEngine()
    assert engine.to_sympy(engine.from_sympy(expr)) == expr


def test_conditional_reuse_and_alternate_certificate():
    k = MathKernel()
    p = k.parse("sqrt(x^2)").data["expr_id"]
    weak = k.create_context({"x": "real"}, ["x>=0"])
    strong = k.create_context({"x": "real"}, ["x>1"])
    result = k.simplify(p, context_id=weak.context_id)
    used = k.differentiate(
        result.data["result_expr_id"], "x", context_id=strong.context_id
    )
    assert used.ok, used.errors
    pytest.importorskip("alkahest")
    e = k.parse("(x+1)^2").data["expr_id"]
    cert = k.alternate_expand(e, "x", "alkahest", verify_formal=True)
    assert cert.ok, cert.errors
    assert cert.data["producer_certificate"]["status"] == "exported"
    assert cert.data["independent_lean_check"]["status"] in (
        "unavailable",
        "proved",
        "unknown",
        "verified",
    )


def test_curve_and_taylor():
    k = MathKernel()
    p = k.parse("x*y").data["expr_id"]
    result = k.calculus(
        "curve_derivative",
        [p],
        ["x", "y"],
        parameters={"map": ["t", "t^2"], "parameter_names": ["t"]},
    )
    handle = result.data["result_expr_ids"][0][0]
    assert k.sympy.to_sympy(k.expressions[handle]) == 3 * sp.Symbol("t") ** 2
    p = k.parse("exp(x+y)").data["expr_id"]
    result = k.calculus(
        "taylor", [p], ["x", "y"], parameters={"point": ["0", "0"], "degree": 2}
    )
    assert result.ok, result.errors
    x, y = sp.symbols("x y")
    assert (
        sp.expand(
            k.sympy.to_sympy(k.expressions[result.data["result_expr_ids"][0][0]])
            - (1 + x + y + (x + y) ** 2 / 2)
        )
        == 0
    )
