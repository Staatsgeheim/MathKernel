"""Authenticated routing to separate, operator-provisioned personal kernels."""

from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import replace
import asyncio
import hashlib
import json
import os
from pathlib import Path
import re

from fastmcp.server.middleware import Middleware
from starlette.applications import Starlette
from starlette.responses import Response
from mathkernel import MathKernel, Settings
from .server import create_server
from .profiles import CORE, PROFILES


class WorkspaceAccess(Middleware):
    """Serialize math calls and resource reads within this kernel."""

    def __init__(self):
        self.lock = asyncio.Lock()

    async def on_call_tool(self, context, call_next):
        async with self.lock:
            return await call_next(context)

    async def on_read_resource(self, context, call_next):
        async with self.lock:
            return await call_next(context)


def workspace_app(config_file, transport, path):
    config_file = Path(config_file).resolve(strict=True)
    config = json.loads(config_file.read_text(encoding="utf-8"))
    principals = config["workspaces"]
    if not isinstance(principals, dict) or not 1 <= len(principals) <= 64:
        raise ValueError("Configure between 1 and 64 named workspaces")
    tenants = {}
    kernels = []
    stores = set()
    for name, options in principals.items():
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
            raise ValueError("Invalid workspace name")
        token = os.environ.get(options["token_env"], "")
        if len(token) < 32 or not token.isascii() or any(ch.isspace() for ch in token):
            raise ValueError(f"Configure a random bearer token for {name}")
        key = hashlib.sha256(token.encode("ascii")).digest()
        if key in tenants:
            raise ValueError("Workspace credentials must be distinct")
        store = options.get("store")
        if store:
            store = (config_file.parent / store).resolve()
            if store in stores or (
                store.exists()
                and any(other.exists() and store.samefile(other) for other in stores)
            ):
                raise ValueError("Workspace SQLite files must be distinct")
            stores.add(store)
        kernel = MathKernel(
            replace(Settings.from_env(), store_path=str(store) if store else None)
        )
        kernels.append(kernel)
        server = create_server(kernel)
        server._mathkernel_profile = "calculus"
        server.add_middleware(WorkspaceAccess())
        # Shared service offers expression-only tools. Generic dispatch, file
        # operations and environment mutation are outside this allowlist.
        allowed = CORE | PROFILES["calculus"] | {"math_parse_latex"}
        allowed = allowed - {"math_tool_profile"}
        server.disable(components={"tool", "prompt"})
        server.enable(names=allowed, components={"tool"})
        tenants[key] = server.http_app(
            path=path,
            transport=transport,
            allowed_hosts=config.get(
                "allowed_hosts", ["localhost", "127.0.0.1", "::1"]
            ),
            allowed_origins=config.get("allowed_origins", []),
            host_origin_protection=True,
        )

    @asynccontextmanager
    async def lifespan(app):
        try:
            async with AsyncExitStack() as stack:
                for tenant in tenants.values():
                    await stack.enter_async_context(
                        tenant.router.lifespan_context(tenant)
                    )
                yield
        finally:
            for kernel in kernels:
                kernel._job_pool.shutdown(wait=True, cancel_futures=True)
                if kernel._store is not None:
                    kernel._store.close()

    lifecycle = Starlette(lifespan=lifespan)

    async def app(scope, receive, send):
        if scope["type"] == "lifespan":
            return await lifecycle(scope, receive, send)
        headers = [v for k, v in scope["headers"] if k.lower() == b"authorization"]
        scheme, _, credential = (
            headers[0].partition(b" ") if len(headers) == 1 else (b"", b"", b"")
        )
        tenant = (
            tenants.get(hashlib.sha256(credential).digest())
            if scheme.lower() == b"bearer"
            else None
        )
        if tenant is None:
            return await Response(
                status_code=401, headers={"WWW-Authenticate": "Bearer"}
            )(scope, receive, send)
        await tenant(scope, receive, send)

    return app
