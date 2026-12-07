"""Launch the same MathKernel application over any supported MCP transport."""

import argparse
import os


def main(argv=None, *, application=None):
    cli = argparse.ArgumentParser(prog="mathkernel-mcp")
    modes = ("stdio", "streamable-http", "http", "sse")
    cli.add_argument(
        "--transport",
        choices=modes,
        default=os.getenv("MATHKERNEL_MCP_TRANSPORT", "stdio"),
    )
    cli.add_argument("--host", help="Network bind address (default 127.0.0.1)")
    cli.add_argument("--port", type=int, help="Network port (default 8000)")
    cli.add_argument("--path", help="MCP endpoint path (default /mcp or /sse)")
    from .profiles import PROFILES

    cli.add_argument(
        "--profile",
        choices=PROFILES,
        default=os.getenv("MATHKERNEL_MCP_PROFILE", "full"),
    )
    cli.add_argument(
        "--workspace-config",
        default=os.getenv("MATHKERNEL_MCP_WORKSPACE_CONFIG"),
        help="JSON file describing authenticated network workspaces",
    )
    args = cli.parse_args(argv)
    if args.transport not in modes or args.profile not in PROFILES:
        cli.error("unknown transport or profile")
    options = {}
    if args.transport == "stdio":
        if any(
            value is not None
            for value in (args.host, args.port, args.path, args.workspace_config)
        ):
            cli.error("--host, --port and --path require a network transport")
    else:
        try:
            port = (
                int(os.getenv("MATHKERNEL_MCP_PORT", "8000"))
                if args.port is None
                else args.port
            )
        except ValueError:
            cli.error("invalid network port")
        path = (
            args.path
            if args.path is not None
            else os.getenv(
                "MATHKERNEL_MCP_PATH", "/sse" if args.transport == "sse" else "/mcp"
            )
        )
        if (
            not 1 <= port <= 65535
            or not path.startswith("/")
            or any(ch in path for ch in "?#")
            or path.startswith("//")
        ):
            cli.error("provide a valid port and an absolute HTTP endpoint path")
        options.update(
            host=args.host or os.getenv("MATHKERNEL_MCP_HOST", "127.0.0.1"),
            port=port,
            path=path,
        )
    if application is None:
        from .server import mcp
    else:
        mcp = application

    if mcp is None:
        cli.exit(1, "Install the transport with: pip install 'mathkernel[mcp]'\n")
    if args.workspace_config:
        if args.profile != "full":
            cli.error("Authenticated workspaces use the shared calculus tool allowlist")
        import uvicorn
        from .workspaces import workspace_app

        try:
            app = workspace_app(args.workspace_config, args.transport, options["path"])
        except (ValueError, KeyError, OSError) as exc:
            cli.error(str(exc))
        return uvicorn.run(app, host=options["host"], port=options["port"], ws="none")
    if options and options["host"] not in ("localhost", "127.0.0.1", "::1"):
        cli.error("Use --workspace-config for an authenticated non-loopback listener")
    from .profiles import apply_profile

    apply_profile(mcp, args.profile)
    mcp.run(transport=args.transport, **options)
