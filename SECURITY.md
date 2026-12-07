# Operating MathKernel MCP

The default stdio process and the loopback HTTP and SSE modes are single-owner services. Connected local clients share expression handles, settings, jobs and filesystem access under that OS account. Keep these endpoints private. Do not proxy a single-owner listener to other users.

For a shared service, start with an operator-owned JSON configuration. Each workspace has a distinct high-entropy bearer token supplied through its named environment variable. Use one isolated database per workspace. Omitting the store selects in-memory state. The supervisor creates one kernel and one MCP transport manager per configured workspace. Every HTTP request, including the SSE message submission, must carry the workspace credential. The shared tool allowlist covers mathematical expressions and calculus.

```json
{"allowed_hosts":["math.example.org"],"allowed_origins":["https://math.example.org"],
 "workspaces":{"notebook":{"token_env":"NOTEBOOK_MCP_TOKEN","store":"notebook.sqlite"}}}
```

Run `mathkernel-mcp --transport streamable-http --workspace-config workspaces.json` behind a TLS reverse proxy. Restrict its backend listener, preserve the Host header, forward Authorization, disable SSE buffering, and configure upstream deadlines for solver work. Keep tokens out of URLs, logs and notebooks. A store is an operator-controlled local file. Set private filesystem permissions, back it up before upgrades, and restore only the original owner's copy. Restart the service to rotate credentials. One server process owns the in-memory state. Multiple workers require an explicit routing and persistence design.

Profiles filter discovery for personal clients. They do not authorize actions. Shared servers use their separate allowlist. Optional external algebra programs require a trusted local installation and inherit the server's OS permissions. Report security issues through the maintainer's verified private contact or the repository's private vulnerability reporting feature when enabled.
