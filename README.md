# Hermes Harness Tree

A zero-core-edit **Hermes Agent** model-provider plugin (`manifest_version: 2`, `kind: model-provider`) and hardened Docker devbox that drives native **Codex**, **Antigravity (`agy`)**, and **Claude Code** CLIs as a live-streaming OpenAI-compatible provider with staged **Plan -> Execute -> Review** pipelines and multi-account quota rollover.

## Architecture

```text
Hermes Agent (host)
  │  ProviderProfile: harness-tree (aliases: htree, harness_tree)
  │  Forwards harness_session_id via build_extra_body()
  │  Optional chat tool: harness_accounts (list / switch slots)
  ▼  HTTP/SSE over host loopback (127.0.0.1:8320/v1)
┌─────────────────────────────────────────────────────────────┐
│  harness-tree-devbox (unprivileged uid 1000, cap_drop: ALL) │
│                                                             │
│  OpenAI-compatible SSE Server (harness_tree)                │
│   ├── Stage 1: Planner   (codex, read-only, effort=high)    │
│   ├── Stage 2: Executor  (agy, workspace-write, xhigh)      │
│   └── Stage 3: Reviewer  (claude opus, review + tests)      │
│                                                             │
│  AccountPool (/srv/harness-auth)                            │
│   └── Isolated HOME per slot · cooldown benching · proxies  │
│                                                             │
│  Mounted Volumes ONLY:                                      │
│   ├── /workspace               (target project repo)        │
│   ├── /srv/harness-auth        (isolated CLI credentials)   │
│   └── /etc/harness-tree/config.yaml:ro                      │
└─────────────────────────────────────────────────────────────┘
```

## Features

- **Zero-core-edit Hermes integration**: Drops straight into `$HERMES_HOME/plugins/model-providers/harness-tree/` with `plugin.yaml` (`manifest_version: 2`) and `__init__.py` auto-registering `HarnessTreeProviderProfile`.
- **Staged multi-harness trees**: Run `harness-tree` to chain a read-only Codex planner, an Antigravity Neon XHigh executor, and a Claude Opus reviewer & test runner in a single streaming Hermes turn—or select any individual CLI directly.
- **Live SSE streaming & session continuity**: Streams incremental CLI progress and outputs over `/v1/chat/completions` and forwards `harness_session_id` so multi-turn Hermes conversations resume native CLI threads cleanly.
- **Multi-account quota rollover**: Isolates each subscription slot in its own credential directory with priority ordering, automatic rate-limit benching/cooldown, optional per-slot HTTP/SOCKS5 proxies, reserve-only slots, and optional CLIProxy fallback (`cliproxy_url`).
- **In-chat slot control**: Registers the `harness_accounts` tool in Hermes so you can inspect cooldowns or switch active slots (`GET /v1/accounts`, `POST /v1/accounts/switch`) directly from chat.
- **Hardened container isolation**: Runs as unprivileged user `devbox` (`uid 1000`), drops all Linux capabilities (`cap_drop: [ALL]`), enforces `no-new-privileges:true`, binds strictly to `127.0.0.1:8320` by default, and never mounts host `~/.hermes` or `/`.
- **Workspace guardrails**: Supports `forbidden_prefixes` to block automated edits to sensitive paths (e.g. `.env`, `secrets/`, `.git/hooks/`), automated `test_commands`, and optional per-turn `worktree_isolation`.

## Quickstart

### 1. Prepare Config and Start the Hardened Devbox

```bash
git clone https://github.com/Skav-06/hermes-harness-tree.git
cd hermes-harness-tree

cp config.example.yaml config.yaml
mkdir -p workspace auth

# Optional: set a bearer token shared between Hermes and the devbox
export HARNESS_TREE_API_KEY="replace-with-a-strong-random-token"

# Build and start (binds strictly to 127.0.0.1:8320 on the host)
docker compose -f docker/docker-compose.yml --project-directory . up -d --build
```

Verify the server is healthy:

```bash
curl -fsS http://127.0.0.1:8320/health
```

> **Note on Antigravity (`agy`) CLI**: `@openai/codex` and `@anthropic-ai/claude-code` install automatically during `docker build` (`INSTALL_CODEX=true`, `INSTALL_CLAUDE_CODE=true`). To bake in the Antigravity CLI at build time, pass `--build-arg INSTALL_AGY_CMD="<your install command>"` or provide a custom base image.

### 2. Register and Authenticate Account Slots

Each account slot receives an isolated `HOME` directory inside `/srv/harness-auth`:

```bash
# Add and sign in primary slots
docker compose -f docker/docker-compose.yml --project-directory . exec -it harness-tree-devbox \
  python3 -m harness_tree accounts add codex primary --label "Primary"
docker compose -f docker/docker-compose.yml --project-directory . exec -it harness-tree-devbox \
  python3 -m harness_tree accounts login codex primary

docker compose -f docker/docker-compose.yml --project-directory . exec -it harness-tree-devbox \
  python3 -m harness_tree accounts add claude primary --label "Primary"
docker compose -f docker/docker-compose.yml --project-directory . exec -it harness-tree-devbox \
  python3 -m harness_tree accounts login claude primary

# Optional: add a reserve backup slot with its own outbound proxy
docker compose -f docker/docker-compose.yml --project-directory . exec -it harness-tree-devbox \
  python3 -m harness_tree accounts add codex backup \
    --label "Backup" \
    --proxy "http://proxy.example.internal:8080" \
    --priority 20 \
    --reserve
```

### 3. Install the Hermes Agent Plugin

Requires Hermes Agent `>=0.22.5`.

```bash
mkdir -p "${HERMES_HOME:-$HOME/.hermes}/plugins/model-providers"
ln -s "$(pwd)" "${HERMES_HOME:-$HOME/.hermes}/plugins/model-providers/harness-tree"
```

(Or install from the Hermes plugin catalog once published: `hermes plugins install harness-tree`.)

Optional configuration in `${HERMES_HOME:-$HOME/.hermes}/config.yaml`:

```yaml
harness_tree:
  base_url: "http://127.0.0.1:8320/v1"
  api_key_env: "HARNESS_TREE_API_KEY"
  default_model: "harness-tree"
```

Then select the provider in Hermes:

```bash
hermes model --provider harness-tree
# Aliases also work: --provider htree or --provider harness_tree
```

## Available Models & Pipelines

| Model ID | Type | Description |
| --- | --- | --- |
| `harness-tree` | 3-stage pipeline | **Planner** (`codex`, `gpt-astra-6.3`, `high`, `read-only`) -> **Executor** (`agy`, `gemini-4-neon-xhigh`, `xhigh`, `workspace-write`) -> **Reviewer & Tester** (`claude`, `opus`, `max`) |
| `codex-plan` | Single harness | Codex read-only planning (`gpt-astra-6.3`, effort `high`) |
| `codex-exec` | Single harness | Codex execution (`gpt-astra-6.3`, effort `high`, `workspace-write`) |
| `agy-neon-xhigh` | Single harness | Antigravity Neon XHigh (`gemini-4-neon-xhigh`, effort `xhigh`; default auxiliary model) |
| `agy-carbon-high` | Single harness | Antigravity Carbon High (`gemini-pro-orchestrator`, effort `high`) |
| `claude-opus` | Single harness | Claude Code Opus (`opus`, effort `max`) |
| `claude-fable` | Single harness | Claude Code Fable (`fable`, effort `max`) |

Customize pipelines, fallback providers, or single-harness entries in `config.yaml` (see [`config.example.yaml`](config.example.yaml)).

## Multi-Account CLI & Hermes Tool

### CLI Commands

```bash
python3 -m harness_tree accounts list [--provider codex|agy|claude] [--json]
python3 -m harness_tree accounts add <provider> <slot_id> [--label ...] [--proxy ...] [--priority N] [--reserve]
python3 -m harness_tree accounts login <provider> <slot_id>
python3 -m harness_tree accounts switch <provider> <slot_id>
python3 -m harness_tree accounts bench <provider> <slot_id> [--cooldown 3600] [--reason "..."]
python3 -m harness_tree accounts unbench <provider> <slot_id>
```

### Hermes Chat Tool (`harness_accounts`)

When loaded with Hermes plugin tool registration, `harness_accounts` allows inspecting and switching slots directly inside chat:

- `action: "list"` (optional `provider`) -> calls `GET /v1/accounts`
- `action: "switch"`, `provider`, `slot_id` -> calls `POST /v1/accounts/switch`

## Environment Variables

### Hermes Plugin (Host)

| Variable | Default | Purpose |
| --- | --- | --- |
| `HARNESS_TREE_BASE_URL` | `http://127.0.0.1:8320/v1` | Overrides `harness_tree.base_url` in `$HERMES_HOME/config.yaml` |
| `HARNESS_TREE_API_KEY` | *(empty)* | Optional Bearer token sent to the Harness Tree server |
| `HERMES_HOME` | `~/.hermes` | Hermes home directory containing `config.yaml` |

### Harness Tree Server & Docker Compose

| Variable | Default | Purpose |
| --- | --- | --- |
| `HARNESS_BIND_IP` | `127.0.0.1` | Host interface bound by Docker Compose (never defaults to `0.0.0.0`) |
| `HARNESS_PORT` | `8320` | Host port published by Docker Compose |
| `HARNESS_WORKSPACE` | `./workspace` | Host workspace directory mounted to `/workspace` |
| `HARNESS_AUTH_DIR` | `./auth` | Host isolated auth directory mounted to `/srv/harness-auth` |
| `HARNESS_CONFIG` | `./config.yaml` | Host server config mounted read-only to `/etc/harness-tree/config.yaml` |
| `HARNESS_TREE_CONFIG` | *(empty)* | Path to YAML/JSON server config file |
| `HARNESS_TREE_HOST` | `127.0.0.1` | Listener address inside server process (`0.0.0.0` inside Docker container) |
| `HARNESS_TREE_PORT` | `8320` | Listener port inside server process |
| `HARNESS_TREE_API_KEY` | *(empty)* | Bearer token required on `/v1/*` endpoints when non-empty |
| `HARNESS_TREE_WORKSPACE` | `/workspace` | Target project directory for CLI execution |
| `HARNESS_TREE_STATE_DIR` | `/srv/harness-auth` | Directory storing `accounts.json`, `sessions.json`, and slot homes |
| `HARNESS_TREE_CLIPROXY_URL` | *(empty)* | Optional OpenAI-compatible fallback endpoint |
| `HARNESS_TREE_CLIPROXY_API_KEY` | *(empty)* | Optional API key for `HARNESS_TREE_CLIPROXY_URL` |
| `HARNESS_TREE_ALLOW_RESERVE` | `false` | Allow automatic failover into `reserve: true` slots |
| `HARNESS_TREE_WORKTREE_ISOLATION` | `false` | Isolate each pipeline run inside a dedicated git worktree |

## HTTP API Endpoints

| Method | Path | Auth | Description |
| --- | --- | --- | --- |
| `GET` | `/health` | Public | Liveness check returning version and workspace path |
| `GET` | `/v1/models` | Bearer (if configured) | OpenAI-compatible model and pipeline catalog |
| `POST` | `/v1/chat/completions` | Bearer (if configured) | OpenAI-compatible chat completions (SSE streaming & non-streaming) |
| `GET` | `/v1/accounts` | Bearer (if configured) | List configured account slots (redacted) with optional `?provider=` filter |
| `POST` | `/v1/accounts/switch` | Bearer (if configured) | Promote `{"provider", "slot_id"}` to active preferred slot |
| `POST` | `/v1/accounts/add` | Bearer (if configured) | Register a new isolated slot |
| `POST` | `/v1/accounts/bench` | Bearer (if configured) | Place a slot on temporary cooldown |
| `POST` | `/v1/accounts/unbench` | Bearer (if configured) | Clear cooldown on a benched slot |

## Security Model & Disclosure

- **Localhost-first transport**: Docker Compose binds `127.0.0.1:8320` on the host by default. Only override `HARNESS_BIND_IP` on an encrypted private network and always configure `HARNESS_TREE_API_KEY` when binding off-loopback.
- **Strict filesystem boundary**: The container mounts only the designated project workspace, a dedicated `/srv/harness-auth` credential volume, and a read-only `config.yaml`. Host `~/.hermes`, SSH keys, and root filesystem paths are never mounted.
- **Least privilege**: The container runs as non-root `devbox` (`uid 1000`) with `cap_drop: [ALL]`, `no-new-privileges:true`, `init: true`, and `pids_limit: 512`.
- **Third-party CLIs**: This plugin connects to a user-hosted Harness Tree server that invokes locally installed coding CLIs (`codex`, `agy`, `claude`) using the user's own accounts and credentials. Use in accordance with each CLI provider's terms of service.

## Local Development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

pytest
python3 -m harness_tree serve --config ./config.example.yaml
```

## License

[MIT](LICENSE) © 2026 Skav-06
