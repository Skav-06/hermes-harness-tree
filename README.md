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
- **Workspace guardrails**: Supports `forbidden_prefixes` to block automated edits to sensitive paths (e.g. `.env`, `secrets/`, `.git/hooks/`) and automated `test_commands`.
- **Parallel Executors inside one task**: With `exec_fanout: auto` the Planner may split a task into 2..`exec_fanout_max` work packages with disjoint files; each package gets its own Executor, all running at once in temporary worktrees, and their patches are merged before the Reviewer (see [Executor fan-out](#executor-fan-out)).
- **Parallel chats on their own branches**: With `worktree_isolation: true` every chat gets its own git worktree on `hermes/<slug>`, so several chats can build at once without touching each other or the main checkout. Finished turns are committed and, with `land_mode`, handed to a host-side lander through `<state_dir>/land-queue/` (see [Per-chat worktrees and landing](#per-chat-worktrees-and-landing)).

## Quickstart

### 1. Prepare Config and Start the Hardened Devbox

```bash
git clone https://github.com/Skav-06/hermes-harness-tree.git
cd hermes-harness-tree

cp config.example.yaml config.yaml
mkdir -p workspace auth

# Optional: a bearer token shared between Hermes and the devbox. Only its SHA-256 goes into
# the container (agents there can read the container's environment); Hermes keeps the token.
export HARNESS_TREE_API_KEY="replace-with-a-strong-random-token"
export HARNESS_TREE_API_KEY_SHA256="$(printf %s "$HARNESS_TREE_API_KEY" | sha256sum | cut -d' ' -f1)"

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

Customize pipelines, fallback providers, or single-harness entries in `config.yaml` (see [`config.example.yaml`](config.example.yaml)). When the file lists `pipelines` or `single_models`, that list replaces the built-in presets (a preset removed there stays removed).

## Multi-Account CLI & Hermes Tool

### CLI Commands

```bash
python3 -m harness_tree accounts list [--provider codex|agy|claude] [--json]
python3 -m harness_tree accounts add <provider> <slot_id> [--label ...] [--proxy ...] [--priority N] [--reserve|--no-reserve]
python3 -m harness_tree accounts remove <provider> <slot_id>
python3 -m harness_tree accounts login <provider> <slot_id>
python3 -m harness_tree accounts login claude <slot_id> --setup-token
python3 -m harness_tree accounts switch <provider> <slot_id>
python3 -m harness_tree accounts bench <provider> <slot_id> [--cooldown 90s|15m|6h|2d|1w|forever] [--reason "..."]
python3 -m harness_tree accounts unbench <provider> <slot_id>
```

`accounts.json` is the source of truth: the running server re-reads it when it changes, and every
write is locked and atomic, so CLI edits are never overwritten. `add` on an existing slot changes
only the options given. `remove` keeps the slot's login files. `list` shows each slot's real
status: `ready`, `benched`, `no-credentials`, `login-expired`, `bad-credentials` or
`login-failed`, with the fix (for example `run: accounts login claude claude-3`). Slots without a
usable login are never picked (`HARNESS_TREE_REQUIRE_CREDENTIALS=0` turns that off). A corrupt
`accounts.json` is moved aside to `accounts.json.corrupt-<time>`; until it is fixed or a slot is
re-added, stages stop with one clear line and the account endpoints answer 503.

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
| `HARNESS_TREE_API_KEY` | *(empty)* | Bearer token required on `/v1/*` endpoints when non-empty (outside Docker; the compose file passes only the SHA-256) |
| `HARNESS_TREE_API_KEY_SHA256` | *(empty)* | SHA-256 (hex) of the Bearer token: the server checks keys against it and never holds the plain key |
| `HARNESS_TREE_REQUIRE_CREDENTIALS` | `1` | `0` lets the server pick account slots that have no login files |
| `HARNESS_TREE_DUMPABLE` | *(unset)* | `1` keeps the server process dumpable (by default agents cannot read its memory or environment) |
| `HARNESS_TREE_WORKSPACE` | `/workspace` | Target project directory for CLI execution |
| `HARNESS_TREE_STATE_DIR` | `/srv/harness-auth` | Directory storing `accounts.json`, `sessions.json`, and slot homes |
| `HARNESS_TREE_CLIPROXY_URL` | *(empty)* | Optional OpenAI-compatible fallback endpoint |
| `HARNESS_TREE_CLIPROXY_API_KEY` | *(empty)* | Optional API key for `HARNESS_TREE_CLIPROXY_URL`; agents in the container can read it (see Security Model) |
| `HARNESS_TREE_ALLOW_RESERVE` | `false` | Allow automatic failover into `reserve: true` slots |
| `HARNESS_TREE_WORKTREE_ISOLATION` | `false` | Give every chat its own git worktree on branch `hermes/<slug>` |
| `HARNESS_TREE_WORKTREE_ROOT` | *(parent of workspace)*`/.hermes-worktrees` | Directory holding per-chat worktrees |
| `HARNESS_TREE_BASE_BRANCH` | *(checked-out branch)* | Branch chats fork from and land on |
| `HARNESS_TREE_LAND_MODE` | `off` | `auto`, `branch` or `off` (see below) |
| `HARNESS_TREE_LAND_WAIT_S` | `240` | Seconds a turn waits for the lander's answer |
| `HARNESS_TREE_EXEC_FANOUT` | `off` | `auto` lets the Planner fan the Executor out into parallel work packages |
| `HARNESS_TREE_EXEC_FANOUT_MAX` | `4` | Most parallel Executors one fan-out may start (2-16) |

## Per-chat worktrees and landing

With `worktree_isolation: true` (and `workspace_dir` a git checkout):

1. **One worktree per chat.** The first turn of a chat that needs to write creates
   `<worktree_root>/<slug>` on a new branch `hermes/<slug>`, forked from `origin/<base_branch>`
   (or `<base_branch>` when there is no remote-tracking ref). `<slug>` is the chat's session id,
   made safe for paths and refs and capped at 48 characters. Read-only gate and Q&A turns run in the
   main checkout and never create a worktree. The harness never writes to the main checkout.
2. **Commit per turn.** After a turn that changed files (the pipeline reached its end, or a
   writing single model finished), the harness stages everything except `.harness_tree/` and
   commits it on `hermes/<slug>` as `git_author_name <git_author_email>` with the subject
   `hermes: <first line of the request>`. Commits an agent made itself during the turn are folded
   into that one commit, and `forbidden_prefixes` paths are reverted again after that fold, so an
   agent cannot get a forbidden edit past the guard by committing it. Turns without changes commit
   nothing. Only one turn of a chat writes at a time: a second request in the same chat waits
   (with keepalives) until the running turn has committed.
3. **Review verdict.** The Reviewer must end with `HARNESS_REVIEW: PASS` or
   `HARNESS_REVIEW: FAIL — <reason>`. Its diff snapshot covers everything that would land: the
   commits since the fork point (with the verdict each one got) plus uncommitted changes. A missing
   line, a turn without a Reviewer stage, or files changed after the last Reviewer all count as FAIL.
   The harness also forces FAIL, whatever the Reviewer said, when the commit would contain unresolved
   merge conflicts or conflict markers, when `fork_sha..head` touches a forbidden path, when a
   fan-out package patch could not be applied, or when `git stash` was used anywhere in the repo
   during the turn (the stash is shared by every worktree, so a pop can pull in another chat's work).
   Agents are told not to run git commands that change refs (including `stash`, `worktree`, `tag`).
4. **Land request.** Unless `land_mode` is `off`, the harness writes
   `<state_dir>/land-queue/<slug>.request.json` atomically (mode `0644`):

   ```json
   {"version": 1, "session": "<slug>", "worktree": "<worktree_root>/<slug>", "branch": "hermes/<slug>",
    "base": "v3.3", "fork_sha": "<fork point>", "head_sha": "<turn commit>", "verdict": "PASS",
    "mode": "auto", "title": "<commit subject>", "created": "2026-12-15T12:00:00Z"}
   ```

   A host-side lander (which holds the Git credentials; the container has none) squashes
   `fork_sha..head_sha` onto `base` when `mode` is `auto` and `verdict` is `PASS`, otherwise pushes
   `hermes/<slug>`, then answers with `<slug>.result.json`
   (`status`: `landed` | `conflict` | `branch_pushed` | `error`, plus `head_sha`, `landed_sha`,
   `pushed_ref`, `message`, `finished`; a `conflict` answer also gives `reason`: `merge` (the squash
   has a content conflict), `held` (the branch is not landed automatically) or `push` (the squash was
   clean but the push was rejected twice), `base_sha` (the base commit the squash was computed on),
   `from_sha` (the start point it squashed from: the fork, or the chat's last landed head) and
   `refreshed` (whether the shared repo got that base commit)). The turn waits up to `land_wait_s` and streams one line:
   `✓ Landed on v3.3 as <sha>`, `⚠ Conflict with v3.3 → pushed branch hermes/<slug>`,
   `↳ Pushed branch hermes/<slug> (review FAIL, not landed)`, or
   `… Landing queued (lander did not answer in N s)`. A late answer is picked up on the chat's next turn,
   also when it arrives while that turn is already running. A turn commit that never reached the
   queue (cancel, restart) is re-queued by the chat's next turn.
5. **Next turn.** If the last result was `landed` and the worktree is clean, the chat's worktree is
   reset to the newest `origin/<base_branch>` and that becomes the new fork point, but only when the
   landed commit is visible locally; otherwise the branch is kept as is and its head becomes the fork
   point. After `conflict` the branch is rebuilt (below); after any other result it is kept as is, so
   unlanded work accumulates until it lands.
   If the session record of a chat is lost, its existing worktree on `hermes/<slug>` is adopted again.
5a. **Rebuild after a conflict** (`refork_rounds`, default 2, 0 = off). Only a `conflict` answer with
   `reason: merge` is rebuilt. A held branch stays held (redo the work in a new chat), a rejected push
   is reported as such, and an answer without `reason` (an older lander) is kept as is. The rebuild
   is exactly the squash the lander tried: `git merge-tree --merge-base=<from_sha> <base_sha> <head>`,
   never this repository's `origin/<base>` (any chat's agents can write it) and never git's own merge
   base. It runs in a separate, empty git directory that shares only the object store, so no merge
   driver, attribute or commit-graph file an agent planted in the shared repository takes part. It
   is refused, with a one-line reason, when the head is not the one that conflicted, the worktree has
   uncommitted changes, another head of the chat is queued, `base_sha` is not in the repository yet
   (the next message retries), `from_sha` is not in the branch, the base contains the chat's own
   unlanded head, the branch holds base commits newer than `from_sha` (the lander's hold rule), the
   base has not moved past `from_sha`, this head was already rebuilt on this base, or a conflicted path
   is a rename or file/directory clash. Conflicted text files get diff3 markers; for other conflicts
   the chat is told per file which version git left in place (base deleted it: the chat's version;
   the chat deleted it: the base's; binary files and symlinks: the base's, with the chat's version as
   `git show <old head SHA>:<path>`). The old head is kept as `refs/hermes-prefork/<slug>/<n>` (newest
   five) and its SHA is recorded. The branch is reset to `base_sha` and the merged files are put in
   the worktree as uncommitted edits (files the base's ignore rules hide are staged too), so the chat's
   work becomes one commit on that base, which is the new fork point. A restart in the middle of this
   is finished or undone at the chat's next attach. Then, in the same turn (for pipelines with one
   single-branch review stage; otherwise with the next full-tree turn): the Executor resolves the
   conflicted files (skipped when nothing conflicted), the Reviewer reviews the whole change against
   the new base, the harness tests run and the commit is landed again, up to `refork_rounds` times; a
   round that would rebuild the same tree as the last one stops. Conflicted text files stay landing
   blockers until each changed since the rebuild and has no conflict marker line left beyond what
   its own versions hold: any `<<<<<<<`, `|||||||`, `=======` or `>>>>>>>` line (or longer run),
   one kind alone too (a half-resolved conflict, a leftover diff3 section), counted against the
   base's version of the file plus what the chat's own change added, read without the shared
   repository's replace refs. A documented conflict example or a heading underline the file
   legitimately has never blocks, and the agents are told to keep such lines. When the
   squash adds nothing to the lander's base, the branch is pointed at it and the chat is recorded as
   landed there. If the conflict answer arrives after the turn stopped waiting, the chat's next turn
   that runs a writing stage rebuilds the branch first. The Planner, Executor and Reviewer (also in
   parallel branches) are told about the rebuild until a commit made after it has landed, and until
   then an Executor stage runs as one Executor (its first branch; no parallel branches or fan-out),
   so the conflicted files are resolved as one change.
5b. **Rebuild lifecycle and crash safety.** A rebuild first saves the chat's head (the
   `refs/hermes-prefork/...` ref is only a GC anchor; the session keeps the head's sha, and every
   message names that sha), then marks the session `refork_state: applying`, resets the branch onto
   the exact base commit the lander compared against, puts the merged files back and marks it
   `applied`. A hard kill in between is repaired before anything else at the chat's next turn: HEAD on
   that base → the rebuild is finished; HEAD still on the old head → it is undone (and redone
   normally); anything else → nothing runs in the chat's worktree and the user is told the backup sha
   to reset the branch to. A failed reset or restore is rolled back at once, and a rollback that fails
   is never taken for success. A conflict left by an earlier turn is rebuilt only when a turn goes on
   to run writing stages (before its first tree stage, so the Planner already sees the rebuilt
   branch): never for gate answers, read-only models, gate-only main-chat turns or the commit of a
   resumed, already reviewed turn. In-turn rebuild rounds run each stage under a `running` turn record
   (stage name, pre-stage snapshot, the problems its write guards found), so `status` shows them, a
   restart undoes a half-written resolution and `continue` resumes it at that stage. A graceful
   restart (deploy) during a round records the turn `interrupted`, so the client's retry or
   `continue` resumes it too; Stop or a failure undoes the stage's edits and leaves the record `done`
   with the rebuilt work pending. A round that ends without its commit keeps what its write guards
   found (another branch checked out, rewritten history) with the chat's landing problems: the next
   commit is forced to FAIL until a full Executor → Reviewer pass, told about them, passes. Rounds run
   only for pipelines whose review is exactly one single-branch review stage; with any other review
   shape the rebuilt work waits for the next full-tree turn. While rebuilt work waits uncommitted,
   `continue` runs the tree on it (the gate never just answers it), and `status`, retries and the gate
   say so. Rebuilt files that the newest base's ignore rules hide are staged with `git add -f` before
   each Reviewer is shown the change (an undo or retry resets the index) and again at the commit; one
   that the last Reviewer was not shown exactly as it is committed forces FAIL, so it never lands
   unreviewed. A `landed` answer for a commit made after the rebuild, even one that arrives late and
   is absorbed as superseded, clears the rebuild state. A resolution that keeps the base's version
   everywhere ends as `rebuilt_empty` (nothing to land; the message names the chat's old head), but
   only after a Reviewer passed exactly that state with no landing blocker (an in-turn round runs its
   Reviewer even when nothing is left). Otherwise (an agent's `reset --hard`, `checkout -- .` or
   `stash`) the rebuilt files go back into the worktree as the rebuild left them and the rebuild stays
   pending. Crash recovery decides 'already on the base' from the base's real tree, as the plan does
   (no replace ref or commit-graph file an agent wrote).
6. **Cleanup.** When a new chat worktree is created, worktrees of chats idle for more than 14 days
   whose work landed and whose tree is clean are removed together with their local branch. Dirty or
   unlanded worktrees are never deleted. The harness never runs `git worktree prune`.

## Executor fan-out

With `exec_fanout: auto`, a pipeline whose Planner (a single plan stage) is followed directly by a
single writing Executor stage (the default `harness-tree` shape) can split one task across several
Executors that run at the same time:

1. The Planner is told it may end its plan with one block, only when the work really splits:

   ````
   ```harness-packages
   [{"name": "ui", "goal": "Build the settings panel", "files": ["app/ui/settings/**"]},
    {"name": "api", "goal": "Add the settings API", "files": ["app/api/settings.py", "tests/test_settings_api.py"]}]
   ```
   ````

2. The block is used when it is valid JSON, lists 2..`exec_fanout_max` packages, every package has
   a name, a goal and at least one file, and no path belongs to two packages. Paths are repo-relative;
   `*` stays in one directory, `**` crosses directories, a directory owns everything below it, and new
   files are listed by their exact path. Square brackets are literal, so route folders such as
   `app/[id]/page.tsx` work. Overlap is checked against `git ls-files` (tracked and untracked files)
   plus the literal new paths, and two globs count as overlapping unless they are provably disjoint.
3. The Executor stage then runs once per package, in parallel, with the stage's own CLI, model and
   fallbacks. Each Executor sees the full plan plus its own package (goal, its files, the other
   packages' files it must not touch) and works in a temporary detached worktree started from the
   chat's current state, uncommitted changes included. Patches are merged back with
   `git apply --3way` as they finish (falling back file by file, so one bad file never drops a whole
   package); the Reviewer gets a summary that names conflicted files, files that could not be applied,
   failed packages and edits outside a package's files. Any patch that conflicted or failed is saved
   under `.harness_tree/fanout/<slug>/` and the turn's verdict is forced to FAIL, so it never
   auto-lands. A cancelled turn saves its packages' patches and merges nothing.
4. The stream shows `⇉ Fan-out: N parallel executors: a, b, c`, or
   `⇉ Fan-out rejected: <why> → single Executor` when a block was unusable. Without a block the single
   Executor runs exactly as before. While a rebuild after a land conflict has not landed (see 5a
   above), there is no fan-out.

Temporary branch worktrees live in `<worktree_root>/.branches/` under worktree isolation (otherwise
`<state_dir>/branch_worktrees/`) and are removed when the branch finishes; leftovers from a crash are
removed by the next parallel stage once they are 6 hours old (or twice `turn_timeout_s`, if longer).

## When an agent stops: retries, clean failure, resume

One stage failing never takes the whole tree down with it.

- **Retry, then fall back.** A crash, stall, timeout, auth or quota error, sandbox failure, empty
  output, or a read-only stage (gate, Planner) that changed files is a failed attempt. The runner
  benches an account that hit a quota, rate, overload or login error and moves to the next
  account; a crash, stall or empty answer gets one more run (on another account when one is
  free); a lost resume session gets one fresh run. Then the stage moves on to each of its
  `fallback_providers`. Failures only the harness sees (a read-only stage that edited tracked
  files, an empty answer, a harness error) retry the same provider `stage_retries` times first.
  Every retry starts from the stage's starting state (the dead attempt's edits are saved under
  `.harness_tree/failed/`), and its text never reaches the next stage. A stage that dies
  mid-answer says so in the answer before the retry's answer follows.
- **Read-only stages.** The gate and the Planner run against a git snapshot of the checkout: after
  each attempt any edit, commit, index change or branch switch is undone (`readonly_guard`). A stray
  new file is just removed and the stage stands; anything else fails the attempt.
- **No orphans.** Every agent CLI starts in its own process session; the harness tracks its whole
  process tree and kills it after every attempt, on stop, stall, timeout and harness shutdown.
- **Clean stop.** If every attempt fails, the turn ends with one line: which stage, and why
  (`✗ Stopped at Stage 3/4 · Executor: …`). Nothing is committed or landed, and the chat's worktree
  goes back to where the last finished stage left it (the unfinished edits are saved under
  `.harness_tree/failed/`).
- **Resume.** Every turn's progress is recorded in `<state_dir>/turns/<chat>.json` after each stage.
  Reply `continue` (or `retry`, `resume`) to resume from the failed stage with the kept plan: the
  Planner is not run again. `start over` re-runs the task from the Planner. A harness restart marks
  running turns interrupted, and the next `continue` picks them up the same way.
- **One turn per chat.** A client retry of the same turn (same chat, same messages) attaches to the
  running turn and replays its output, so a cut stream never starts a second tree. Another message
  while a turn runs is answered at once (`⏳ Still working on … (Stage 3/4 · Executor, 12 min)`) and
  not run; `stop` cancels the running turn, `status` reports it. When the client disconnects, the
  turn is cancelled after `detach_grace_s` unless it reconnects (`detach_policy: finish` lets it
  finish in the background). Cancelling kills the CLI's whole process group.
- **Parallel branches.** A file whose merge would conflict with another branch's edits is left as
  it was (never with conflict markers), named in the answer and the Reviewer's summary, and its
  patch kept under `.harness_tree/fanout/`; the turn is then forced to FAIL so it cannot land half
  merged. A failed branch is reported the same way. Stop never merges a killed branch's edits.
- **Guards.** After every writing stage, commits an agent made itself are undone in the chat's
  worktree (the changes stay; the harness commits them) and forbidden paths are reverted, so the
  Reviewer sees exactly what would land. After a PASS review the harness runs `test_commands`
  itself; failures go back to the Reviewer (`test_fix_rounds`), and a still-failing gate fails the
  verdict. A command that also fails on the chat's fork point is re-run there each time (a failing
  base result is never cached) and is waived only when the change adds nothing to it: same exit
  code, and every failure line of the change's output (paths, times and ids masked, never a
  name the base's tree uses) is in the base's output too. A new line, a changed count in a
  summary (`2 failed, 410 passed`, `Passed 410 of 414`), or a failure with no output to compare
  still counts; only lines that just report one passed check are left out. Waived failures are
  shown in the answer and told to the chat's next Reviewer (the gate runs after the Reviewer's
  PASS, so the Reviewer of that turn has already answered). A command that stops at its first
  failure (`pytest -x`, `a && b`) hides whatever comes after the base's own failure, so prefer
  commands that report every failure. Whatever a test run writes or deletes in the chat's worktree
  (coverage output, generated files, updated snapshots) is undone right after it, in a rebuild
  round's gate too, and so is a test run's change to a rebuilt file under a path the newest base
  ignores: what is committed is what the Reviewer passed, never the test run's leftovers.
- **Usage.** `usage.prompt_tokens` is the size of the conversation Hermes sent (what Hermes's own
  compression can act on), not the CLIs' cumulative token use; those totals are in
  `usage.harness_usage`. `/v1/models` advertises `context_length`.

## Main chat and task chats

The Hermes plugin sends `harness_session_id` (physical session), `harness_conversation_id`
(logical, stable across Hermes compression; sessions, worktrees and branches are keyed on it) and
`harness_chat_role`:

- `main`: the gate answers questions and never edits code. A dev task gets
  `Dev task → run it in a `new` chat or `here`?` with a `::javy-route{title="…"}` line (buttons in
  Desktop and the Webapp through the `javy-route` desktop plugin; typing the word works too). `here` runs the
  tree on that task in the main chat; `new` is handled by the Hermes router plugin (if it reaches the
  harness, the answer says how to open the chat by hand).
- `task`: the first message goes straight to the Planner; follow-ups go through the gate, which
  answers questions itself (it sees the tree's last report) and forwards anything that changes code.
- absent: gate, then tree (as before).

## HTTP API Endpoints

| Method | Path | Auth | Description |
| --- | --- | --- | --- |
| `GET` | `/health` | Public | Liveness check returning version and workspace path |
| `GET` | `/v1/models` | Bearer (if configured) | OpenAI-compatible model and pipeline catalog (with `context_length`) |
| `GET` | `/v1/tree` | Bearer (if configured) | Config, accounts, running turns (`turns`) and config `warnings` |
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
- **Secrets in the container environment are visible to agents**: the server makes itself non-dumpable, but `docker-init` (PID 1, same uid) holds the whole container environment and every agent CLI can read `/proc/1/environ`. So the compose file passes only `HARNESS_TREE_API_KEY_SHA256` (never the plain token), and a configured `HARNESS_TREE_CLIPROXY_API_KEY` must be treated as readable by the agents.
- **Read-only stages are write-blocked by the kernel**: gate/plan stages of CLIs without a sandbox of their own (codex, whose bubblewrap cannot start in the container) run under Landlock (`readonly_sandbox`), so they cannot write the workspace, worktrees, the shared `.git`, the land queue or the config. They can write only a per-run scratch directory (`<state_dir>/ro-sandbox/`, deleted afterwards) holding their `HOME`, `TMPDIR`, `XDG_*` dirs and a copy of their CLI's state dir (`CODEX_HOME`...): never the real home, `CODEX_HOME` or `/tmp`, so they cannot plant a `~/.gitconfig` hook, a user-site `.pth` file or a CLI `AGENTS.md` / `config.toml` / hooks file for a later run. Only two things come back: the login file (synced both ways while the run goes, under the CLI's own refresh lock, only for the account the run started with) and the run's own session transcript; another chat's transcript is never written.
- **The harness's own git never runs agent hooks or config**: every git command it starts passes `-c core.hooksPath=/dev/null -c core.fsmonitor=false` and reads its global config from a file the agents cannot write (`GIT_CONFIG_GLOBAL` when root-owned and read-only, as the image sets it, else `/dev/null`); commit identities come from `git_author_name` / `git_author_email`. The image also sets `PYTHONNOUSERSITE=1`.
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
