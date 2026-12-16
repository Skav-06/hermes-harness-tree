# Hermes-side plugins for Javy Dev

| Path | Kind | Installed to | What it does |
|---|---|---|---|
| `../__init__.py`, `../plugin.yaml` | model-provider plugin `harness-tree` | VPS: `/home/javydev/.hermes/plugins/model-providers/harness-tree/` | Sends `harness_session_id`, `harness_conversation_id` and `harness_chat_role` (`main` for the hidden "Bot Chat", `task` otherwise) with every request. |
| `javy-task-router/` | general plugin (`pre_llm_call` hook) | VPS: `/home/javydev/.hermes/plugins/javy-task-router/`, enabled with `hermes plugins enable javy-task-router` | In the main chat, `new` after the harness's route question (or `!new <task>`) opens a titled chat in the same profile, submits the task there and confirms, without a model call. Any failure lets the message through to the harness, which answers with its fallback. |
| `javy-route/plugin.js` | Desktop plugin | Desktop machine: `~/.hermes/desktop-plugins/javy-route/plugin.js` | Renders `::javy-route{title="…"}` as **Here** / **New chat** buttons that send `here` / `new`. |

Install with `deploy/install_hermes_plugins.sh vps` (on the VPS, as root) and
`deploy/install_hermes_plugins.sh laptop` (on the Desktop machine). Then restart the javydev gateway
while it is idle: `sudo -iu javydev hermes gateway restart`.

Tests: `python3 tests/test_hermes_plugins.py` (no Hermes install needed).
