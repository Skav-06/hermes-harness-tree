# Hardened devbox image for Hermes Harness Tree.
# Runs native Codex, Antigravity (agy), and Claude Code CLIs as an unprivileged
# user inside an isolated container exposing only the OpenAI-compatible HTTP API.

FROM python:3.11-slim

ARG INSTALL_CLAUDE_CODE=true
ARG INSTALL_CODEX=true
ARG INSTALL_AGY_CMD=""

# PYTHONNOUSERSITE: no python in the box (server, test commands) imports the devbox user site
# (~/.local/lib/python3.*/site-packages): agents can write there, so a planted .pth would run.
# GIT_CONFIG_GLOBAL: every git in the box reads a root-owned, read-only global config instead of
# ~/.gitconfig, which agents could fill with core.hooksPath / core.fsmonitor commands.
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONNOUSERSITE=1 \
    GIT_CONFIG_GLOBAL=/usr/local/etc/harness-tree/gitconfig \
    PYTHONPATH=/app \
    HARNESS_TREE_HOST=0.0.0.0 \
    HARNESS_TREE_PORT=8320 \
    HARNESS_TREE_WORKSPACE=/workspace \
    HARNESS_TREE_STATE_DIR=/srv/harness-auth

# Core dev tools + Node.js 22 LTS + GitHub CLI (gh)
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        git \
        gnupg \
        openssh-client \
        ripgrep \
    && mkdir -p /etc/apt/keyrings \
    && curl -fsSL https://deb.nodesource.com/gpgkey/nodesource-repo.gpg.key \
        | gpg --dearmor -o /etc/apt/keyrings/nodesource.gpg \
    && echo "deb [signed-by=/etc/apt/keyrings/nodesource.gpg] https://deb.nodesource.com/node_22.x nodistro main" \
        > /etc/apt/sources.list.d/nodesource.list \
    && curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg \
        | dd of=/etc/apt/keyrings/githubcli-archive-keyring.gpg \
    && chmod go+r /etc/apt/keyrings/githubcli-archive-keyring.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" \
        > /etc/apt/sources.list.d/github-cli.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        gh \
        nodejs \
    && rm -rf /var/lib/apt/lists/*

# YAML for /etc/harness-tree/config.yaml; Pillow for the app's test gates (hermes_coverage, lockdown_guard)
RUN pip install --no-cache-dir "PyYAML>=6.0" "Pillow>=10"

# Optional native CLI installs (toggle via --build-arg at build time)
RUN if [ "${INSTALL_CLAUDE_CODE}" = "true" ]; then \
        npm install -g @anthropic-ai/claude-code; \
    fi \
    && if [ "${INSTALL_CODEX}" = "true" ]; then \
        npm install -g @openai/codex; \
    fi \
    && if [ -n "${INSTALL_AGY_CMD}" ]; then \
        sh -c "${INSTALL_AGY_CMD}"; \
    fi \
    && npm cache clean --force

# The global git config GIT_CONFIG_GLOBAL names: root-owned and read-only (not under
# /etc/harness-tree, which devbox owns). Commit identities come from the repo config or the
# harness's git_author_* settings, never from here.
RUN mkdir -p /usr/local/etc/harness-tree \
    && printf '%s\n' '# Global git config for javy-dev-box (root-owned, read-only: see docker/Dockerfile).' \
        > /usr/local/etc/harness-tree/gitconfig \
    && chown -R root:root /usr/local/etc/harness-tree \
    && chmod 0755 /usr/local/etc/harness-tree \
    && chmod 0444 /usr/local/etc/harness-tree/gitconfig

# Unprivileged runtime user (uid/gid 1000) and isolated runtime directories
RUN groupadd --gid 1000 devbox \
    && useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash devbox \
    && mkdir -p /app /workspace /srv/harness-auth /etc/harness-tree \
    && chown -R devbox:devbox /workspace /srv/harness-auth /etc/harness-tree

# Harness code stays root-owned and read-only to devbox: the agent CLIs run as the same uid
# and must not be able to change the server that supervises them.
WORKDIR /app
COPY harness_tree/ /app/harness_tree/
RUN chmod -R a+rX,go-w /app

EXPOSE 8320

USER devbox

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python3", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8320/health', timeout=3)"]

ENTRYPOINT ["python3", "-m", "harness_tree", "serve"]
