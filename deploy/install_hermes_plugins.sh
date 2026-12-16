#!/usr/bin/env bash
# Install the Javy Dev Hermes plugins from this repo.
#
#   install_hermes_plugins.sh vps [options]
#       On the VPS, as root (or as javydev). Installs into the javydev Hermes home
#       (/home/javydev/.hermes):
#         plugins/javy-task-router/                 general plugin (pre_llm_call: `new` -> new chat)
#         plugins/model-providers/harness-tree/      model-provider plugin (repo root __init__.py)
#         desktop-plugins/javy-route/plugin.js       "new chat / here" buttons for the Webapp
#                                                    (phone and browser; polled, no restart)
#       then enables javy-task-router in that profile with `hermes plugins enable` (the CLI writes
#       config.yaml through Hermes's own admission path; the file is never edited here).
#
#   install_hermes_plugins.sh laptop [options]
#       On the machine that runs Hermes Desktop, as that user. Installs the Desktop plugin into
#       ${HERMES_HOME:-~/.hermes}/desktop-plugins/javy-route/plugin.js (Desktop hot-reloads it).
#
# Options:
#   --hermes-home DIR   target Hermes home (vps default /home/javydev/.hermes; laptop default
#                       ${HERMES_HOME:-$HOME/.hermes})
#   --user NAME         owner of the VPS plugin files (default javydev)
#   --no-provider       VPS: skip the harness-tree provider plugin
#   --no-enable         VPS: copy files only, do not run `hermes plugins enable`
#   --dry-run           print what would change, change nothing
#
# Idempotent: unchanged files are left alone, changed ones are backed up first
# (<hermes-home>/backups/javy-plugins/<timestamp>/), and enabling an enabled plugin is a no-op.
# It never restarts anything: it prints the restart step instead.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROUTER_SRC="$REPO_ROOT/hermes_plugins/javy-task-router"
DESKTOP_SRC="$REPO_ROOT/hermes_plugins/javy-route"
ROUTER_NAME="javy-task-router"
DESKTOP_NAME="javy-route"
PROVIDER_NAME="harness-tree"

MODE="${1:-}"
if [ $# -gt 0 ]; then shift; fi
ORIG_ARGS=("$@")
TARGET_HOME=""
TARGET_USER="javydev"
WITH_PROVIDER=1
DO_ENABLE=1
DRY_RUN=0
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
CHANGED=0

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }
log() { printf '%s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --hermes-home) [ $# -ge 2 ] || die "--hermes-home needs a path"; TARGET_HOME="$2"; shift 2 ;;
    --user) [ $# -ge 2 ] || die "--user needs a name"; TARGET_USER="$2"; shift 2 ;;
    --no-provider) WITH_PROVIDER=0; shift ;;
    --no-enable) DO_ENABLE=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option: $1 (see --help)" ;;
  esac
done

is_root() { [ "$(id -u)" -eq 0 ]; }

# As root on the VPS, every write into the profile owner's Hermes home happens as that owner:
# a root copy into a directory the owner controls could be redirected by a planted symlink.
# The sources are staged in a private, world-readable temp dir and this script re-runs from
# there under runuser.
if [ "$MODE" = "vps" ] && [ -z "${JAVY_PLUGINS_AS_TARGET:-}" ] && is_root && [ "$TARGET_USER" != "root" ]; then
  id "$TARGET_USER" >/dev/null 2>&1 || die "user not found: $TARGET_USER"
  [ -n "$TARGET_HOME" ] || TARGET_HOME="/home/$TARGET_USER/.hermes"
  STAGE_DIR="$(mktemp -d)"
  trap 'rm -rf "$STAGE_DIR"' EXIT
  mkdir -p "$STAGE_DIR/deploy" "$STAGE_DIR/hermes_plugins"
  cp "$REPO_ROOT/__init__.py" "$REPO_ROOT/plugin.yaml" "$STAGE_DIR/"
  cp "${BASH_SOURCE[0]}" "$STAGE_DIR/deploy/install_hermes_plugins.sh"
  cp -R "$ROUTER_SRC" "$DESKTOP_SRC" "$STAGE_DIR/hermes_plugins/"
  chmod -R a+rX,go-w "$STAGE_DIR"
  log "running as $TARGET_USER (files are written by the profile owner, never by root)"
  rc=0
  runuser -u "$TARGET_USER" -- env JAVY_PLUGINS_AS_TARGET=1 HOME="$(dirname "$TARGET_HOME")" \
    HERMES_HOME="$TARGET_HOME" bash "$STAGE_DIR/deploy/install_hermes_plugins.sh" vps \
    "${ORIG_ARGS[@]}" || rc=$?
  exit "$rc"
fi

# install_file SRC DST MODE: copy when different, back up the old copy first.
install_file() {
  local src="$1" dst="$2" mode="$3" backup_dir rel
  [ -f "$src" ] || die "missing source file: $src"
  if [ -f "$dst" ] && cmp -s "$src" "$dst"; then
    log "  unchanged  $dst"
    return 0
  fi
  CHANGED=1
  if [ "$DRY_RUN" -eq 1 ]; then
    log "  would copy $src -> $dst"
    return 0
  fi
  if [ -f "$dst" ]; then
    rel="${dst#"$TARGET_HOME"/}"
    backup_dir="$TARGET_HOME/backups/javy-plugins/$STAMP/$(dirname "$rel")"
    mkdir -p "$backup_dir"
    cp -p "$dst" "$backup_dir/"
    log "  backup     $backup_dir/$(basename "$dst")"
  fi
  mkdir -p "$(dirname "$dst")"
  install -m "$mode" "$src" "$dst.tmp.$$"
  mv -f "$dst.tmp.$$" "$dst"
  log "  installed  $dst"
}

# Hand the tree to the profile owner when run as root (no-op otherwise).
own_tree() {
  local path="$1"
  if [ "$DRY_RUN" -eq 0 ] && is_root && id "$TARGET_USER" >/dev/null 2>&1 && [ -e "$path" ]; then
    chown -R "$TARGET_USER:$TARGET_USER" "$path"
  fi
}

check_python() {
  local py
  py="$(command -v python3 || true)"
  [ -n "$py" ] || { log "  (python3 not found: syntax check skipped)"; return 0; }
  for f in "$@"; do
    "$py" - "$f" <<'PY' || die "syntax error in $f"
import ast, sys
with open(sys.argv[1], encoding="utf-8") as fh:
    ast.parse(fh.read(), sys.argv[1])
PY
  done
}

# The profile owner's own hermes launcher (root's PATH may hold another install).
hermes_bin() {
  local home_dir candidate
  home_dir="$(dirname "$TARGET_HOME")"
  candidate="$home_dir/.local/bin/hermes"
  if [ -x "$candidate" ]; then
    printf '%s\n' "$candidate"
    return 0
  fi
  if ! is_root && [ "$(id -un)" = "$TARGET_USER" ]; then
    candidate="$(command -v hermes 2>/dev/null || true)"
    if [ -n "$candidate" ] && [ -x "$candidate" ]; then
      printf '%s\n' "$candidate"
      return 0
    fi
  fi
  return 1
}

# run_as_target CMD...: run as the profile owner with that owner's HERMES_HOME.
run_as_target() {
  local home_dir
  home_dir="$(dirname "$TARGET_HOME")"
  if is_root && [ "$(id -un)" != "$TARGET_USER" ]; then
    runuser -u "$TARGET_USER" -- env HOME="$home_dir" HERMES_HOME="$TARGET_HOME" "$@"
  else
    env HERMES_HOME="$TARGET_HOME" "$@"
  fi
}

install_vps() {
  [ -n "$TARGET_HOME" ] || TARGET_HOME="/home/$TARGET_USER/.hermes"
  [ -d "$TARGET_HOME" ] || die "Hermes home not found: $TARGET_HOME"
  if is_root || [ "$(id -un)" = "$TARGET_USER" ]; then :; else
    log "note: not root and not $TARGET_USER; files keep your ownership"
  fi
  log "VPS plugins -> $TARGET_HOME"
  check_python "$ROUTER_SRC/__init__.py" "$REPO_ROOT/__init__.py"

  local router_dst="$TARGET_HOME/plugins/$ROUTER_NAME"
  log "general plugin $ROUTER_NAME:"
  install_file "$ROUTER_SRC/plugin.yaml" "$router_dst/plugin.yaml" 0644
  install_file "$ROUTER_SRC/__init__.py" "$router_dst/__init__.py" 0644
  own_tree "$router_dst"

  if [ "$WITH_PROVIDER" -eq 1 ]; then
    local provider_dst="$TARGET_HOME/plugins/model-providers/$PROVIDER_NAME"
    log "model-provider plugin $PROVIDER_NAME:"
    install_file "$REPO_ROOT/plugin.yaml" "$provider_dst/plugin.yaml" 0644
    install_file "$REPO_ROOT/__init__.py" "$provider_dst/__init__.py" 0644
    own_tree "$provider_dst"
  fi
  # The Webapp (phone, browser) loads desktop plugins from the host's own desktop-plugins/.
  check_desktop_js
  local desktop_dst="$TARGET_HOME/desktop-plugins/$DESKTOP_NAME"
  log "Webapp desktop plugin $DESKTOP_NAME:"
  install_file "$DESKTOP_SRC/plugin.js" "$desktop_dst/plugin.js" 0644
  own_tree "$desktop_dst"
  if [ -d "$TARGET_HOME/backups/javy-plugins" ]; then own_tree "$TARGET_HOME/backups/javy-plugins"; fi
  # Parent dirs this run may have created as root (Hermes writes into backups/ itself).
  if [ "$DRY_RUN" -eq 0 ] && is_root && id "$TARGET_USER" >/dev/null 2>&1; then
    for dir in "$TARGET_HOME/plugins" "$TARGET_HOME/plugins/model-providers" "$TARGET_HOME/desktop-plugins" "$TARGET_HOME/backups"; do
      if [ -d "$dir" ] && [ "$(stat -c %u "$dir")" = "0" ]; then chown "$TARGET_USER:$TARGET_USER" "$dir"; fi
    done
  fi

  if [ "$DO_ENABLE" -eq 1 ]; then
    local hermes
    hermes="$(hermes_bin)" || die "hermes CLI not found for $TARGET_USER; enable by hand: hermes plugins enable $ROUTER_NAME"
    if [ "$DRY_RUN" -eq 1 ]; then
      log "would run: $hermes plugins enable $ROUTER_NAME (as $TARGET_USER)"
    else
      log "enabling $ROUTER_NAME in $TARGET_HOME/config.yaml (plugins.enabled):"
      run_as_target "$hermes" plugins enable "$ROUTER_NAME" </dev/null
    fi
  fi

  log ""
  if [ "$CHANGED" -eq 1 ] || [ "$DO_ENABLE" -eq 1 ]; then
    log "Next (not done here): restart the javydev gateway while no turn is running, so the"
    log "provider plugin and the hook load:  sudo -iu $TARGET_USER hermes gateway restart"
    log "Check:  sudo -iu $TARGET_USER hermes plugins list   (javy-task-router: enabled)"
  else
    log "Nothing changed."
  fi
}

check_desktop_js() {
  if command -v node >/dev/null 2>&1; then
    local tmp
    tmp="$(mktemp -d)"
    cp "$DESKTOP_SRC/plugin.js" "$tmp/plugin.mjs"
    node --check "$tmp/plugin.mjs" || { rm -rf "$tmp"; die "syntax error in $DESKTOP_SRC/plugin.js"; }
    rm -rf "$tmp"
  fi
}

install_laptop() {
  [ -n "$TARGET_HOME" ] || TARGET_HOME="${HERMES_HOME:-$HOME/.hermes}"
  log "Desktop plugin -> $TARGET_HOME/desktop-plugins/$DESKTOP_NAME"
  check_desktop_js
  [ "$DRY_RUN" -eq 1 ] || mkdir -p "$TARGET_HOME/desktop-plugins"
  install_file "$DESKTOP_SRC/plugin.js" "$TARGET_HOME/desktop-plugins/$DESKTOP_NAME/plugin.js" 0644
  log ""
  if [ "$CHANGED" -eq 1 ]; then
    log "Desktop loads it within seconds (else ⌘K / Ctrl+K -> Reload desktop plugins)."
    log "It is on by default; Capabilities -> Plugins -> Javy route switches it."
  else
    log "Nothing changed."
  fi
}

case "$MODE" in
  vps) install_vps ;;
  laptop) install_laptop ;;
  -h|--help|"") usage; [ -n "$MODE" ] || exit 2 ;;
  *) die "unknown mode: $MODE (vps | laptop)" ;;
esac
