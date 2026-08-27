#!/usr/bin/env bash
# Download Math Reader and start its local production stack.
#
# Environment overrides:
#   MATH_READER_INSTALL_DIR    Installation directory
#   MATH_READER_REF            Git branch to download (default: main)
#   MATH_READER_ARCHIVE_URL    Full archive URL; overrides MATH_READER_REF.
#                              Used by CI to pin an exact commit SHA.
#   MATH_READER_SKIP_START     Set to 1 to download without starting the stack

set -euo pipefail

readonly PROJECT="stephan271c/math_reader"
readonly DEFAULT_REF="main"
readonly INSTALL_REF="${MATH_READER_REF:-$DEFAULT_REF}"
readonly INSTALL_DIR="${MATH_READER_INSTALL_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/math-reader}"
readonly ARCHIVE_URL="${MATH_READER_ARCHIVE_URL:-https://github.com/${PROJECT}/archive/refs/heads/${INSTALL_REF}.tar.gz}"
readonly PREFIX="[math-reader]"
INSTALL_TEMP_DIR=""

log() {
  printf '%s %s\n' "$PREFIX" "$*"
}

fail() {
  printf '%s Error: %s\n' "$PREFIX" "$*" >&2
  exit 1
}

require_command() {
  command -v "$1" >/dev/null 2>&1 || fail "$1 is required but was not found."
}

cleanup_download() {
  [[ -z "$INSTALL_TEMP_DIR" ]] || rm -rf -- "$INSTALL_TEMP_DIR"
}

check_platform() {
  case "$(uname -s)" in
    Darwin|Linux*) ;;
    *) fail "Use Linux, macOS, or the Windows installer from PowerShell." ;;
  esac
}

check_docker() {
  require_command docker
  docker compose version >/dev/null 2>&1 \
    || fail "Docker Compose is unavailable. Install or update Docker Desktop."
  docker info >/dev/null 2>&1 \
    || fail "Docker is not running. Start Docker Desktop and try again."
}

download_source() {
  local parent

  if [[ -f "$INSTALL_DIR/scripts/prod.sh" ]]; then
    log "Using the existing installation at $INSTALL_DIR."
    return
  fi

  if [[ -e "$INSTALL_DIR" && -n "$(ls -A "$INSTALL_DIR" 2>/dev/null)" ]]; then
    fail "$INSTALL_DIR exists and is not a Math Reader installation."
  fi

  require_command curl
  require_command tar

  parent="$(dirname -- "$INSTALL_DIR")"
  mkdir -p -- "$parent"
  INSTALL_TEMP_DIR="$(mktemp -d "${parent}/.math-reader-install.XXXXXX")"
  trap cleanup_download EXIT

  if [[ -n "${MATH_READER_ARCHIVE_URL:-}" ]]; then
    log "Downloading Math Reader from pinned archive URL."
  else
    log "Downloading Math Reader ($INSTALL_REF)."
  fi
  curl --fail --silent --show-error --location "$ARCHIVE_URL" \
    | tar -xz --strip-components=1 -C "$INSTALL_TEMP_DIR"

  [[ -x "$INSTALL_TEMP_DIR/scripts/prod.sh" ]] \
    || fail "The downloaded archive does not contain the production launcher."

  if [[ -d "$INSTALL_DIR" ]]; then
    rmdir -- "$INSTALL_DIR"
  fi
  mv -- "$INSTALL_TEMP_DIR" "$INSTALL_DIR"
  INSTALL_TEMP_DIR=""
  trap - EXIT
  log "Installed at $INSTALL_DIR."
}

start_math_reader() {
  if [[ "${MATH_READER_SKIP_START:-0}" == "1" ]]; then
    log "Startup skipped. Run $INSTALL_DIR/scripts/prod.sh up when ready."
    return
  fi

  log "Building and starting Math Reader. The first run can take several minutes."
  "$INSTALL_DIR/scripts/prod.sh" up
  log "Services may still be initializing; GLM-OCR can continue warming in the background."
  log "Open http://localhost:3000"
  log "Stop with: $INSTALL_DIR/scripts/prod.sh down"
}

check_platform
check_docker
download_source
start_math_reader
