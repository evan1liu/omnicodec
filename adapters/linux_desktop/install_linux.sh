#!/usr/bin/env bash
# install_linux.sh — Install OmniCodec V4 (.omni) freedesktop MIME type, GNOME/KDE/XFCE
# thumbnailer, desktop launcher, and native Rust `omni_decode` CLI on Linux desktops.
#
# Usage:
#   ./install_linux.sh [--user | --system] [--uninstall]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUST_DIR="${REPO_ROOT}/runtime/rust_decoder"

MODE="user"
UNINSTALL=0

for arg in "$@"; do
  case "${arg}" in
    --user)      MODE="user" ;;
    --system)    MODE="system" ;;
    --uninstall) UNINSTALL=1 ;;
    -h|--help)
      echo "Usage: $0 [--user | --system] [--uninstall]"
      exit 0
      ;;
    *)
      echo "Unknown option: ${arg}" >&2
      exit 2
      ;;
  esac
done

if [[ "${MODE}" == "system" ]]; then
  BIN_DIR="/usr/local/bin"
  DATA_DIR="/usr/local/share"
else
  BIN_DIR="${HOME}/.local/bin"
  DATA_DIR="${XDG_DATA_HOME:-${HOME}/.local/share}"
fi

MIME_DIR="${DATA_DIR}/mime"
MIME_PKG_DIR="${MIME_DIR}/packages"
THUMB_DIR="${DATA_DIR}/thumbnailers"
APP_DIR="${DATA_DIR}/applications"

if [[ "${UNINSTALL}" -eq 1 ]]; then
  echo "==> Uninstalling OmniCodec V4 Linux desktop integration (${MODE})"
  rm -f "${BIN_DIR}/omni_decode" "${BIN_DIR}/omni-thumbnailer"
  rm -f "${MIME_PKG_DIR}/omnicodec-mime.xml"
  rm -f "${THUMB_DIR}/omni.thumbnailer"
  rm -f "${APP_DIR}/omni-viewer.desktop"
  command -v update-mime-database >/dev/null 2>&1 && update-mime-database "${MIME_DIR}" || true
  command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "${APP_DIR}" || true
  echo "SUCCESS: OmniCodec V4 Linux desktop adapter uninstalled."
  exit 0
fi

echo "==> [1/4] Building or locating native Rust V4 omni_decode CLI"
OMNI_DECODE_BIN="${RUST_DIR}/target/release/omni_decode"
if [[ ! -x "${OMNI_DECODE_BIN}" ]]; then
  if command -v cargo >/dev/null 2>&1; then
    (cd "${RUST_DIR}" && cargo build --release)
  else
    echo "cargo not found and ${OMNI_DECODE_BIN} missing; build runtime/rust_decoder first." >&2
    exit 1
  fi
fi

echo "==> [2/4] Installing binaries to ${BIN_DIR}"
mkdir -p "${BIN_DIR}" "${MIME_PKG_DIR}" "${THUMB_DIR}" "${APP_DIR}"
install -m 0755 "${OMNI_DECODE_BIN}" "${BIN_DIR}/omni_decode"
install -m 0755 "${SCRIPT_DIR}/omni-thumbnailer" "${BIN_DIR}/omni-thumbnailer"

echo "==> [3/4] Installing freedesktop MIME XML, thumbnailer, and .desktop launcher"
install -m 0644 "${SCRIPT_DIR}/omnicodec-mime.xml" "${MIME_PKG_DIR}/omnicodec-mime.xml"
install -m 0644 "${SCRIPT_DIR}/omni.thumbnailer" "${THUMB_DIR}/omni.thumbnailer"
install -m 0644 "${SCRIPT_DIR}/omni-viewer.desktop" "${APP_DIR}/omni-viewer.desktop"

echo "==> [4/4] Updating freedesktop MIME & desktop databases"
if command -v update-mime-database >/dev/null 2>&1; then
  update-mime-database "${MIME_DIR}"
fi
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "${APP_DIR}"
fi
if command -v xdg-mime >/dev/null 2>&1; then
  xdg-mime default omni-viewer.desktop application/vnd.omnicodec.omni || true
fi

echo "SUCCESS: OmniCodec V4 (.omni) Linux desktop adapter installed (${MODE})."
echo "Verify with: xdg-mime query filetype sample.omni && omni_decode inspect sample.omni"
