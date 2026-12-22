#!/usr/bin/env bash
# Build and install the native macOS QuickLook Preview & Thumbnail Extension for 2026 `.omni` files.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUST_DIR="${REPO_ROOT}/runtime/rust_decoder"
NATIVE_PLAYER="${REPO_ROOT}/adapters/native_player/omni-play"
EXPORTED_DIR="${REPO_ROOT}/models/exported_decoders"
APP_DIR="${HOME}/Applications/OmniQuickLookHost.app"
PREVIEW_APPEX="${APP_DIR}/Contents/PlugIns/OmniQuickLookPreview.appex"
THUMB_APPEX="${APP_DIR}/Contents/PlugIns/OmniQuickLookThumbnail.appex"
SIGN_IDENTITY="${OMNI_CODESIGN_IDENTITY:--}"

echo "==> [1/5] Building native Rust omni_decode (release)"
(cd "${RUST_DIR}" && cargo build --release)
OMNI_DECODE_BIN="${RUST_DIR}/target/release/omni_decode"
OMNI_DYLIB="${RUST_DIR}/target/release/libomni_runtime.dylib"
[[ -x "${OMNI_DECODE_BIN}" ]] || { echo "Missing ${OMNI_DECODE_BIN}" >&2; exit 1; }

echo "==> [2/5] Validating Info.plist & ThumbnailInfo.plist"
plutil -lint "${SCRIPT_DIR}/Info.plist"
plutil -lint "${SCRIPT_DIR}/ThumbnailInfo.plist"

echo "==> [3/5] Preparing host app & QuickLook .appex bundle hierarchy"
mkdir -p "${APP_DIR}/Contents/MacOS" "${PREVIEW_APPEX}/Contents/MacOS" "${PREVIEW_APPEX}/Contents/Resources" \
         "${THUMB_APPEX}/Contents/MacOS" "${THUMB_APPEX}/Contents/Resources"

cat > "${APP_DIR}/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleExecutable</key><string>OmniQuickLookHost</string>
  <key>CFBundleIdentifier</key><string>dev.omnicodec.quicklook.host</string>
  <key>CFBundleName</key><string>OmniQuickLookHost</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>0.5.4</string>
  <key>LSUIElement</key><true/>
</dict></plist>
PLIST

SDK_PATH="$(xcrun --sdk macosx --show-sdk-path)"
TARGET="$(uname -m)-apple-macosx14.0"

compile_appex() {
  local mod_name="$1" src_plist="$2" appex_dir="$3"
  sed "s/\$(EXECUTABLE_NAME)/${mod_name}/g; s/\$(PRODUCT_MODULE_NAME)/${mod_name}/g" "${src_plist}" > "${appex_dir}/Contents/Info.plist"
  cp "${OMNI_DECODE_BIN}" "${appex_dir}/Contents/Resources/omni_decode"
  chmod +x "${appex_dir}/Contents/Resources/omni_decode"
  [[ -x "${NATIVE_PLAYER}" ]] && cp "${NATIVE_PLAYER}" "${appex_dir}/Contents/Resources/omni-play"
  [[ -f "${OMNI_DYLIB}" ]] && cp "${OMNI_DYLIB}" "${appex_dir}/Contents/Resources/libomni_runtime.dylib"
  if [[ -d "${EXPORTED_DIR}" ]]; then
    for pkg in "${EXPORTED_DIR}"/*/*.mlpackage; do
      [[ -d "${pkg}" ]] && xcrun coremlcompiler compile "${pkg}" "${appex_dir}/Contents/Resources/" || true
    done
  fi
  swiftc -O -target "${TARGET}" -sdk "${SDK_PATH}" -module-name "${mod_name}" -application-extension \
    -framework AppKit -framework CoreGraphics -framework CoreML -framework ImageIO -framework QuickLookUI \
    -framework QuickLookThumbnailing -framework UniformTypeIdentifiers \
    -Xlinker -e -Xlinker _NSExtensionMain \
    "${SCRIPT_DIR}/OmniQuickLookExtension.swift" -o "${appex_dir}/Contents/MacOS/${mod_name}"
}

echo "==> [4/5] Compiling Swift QuickLook extensions with swiftc"
compile_appex "OmniQuickLookPreview" "${SCRIPT_DIR}/Info.plist" "${PREVIEW_APPEX}"
compile_appex "OmniQuickLookThumbnail" "${SCRIPT_DIR}/ThumbnailInfo.plist" "${THUMB_APPEX}"

printf '#!/bin/sh\nexit 0\n' > "${APP_DIR}/Contents/MacOS/OmniQuickLookHost"
chmod +x "${APP_DIR}/Contents/MacOS/OmniQuickLookHost"

echo "==> [5/5] Code-signing and registering QuickLook extensions"
codesign --force --deep --sign "${SIGN_IDENTITY}" "${APP_DIR}"
LSREGISTER="/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"
[[ -x "${LSREGISTER}" ]] && "${LSREGISTER}" -f "${APP_DIR}"
pluginkit -a "${PREVIEW_APPEX}" || true
pluginkit -a "${THUMB_APPEX}" || true
qlmanage -r || true
qlmanage -r cache || true
echo "SUCCESS: OmniCodec 2026 QuickLook installed at ${APP_DIR} (test: qlmanage -p sample.omni)"
