#!/usr/bin/env bash
# Sign, notarize, staple, and Gatekeeper-verify OmniPlayer.app and OmniPlayer.dmg on macOS.
# Auth precedence (secrets never logged):
#   1) --notary-profile / APPLE_NOTARY_PROFILE
#   2) APPLE_API_KEY_PATH + APPLE_API_KEY + APPLE_API_ISSUER
#   3) APPLE_ID + (APPLE_APP_PASSWORD or APPLE_PASSWORD) + APPLE_TEAM_ID
#   4) Local auto-detected notarytool keychain profile "hive"
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
APP_PATH="$APP_ROOT/src-tauri/target/release/bundle/macos/OmniPlayer.app"
DMG_PATH="$APP_ROOT/src-tauri/target/release/bundle/dmg/OmniPlayer-macOS-arm64.dmg"
PREFERRED_IDENTITY="Developer ID Application: Evan Liu (9684Z8GZ26)"
TAR_PATH="" SIGN_DMG_ONLY="" KEYCHAIN="" ENTITLEMENTS="" VOLNAME="OmniPlayer"
IDENTITY="${APPLE_SIGNING_IDENTITY:-}" NOTARY_PROFILE="${APPLE_NOTARY_PROFILE:-}"
SKIP_DMG=0 SKIP_NOTARIZE=0 REQUIRE_NOTARIZE=0 SKIP_QUARANTINE_TEST=0
ALLOW_ADHOC="${OMNI_ALLOW_ADHOC:-0}" NOTARY_MODE="none" TMP_DIR=""
APPLE_PASS_RESOLVED="${APPLE_APP_PASSWORD:-${APPLE_PASSWORD:-}}"

cleanup() { [ -n "$TMP_DIR" ] && [ -d "$TMP_DIR" ] && rm -rf "$TMP_DIR" || true; }
trap cleanup EXIT INT TERM
log() { printf '[omni-macos-sign] %s\n' "$*"; }
warn() { printf '[omni-macos-sign] WARNING: %s\n' "$*" >&2; }
die() { printf '[omni-macos-sign] ERROR: %s\n' "$*" >&2; exit 1; }

usage() {
  cat <<'EOF'
Usage: sign-and-notarize-macos.sh [options]
  --app <path>             .app bundle path (default: src-tauri/target/release/bundle/macos/OmniPlayer.app)
  --dmg <path>             Output .dmg path (default: src-tauri/target/release/bundle/dmg/OmniPlayer-macOS-arm64.dmg)
  --sign-dmg-only <path>   Sign/verify/notarize/staple an existing .dmg only
  --tar <path>             Optional .app.tar.gz packaged from signed/stapled .app
  --identity <id|->        Signing identity (default: $APPLE_SIGNING_IDENTITY or auto-detected Developer ID)
  --keychain <path>        Optional keychain path for codesign/security
  --entitlements <path>    Optional entitlements plist for codesign
  --notary-profile <name>  notarytool profile (default: $APPLE_NOTARY_PROFILE or auto-detect "hive")
  --volname <name>         DMG volume name (default: OmniPlayer)
  --skip-dmg | --skip-notarize | --require-notarize | --allow-adhoc | --skip-quarantine-test
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --app) APP_PATH="${2:?--app requires a path}"; shift 2 ;;
    --dmg) DMG_PATH="${2:?--dmg requires a path}"; shift 2 ;;
    --sign-dmg-only) SIGN_DMG_ONLY="${2:?--sign-dmg-only requires a path}"; shift 2 ;;
    --tar) TAR_PATH="${2:?--tar requires a path}"; shift 2 ;;
    --identity) IDENTITY="${2:?--identity requires a value}"; shift 2 ;;
    --keychain) KEYCHAIN="${2:?--keychain requires a path}"; shift 2 ;;
    --entitlements) ENTITLEMENTS="${2:?--entitlements requires a path}"; shift 2 ;;
    --notary-profile) NOTARY_PROFILE="${2:?--notary-profile requires a name}"; shift 2 ;;
    --volname) VOLNAME="${2:?--volname requires a name}"; shift 2 ;;
    --skip-dmg) SKIP_DMG=1; shift ;;
    --skip-notarize) SKIP_NOTARIZE=1; shift ;;
    --require-notarize) REQUIRE_NOTARIZE=1; shift ;;
    --allow-adhoc) ALLOW_ADHOC=1; shift ;;
    --skip-quarantine-test) SKIP_QUARANTINE_TEST=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "Unknown option: $1 (use --help)" ;;
  esac
done

[ "$(uname -s)" = "Darwin" ] || die "macOS (Darwin) required."
for t in codesign xcrun hdiutil ditto spctl security; do command -v "$t" >/dev/null 2>&1 || die "Missing tool: $t"; done
[ -z "$ENTITLEMENTS" ] || [ -f "$ENTITLEMENTS" ] || die "Entitlements file not found: $ENTITLEMENTS"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/omni-macos-sign.XXXXXX")"

resolve_identity() {
  if [ -n "$IDENTITY" ]; then log "Signing identity: $IDENTITY"; return 0; fi
  local sec_args=(-v -p codesigning) ids=""
  [ -n "$KEYCHAIN" ] && sec_args+=("$KEYCHAIN")
  ids="$(security find-identity "${sec_args[@]}" 2>/dev/null || true)"
  if printf '%s\n' "$ids" | grep -Fq "\"$PREFERRED_IDENTITY\""; then
    IDENTITY="$PREFERRED_IDENTITY"
  else
    IDENTITY="$(printf '%s\n' "$ids" | sed -n 's/.*"\(Developer ID Application: [^"]*\)".*/\1/p' | head -n 1)"
  fi
  if [ -n "$IDENTITY" ]; then log "Auto-selected Developer ID identity: $IDENTITY"
  elif [ "$ALLOW_ADHOC" = "1" ]; then IDENTITY="-"; warn "No Developer ID cert; using ad-hoc (-)."
  else die "No Developer ID Application certificate found. Pass --identity or --allow-adhoc."; fi
}

detect_notary_auth() {
  if [ "$SKIP_NOTARIZE" = "1" ] || [ "$IDENTITY" = "-" ]; then NOTARY_MODE="skip"; return 0; fi
  if [ -n "$NOTARY_PROFILE" ]; then
    NOTARY_MODE="profile"; log "Notary auth: keychain profile '$NOTARY_PROFILE'."
  elif [ -n "${APPLE_API_KEY_PATH:-}" ] && [ -n "${APPLE_API_KEY:-}" ] && [ -n "${APPLE_API_ISSUER:-}" ]; then
    [ -f "$APPLE_API_KEY_PATH" ] || die "APPLE_API_KEY_PATH not found: $APPLE_API_KEY_PATH"
    NOTARY_MODE="api_key"; log "Notary auth: App Store Connect API key (${APPLE_API_KEY})."
  elif [ -n "${APPLE_ID:-}" ] && [ -n "$APPLE_PASS_RESOLVED" ] && [ -n "${APPLE_TEAM_ID:-}" ]; then
    NOTARY_MODE="apple_id"; log "Notary auth: Apple ID + App Password (Team ${APPLE_TEAM_ID})."
  elif [ -z "${CI:-}" ] && xcrun notarytool history --keychain-profile "hive" >/dev/null 2>&1; then
    NOTARY_PROFILE="hive"; NOTARY_MODE="profile"; log "Auto-detected working local notarytool profile: 'hive'."
  else
    NOTARY_MODE="none"
    [ "$REQUIRE_NOTARIZE" = "1" ] && die "Notarization required, but no credentials configured."
    warn "No notarization credentials found; signing only (not notarized)."
  fi
}

has_notary() { [ "$NOTARY_MODE" = "profile" ] || [ "$NOTARY_MODE" = "api_key" ] || [ "$NOTARY_MODE" = "apple_id" ]; }

run_codesign() {
  local target="$1"; shift; local args=(--force)
  if [ "$IDENTITY" = "-" ]; then args+=(--sign -)
  else
    args+=(--options runtime --timestamp --sign "$IDENTITY")
    [ -n "$KEYCHAIN" ] && args+=(--keychain "$KEYCHAIN")
  fi
  [ -n "$ENTITLEMENTS" ] && args+=(--entitlements "$ENTITLEMENTS")
  [ "$#" -gt 0 ] && args+=("$@")
  codesign "${args[@]}" "$target"
}

is_macho() { file -b "$1" 2>/dev/null | grep -q "Mach-O"; }

sign_and_verify_app() {
  local app="$1" main_exec main_exec_path item info
  [ -d "$app" ] && [ -f "$app/Contents/Info.plist" ] || die "Invalid .app bundle: $app"
  xattr -cr "$app" 2>/dev/null || true
  find "$app" -name ".DS_Store" -delete 2>/dev/null || true
  main_exec="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleExecutable' "$app/Contents/Info.plist" 2>/dev/null || true)"
  main_exec_path="$app/Contents/MacOS/$main_exec"
  log "Signing all nested Mach-O binaries & bundles inside $app (inside-out)..."
  # 1. Sign EVERY nested Mach-O regular file anywhere under Contents/ (dylib/so/node/helpers/Resources) deepest-first.
  while IFS= read -r item; do
    [ -n "$item" ] || continue
    [ -n "$main_exec" ] && [ "$item" = "$main_exec_path" ] && continue
    if is_macho "$item"; then
      log "  Signing Mach-O: ${item#"$app/"}"
      run_codesign "$item"
    fi
  done < <(find "$app/Contents" -type f ! -path "*/_CodeSignature/*" 2>/dev/null | awk '{print length,$0}' | sort -rn | cut -d' ' -f2-)
  # 2. Sign nested bundles (.framework, .xpc, .appex, .app) deepest-first.
  while IFS= read -r item; do
    [ -n "$item" ] || continue
    log "  Signing nested bundle: ${item#"$app/"}"
    run_codesign "$item"
  done < <(find "$app/Contents" \( -name "*.framework" -o -name "*.xpc" -o -name "*.appex" -o -name "*.app" \) 2>/dev/null | awk '{print length,$0}' | sort -rn | cut -d' ' -f2-)
  # 3. Sign outer .app bundle (binds Info.plist + seals Contents/_CodeSignature/CodeResources).
  log "Signing outer bundle: $app"
  run_codesign "$app" --deep
  codesign --verify --deep --strict --verbose=2 "$app"
  info="$(codesign -dvvv "$app" 2>&1)"
  printf '%s\n' "$info"
  if printf '%s\n' "$info" | grep -Eq "Sealed Resources=none|Info\.plist=not bound"; then die "Unsealed signature on $app"; fi
  if [ "$IDENTITY" != "-" ]; then
    # 4. Audit EVERY Mach-O file inside the bundle so Apple Notary cannot reject any nested binary.
    while IFS= read -r item; do
      [ -n "$item" ] || continue
      if is_macho "$item"; then
        local minfo; minfo="$(codesign -dvvv "$item" 2>&1)" || die "Unsigned nested Mach-O: ${item#"$app/"}"
        printf '%s\n' "$minfo" | grep -q "Authority=Developer ID Application:" || die "Missing Developer ID Authority on ${item#"$app/"}"
        printf '%s\n' "$minfo" | grep -Eq 'flags=.*runtime' || die "Missing Hardened Runtime on ${item#"$app/"}"
        printf '%s\n' "$minfo" | grep -q "Timestamp=" || die "Missing secure timestamp on ${item#"$app/"}"
      fi
    done < <(find "$app/Contents" -type f ! -path "*/_CodeSignature/*" 2>/dev/null)
  fi
}

notary_submit() {
  local artifact="$1" label="$2" auth_args=() safe_label="${2//[^A-Za-z0-9._-]/_}" try=1 rc sid
  local logf="$TMP_DIR/notary-${safe_label}.log"
  case "$NOTARY_MODE" in
    profile) auth_args=(--keychain-profile "$NOTARY_PROFILE"); [ -n "${APPLE_NOTARY_KEYCHAIN:-}" ] && auth_args+=(--keychain "$APPLE_NOTARY_KEYCHAIN") ;;
    api_key) auth_args=(--key "$APPLE_API_KEY_PATH" --key-id "$APPLE_API_KEY" --issuer "$APPLE_API_ISSUER") ;;
    apple_id) auth_args=(--apple-id "$APPLE_ID" --password "$APPLE_PASS_RESOLVED" --team-id "$APPLE_TEAM_ID") ;;
    *) die "Unexpected NOTARY_MODE=$NOTARY_MODE" ;;
  esac
  while [ "$try" -le 3 ]; do
    log "Submitting $label to Apple Notary Service (attempt $try/3)..."
    rc=0; xcrun notarytool submit "$artifact" "${auth_args[@]}" --wait >"$logf" 2>&1 || rc=$?
    cat "$logf"
    if [ "$rc" -eq 0 ] && grep -q "status: Accepted" "$logf"; then return 0; fi
    sid="$(awk '/^[[:space:]]*id:/ { print $2; exit }' "$logf" || true)"
    if grep -Eq "status: (Invalid|Rejected)" "$logf"; then
      [ -n "$sid" ] && xcrun notarytool log "$sid" "${auth_args[@]}" >&2 || true
      die "Apple Notary rejected $label (id=${sid:-unknown})."
    fi
    [ "$try" -lt 3 ] && sleep 5; try=$((try + 1))
  done
  die "Notarization failed for $label after 3 attempts."
}

assert_spctl() {
  local target="$1"; shift; local out
  out="$(spctl --assess "$@" -vvv "$target" 2>&1)" || { printf '%s\n' "$out" >&2; die "spctl rejected $target"; }
  printf '%s\n' "$out"
  printf '%s\n' "$out" | grep -q "accepted" || die "spctl did not accept $target"
  printf '%s\n' "$out" | grep -q "source=Notarized Developer ID" || die "spctl missing Notarized Developer ID on $target"
}

notarize_and_verify_app() {
  local app="$1" zip="$TMP_DIR/app-notarize.zip"
  rm -f "$zip"; ditto -c -k --keepParent --sequesterRsrc "$app" "$zip"
  notary_submit "$zip" "$(basename "$app")"; rm -f "$zip"
  xcrun stapler staple "$app"; xcrun stapler validate "$app"
  assert_spctl "$app" --type execute
  if [ "$SKIP_QUARANTINE_TEST" != "1" ]; then
    local qdir="$TMP_DIR/qtest" qapp="$TMP_DIR/qtest/$(basename "$app")"
    rm -rf "$qdir"; mkdir -p "$qdir"; ditto "$app" "$qapp"
    xattr -w -r com.apple.quarantine "0081;$(printf %x "$(date +%s)");Safari;" "$qapp"
    assert_spctl "$qapp" --type execute; xcrun stapler validate "$qapp"; rm -rf "$qdir"
  fi
}

build_dmg() {
  local app="$1" dmg="$2" stage="$TMP_DIR/dmg-stage" try=1
  rm -rf "$stage"; mkdir -p "$stage" "$(dirname "$dmg")"
  ditto "$app" "$stage/$(basename "$app")"; ln -s /Applications "$stage/Applications"
  [ -f "$app/Contents/Resources/icon.icns" ] && cp "$app/Contents/Resources/icon.icns" "$stage/.VolumeIcon.icns"
  while [ "$try" -le 3 ]; do
    rm -f "$dmg"
    if hdiutil create -volname "$VOLNAME" -srcfolder "$stage" -ov -format UDZO -imagekey zlib-level=9 "$dmg"; then
      rm -rf "$stage"; return 0
    fi
    [ "$try" -lt 3 ] && sleep 3; try=$((try + 1))
  done
  die "hdiutil create failed for $dmg after 3 attempts."
}

sign_and_verify_dmg() {
  local dmg="$1"
  [ -f "$dmg" ] || die "DMG not found: $dmg"
  xattr -c "$dmg" 2>/dev/null || true
  if [ "$IDENTITY" = "-" ]; then log "Ad-hoc mode: DMG wraps ad-hoc signed .app ($dmg)."; return 0; fi
  local args=(--force --timestamp --sign "$IDENTITY")
  [ -n "$KEYCHAIN" ] && args+=(--keychain "$KEYCHAIN")
  codesign "${args[@]}" "$dmg"; codesign --verify --verbose=2 "$dmg"
  if has_notary; then
    notary_submit "$dmg" "$(basename "$dmg")"
    xcrun stapler staple "$dmg"; xcrun stapler validate "$dmg"
    assert_spctl "$dmg" --type open --context context:primary-signature
  fi
}

resolve_identity; detect_notary_auth
if [ -n "$SIGN_DMG_ONLY" ]; then
  sign_and_verify_dmg "$SIGN_DMG_ONLY"
  log "SUCCESS: DMG signed & verified: $SIGN_DMG_ONLY"
  exit 0
fi
sign_and_verify_app "$APP_PATH"
if has_notary; then notarize_and_verify_app "$APP_PATH"; fi
if [ -n "$TAR_PATH" ]; then
  mkdir -p "$(dirname "$TAR_PATH")"
  COPYFILE_DISABLE=1 tar -czf "$TAR_PATH" -C "$(dirname "$APP_PATH")" "$(basename "$APP_PATH")"
fi
if [ "$SKIP_DMG" != "1" ]; then build_dmg "$APP_PATH" "$DMG_PATH"; sign_and_verify_dmg "$DMG_PATH"; fi
log "SUCCESS: app=$APP_PATH dmg=$([ "$SKIP_DMG" = "1" ] && echo skipped || echo "$DMG_PATH") identity='$IDENTITY' notary=$NOTARY_MODE"
