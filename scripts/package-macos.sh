#!/bin/sh
# Build dist/PoodPim-<version>-mac.zip to give to other people: PoodPim.app preset to the
# local backend (it offers to download the model on first launch) and a Thai install guide.
# Also dist/PoodPim-mac.pkg, the click-to-install wizard with the same PoodPim.app (below).
# Neither a server URL nor an API key is in the zip (it may be published): to use a team's
# serverless backend, give them to each person separately (menu → Server URL & API key…).
set -eu
cd "$(dirname "$0")/.."

VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
STAGE=dist/share/PoodPim
ZIP=dist/PoodPim-$VERSION-mac.zip
PKG=dist/PoodPim-mac.pkg
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

# The preset: local backend, no server URL or key.
cat > "$TMP/preset.json" <<'JSON'
{
  "backend": "local",
  "server_url": "",
  "api_key": "",
  "mixed_english": true,
  "restore_clipboard": true,
  "start_at_login": true
}
JSON

rm -rf dist/share "$ZIP" "$PKG"
APP="$STAGE/PoodPim.app" POODPIM_PRESET="$TMP/preset.json" ./scripts/bundle-macos.sh
cp scripts/share/install-th.txt "$STAGE/README-TH.txt"
cp THIRD-PARTY-NOTICES.txt "$STAGE/"
ditto -c -k --keepParent "$STAGE" "$ZIP"

# The installer package: Introduction, Licence, Install, Summary in Thai or English
# (scripts/installer/macos/). It puts the same PoodPim.app, signature untouched, in
# /Applications; its scripts quit a running copy, give the app to the person installing and
# open it. Not signed (that needs a paid Apple certificate), so macOS asks once to Open Anyway.
# No version in its name: README links …/releases/latest/download/PoodPim-mac.pkg.
INST=scripts/installer/macos
mkdir -p "$TMP/root" "$TMP/pkgs"
ditto "$STAGE/PoodPim.app" "$TMP/root/PoodPim.app"
pkgbuild --analyze --root "$TMP/root" "$TMP/component.plist" >/dev/null
# Only /Applications: a relocatable bundle would "upgrade" any other copy with the same id (a
# dev build in dist/, ~/Applications). And always the version in the package, like install.sh.
plutil -replace 0.BundleIsRelocatable -bool NO "$TMP/component.plist"
plutil -replace 0.BundleIsVersionChecked -bool NO "$TMP/component.plist"
pkgbuild --quiet --root "$TMP/root" --component-plist "$TMP/component.plist" \
  --identifier local.poodpim.pkg --version "$VERSION" --install-location /Applications \
  --scripts "$INST/scripts" "$TMP/pkgs/PoodPim.pkg"
sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g' LICENSE > "$TMP/license.txt"
for LANG_DIR in "$INST"/*.lproj; do
  OUT=$TMP/resources/$(basename "$LANG_DIR")
  mkdir -p "$OUT"
  sed "s/@VERSION@/$VERSION/g" "$LANG_DIR/welcome.html" > "$OUT/welcome.html"
  sed -e "/@LICENSE@/r $TMP/license.txt" -e '/@LICENSE@/d' "$LANG_DIR/license.html" > "$OUT/license.html"
  cp "$LANG_DIR/conclusion.html" "$OUT/"
done
sed "s/@VERSION@/$VERSION/g" "$INST/distribution.xml" > "$TMP/distribution.xml"
productbuild --quiet --distribution "$TMP/distribution.xml" --resources "$TMP/resources" \
  --package-path "$TMP/pkgs" "$PKG"

rm -rf dist/share
# install.sh checks the download against this (upload it next to the zip).
(cd dist && shasum -a 256 "$(basename "$ZIP")" > "$(basename "$ZIP").sha256")
(cd dist && shasum -a 256 "$(basename "$PKG")" > "$(basename "$PKG").sha256")
echo "Built $ZIP ($(du -h "$ZIP" | cut -f1)) and $ZIP.sha256"
echo "Built $PKG ($(du -h "$PKG" | cut -f1)) and $PKG.sha256"
