#!/bin/sh
# Build dist/PoodPim-<version>-windows.zip from this Mac: cross-compiles PoodPim.exe with
# cargo-xwin (`cargo install --locked cargo-xwin`; it downloads the MSVC CRT and Windows SDK
# libraries into target/xwin-cache and accepts Microsoft's license for them; libopus is built
# with CMake, which also needs `brew install cmake ninja` and `rustup component add llvm-tools`),
# and ships it with
#   - DirectML.dll: the prebuilt ONNX Runtime for Windows always links DirectML, and the
#     copy in older Windows versions may be too old, so the redistributable goes next to the exe;
#   - preset.json: local backend, no server URL or API key (see package-macos.sh);
#   - README-TH.txt: Thai install guide;
#   - PoodPim.ico: Start menu shortcut and Settings > Apps icon;
#   - THIRD-PARTY-NOTICES.txt: licences of libopus and Symphonia (scripts/make-notices.sh).
# Also writes <zip>.sha256, which install.ps1 and the app's updater check the download against.
# And dist/PoodPim-windows-setup.exe (+ .sha256), the click-to-install wizard with the same files
# (scripts/installer/windows/poodpim.nsi, `brew install makensis`). It carries
# vc_redist.x64.exe, run only when the PC lacks the Visual C++ Runtime: downloaded into
# target/xwin-cache and pinned, like DirectML.dll.
# No PowerShell scripts: the app updates and uninstalls itself.
# The exe also needs the Visual C++ runtime (msvcp140.dll), present on most PCs; install.ps1 and
# the setup install it when missing, the zip's guide links it.
set -eu
cd "$(dirname "$0")/.."

VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
TARGET=x86_64-pc-windows-msvc
export XWIN_CACHE_DIR="${XWIN_CACHE_DIR:-$PWD/target/xwin-cache}"
export XWIN_ACCEPT_LICENSE=1
DML_VERSION=1.15.4
DML_SHA256=9c9e6d822561c6c41b90e6994b3e8857cf1d66dbfb1e0c4c799c7c89b4e92da1
DML_DIR="$XWIN_CACHE_DIR/directml-$DML_VERSION"
# Visual Studio 2015-2022 Redistributable (x64) 14.44.35211.0. When Microsoft replaces the file
# behind the link, a fresh download stops the build: check the new one, then update the pin.
VC_URL=https://aka.ms/vs/17/release/vc_redist.x64.exe
VC_SHA256=cc0ff0eb1dc3f5188ae6300faef32bf5beeba4bdd6e8e445a9184072096b713b
VC_REDIST="$XWIN_CACHE_DIR/vc_redist/vc_redist.x64.exe"
STAGE=dist/share-windows/PoodPim
ZIP=dist/PoodPim-$VERSION-windows.zip
SETUP=dist/PoodPim-windows-setup.exe

cargo xwin build --release --target "$TARGET"

if [ ! -f "$DML_DIR/bin/x64-win/DirectML.dll" ]; then
  mkdir -p "$DML_DIR"
  curl -fsSL -o "$DML_DIR/directml.nupkg" \
    "https://api.nuget.org/v3-flatcontainer/microsoft.ai.directml/$DML_VERSION/microsoft.ai.directml.$DML_VERSION.nupkg"
  (cd "$DML_DIR" && unzip -o -q directml.nupkg 'bin/x64-win/DirectML.dll' LICENSE.txt && rm directml.nupkg)
fi
echo "$DML_SHA256  $DML_DIR/bin/x64-win/DirectML.dll" | shasum -a 256 -c - >/dev/null

if [ ! -f "$VC_REDIST" ]; then
  mkdir -p "$(dirname "$VC_REDIST")"
  curl -fsSL -o "$VC_REDIST.part" "$VC_URL"
  mv "$VC_REDIST.part" "$VC_REDIST"
fi
echo "$VC_SHA256  $VC_REDIST" | shasum -a 256 -c - >/dev/null || {
  echo "$VC_REDIST is not the pinned one (VC_SHA256): Microsoft may have replaced it." >&2
  echo "Check it, then update VC_SHA256 and its version in $0." >&2
  exit 1
}

rm -rf dist/share-windows "$ZIP" "$SETUP"
mkdir -p "$STAGE"
cp "target/$TARGET/release/poodpim.exe" "$STAGE/PoodPim.exe"
cp "$DML_DIR/bin/x64-win/DirectML.dll" "$STAGE/"
cp "$DML_DIR/LICENSE.txt" "$STAGE/LICENSE-DirectML.txt"
cp scripts/share/install-th-windows.txt "$STAGE/README-TH.txt"
cp THIRD-PARTY-NOTICES.txt "$STAGE/"
cp assets/PoodPim.ico "$STAGE/"
cat > "$STAGE/preset.json" <<'JSON'
{
  "backend": "local",
  "server_url": "",
  "api_key": "",
  "mixed_english": true,
  "restore_clipboard": true,
  "start_at_login": true
}
JSON
(cd dist/share-windows && python3 -m zipfile -c "../$(basename "$ZIP")" PoodPim)

# The setup wizard, from the same files. -WX: a warning fails the build. VIProductVersion needs
# four numbers: 1.0.11-rc.1 -> 1.0.11.0.
makensis -WX -V2 -DVERSION="$VERSION" -DVERSION_NUM="${VERSION%%-*}.0" -DSTAGE="$PWD/$STAGE" \
  -DVC_REDIST="$VC_REDIST" -DLICENSE="$PWD/LICENSE" -DOUTFILE="$PWD/$SETUP" \
  scripts/installer/windows/poodpim.nsi

rm -rf dist/share-windows
(cd dist && shasum -a 256 "$(basename "$ZIP")" > "$(basename "$ZIP").sha256")
(cd dist && shasum -a 256 "$(basename "$SETUP")" > "$(basename "$SETUP").sha256")
echo "Built $ZIP ($(du -h "$ZIP" | cut -f1)) and $ZIP.sha256"
echo "Built $SETUP ($(du -h "$SETUP" | cut -f1)) and $SETUP.sha256"
