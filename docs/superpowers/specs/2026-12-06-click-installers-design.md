# Download and click to install

Status: design, 2026-12-06. Not built yet. Branch to be decided; it does not touch `src/`.

## Goal

People who can't use a terminal can install PoodPim by downloading one file and clicking
through a step-by-step installer. It stays free: no paid certificates for now.

- **macOS:** `PoodPim-mac.pkg`, the standard Installer wizard (Introduction → Licence →
  Install → Summary), in Thai. One "Open Anyway" step, because the package is not signed by
  Apple.
- **Windows:** `PoodPim-windows-setup.exe`, an NSIS wizard (Welcome → Licence → Install →
  Finish with "Open PoodPim"), in Thai, per user, no admin rights. SmartScreen asks once
  ("More info → Run anyway").
- `install.sh`, `install.ps1`, the zips and the in-app updater keep working unchanged.
- **The app does not change.** No new threads, locks or callbacks (project rule).
- Signing slots in later (§7).

## Evidence (checked on this Mac, macOS 26.6)

- `spctl -a -vv /Applications/PoodPim.app` → `rejected, origin=PoodPim Local Signing`. The
  self-signed signature does not satisfy Gatekeeper; it only keeps the Accessibility grant
  and lets `install.sh` check the leaf (`H"1a848cc3…"`).
- A test `.pkg` built with `pkgbuild` and `productbuild` from `dist/PoodPim.app`:
  `spctl -a -t install` → `rejected, source=no usable signature`. A test `.dmg`: the same. The
  app inside the pkg keeps its signature and its designated requirement unchanged.
- `poodpim.exe` (`target/x86_64-pc-windows-msvc/release`, `llvm-objdump -p`) imports
  `MSVCP140.dll`, `MSVCP140_1.dll`, `VCRUNTIME140.dll`, `VCRUNTIME140_1.dll`, the UCRT
  (`api-ms-win-crt-*`, part of Windows 10 and 11) and `DirectML.dll` (shipped).
- `MSVCP140*` is the C++ library, used by ONNX Runtime. pyke's prebuilt `onnxruntime.lib`
  (linked statically) is built `RuntimeLibrary=MD_DynamicRelease` with `/DEFAULTLIB:msvcprt`,
  and `ort-sys` rc.15 has no static-CRT build. So `+crt-static` is out unless we build ONNX
  Runtime ourselves.
- `makensis` 3.13 (Homebrew, now installed) compiles a test script with MUI2, Unicode,
  `RequestExecutionLevel user`, Thai, `ExecShellWait "runas"` and a Finish-page run box; the
  name `PoodPim-1.0.11-windows-setup.exe` gives no warning. `vc_redist.x64.exe` is 25.6 MB.
- v1.0.10's assets are the two zips and their `.sha256`. The updater and the install scripts
  download only `PoodPim-<v>-<os>.zip(.sha256)`.

## 1. macOS: .pkg, not .dmg

**Decision: ship a `.pkg`.** Compared honestly with a drag-install `.dmg`:

| | `.pkg` (Installer wizard) | `.dmg` (drag to Applications) |
|---|---|---|
| Gatekeeper | blocked once, on the pkg | blocked once, on the app at first open |
| Steps for the user | open, Open Anyway, Continue ×3, password | open, drag, open app, Open Anyway, open again |
| Licence and model note | shown on the Licence page | only in a text file |
| Wrong place | can't happen | running straight from the disk image breaks updates (read-only) and points start-at-login at `/Volumes/…` |
| Opens the app | yes (postinstall) | the user does it |
| Build tools | `pkgbuild`, `productbuild` (built in) | `hdiutil` (built in) |

The pkg is also what the user asked for (a step-by-step installer). No `.dmg` is built.

**What the user sees (macOS 15 Sequoia and 26 Tahoe):**
1. Double-click `PoodPim-mac.pkg`: "Apple could not verify 'PoodPim-mac.pkg' is free of
   malware…", buttons Done and Move to Trash. Click Done.
2. System Settings › Privacy & Security, scroll down: "'PoodPim-mac.pkg' was blocked…" →
   **Open Anyway** → password or Touch ID → Open.
3. Installer, in Thai: Introduction, Licence (Agree), Install (admin password), Summary.
4. PoodPim opens by itself. Its Accessibility and Microphone prompts follow, as today.

macOS 14 Sonoma still allows right-click › Open › Open on the pkg; the guide mentions it in one
line. The installed app is not blocked a second time: Installer does not quarantine the files
it writes (to be confirmed in testing, §6).

**Signing the pkg now: no.** `productsign` needs an "Installer" certificate, and a
self-signed one gives Gatekeeper nothing it trusts. The app inside stays signed by
`bundle-macos.sh` with the PoodPim Local Signing identity, as today.

**Package layout** (`scripts/installer/macos/`):
- `distribution.xml`: title, `<options customize="never" hostArchitectures="arm64"/>`,
  `<allowed-os-versions><os-version min="13.4"/></allowed-os-versions>`,
  `<domains enable_localSystem="true"/>`, and welcome, licence and conclusion pages.
- `th.lproj/` and `en.lproj/` with `welcome.html`, `license.html` and `conclusion.html`;
  Installer picks the one matching the Mac's language.
- The component is `PoodPim.app`, installed to `/Applications`, identifier `local.poodpim.pkg`,
  with `BundleIsRelocatable` false. Otherwise Installer "upgrades" another copy with the
  same bundle id wherever it is (a dev build in `dist/`, `~/Applications`).
- `preinstall`: quits a running `/Applications/PoodPim.app` (same wait-then-kill loop as
  `install.sh`).
- `postinstall` (runs as root), for the console user (`stat -f %Su /dev/console`):
  - `chown -R` the app to that user. Otherwise root owns it, and the updater and uninstaller,
    which run as the user, could not replace or delete it;
  - removes that user's `~/Applications/PoodPim.app` if its leaf is PoodPim's (one copy only);
  - `launchctl asuser <uid> sudo -u <user> open /Applications/PoodPim.app`. `open`
    (LaunchServices) makes PoodPim, not Installer, the process macOS asks about for
    Accessibility and Microphone. Skipped when there is no console user.

**Install location:** `/Applications` only, which needs an admin password. The user already
types it for Open Anyway. A per-user `~/Applications` choice ("Install for me only") is left
out: it adds a page and a second layout to support. People without admin rights use
`install.sh`, which falls back to `~/Applications`.

**Permissions:** unchanged. The app is the same bundle with the same signature and identifier,
so a Mac that granted Accessibility to a zip or `install.sh` copy keeps the grant. A new Mac
gets the app's own prompts on first run (Accessibility at start, Microphone at the first
recording).

**Updater and `install.sh`:** they need no change. The pkg puts `PoodPim.app` (with
`Contents/Resources/install.sh`) where `install.sh` would. The updater runs that bundled script
with `POODPIM_APP=/Applications/PoodPim.app`. The script downloads the zip, checks the
SHA-256 and the leaf, and swaps the app; this works because the app belongs to the user
(postinstall). Running `install.sh` over a pkg install, or the pkg over an `install.sh`
install, replaces the same app. The pkg receipt (`pkgutil --pkgs`) goes stale after an
update; nothing reads it.

## 2. Windows: NSIS Setup.exe

**Tool: NSIS** (`makensis` via Homebrew). It builds on this Mac next to `cargo xwin`, has a
Thai translation and needs no Windows. Inno Setup needs Windows or wine.

**Pages** (MUI2, `Unicode true`, `RequestExecutionLevel user`):
1. **Welcome:** what PoodPim is; that a running PoodPim will be closed.
2. **Licence:** PoodPim's MIT licence, with the model note above it (§4).
3. **Install:** no folder page.
4. **Finish:** a checked box "เปิด PoodPim"; the run uses `Exec` as the same user.

Thai if Windows' display language is Thai; otherwise English.

**What it does:**
- **Folder:** `%LOCALAPPDATA%\Programs\PoodPim`, the same as `install.ps1`. If the
  `HKCU\…\Uninstall\PoodPim` key already has an `InstallLocation` (the app writes it at every
  start, even for a zip unpacked by hand), it installs there instead (`InstallDirRegKey`).
- **Running app:** closes it first (`taskkill /IM PoodPim.exe`, then `/F` after 10 s).
- **Files:** exactly the zip's files (`PoodPim.exe`, `DirectML.dll`, `LICENSE-DirectML.txt`,
  `preset.json`, `PoodPim.ico`, `README-TH.txt`, `THIRD-PARTY-NOTICES.txt`). The updater and
  the app's uninstall then treat the folder as they do today.
- **Start-menu shortcut:** `%APPDATA%\Microsoft\Windows\Start Menu\Programs\PoodPim.lnk`. This
  is the path `install.ps1` writes and `win::uninstall` deletes.
- **Apps & Features entry:** `HKCU\Software\Microsoft\Windows\CurrentVersion\Uninstall\PoodPim`,
  with the same values as `win::register`, plus `EstimatedSize`, `NoModify` and `NoRepair`.
  `UninstallString` is `"…\PoodPim.exe" --uninstall`. **No NSIS uninstaller:** the app
  re-registers this key at every start, and its uninstall removes everything (shortcut, key,
  autostart, settings, optionally the model, the folder).
- **Start at login:** not an installer option. The app writes or removes the `HKCU\…\Run`
  value at every start from its setting, which the preset turns on. An installer checkbox would
  be overwritten at first start. The Finish page says where to turn it off.
- **No admin:** everything above is per user. Only the VC++ Runtime below may ask.

**VC++ Runtime. Decision: bundle `vc_redist.x64.exe` and run it only when missing.**
- **Check:** as `install.ps1`, plus `msvcp140_1.dll`, which the exe imports. x64: the four DLLs
  in the 64-bit System32 (NSIS is 32-bit, so through `$WINDIR\Sysnative`). ARM64:
  `HKLM\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\X64` has `Installed`=1.
- **If missing:** `ExecShellWait "runas" vc_redist.x64.exe "/install /quiet /norestart"`: one
  UAC prompt, the only admin step; then check again. If still missing (UAC declined), the
  Finish page gives `https://aka.ms/vs/17/release/vc_redist.x64.exe` and unticks "Open PoodPim".
- **Redistribution:** `vc_redist.x64.exe` is distributable code under the Visual Studio licence
  that `cargo xwin` accepts for this build. `package-windows.sh` downloads it into
  `target/xwin-cache` and pins its SHA-256, like `DirectML.dll`; when Microsoft replaces the
  file behind the aka.ms link, the build stops and the pin is updated deliberately.
- The setup grows from about 20 MB to about 45 MB.
- **Rejected:** `+crt-static` (ONNX Runtime is `/MD`, see Evidence). App-local CRT DLLs never
  ask for admin, but the xwin cache has only import libraries, not the DLLs, and they would miss
  Windows Update fixes; possible later (decision 2).

**SmartScreen and browsers:** the downloaded, unsigned Setup.exe carries the mark of the web.
Edge or Chrome may first say it "isn't commonly downloaded" (… → Keep); then SmartScreen:
"Windows protected your PC" → More info → Run anyway. Files the installer writes carry no mark,
so PoodPim.exe starts without a second warning. Antivirus heuristics sometimes flag unsigned
NSIS installers; the user's PC with Norton is the check (§6).

**Coexistence:** `install.ps1` and Setup.exe write the same folder, shortcut and key, so either
upgrades the other in place. The updater downloads the zip into the folder of `PoodPim.exe`,
as today.

## 3. Release assets and scripts

| Asset | Built by | Used by |
|---|---|---|
| `PoodPim-<v>-mac.zip` (+`.sha256`) | `scripts/package-macos.sh` | `install.sh`, updater |
| `PoodPim-<v>-windows.zip` (+`.sha256`) | `scripts/package-windows.sh` | `install.ps1`, updater |
| `PoodPim-mac.pkg` (+`.sha256`) | `scripts/package-macos.sh` (new step) | people, via README |
| `PoodPim-windows-setup.exe` (+`.sha256`) | `scripts/package-windows.sh` (new step) | people, via README |

**Names:** the installers carry no version, so
`https://github.com/thirawat/PoodPim/releases/latest/download/PoodPim-mac.pkg` is one
permanent click. Nothing in the code downloads them, so the updater's naming rule is
unaffected. RCs carry the same names, but `latest` never points at an RC. The version shows on
the Welcome page and in Apps & Features.

**Builds:** each package script builds its installer from the same staged folder as its zip,
before it deletes `dist/share*`, so both hold identical bytes; versions come from `Cargo.toml`.
Templates and Thai texts live in `scripts/installer/macos/` and
`scripts/installer/windows/poodpim.nsi` (UTF-8 with BOM, which NSIS needs for Thai). The
release flow is otherwise unchanged: build both on this Mac (Mac signing stays here),
`gh release create … --prerelease` with all eight files, test, then the final release.

## 4. Wizard texts (Thai; English versions say the same)

- **Welcome:** "ยินดีต้อนรับสู่ PoodPim (พูดพิมพ์) โปรแกรมพิมพ์ด้วยเสียงภาษาไทย ใช้ได้ทุกแอป
  กดปุ่ม Option ขวา (Windows: Alt ขวา) ค้างไว้ พูด แล้วปล่อย ข้อความจะพิมพ์ลงตรงที่เคอร์เซอร์อยู่
  ตัวติดตั้งจะติดตั้ง PoodPim และเปิดให้เมื่อเสร็จ ถ้า PoodPim เปิดอยู่ จะปิดให้ก่อน
  เวอร์ชัน <v>"
- **Licence**, above the MIT text: "ตัวโปรแกรม PoodPim เป็นโอเพนซอร์ส ใช้สัญญาอนุญาต MIT (ด้านล่าง)
  โมเดลถอดเสียง OpenThai2.1 ASR Edge ของ iApp Technology ไม่ได้มากับตัวติดตั้งนี้ แอปจะถามให้ดาวน์โหลด
  (141 MB ครั้งเดียว) ตอนเปิดครั้งแรก โมเดลใช้ OpenThai Community License 1.0: ใช้ฟรี
  ยกเว้นองค์กรที่มีรายได้เกิน 10 ล้านดอลลาร์สหรัฐต่อปีและใช้เชิงพาณิชย์ ต้องขอ Enterprise License
  จาก iApp (sale@iapp.co.th)"
- **Summary (macOS):** "ติดตั้งเสร็จแล้ว PoodPim เปิดอยู่ ดูไอคอนไมโครโฟนที่แถบเมนูด้านบนขวา
  ถ้า macOS ถามเรื่อง Accessibility ให้กด Open System Settings แล้วเปิดสวิตช์ของ PoodPim
  ครั้งแรกที่พูด ให้กด Allow เพื่อใช้ไมโครโฟน"
- **Finish (Windows):** "ติดตั้ง PoodPim เสร็จแล้ว ดูไอคอนไมโครโฟนข้างนาฬิกา (ถ้าไม่เห็น กดลูกศร ^)
  แล้วกด Alt ขวาค้างไว้เพื่อพูด ปิดการเปิดเองตอนเข้าเครื่องได้ที่ Settings… ของ PoodPim"

## 5. README, guides and the model

- **README.md and README.th.md, Install:** the click path first, with the two direct links and
  the steps above (with a screenshot of the Open Anyway button and one of the SmartScreen
  dialog in `docs/images/`). The terminal command second, as "or, in Terminal / PowerShell".
  - The line "the zips … will ask whether to trust them" moves under the command.
  - README.th drops "ไม่ต้องกด Open Anyway" from the general list; it now belongs to the
    command only.
- **`scripts/share/install-th*.txt`:** the zip guides (they ship inside the zips) point to the
  installer as the easy way, then the command, then the zip steps as today.
- **`docs/how-it-works.md`:** one line each in macOS and Windows specifics on what the
  installers write and that the updater still uses the zip.
- **The model:** nothing changes. The 141 MB download happens in the app on first run, through
  today's prompt with the licence line.

## 6. Testing

**On this Mac (macOS 26.6):**
- **The pkg end to end:** quarantine it (`xattr -w com.apple.quarantine "0081;<hex
  time>;Safari;"`), double-click, Open Anyway, the Thai wizard. Then check: the app is owned by
  the user (`stat`), has no quarantine (`xattr -l`), keeps the leaf (`codesign -d -r-`), opens
  by itself, and the LaunchAgent points at `/Applications`.
- **Then:** an update through `install.sh` (`POODPIM_APP=/Applications/PoodPim.app`,
  `POODPIM_ZIP=dist/…-mac.zip`); Settings › Uninstall; the pkg over a running copy and over a
  `~/Applications` copy.
- **First-run prompts** in a fresh macOS user account; this account's Accessibility grant would
  carry over. Don't reset the user's own grant with `tccutil` without asking.
- **Windows build:** `makensis -WX` compiles (warnings are errors); `llvm-objdump -p` shows no
  DLL beyond Windows, the CRT the script checks, and `DirectML.dll`; the pins of
  `vc_redist.x64.exe` and `DirectML.dll` match.
- Idle CPU and a finished dictation, as before every release.
- Not testable here: macOS 14 and 15 (Sonoma's right-click Open is documented, not tested).

**On the user's Windows PC, from an RC:**
- Download through Edge (browser warning, SmartScreen); install over the current `install.ps1`
  copy (same folder, settings and model kept); Finish opens the app; Apps & Features shows
  PoodPim and uninstalls it; Norton says nothing.
- **Windows Sandbox** (clean, no VC++ Runtime): the UAC prompt, the runtime, the app starts.
  Declining UAC shows the link on the Finish page.
- **Updater:** install rc.N with Setup.exe; the app updates to rc.N+1.

## 7. Later signing

- **macOS, Developer ID (USD 99 a year):** the app gets "Developer ID Application" with the
  hardened runtime and the `com.apple.security.device.audio-input` entitlement; the pkg gets
  "Developer ID Installer" (`productbuild --sign`), is notarised (`xcrun notarytool submit
  --wait`) and stapled. Open Anyway disappears. The scripts take `POODPIM_SIGN_IDENTITY`,
  `POODPIM_INSTALLER_IDENTITY` and `POODPIM_NOTARY_PROFILE`; unset means today's behaviour.
- **The leaf pin is the hard part.** The updater runs the *installed* app's `install.sh`, which
  pins the self-signed leaf, so it would refuse a Developer ID build. First a bridge release:
  still self-signed, its `install.sh` accepts the old leaf or `anchor apple generic and
  certificate leaf[subject.OU] = "<team id>"`, and it stays "latest" long enough for people to
  update. Accessibility is tied to the signature, so everyone grants it once more after the
  switch.
- **Windows, Azure Trusted Signing (about USD 10 a month):** `jsign` signs `PoodPim.exe` before
  it goes into the zip and the setup, and Setup.exe after `makensis`, from this Mac: one
  `sign_windows` step in `package-windows.sh`, a no-op while unset. SmartScreen's warning fades
  as the certificate gains reputation. The updater could then also check Authenticode; not
  part of this work.

## 8. App changes

None. No new threads, locks or callbacks.
- The installers write what `install.sh` and `install.ps1` write.
- The app keeps owning start at login and the Apps & Features entry.
- `update.rs`, `install.sh`, `install.ps1` and `uninstall.sh` stay as they are.

## Decisions (user, 2026-12-06)

1. **macOS: the `.pkg` only.** No `.dmg`.
2. **Windows: `vc_redist.x64.exe` bundled in the Setup.exe.** It runs only when the runtime is missing.

## Out of scope

- Paid signing and notarisation (§7 only plans for it).
- A Windows ARM64 build. The x64 build runs under emulation, as today.
- Changing the model download.
