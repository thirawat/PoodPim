; PoodPim-windows-setup.exe: the click-to-install wizard for Windows 10/11 (64-bit).
; Built by scripts/package-windows.sh with makensis (brew install makensis), from the same
; staged folder as the zip:
;   makensis -WX -DVERSION=… -DVERSION_NUM=a.b.c.0 -DSTAGE=<folder> -DVC_REDIST=<exe>
;            -DLICENSE=<LICENSE> -DOUTFILE=<setup.exe> poodpim.nsi
; Welcome, Licence (MIT, with the model note above it), Install, Finish ("Open PoodPim"), in
; Thai when Windows is in Thai, otherwise English. Per user, no administrator rights: it writes
; what install.ps1 writes (folder, Start menu shortcut, Settings > Apps entry), so either one
; upgrades the other. No NSIS uninstaller: the app re-registers the Settings > Apps entry at
; every start and uninstalls itself (PoodPim.exe --uninstall). Start at login is the app's own
; setting (the preset turns it on). Only the Visual C++ Runtime, run when it is missing, asks
; for administrator rights (UAC).
; This file is UTF-8 with a BOM: makensis needs it for the Thai texts.

Unicode true
ManifestDPIAware true
RequestExecutionLevel user
SetCompressor /SOLID lzma

!include MUI2.nsh
!include LogicLib.nsh
!include x64.nsh
!include FileFunc.nsh

!define UNINST_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\PoodPim"
!define VC_URL "https://aka.ms/vs/17/release/vc_redist.x64.exe"
!define VC_KEY "SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\X64"

Name "PoodPim"
OutFile "${OUTFILE}"
BrandingText "PoodPim ${VERSION}"
; The same folder as install.ps1, or wherever PoodPim already is: the app writes
; InstallLocation at every start, also for a zip unpacked by hand.
InstallDir "$LOCALAPPDATA\Programs\PoodPim"
InstallDirRegKey HKCU "${UNINST_KEY}" "InstallLocation"

Var VcReady ; 1 when the Visual C++ Runtime is there
Var FinishText

; ---- Pages ----

!define MUI_ICON "${STAGE}/PoodPim.ico"
!define MUI_ABORTWARNING

!define MUI_WELCOMEPAGE_TITLE "$(WelcomeTitle)"
!define MUI_WELCOMEPAGE_TEXT "$(WelcomeText)"
!insertmacro MUI_PAGE_WELCOME
!define MUI_LICENSEPAGE_TEXT_BOTTOM "$(LicenseBottom)"
!insertmacro MUI_PAGE_LICENSE "$(PoodPimLicense)"
!insertmacro MUI_PAGE_INSTFILES
!define MUI_FINISHPAGE_TITLE "$(FinishTitle)"
!define MUI_FINISHPAGE_TEXT "$FinishText"
!define MUI_FINISHPAGE_TEXT_LARGE
!define MUI_FINISHPAGE_RUN
!define MUI_FINISHPAGE_RUN_TEXT "$(RunText)"
!define MUI_FINISHPAGE_RUN_FUNCTION OpenPoodPim
!define MUI_FINISHPAGE_LINK "$(VcLinkText)"
!define MUI_FINISHPAGE_LINK_LOCATION "${VC_URL}"
!define MUI_PAGE_CUSTOMFUNCTION_SHOW FinishShow
!insertmacro MUI_PAGE_FINISH

; The first language is the default: English unless Windows is in Thai.
!insertmacro MUI_LANGUAGE "English"
!insertmacro MUI_LANGUAGE "Thai"

; ---- Texts ----

LangString WelcomeTitle ${LANG_THAI} "ยินดีต้อนรับสู่ PoodPim (พูดพิมพ์)"
LangString WelcomeText ${LANG_THAI} "โปรแกรมพิมพ์ด้วยเสียงภาษาไทย ใช้ได้ทุกแอป$\r$\n$\r$\nกดปุ่ม Alt ขวาค้างไว้ พูด แล้วปล่อย ข้อความจะพิมพ์ลงตรงที่เคอร์เซอร์อยู่$\r$\n$\r$\nตัวติดตั้งจะติดตั้ง PoodPim และเปิดให้เมื่อเสร็จ ถ้า PoodPim เปิดอยู่ จะปิดให้ก่อน$\r$\n$\r$\nเวอร์ชัน ${VERSION}"
; NSIS's own Thai texts name a button ("ฉันยอมรับ") that it labels "ตกลง", hence these two.
LangString LicenseBottom ${LANG_THAI} "ถ้ายอมรับข้อตกลง กด ตกลง เพื่อติดตั้งต่อ"
LangString FinishTitle ${LANG_THAI} "ติดตั้งเสร็จสิ้น"
LangString FinishDone ${LANG_THAI} "ติดตั้ง PoodPim เสร็จแล้ว ดูไอคอนไมโครโฟนข้างนาฬิกา (ถ้าไม่เห็น กดลูกศร ^) แล้วกด Alt ขวาค้างไว้เพื่อพูด$\r$\n$\r$\nปิดการเปิดเองตอนเข้าเครื่องได้ที่ Settings… ของ PoodPim"
LangString FinishNoVc ${LANG_THAI} "ติดตั้ง PoodPim แล้ว แต่เครื่องนี้ยังไม่มี Microsoft Visual C++ Runtime ที่ PoodPim ต้องใช้ (ติดตั้งไม่สำเร็จ หรือไม่ได้กด Yes ตอน Windows ถามสิทธิ์)$\r$\n$\r$\nให้ติดตั้งจากลิงก์ด้านล่าง แล้วเปิด PoodPim จาก Start menu"
LangString RunText ${LANG_THAI} "เปิด PoodPim"
LangString VcLinkText ${LANG_THAI} "ดาวน์โหลด Microsoft Visual C++ Runtime"
LangString Needs64 ${LANG_THAI} "PoodPim ใช้ได้กับ Windows 10 / 11 แบบ 64-bit เท่านั้น"
LangString Closing ${LANG_THAI} "กำลังปิด PoodPim ตัวเดิม…"
LangString InstallingVc ${LANG_THAI} "กำลังติดตั้ง Microsoft Visual C++ Runtime (Windows จะถามสิทธิ์ ให้กด Yes)…"

LangString WelcomeTitle ${LANG_ENGLISH} "Welcome to PoodPim (พูดพิมพ์)"
LangString WelcomeText ${LANG_ENGLISH} "Thai dictation that works in any app.$\r$\n$\r$\nHold Right Alt, speak, and let go: the text is typed where your cursor is.$\r$\n$\r$\nThis installer installs PoodPim and opens it when it is done. If PoodPim is running, it is closed first.$\r$\n$\r$\nVersion ${VERSION}"
LangString LicenseBottom ${LANG_ENGLISH} "If you accept the terms, click I Agree to continue."
LangString FinishTitle ${LANG_ENGLISH} "Setup complete"
LangString FinishDone ${LANG_ENGLISH} "PoodPim is installed. Look for the microphone icon next to the clock (if you can't see it, click the ^ arrow), then hold Right Alt to talk.$\r$\n$\r$\nTo stop PoodPim from starting when you sign in, use PoodPim's Settings…"
LangString FinishNoVc ${LANG_ENGLISH} "PoodPim is installed, but this PC doesn't have the Microsoft Visual C++ Runtime that PoodPim needs yet (its installer failed, or Windows' permission prompt was declined).$\r$\n$\r$\nInstall it from the link below, then open PoodPim from the Start menu."
LangString RunText ${LANG_ENGLISH} "Open PoodPim"
LangString VcLinkText ${LANG_ENGLISH} "Download the Microsoft Visual C++ Runtime"
LangString Needs64 ${LANG_ENGLISH} "PoodPim needs 64-bit Windows 10 or 11."
LangString Closing ${LANG_ENGLISH} "Closing the running PoodPim…"
LangString InstallingVc ${LANG_ENGLISH} "Installing the Microsoft Visual C++ Runtime (click Yes when Windows asks)…"

; The licence page shows a file: the model note above the MIT text, made here at compile time.
!define LICENSE_NOTE_TH "ตัวโปรแกรม PoodPim เป็นโอเพนซอร์ส ใช้สัญญาอนุญาต MIT (ด้านล่าง)$\r$\n$\r$\nโมเดลถอดเสียง OpenThai2.1 ASR Edge ของ iApp Technology ไม่ได้มากับตัวติดตั้งนี้ แอปจะถามให้ดาวน์โหลด (141 MB ครั้งเดียว) ตอนเปิดครั้งแรก โมเดลใช้ OpenThai Community License 1.0: ใช้ฟรี ยกเว้นองค์กรที่มีรายได้เกิน 10 ล้านดอลลาร์สหรัฐต่อปีและใช้เชิงพาณิชย์ ต้องขอ Enterprise License จาก iApp (sale@iapp.co.th)"
!define LICENSE_NOTE_EN "The PoodPim program is open source, under the MIT licence (below).$\r$\n$\r$\nThe speech model, OpenThai2.1 ASR Edge by iApp Technology, does not come with this installer: the app asks to download it (141 MB, once) the first time it opens. The model is under the OpenThai Community License 1.0: free to use, except that organisations with revenue over USD 10 million a year that use it commercially need an Enterprise License from iApp (sale@iapp.co.th)."
!define /file LICENSE_TEXT "${LICENSE}"
!searchreplace LICENSE_CRLF `${LICENSE_TEXT}` "$\n" "$\r$\n"
!tempfile LICENSE_TH
!appendfile /CHARSET=UTF8SIG "${LICENSE_TH}" "${LICENSE_NOTE_TH}$\r$\n$\r$\n"
!appendfile /CHARSET=UTF8SIG "${LICENSE_TH}" `${LICENSE_CRLF}`
!tempfile LICENSE_EN
!appendfile /CHARSET=UTF8SIG "${LICENSE_EN}" "${LICENSE_NOTE_EN}$\r$\n$\r$\n"
!appendfile /CHARSET=UTF8SIG "${LICENSE_EN}" `${LICENSE_CRLF}`
LicenseLangString PoodPimLicense ${LANG_THAI} "${LICENSE_TH}"
LicenseLangString PoodPimLicense ${LANG_ENGLISH} "${LICENSE_EN}"
!delfile "${LICENSE_TH}"
!delfile "${LICENSE_EN}"

VIProductVersion "${VERSION_NUM}"
VIAddVersionKey /LANG=${LANG_ENGLISH} "ProductName" "PoodPim"
VIAddVersionKey /LANG=${LANG_ENGLISH} "ProductVersion" "${VERSION}"
VIAddVersionKey /LANG=${LANG_ENGLISH} "FileVersion" "${VERSION}"
VIAddVersionKey /LANG=${LANG_ENGLISH} "FileDescription" "PoodPim Setup"
VIAddVersionKey /LANG=${LANG_ENGLISH} "LegalCopyright" "Copyright (c) 2026 Thirawat Sutalungka"

; ---- Install ----

Function .onInit
  ${IfNot} ${RunningX64}
    MessageBox MB_ICONSTOP "$(Needs64)"
    Abort
  ${EndIf}
FunctionEnd

; Quits a running PoodPim.exe (this user's), as install.ps1 does: asked to close, then
; ended after 10 s. taskkill exits 0 when it found one, 128 when there is none.
Function CloseRunning
  nsExec::Exec 'taskkill /IM PoodPim.exe'
  Pop $0
  ${If} $0 != 0
    Return
  ${EndIf}
  DetailPrint "$(Closing)"
  StrCpy $1 0
  ${Do}
    Sleep 500
    IntOp $1 $1 + 1
    ${If} $1 = 20
      nsExec::Exec 'taskkill /F /IM PoodPim.exe'
    ${Else}
      nsExec::Exec 'taskkill /IM PoodPim.exe'
    ${EndIf}
    Pop $0
    ${If} $0 != 0
    ${OrIf} $1 >= 30
      ${ExitDo}
    ${EndIf}
  ${Loop}
  Sleep 500 ; let Windows release the exe and DLLs
FunctionEnd

; Sets $VcReady: the x64 Visual C++ Runtime PoodPim.exe imports. As install.ps1, plus
; msvcp140_1.dll. On x64, the DLLs in the 64-bit System32 (this installer is 32-bit, so
; through Sysnative); on ARM64, whose System32 holds ARM64 DLLs, the registered x64 runtime.
Function CheckVcRuntime
  StrCpy $VcReady 0
  ${If} ${IsNativeARM64}
    SetRegView 64
    ReadRegDWORD $0 HKLM "${VC_KEY}" "Installed"
    SetRegView 32
    ReadRegDWORD $1 HKLM "${VC_KEY}" "Installed"
    SetRegView default
    ${If} $0 = 1
    ${OrIf} $1 = 1
      StrCpy $VcReady 1
    ${EndIf}
  ${ElseIf} ${FileExists} "$WINDIR\Sysnative\msvcp140.dll"
  ${AndIf} ${FileExists} "$WINDIR\Sysnative\msvcp140_1.dll"
  ${AndIf} ${FileExists} "$WINDIR\Sysnative\vcruntime140.dll"
  ${AndIf} ${FileExists} "$WINDIR\Sysnative\vcruntime140_1.dll"
    StrCpy $VcReady 1
  ${EndIf}
FunctionEnd

Section
  Call CloseRunning

  ; Exactly the zip's files: the updater and the app's uninstall treat the folder as today.
  SetOutPath "$INSTDIR"
  File "${STAGE}/PoodPim.exe"
  File "${STAGE}/DirectML.dll"
  File "${STAGE}/LICENSE-DirectML.txt"
  File "${STAGE}/preset.json"
  File "${STAGE}/PoodPim.ico"
  File "${STAGE}/README-TH.txt"
  File "${STAGE}/THIRD-PARTY-NOTICES.txt"

  ; Start menu shortcut: the path install.ps1 writes and the app's uninstall deletes.
  CreateShortCut "$SMPROGRAMS\PoodPim.lnk" "$INSTDIR\PoodPim.exe" "" "$INSTDIR\PoodPim.ico" 0 \
    SW_SHOWNORMAL "" "PoodPim: Thai dictation"

  ; Settings > Apps: the values the app writes at every start, plus size and no Modify/Repair.
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayName" "PoodPim"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${UNINST_KEY}" "Publisher" "PoodPim"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayIcon" "$INSTDIR\PoodPim.ico"
  WriteRegStr HKCU "${UNINST_KEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNINST_KEY}" "URLInfoAbout" "https://github.com/thirawat/PoodPim"
  WriteRegStr HKCU "${UNINST_KEY}" "UninstallString" '"$INSTDIR\PoodPim.exe" --uninstall'
  WriteRegDWORD HKCU "${UNINST_KEY}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINST_KEY}" "NoRepair" 1
  ${GetSize} "$INSTDIR" "/S=0K" $0 $1 $2
  WriteRegDWORD HKCU "${UNINST_KEY}" "EstimatedSize" $0

  ; The Visual C++ Runtime, only when missing: the one step that asks for administrator rights.
  Call CheckVcRuntime
  ${If} $VcReady != 1
    DetailPrint "$(InstallingVc)"
    InitPluginsDir
    File "/oname=$PLUGINSDIR\vc_redist.x64.exe" "${VC_REDIST}"
    ExecShellWait "runas" "$PLUGINSDIR\vc_redist.x64.exe" "/install /quiet /norestart"
    Delete "$PLUGINSDIR\vc_redist.x64.exe"
    Call CheckVcRuntime
  ${EndIf}
  ${If} $VcReady = 1
    StrCpy $FinishText "$(FinishDone)"
  ${Else}
    StrCpy $FinishText "$(FinishNoVc)"
  ${EndIf}
SectionEnd

; ---- Finish ----

; Without the runtime PoodPim can't start: untick "Open PoodPim" and show the download link.
Function FinishShow
  ${If} $VcReady = 1
    ShowWindow $mui.FinishPage.Link ${SW_HIDE}
  ${Else}
    ${NSD_Uncheck} $mui.FinishPage.Run
  ${EndIf}
FunctionEnd

; Runs as the same user: this installer is not elevated.
Function OpenPoodPim
  SetOutPath "$INSTDIR"
  Exec '"$INSTDIR\PoodPim.exe"'
FunctionEnd
