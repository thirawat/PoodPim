# How PoodPim works

The details behind the [README](../README.md): what the app does in each situation, why, and
the measurements behind each choice. To build it, see [building.md](building.md).

- [Pipeline](#pipeline)
- [Recording](#recording)
- [Long dictation](#long-dictation)
- [Typing while you speak](#typing-while-you-speak)
- [Words in the pill](#words-in-the-pill)
- [Pasting and the clipboard](#pasting-and-the-clipboard)
- [Text clean-up: spaces and numbers](#text-clean-up-spaces-and-numbers)
- [Vocabulary and corrections](#vocabulary-and-corrections)
- [Transcribing a file](#transcribing-a-file)
- [The model](#the-model)
- [Serverless backend](#serverless-backend)
- [Freeing memory when idle](#freeing-memory-when-idle)
- [macOS specifics](#macos-specifics)
- [Windows specifics](#windows-specifics)
- [Source map](#source-map)

## Pipeline

```
talk key (CGEventTap / WH_KEYBOARD_LL) → cpal mic capture → resample to 16 kHz → trim silence
  → cut at pauses → log-mel (80 bands, normalised per band, NeMo settings) → encoder.onnx
  → TDT beam search over decoder_joint.onnx (with the vocabulary as hotwords)
  → spaces, digits, corrections → clipboard + ⌘V / Ctrl+V → restore previous clipboard
```

The model is [iapp/OpenThai2.1-ASR-Edge-20261205](https://huggingface.co/iapp/OpenThai2.1-ASR-Edge-20261205),
a 33M-parameter FastConformer with a TDT decoder: each step also predicts how many 80 ms frames
to move on, so silence passes in a few steps. It runs with ONNX Runtime, linked statically into
one Rust binary (~22 MB). Sessions are pinned to the CPU: ort's default device policy sends the
model to CoreML on macOS, which was ~2× slower (measured with OpenThai2.0). Versions up to
1.0.10 used OpenThai2.0 ASR Streaming (640M parameters, RNN-T, ~1 GB).

The overall design (global hotkey → recorder with silence trim → local ASR → ⌘V insertion
that borrows the clipboard) follows what REA found when inspecting Spokenly.app. No Spokenly
code or assets are used.

## Recording

- **Microphone drops out.** If the microphone stops sending sound mid-recording (unplugged,
  a Bluetooth headset dropping: nothing for 2 s, or 5 s from the start), the recording ends,
  what was heard is typed, and the pill says so.
- **Digital silence.** If the microphone sends nothing but zeros (muted, or the wrong one
  chosen), the pill says that instead of "no speech".
- **Missed release.** If the talk key's release never arrives (macOS Secure Input, e.g. in a
  password field), the app notices the key is up after a second and finishes as if it had been
  let go.
- **Busy.** Pressing the talk key while the last recording is still being transcribed (e.g.
  during a serverless cold start), while the model is loading or downloading, or during a file
  job starts nothing, and the pill says why.
- **Secure Input.** Dictating into a password field works, but the pill doesn't show the words,
  and the text isn't kept for "Paste last transcript" or Recent.
- **Microphone choice.** By default the system's. Choosing the Mac's or laptop's own
  microphone keeps Bluetooth headphones playing in high quality (using their microphone
  switches them to headset mode). If the chosen one isn't plugged in, the system's is used.
- One recording is capped at 10 minutes; it then finishes on its own.

## Long dictation

While you talk, the recording is cut at pauses into segments of at most ~25 s
([src/segment.rs](../src/segment.rs)), and each finished segment is transcribed in the
background, one at a time, in order ([src/pipeline.rs](../src/pipeline.rs)). So:

- releasing the key only waits for the last segment, however long you spoke;
- no request comes near Lambda's 6 MB payload limit (≈ 2 min 20 s of audio in one request) or
  API Gateway's 30 s timeout (a single 4-minute request is rejected with 413);
- long silent pauses never sit inside one decode (the model can drop words after them).

Cut rules: a pause ≥ 0.5 s once the segment is ≥ 8 s long; a pause ≥ 1.2 s once it is ≥ 2 s;
with no pause by 25 s, the quietest 0.2 s in the last 6 s. Measured on a 4 min 17 s file:
20 segments, same accuracy as decoding it whole (CER 9.3% vs 10.0% against the script, mostly
digits and English spellings). Text is pasted once, at the end.

## Typing while you speak

Tap the talk key once and keep talking. Each time you pause for about half a second (after at
least 3 s of speech) the part you've finished is typed straight away.

- Switch to another window meanwhile and typing stops; the rest is put on the clipboard at the
  end for you to paste, and the pill says so once it is there. The same happens if a part can't
  be pasted (Windows: a Shift, Alt or Windows key still held, or an administrator window in
  front).
- Esc stops listening, leaves what was already typed and drops the parts not typed yet.
- The clipboard is saved before the first part and put back after the last.
- The shorter cuts cost a little accuracy (CER 23.9 → 23.6% on the tech set, 26.0 → 27.1% on
  the BA set of tools/asr-eval), so only this mode uses them; hold-to-talk still types
  everything on release.

## Words in the pill

With the local model, the pill shows the end of what it has heard so far, updated about every
1.2 s while you speak (not in silence). The unfinished part is transcribed again in the
background (only its last 6 s, ~250 ms on an M3), only while the model has nothing else to
do, so typing is never held up. On a slower PC it updates less often. It costs about a third
of a CPU core while you speak (on an M3, 53 s of speech took ~31 CPU-seconds with it, ~15
without).

## Pasting and the clipboard

With "Restore clipboard" on (the default):

- the transcript is marked so clipboard managers (Maccy, Paste, Windows clipboard history)
  skip it;
- the previous clipboard is put back only if nothing else was copied meanwhile;
- on macOS every type on the clipboard is kept (copied files, rich text, HTML), not only plain
  text and images.

On Windows:

- when the focused app runs as administrator (Windows drops PoodPim's Ctrl+V there), the text
  is put on the clipboard for you to paste, and the pill says so;
- the app waits (up to half a second) for a Shift, Alt or Windows key you still hold to be let
  go before sending Ctrl+V, which would otherwise become another shortcut; if it stays down,
  or another window comes to the front meanwhile, the text is left on the clipboard instead.

"Copy only" puts the transcript on the clipboard and pastes nothing (Remote Desktop, apps that
ignore a pasted keystroke); typing while you speak is off in that mode.

## Text clean-up: spaces and numbers

**Spaces at pauses.** Thai marks the end of a clause with a space rather than punctuation, and
the model writes none, so a pause between two Thai words becomes a space (not before an ending
particle such as ครับ or นะ: "ยังไง นะครับ" reads wrong). A pause needs both:

- the model waited 0.64 s or more between the two pieces (the decoder keeps the frame each
  piece was emitted on);
- the audio in between has 0.5 s or more of silence (a long wait alone is sometimes the model
  emitting late).

Subtitle spaces follow line wraps, sometimes mid-word, so they could not be used to tune it.
By eye on the BA clips, 0.3 s of silence also spaced thinking pauses inside phrases; 0.5 s
kept mostly clause breaks. `POODPIM_PAUSE_FRAMES` (80 ms each, 0 = off) and
`POODPIM_PAUSE_MS` override them for testing.

**Numbers as digits** ("สองร้อยห้าสิบ" → 250, "สามจุดสอง" → 3.2, "ห้าสิบเปอร์เซ็นต์" → 50%),
carefully ([src/numbers.rs](../src/numbers.rs)):

- a lone number word only after a word that asks for a number (ข้อ, เวอร์ชัน, ครั้งที่…) or a
  Latin word;
- digits said one by one only from six (or from three starting with ศูนย์);
- words like สามารถ, ห้าม, เรียบร้อย are protected.

Run over 5,583 lines of human-written Thai subtitles, it changed no ordinary word. Numbers
and Latin words get spaces around them in Thai text.

## Vocabulary and corrections

The model hears many English words in Thai speech but spells them by ear ("จีพียู",
"เอ็นเดีย"). Three things help while Thai + English is on (Settings › ไทยปนอังกฤษ; off, or
`--thai-only` in the CLI, decoding is greedy without the vocabulary):

- **Hotwords.** Words in the user's vocabulary file are favoured while decoding. The file is
  created from [assets/vocabulary.txt](../assets/vocabulary.txt), ~450 tech terms and words
  Thai developers say in English. Decoding is a TDT beam search with 6 hypotheses. Each
  hypothesis is on its own frame, and those on the earliest frame go through the decoder in one
  batched call, with up to 10 pieces per 80 ms frame. The terms are kept in a character trie,
  so any way the model splits a word into pieces matches. Each matching piece earns a bonus of
  1.0, which is taken back if the match fails. The list is reloaded when the file changes and
  sent to the serverless backend in the `x-poodpim-vocabulary` header. An empty list means
  plain greedy decoding.
- **The model's own reading is kept too.** Hypotheses part-way through a hotword carry
  bonus they may lose, and could fill the whole beam: the speech they replaced was then lost
  for good ("ลองถามแชท GPT กับ Gemini ดูก่อนแล้วค่อยเขียนโค้ด" came out as "…กับ Cwindows").
  So besides the 6 best, the beam keeps the 2 best by the model's score alone. With OpenThai2.0, on both sets
  below this lowered CER (tech 24.0 → 23.2%, BA 26.0 → 24.9%) and found more English words
  (63.0 → 65.2%, 50.0 → 51.2%) at no measurable cost in time; beams of 8 or 12 without it
  did less well.
- **Unsure words glow.** Besides its best reading, the beam leaves others: the best by the
  model alone, its 2nd and 3rd, and a greedy decode of the same encoder output. Where they
  disagree with the typed text, the pill shows the words in yellow for a few seconds, and
  menu › Recent offers the other readings; picking one copies the fixed text and can save it
  as a correction. A pick is only offered to be remembered when it is safe as a rule: an
  English word of three letters or more, or a Thai stretch of four letters or more without
  commas. In the prototype (asr-eval lab/ot21) this flagged 10 / 6 / 6% of the text on the user's
  recordings / tech / BA clips, and 53 / 63 / 74% of what it flagged was wrong (11–25% of all
  text is). Voting between the readings didn't
  lower errors: they come from one model and make the same mistakes.
- **Acronyms.** Tech acronyms spelled in Thai are written in Latin ("จีพียู" → "GPU").
- **Corrections.** Replacements applied after decoding, in the app, so with either backend
  (lines `heard, heard = wanted`; started from [assets/corrections.txt](../assets/corrections.txt)).
  Longest match first; Latin words match whole words only; a Latin replacement next to Thai
  letters gets a space. `\n` on the right is a new line and nothing on the right deletes the
  word; both are in the default file, commented out.

Both files start from the defaults, and a copy of the default is kept beside each
(`*.txt.orig`): while a file is unedited it follows newer defaults; once edited it is left
alone.

Measured with asr-eval's prototype of this decoder (lab/ot21, RESULTS.md), as CER after the
app's clean-up on the user's own recordings / 60 tech clips / 36 BA clips:

| Decoding | CER (mine / tech / BA) |
|---|---|
| greedy | 13.71 / 23.86 / 24.71% |
| beam with the vocabulary | 10.73 / 23.65 / 24.69% |
| a bonus of 2.0 per piece (OpenThai2.0's setting) | 13.23 / 25.14 / 26.76% |

- With the vocabulary, the English words found on the user's recordings went from 67% to 78%.
- The bonus of 2.0 pulled in terms that weren't said.
- Short words that sound like Thai ones (LINE ~ "ไลน์") cause false matches, so the default
  list leaves them out. It also leaves out "Facebook", which turned "เฟส", phase, into Facebook.
- The BA clips' subtitles are partly machine-made, so their CER is only good for comparing
  conditions.

## Transcribing a file

Menu › Transcribe a file… and `poodpim transcribe` read the same formats: .wav; AAC, ALAC and
MP3 in .m4a, .mp3, .mp4 and .mov; Opus in .webm, .mkv and .opus (symphonia, plus libopus).
From a video they take the first audio track.

- The file is read a piece at a time (`audio::MediaReader`), ~27 s ahead of the last cut, and
  what was sent is dropped, so memory doesn't grow with the file's length: a 62 min job peaks
  at 1.16 GB footprint for the whole app, against 0.65 GB idle with the model (measured with OpenThai2.0).
- Each part is at most 25 s, as in dictation. One line is written per part as each part is
  done ([src/filejob.rs](../src/filejob.rs)), so Cancel or Quit keeps what was done.
- The output is `<name>.txt` next to the file, `<name> (2).txt` if taken, Downloads if that
  folder can't be written. No file is made if nothing is heard.
- The job stops early on a write error, or when the first 3 parts all fail.
- It always runs on this computer. With the Serverless backend it asks first, then loads the
  downloaded model for the job only and frees it after.
- A file cut off, damaged or with joined streams is read as far as it goes and reported as
  partly read. symphonia won't open a cut-off WebM, Ogg or ffmpeg-written MP4 at all, so those
  are an error. ALAC in .mov isn't found in what ffmpeg writes.
- Words can differ slightly between the same speech in m4a, WebM and ffmpeg-decoded WAV.
  Decoding matches ffmpeg at 51 dB SNR; the model flips borderline words on tiny input changes,
  and no format is consistently better.

## The model

OpenThai2.1 ASR Edge is downloaded once (141 MB: `encoder.onnx` 115 MB, `decoder_joint.onnx`
26 MB, `tokenizer.model`, `meta.json`, `LICENSE`, `NOTICE`). It comes from a fixed revision of
iApp's Hugging Face repo and goes into `$POODPIM_MODEL_DIR` or the per-user data folder:

- macOS: `~/Library/Application Support/poodpim/openthai2.1-asr-edge`
- Windows: `%APPDATA%\poodpim\openthai2.1-asr-edge`

The download carries on where it stopped after a dropped connection or a restart, and each
file is checked against its SHA-256 before use.

- **fp32.** An int8 build halves the download and decodes ~25% faster. In the prototype,
  though, its greedy CER on the user's recordings was 1.55 points worse (13.23 → 14.78%), so
  fp32 ships. The fp32 files also come straight from iApp's repo, unchanged.
- **Tokens** are read from `tokenizer.model` when the model loads, by a small protobuf reader
  ([src/tokenizer.rs](../src/tokenizer.rs)). So no part of the model is built into the app.
- **Moving off OpenThai2.0.** Versions up to 1.0.10 kept OpenThai2.0 ASR Streaming (int8,
  ~1 GB) in `poodpim/openthai-asr`.
  - A newer version that finds only that folder offers the 2.1 download.
  - Once 2.1 has loaded, the app deletes 2.0's files there by name, and then the folder if it
    is empty. Only known 2.0 files are deleted. Links are never followed: a link is removed,
    never what it points to, and if the folder itself is a link nothing in it is touched.
    Any other file stays.
  - With the team server (Lambda) chosen, no 2.1 load comes, so the same delete runs once at
    start instead.
  - Windows won't delete a file that is still open. Such a file is tried again at the next
    start; `.remove-2.0` in the data folder marks that.
- **Licence.** The model is under the OpenThai Community License 1.0. It is free for personal
  use, research and testing, and for commercial use by organisations earning USD 10 million a
  year or less. A larger organisation needs iApp's Enterprise License (sale@iapp.co.th) before
  commercial use. The download prompt says so in one line.

## Serverless backend

| | Local | Serverless (AWS Lambda) |
|---|---|---|
| Where | this computer (~0.4 GB RAM) | Lambda in ap-southeast-7 (the same model) |
| 6 s sentence | ~0.3 s | ~0.9 s warm · first use after ~10 min idle: +13 s cold start |
| Needs | model download (141 MB) | internet, server URL + API key |
| Audio leaves the machine | no | yes (HTTPS to your own AWS account) |

- The app wakes the Lambda as soon as the talk key goes down, so most of a cold start happens
  while you speak.
- One HTTP connection is shared by all requests, so the parts reuse the connection the wake-up
  opened.
- After a part gets no answer, the parts after it are skipped for a while instead of each
  waiting out the timeout.
- Setup, costs and key rotation: [deploy/lambda/README.md](../deploy/lambda/README.md).

## Freeing memory when idle

"Free memory when idle" (off by default) frees the local model (~0.4 GB) after 15 minutes
without dictation. The next press of the talk key records at once and loads the model while
you speak (about 1–3 s), so only a short sentence waits a little longer.

## macOS specifics

- **Permissions.** Grant to PoodPim.app (or to your terminal when running
  `target/release/poodpim`): **Microphone**, asked on first recording, and **Accessibility**,
  to see the talk key in other apps and to send ⌘V. Until Accessibility is granted, the menu's
  top line says so and "Open Accessibility settings…" opens the right page. If it is taken
  away while the app runs, the app notices within a second: a recording in progress finishes,
  text is copied instead of pasted, and the menu shows the same line until it is given back.
  The app is signed with a fixed local certificate, so the permission survives updates.
- **Right ⌥** still reaches the app you're in, so it also types symbols and moves the cursor
  (⌥E for an accent, ⌥← to jump a word). If another key goes down within 0.5 s of pressing it,
  the recording that press started is dropped instead of turning hands-free.
- **Esc** while listening is not passed on to the app you're in.
- **Dialogs** use CFUserNotification (on screen in ~0.12 s); text prompts use osascript, whose
  fields take ⌘V. The file picker is NSOpenPanel, and the app you were in gets the keyboard
  back when it closes.
- **Settings** is a WKWebView ([assets/settings.html](../assets/settings.html)). While it is
  open the app gets a Dock icon and an Edit menu (⌘C / ⌘V in the fields).
- Start at login is a LaunchAgent in `~/Library/LaunchAgents/local.poodpim.app.plist`.
- **PoodPim-mac.pkg** ([scripts/installer/macos](../scripts/installer/macos)) puts the same
  signed PoodPim.app in `/Applications` (only there), after quitting a running copy, then gives
  it to the logged-in user, removes their `~/Applications` copy and opens it. Updates still go
  through the zip and the app's own `install.sh`; the pkg's receipt just goes stale.

## Windows specifics

- **Right Alt** belongs to PoodPim while it runs: other apps never see it, because an Alt
  pressed and released on its own opens the focused app's menu (Office KeyTips). Left Alt is
  unaffected; on keyboard layouts that type with AltGr (Right Alt), AltGr is unavailable.
- **The hook.** Windows can drop a keyboard hook without notice (after sleep, for instance), so
  PoodPim puts its hook in again after the PC wakes and every 30 minutes while idle. The hook
  can't see keys while the screen is locked, a UAC prompt is up or an administrator window is in
  front; if you are holding the talk key then, the app ends the hold after a second.
- **UI.** The pill is a GDI tool window. Settings is WebView2 (built into Windows 11, installed
  with Edge on Windows 10; without it the app offers Microsoft's download page). Server URL /
  API key prompts are InputBox dialogs; alerts are topmost message boxes.
- **Runtime.** The zip ships `DirectML.dll` next to the exe (the prebuilt ONNX Runtime for
  Windows always links it) and needs the Visual C++ runtime, which install.ps1 and the setup
  install when missing.
- Start at login is the `HKCU\…\Run` registry key.
- **PoodPim-windows-setup.exe** ([scripts/installer/windows](../scripts/installer/windows/poodpim.nsi))
  writes what install.ps1 writes: the zip's files in `%LOCALAPPDATA%\Programs\PoodPim` (or the
  folder the app last registered), the Start menu shortcut and the Settings › Apps key. It has no
  uninstaller of its own (Settings › Apps runs `PoodPim.exe --uninstall`), and updates still use
  the zip.

## Source map

| File | What |
|---|---|
| [src/app.rs](../src/app.rs) | tray app, recording state machine, menu, file jobs, local/serverless switch |
| [src/audio.rs](../src/audio.rs) | microphone, resampler, silence trim, reading WAV and media files |
| [src/segment.rs](../src/segment.rs), [src/pipeline.rs](../src/pipeline.rs) | cut at pauses, transcribe while recording |
| [src/features.rs](../src/features.rs) | log-mel features (Slaney mel filters, matches librosa) |
| [src/tokenizer.rs](../src/tokenizer.rs) | the pieces of tokenizer.model (minimal protobuf reader) |
| [src/asr.rs](../src/asr.rs) | ONNX sessions, warm-up, greedy TDT, TDT beam search with hotwords |
| [src/numbers.rs](../src/numbers.rs), [src/corrections.rs](../src/corrections.rs), [src/hotwords.rs](../src/hotwords.rs) | digits, corrections, vocabulary |
| [src/inserter.rs](../src/inserter.rs) | paste and clipboard restore |
| [src/model.rs](../src/model.rs) | model download, data folder, removing OpenThai2.0 |
| [src/filejob.rs](../src/filejob.rs) | Transcribe a file… |
| [src/overlay.rs](../src/overlay.rs) | the pill |
| [src/settings.rs](../src/settings.rs) | the Settings window |
| [src/platform/](../src/platform/) | talk key, paste keystroke and dialogs per OS |
| [src/remote.rs](../src/remote.rs) | client for the serverless backend |
| [src/update.rs](../src/update.rs) | update checks and installs |
| [src/bin/poodpim-lambda.rs](../src/bin/poodpim-lambda.rs) | Lambda handler (`--features lambda`) |
