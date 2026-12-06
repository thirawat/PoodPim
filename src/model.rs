//! Where the speech model (OpenThai2.1 ASR Edge) lives, downloading it from Hugging Face, and
//! removing the model that versions up to 1.0.10 used (OpenThai2.0 ASR Streaming).

use std::path::{Path, PathBuf};

#[cfg(feature = "desktop")]
pub use download::{download, remote_sizes, remove_damaged};

/// The model's licence in one line, for the command line (`poodpim download`). The app's
/// prompt has the same in Thai.
pub const LICENCE_NOTE: &str = "The model is under the OpenThai Community License 1.0 (LICENSE in the model folder): \
free to use, except that an organisation earning over USD 10 million a year needs an Enterprise License \
from iApp (sale@iapp.co.th) to use it commercially.";

/// The speech model's name, for people.
pub const NAME: &str = "OpenThai2.1 ASR Edge";

/// `poodpim --version`: the app's version and the model it uses.
pub fn version_line() -> String {
    format!("poodpim {} ({NAME})", env!("CARGO_PKG_VERSION"))
}

/// The model files the app loads (OpenThai2.1 ASR Edge).
pub const ENCODER: &str = "encoder.onnx";
pub const DECODER: &str = "decoder_joint.onnx";
pub const TOKENIZER: &str = "tokenizer.model";
/// The model's folder in the data folder.
pub const FOLDER: &str = "openthai2.1-asr-edge";
/// What the download weighs, for people (the sizes in `download::FILES` add up to it).
pub const SIZE_TEXT: &str = "141 MB";

/// Download progress for people: "12 / 141 MB".
pub fn progress_text(done: u64, total: u64) -> String {
    format!("{} / {} MB", (done as f64 / 1e6).round(), (total as f64 / 1e6).round())
}
/// Where OpenThai2.0 was kept, in the data folder.
pub const OLD_FOLDER: &str = "openthai-asr";
/// In the data folder while some of OpenThai2.0's files couldn't be deleted (Windows: a file
/// still open); the next start tries again.
pub const OLD_MARKER: &str = ".remove-2.0";
/// OpenThai2.0's files as versions up to 1.0.10 downloaded them (the int8 build, the older
/// fp32 one, the int8 decoder from PoodPim's release, the zip they came in). A partial
/// download of each ends in `.part`.
const OLD_FILES: [&str; 9] = [
    "encoder.int8.onnx",
    "encoder.int8.onnx.data",
    "encoder.onnx",
    "encoder.onnx.data",
    "decoder_joint.onnx",
    "decoder_joint.int8.onnx",
    "tokens.txt",
    "LICENSE",
    "openthai2.0-asr-streaming-int8.asr.zip",
];

#[cfg_attr(not(feature = "desktop"), allow(dead_code))]
/// A fixed revision of iApp's repo: the files PoodPim was measured with (asr-eval lab/ot21),
/// whatever changes there later. download() checks each file's SHA-256.
const REPO_URL: &str = "https://huggingface.co/iapp/OpenThai2.1-ASR-Edge-20261205/resolve/783ff111a86527de0997a4ab9293a4b5fec84096";

/// `$POODPIM_MODEL_DIR`, else `<data dir>/poodpim/openthai2.1-asr-edge`
/// (macOS: ~/Library/Application Support, Windows: %APPDATA%).
pub fn model_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("POODPIM_MODEL_DIR") {
        return PathBuf::from(d);
    }
    app_dir(dirs::data_dir()).join(FOLDER)
}

/// `<base>/poodpim`. The app used to be called thocr: on first use, its old folder
/// (settings and the downloaded model) is renamed to the new name.
pub fn app_dir(base: Option<PathBuf>) -> PathBuf {
    let base = base.unwrap_or_else(|| PathBuf::from("."));
    let dir = base.join("poodpim");
    let old = base.join("thocr");
    if std::fs::symlink_metadata(&dir).is_err() && std::fs::symlink_metadata(&old).is_ok() {
        let _ = std::fs::rename(&old, &dir);
    }
    dir
}

/// Makes sure `dir` (a data folder from `app_dir`) exists. People move it to another drive
/// and leave a link in its place; if what the link points to was deleted, it is made again
/// (the model is then downloaded again). Not when the drive it is on isn't there (an
/// external drive not plugged in): that would make the folder on the internal disk instead.
/// The error says what is wrong, for the user. Ok(Some(where)): the linked folder was made again.
pub fn ensure_dir(dir: &Path) -> Result<Option<PathBuf>, String> {
    let made = std::fs::create_dir_all(dir);
    if dir.is_dir() {
        return Ok(None);
    }
    let is_link = std::fs::symlink_metadata(dir).is_ok_and(|m| m.file_type().is_symlink());
    let target = is_link.then(|| std::fs::read_link(dir).ok()).flatten().map(|t| dir.parent().unwrap_or(dir).join(t));
    let Some(target) = target else {
        let why = made.err().map_or_else(|| "it isn't a folder".to_string(), |e| e.to_string());
        return Err(format!("PoodPim ใช้โฟลเดอร์เก็บข้อมูล {} ไม่ได้ ({why})", dir.display()));
    };
    // The nearest folder on the way that is there. None (Windows: no D:\ at all) or /Volumes
    // (macOS: no /Volumes/<drive>) means the drive itself is missing.
    let present = target.ancestors().skip(1).find(|a| a.is_dir());
    let drive_missing = present.is_none_or(|a| a == Path::new("/Volumes"));
    if drive_missing {
        return Err(format!(
            "โฟลเดอร์เก็บข้อมูลของ PoodPim ({}) เป็นทางลัดไปที่\n{}\nซึ่งตอนนี้ไม่มีอยู่ (ไดรฟ์ไม่ได้เสียบอยู่?)\n\n\
             เสียบไดรฟ์นั้นแล้วเปิด PoodPim ใหม่ หรือลบทางลัดนี้ทิ้งเพื่อเริ่มใหม่ในเครื่อง (ต้องดาวน์โหลดโมเดลอีกครั้ง)",
            dir.display(),
            target.display()
        ));
    }
    std::fs::create_dir_all(&target).map_err(|e| {
        format!("โฟลเดอร์เก็บข้อมูลของ PoodPim ({}) เป็นทางลัดไปที่ {} ซึ่งถูกลบไป และสร้างใหม่ไม่ได้ ({e})", dir.display(), target.display())
    })?;
    Ok(Some(target))
}

/// The files the app loads are all in `dir` (meta.json, LICENSE and NOTICE are downloaded for
/// people, not loaded).
pub fn is_ready(dir: &Path) -> bool {
    [ENCODER, DECODER, TOKENIZER].iter().all(|f| dir.join(f).is_file())
}

/// Whether OpenThai2.0's files are in the data folder `data` (from a version up to 1.0.10).
/// A folder that is a link doesn't count: `remove_old_model` leaves it alone.
pub fn has_old_model(data: &Path) -> bool {
    let old = data.join(OLD_FOLDER);
    !is_link(&old) && OLD_FILES.iter().any(|f| old.join(f).is_file())
}

fn is_link(p: &Path) -> bool {
    std::fs::symlink_metadata(p).is_ok_and(|m| m.file_type().is_symlink())
}

/// What `remove_old_model` did.
#[derive(Debug, PartialEq, Eq)]
pub enum OldModel {
    /// None of OpenThai2.0's files are left.
    Gone,
    /// Some couldn't be deleted (Windows: still open). OLD_MARKER is set for the next start.
    Retry,
    /// Not done: the model in use (`current`) is in OpenThai2.0's folder, or that folder is a
    /// link (to a folder somewhere else, maybe a backup: nothing there is deleted).
    Skipped,
}

/// Deletes OpenThai2.0's files from `<data>/openthai-asr` by name, and the folder if that
/// leaves it empty. Anything else in the folder stays, and so does the folder then.
/// - A file that is a link is removed as a link; what it points to stays.
/// - If the folder itself is a link, nothing is deleted: links are never followed.
/// - Nothing is deleted when the model in use (`current`) is in that folder: 2.0 and 2.1
///   share file names (decoder_joint.onnx, LICENSE).
///
/// A failed delete leaves `<data>/.remove-2.0`, so that the next start tries again. Once
/// everything is gone, the marker goes too.
pub fn remove_old_model(data: &Path, current: &Path) -> OldModel {
    let old = data.join(OLD_FOLDER);
    let marker = data.join(OLD_MARKER);
    let same = match (old.canonicalize(), current.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => old == current,
    };
    if same || is_link(&old) {
        let _ = std::fs::remove_file(&marker);
        return OldModel::Skipped;
    }
    let mut failed = false;
    for name in OLD_FILES {
        for f in [name.to_string(), format!("{name}.part")] {
            let p = old.join(&f);
            let Ok(meta) = std::fs::symlink_metadata(&p) else { continue };
            if meta.is_dir() {
                continue; // a folder with that name isn't one of 2.0's files
            }
            match std::fs::remove_file(&p) {
                Ok(()) => eprintln!("removed OpenThai2.0's {}", p.display()),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    eprintln!("can't remove {}: {e}", p.display());
                    failed = true;
                }
            }
        }
    }
    // The folder itself, if it is a real one (not a link) and now empty.
    if std::fs::symlink_metadata(&old).is_ok_and(|m| m.is_dir()) {
        let _ = std::fs::remove_dir(&old);
    }
    if failed {
        let _ = std::fs::write(&marker, b"");
        OldModel::Retry
    } else {
        let _ = std::fs::remove_file(&marker);
        OldModel::Gone
    }
}

#[cfg(feature = "desktop")]
mod download {
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use sha2::{Digest, Sha256};

use super::{DECODER, ENCODER, REPO_URL, TOKENIZER, is_ready};

/// The files to download from the pinned revision in `REPO_URL`: (name in the model folder,
/// path in the repo, size, SHA-256). Never ctc.onnx: the app uses the TDT head only.
pub(super) const FILES: [(&str, &str, u64, &str); 6] = [
    (ENCODER, "onnx/encoder.onnx", 115_283_854, "8a0ea0e3d1b840b69cbc2feeabbf00e11a7c15ca9acc5928b88788cdaa7917e1"),
    (DECODER, "onnx/decoder_joint.onnx", 25_941_828, "e6639872668e2707c9af28f59abca759940e5b5d308972df3fa077d25456c9e2"),
    (TOKENIZER, "onnx/tokenizer.model", 41_929, "c822212df292d1f21ed12733a45e5c6dc646e9cb566026f88f47ec7827b6f3a6"),
    ("meta.json", "onnx/meta.json", 441, "22a041ce7206149c640053c78f77f450bf4eea01fe0b26c244e3e8d884fa143c"),
    ("LICENSE", "LICENSE", 8_308, "ca77173c071044fa3b827c105e55da74207a28c4ff393795a1e5a908ee993462"),
    ("NOTICE", "NOTICE", 1_430, "259104b007d67cde08eba9b3a18472202083025eb6947d23f5f6f4c00d38d0b8"),
];
/// Tries per file. Each try carries on from the bytes already saved.
const ATTEMPTS: u32 = 6;
/// Tries per file in all, however much each one gets: a server that sends a little and then
/// drops the connection, again and again, can't keep a download going for ever.
const MAX_TRIES: u32 = 100;
/// No bytes for this long: the connection is stuck, start a new one (resuming).
const STALL: Duration = Duration::from_secs(45);

/// Downloads the model (141 MB). `progress(done_bytes, total_bytes)` is called as it goes.
/// An interrupted download carries on where it stopped (also after quitting the app), and
/// every file is checked against its SHA-256 before it is used. A file already there is
/// checked too (about 0.5 s for the model, only here, never at start), and downloaded again
/// if it was damaged on disk.
pub fn download(dir: &Path, progress: &dyn Fn(u64, u64)) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let total: u64 = FILES.iter().map(|f| f.2).sum();
    let mut done = 0u64;
    for (name, remote, size, sha) in FILES {
        let dest = dir.join(name);
        if !have_good_copy(&dest, size, sha)? {
            fetch(REPO_URL, remote, &dest, size, sha, &|n| progress(done + n, total))?;
        }
        done += size;
    }
    if !is_ready(dir) {
        return Err(anyhow!("model files missing after download in {}", dir.display()));
    }
    Ok(())
}

/// Whether `dest` is there whole, with the right SHA-256. One of the right size that isn't
/// (damaged on disk after the download; every load would fail) is deleted.
fn have_good_copy(dest: &Path, size: u64, sha256: &str) -> Result<bool> {
    if !(dest.is_file() && dest.metadata()?.len() == size) {
        return Ok(false);
    }
    if sha256_of(dest)? == sha256 {
        return Ok(true);
    }
    eprintln!("{} is damaged: deleted", dest.display());
    std::fs::remove_file(dest)?;
    Ok(false)
}

/// After the model failed to load with all its files there: checks the files the app loads
/// against their SHA-256 and deletes the damaged ones, so that `is_ready` is false and the
/// download is offered again. Returns the names deleted. Hashes the model (about 0.5 s): call
/// it off the event loop, once per failed load.
pub fn remove_damaged(dir: &Path) -> Result<Vec<&'static str>> {
    let loaded: Vec<_> = FILES.iter().filter(|f| [ENCODER, DECODER, TOKENIZER].contains(&f.0)).map(|f| (f.0, f.2, f.3)).collect();
    remove_damaged_of(dir, &loaded)
}

/// `remove_damaged` for `files`: (name, size, SHA-256). A file that isn't there is left to the
/// download; one of the wrong size or with the wrong SHA-256 is deleted.
fn remove_damaged_of(dir: &Path, files: &[(&'static str, u64, &str)]) -> Result<Vec<&'static str>> {
    let mut gone = Vec::new();
    for &(name, size, sha) in files {
        let path = dir.join(name);
        if !path.is_file() || have_good_copy(&path, size, sha)? {
            continue;
        }
        // have_good_copy deleted a damaged copy of the right size; one of another size goes here.
        if path.exists() {
            eprintln!("{} is the wrong size: deleted", path.display());
            std::fs::remove_file(&path)?;
        }
        gone.push(name);
    }
    Ok(gone)
}

/// When `fetch` stops trying.
#[derive(Default)]
struct Tries {
    /// Tries in a row that got nothing (a try that saved some of the file sets it back to 1).
    attempt: u32,
    /// Whole copies with the wrong SHA-256.
    damaged: u32,
    /// All tries.
    total: u32,
}

impl Tries {
    fn go_on(&self) -> bool {
        self.attempt < ATTEMPTS && self.damaged < 2 && self.total < MAX_TRIES
    }

    /// A try that failed. Tries that got some of the file (`progressed`) don't count against
    /// ATTEMPTS: a connection that keeps dropping still gets there. They count against MAX_TRIES.
    fn failed(&mut self, progressed: bool) {
        self.total += 1;
        self.attempt = if progressed { 1 } else { self.attempt + 1 };
    }

    /// A whole copy whose SHA-256 is wrong: it is downloaded once more from the start; a
    /// second bad copy is an error.
    fn damaged(&mut self) {
        self.total += 1;
        self.damaged += 1;
        self.attempt += 1;
    }
}

/// HTTP client using the OS TLS stack (Security.framework / SChannel): no C toolchain needed to cross-build.
fn agent() -> ureq::Agent {
    use ureq::tls::{TlsConfig, TlsProvider};
    ureq::Agent::config_builder()
        .tls_config(TlsConfig::builder().provider(TlsProvider::NativeTls).build())
        .timeout_resolve(Some(Duration::from_secs(30)))
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_per_read(Some(STALL))
        .build()
        .new_agent()
}

/// Remote file sizes, without downloading (for `poodpim download --check`).
pub fn remote_sizes() -> Result<Vec<(&'static str, u64)>> {
    FILES.iter().map(|&(name, remote, _, _)| Ok((name, remote_size(REPO_URL, remote)?))).collect()
}

fn remote_size(base: &str, file: &str) -> Result<u64> {
    let resp = agent().head(&format!("{base}/{file}")).call()?;
    let h = resp.headers();
    let v = h.get("x-linked-size").or_else(|| h.get("content-length")).ok_or_else(|| anyhow!("no size"))?;
    Ok(v.to_str()?.parse()?)
}

/// Downloads `file` to `dest` through `<dest>.part`, retrying and resuming, then checks it.
fn fetch(base: &str, file: &str, dest: &Path, size: u64, sha256: &str, progress: &dyn Fn(u64)) -> Result<()> {
    let part = part_path(dest);
    let mut last_err = None;
    let mut tries = Tries::default();
    let saved = || part.metadata().map(|m| m.len()).unwrap_or(0);
    while tries.go_on() {
        let before = saved();
        if tries.attempt > 0 {
            let wait = Duration::from_secs(2u64 << tries.attempt.min(4)); // 4, 8, 16, 32, 32 s
            eprintln!("download {file}: retrying in {} s ({:#})", wait.as_secs(), last_err.as_ref().unwrap());
            std::thread::sleep(wait);
        }
        match fetch_once(base, file, &part, size, progress) {
            Ok(()) => {
                let got = sha256_of(&part)?;
                if got == sha256 {
                    std::fs::rename(&part, dest)?;
                    return Ok(());
                }
                let _ = std::fs::remove_file(&part);
                tries.damaged();
                last_err = Some(anyhow!("{file} is damaged (SHA-256 {got}, expected {sha256})"));
            }
            Err(e) => {
                last_err = Some(e);
                tries.failed(saved() > before);
            }
        }
    }
    Err(last_err.unwrap().context(format!("downloading {file}")))
}

fn part_path(dest: &Path) -> PathBuf {
    let mut name = dest.file_name().unwrap_or_default().to_os_string();
    name.push(".part");
    dest.with_file_name(name)
}

/// One request: asks for the bytes after those already in `part` and appends them.
fn fetch_once(base: &str, file: &str, part: &Path, size: u64, progress: &dyn Fn(u64)) -> Result<()> {
    let mut have = part.metadata().map(|m| m.len()).unwrap_or(0);
    if have > size {
        std::fs::remove_file(part)?;
        have = 0;
    }
    if have == size {
        progress(have);
        return Ok(());
    }
    let mut req = agent().get(&format!("{base}/{file}"));
    if have > 0 {
        req = req.header("Range", format!("bytes={have}-"));
    }
    let resp = req.call()?;
    // 206 = the rest of the file, from where we asked (checked); anything else = all of it.
    let resumed = resp.status().as_u16() == 206
        && resp.headers().get("content-range").and_then(|v| v.to_str().ok()).is_some_and(|v| v.starts_with(&format!("bytes {have}-")));
    if !resumed {
        have = 0;
    }
    let mut out = OpenOptions::new().create(true).write(true).append(resumed).truncate(!resumed).open(part)?;
    let mut reader = resp.into_body().into_with_config().limit(size).reader();
    let mut buf = vec![0u8; 1 << 20];
    let mut n = have;
    progress(n);
    loop {
        let k = reader.read(&mut buf).context("connection lost")?;
        if k == 0 {
            break;
        }
        out.write_all(&buf[..k])?;
        n += k as u64;
        progress(n);
    }
    out.flush()?;
    if n != size {
        bail!("got {n} of {size} bytes");
    }
    Ok(())
}

fn sha256_of(path: &Path) -> Result<String> {
    let mut f = File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let k = f.read(&mut buf)?;
        if k == 0 {
            break;
        }
        h.update(&buf[..k]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

#[cfg(test)]
mod tests {
    use super::{DECODER, ENCODER, MAX_TRIES, TOKENIZER, Tries, have_good_copy, is_ready, remove_damaged, remove_damaged_of, sha256_of};
    use crate::model::{NAME, version_line};

    #[test]
    fn version_line_names_the_version_and_the_model() {
        assert_eq!(version_line(), format!("poodpim {} (OpenThai2.1 ASR Edge)", env!("CARGO_PKG_VERSION")));
        assert_eq!(NAME, "OpenThai2.1 ASR Edge");
    }

    #[test]
    fn a_download_that_keeps_getting_somewhere_still_ends() {
        let mut tries = Tries::default();
        let mut n = 0;
        while tries.go_on() {
            tries.failed(true); // some bytes every time, never the whole file
            n += 1;
        }
        assert_eq!(n, MAX_TRIES);
    }

    #[test]
    fn tries_that_get_nowhere_end_sooner() {
        let mut tries = Tries::default();
        let mut n = 0;
        while tries.go_on() {
            tries.failed(false);
            n += 1;
        }
        assert_eq!(n, super::ATTEMPTS);
        let mut tries = Tries::default();
        tries.damaged();
        assert!(tries.go_on(), "one bad copy: once more");
        tries.damaged();
        assert!(!tries.go_on(), "a second bad copy is an error");
    }

    #[test]
    fn a_file_of_the_right_size_is_checked_and_a_damaged_one_goes() {
        let d = std::env::temp_dir().join(format!("poodpim-download-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let f = d.join("encoder.onnx");
        std::fs::write(&f, b"good bytes").unwrap();
        let sha = sha256_of(&f).unwrap();
        assert!(have_good_copy(&f, 10, &sha).unwrap());
        assert!(f.exists());
        assert!(!have_good_copy(&f, 11, &sha).unwrap(), "another size: fetched again");
        std::fs::write(&f, b"bad! bytes").unwrap(); // same size, damaged on disk
        assert!(!have_good_copy(&f, 10, &sha).unwrap());
        assert!(!f.exists(), "the damaged copy is deleted, so that it is downloaded again");
        assert!(!have_good_copy(&f, 10, &sha).unwrap(), "not there");
        let _ = std::fs::remove_dir_all(&d);
    }

    fn temp(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("poodpim-damaged-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn after_a_failed_load_only_damaged_files_go() {
        let d = temp("some");
        for (f, bytes) in [("good", "good bytes"), ("flipped", "bad! bytes"), ("short", "short"), ("mine.txt", "x")] {
            std::fs::write(d.join(f), bytes).unwrap();
        }
        let good = sha256_of(&d.join("good")).unwrap();
        let files = [("good", 10, good.as_str()), ("flipped", 10, good.as_str()), ("short", 10, good.as_str()), ("missing", 10, good.as_str())];
        assert_eq!(remove_damaged_of(&d, &files).unwrap(), ["flipped", "short"]);
        assert!(d.join("good").exists() && d.join("mine.txt").exists());
        assert!(!d.join("flipped").exists() && !d.join("short").exists(), "damaged copies go, of any size");
        assert_eq!(remove_damaged_of(&d, &files).unwrap(), Vec::<&str>::new(), "nothing left to delete");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_damaged_model_is_no_longer_ready() {
        let d = temp("model");
        for f in [ENCODER, DECODER, TOKENIZER, "meta.json"] {
            std::fs::write(d.join(f), b"not the model").unwrap();
        }
        assert!(is_ready(&d));
        let mut gone = remove_damaged(&d).unwrap();
        gone.sort();
        assert_eq!(gone, [DECODER, ENCODER, TOKENIZER], "only the files the app loads are checked");
        assert!(!is_ready(&d), "so the download is offered again");
        assert!(d.join("meta.json").exists());
        let _ = std::fs::remove_dir_all(&d);
    }
}
}

#[cfg(test)]
mod tests {
    use super::{OLD_FOLDER, OLD_MARKER, OldModel, ensure_dir, has_old_model, is_ready, remove_old_model};
    use std::path::PathBuf;

    fn temp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("poodpim-model-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn makes_the_folder() {
        let d = temp("plain");
        ensure_dir(&d.join("poodpim")).unwrap();
        assert!(d.join("poodpim").is_dir());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[cfg(unix)]
    #[test]
    fn a_link_to_a_deleted_folder_gets_the_folder_back() {
        // As on the user's Mac: the folder the link went to was deleted with its parent.
        let d = temp("deleted");
        let link = d.join("poodpim");
        let target = d.join("offload/model-cache/poodpim");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert_eq!(ensure_dir(&link).unwrap(), Some(target.clone()));
        assert!(target.is_dir() && link.is_dir());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[cfg(unix)]
    #[test]
    fn a_link_to_a_deleted_folder_at_the_top_of_a_drive_gets_it_back() {
        // Like D:\PoodPim on Windows: the folder above the target is the drive's top.
        let d = temp("top");
        let link = d.join("poodpim");
        let target = d.join("PoodPim data");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert_eq!(ensure_dir(&link).unwrap(), Some(target.clone()));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[cfg(unix)]
    #[test]
    fn a_link_to_a_drive_that_isnt_there_is_an_error() {
        let d = temp("unplugged");
        let link = d.join("poodpim");
        std::os::unix::fs::symlink("/Volumes/poodpim-no-such-drive/data/poodpim", &link).unwrap();
        let e = ensure_dir(&link).unwrap_err();
        assert!(e.contains("/Volumes/poodpim-no-such-drive/data/poodpim"), "{e}");
        assert!(!std::path::Path::new("/Volumes/poodpim-no-such-drive").exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A data folder whose OpenThai2.0 folder holds `files`.
    fn data_with_old(name: &str, files: &[&str]) -> PathBuf {
        let d = temp(name);
        std::fs::create_dir_all(d.join(OLD_FOLDER)).unwrap();
        for f in files {
            std::fs::write(d.join(OLD_FOLDER).join(f), b"x").unwrap();
        }
        d
    }

    fn new_dir(d: &std::path::Path) -> PathBuf {
        d.join("openthai2.1-asr-edge")
    }

    #[test]
    fn ready_needs_the_21_files() {
        let d = temp("ready");
        for f in ["decoder_joint.onnx", "tokens.txt", "encoder.int8.onnx"] {
            std::fs::write(d.join(f), b"x").unwrap();
        }
        assert!(!is_ready(&d), "OpenThai2.0's files are not 2.1");
        for f in [super::ENCODER, super::TOKENIZER] {
            std::fs::write(d.join(f), b"x").unwrap();
        }
        assert!(is_ready(&d));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn removes_only_old_model_files() {
        let d = data_with_old("known", &["encoder.int8.onnx", "encoder.int8.onnx.data", "tokens.txt", "decoder_joint.onnx.part", "my notes.txt"]);
        assert!(has_old_model(&d));
        assert_eq!(remove_old_model(&d, &new_dir(&d)), OldModel::Gone);
        let left: Vec<String> = std::fs::read_dir(d.join(OLD_FOLDER)).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        assert_eq!(left, ["my notes.txt"], "an unknown file stays, and so does its folder");
        assert!(!has_old_model(&d));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn an_emptied_folder_goes_too() {
        let d = data_with_old("empty", &["encoder.int8.onnx", "decoder_joint.int8.onnx", "LICENSE"]);
        assert_eq!(remove_old_model(&d, &new_dir(&d)), OldModel::Gone);
        assert!(!d.join(OLD_FOLDER).exists() && !d.join(OLD_MARKER).exists());
        assert_eq!(remove_old_model(&d, &new_dir(&d)), OldModel::Gone, "nothing left: nothing to do");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn never_in_the_folder_in_use() {
        let d = data_with_old("current", &["decoder_joint.onnx", "LICENSE"]);
        assert_eq!(remove_old_model(&d, &d.join(OLD_FOLDER)), OldModel::Skipped);
        assert!(d.join(OLD_FOLDER).join("decoder_joint.onnx").exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[cfg(unix)]
    #[test]
    fn a_link_is_removed_not_what_it_points_to() {
        let d = data_with_old("link", &[]);
        std::fs::write(d.join("precious.onnx"), b"x").unwrap();
        std::os::unix::fs::symlink(d.join("precious.onnx"), d.join(OLD_FOLDER).join("encoder.onnx")).unwrap();
        assert_eq!(remove_old_model(&d, &new_dir(&d)), OldModel::Gone);
        assert!(d.join("precious.onnx").exists(), "the link's target stays");
        assert!(std::fs::symlink_metadata(d.join(OLD_FOLDER).join("encoder.onnx")).is_err(), "the link is gone");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[cfg(unix)]
    #[test]
    fn a_linked_folder_is_left_alone() {
        let d = temp("linked-folder");
        let target = d.join("elsewhere/openthai-asr");
        std::fs::create_dir_all(&target).unwrap();
        std::fs::write(target.join("tokens.txt"), b"x").unwrap();
        std::fs::write(target.join("keep.txt"), b"x").unwrap();
        std::os::unix::fs::symlink(&target, d.join(OLD_FOLDER)).unwrap();
        std::fs::write(d.join(OLD_MARKER), b"").unwrap();
        assert!(!has_old_model(&d), "no upgrade prompt that promises a delete");
        assert_eq!(remove_old_model(&d, &new_dir(&d)), OldModel::Skipped);
        assert!(target.join("tokens.txt").exists(), "links are never followed");
        assert!(target.join("keep.txt").exists());
        assert!(!d.join(OLD_MARKER).exists(), "no retry for a folder that is left alone");
        assert!(std::fs::symlink_metadata(d.join(OLD_FOLDER)).unwrap().file_type().is_symlink(), "the link stays");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[cfg(unix)]
    #[test]
    fn a_failed_delete_is_tried_again_later() {
        use std::os::unix::fs::PermissionsExt;
        let d = data_with_old("retry", &["tokens.txt"]);
        let old = d.join(OLD_FOLDER);
        std::fs::set_permissions(&old, std::fs::Permissions::from_mode(0o555)).unwrap();
        assert_eq!(remove_old_model(&d, &new_dir(&d)), OldModel::Retry);
        assert!(d.join(OLD_MARKER).exists());
        std::fs::set_permissions(&old, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(remove_old_model(&d, &new_dir(&d)), OldModel::Gone);
        assert!(!d.join(OLD_MARKER).exists() && !old.exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn download_progress_for_people() {
        assert_eq!(super::progress_text(12_400_000, 141_277_790), "12 / 141 MB");
    }

    #[cfg(feature = "desktop")]
    #[test]
    fn the_size_people_see_is_the_download() {
        let total: u64 = super::download::FILES.iter().map(|f| f.2).sum();
        assert_eq!(format!("{} MB", (total as f64 / 1e6).round()), super::SIZE_TEXT);
    }
}
