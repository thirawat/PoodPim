//! Updates and uninstalling: checks GitHub Releases for a newer version and installs it, or
//! removes the app. macOS runs the scripts bundled in PoodPim.app/Contents/Resources (the
//! same install.sh / uninstall.sh people run from Terminal); Windows does it all in-process,
//! without PowerShell (see `install`).

use std::path::PathBuf;
use std::time::Duration;

#[allow(unused_imports)]
use anyhow::{Context, Result, anyhow, bail};
use serde::Deserialize;

const REPO: &str = "thirawat/PoodPim";
pub const CURRENT: &str = env!("CARGO_PKG_VERSION");

/// `1.2.3` → (1, 2, 3, 1, 0); `1.2.3-rc.4` → (1, 2, 3, 0, 4): a release candidate sorts
/// before its release. Other shapes are not understood (None).
fn parse(v: &str) -> Option<(u64, u64, u64, u64, u64)> {
    let v = v.trim().trim_start_matches('v');
    let (core, pre) = match v.split_once('-') {
        Some((c, p)) => (c, Some(p)),
        None => (v, None),
    };
    let nums: Vec<u64> = core.split('.').map(|x| x.parse().ok()).collect::<Option<_>>()?;
    let [a, b, c] = nums[..] else { return None };
    match pre {
        None => Some((a, b, c, 1, 0)),
        Some(p) => Some((a, b, c, 0, p.strip_prefix("rc.")?.parse().ok()?)),
    }
}

pub fn is_newer(candidate: &str, current: &str) -> bool {
    matches!((parse(candidate), parse(current)), (Some(a), Some(b)) if a > b)
}

#[derive(Deserialize)]
struct Release {
    tag_name: String,
    #[serde(default)]
    draft: bool,
}

fn get(url: &str) -> Result<String> {
    use ureq::tls::{TlsConfig, TlsProvider};
    let agent = ureq::Agent::config_builder()
        .tls_config(TlsConfig::builder().provider(TlsProvider::NativeTls).build())
        .timeout_global(Some(Duration::from_secs(20)))
        .build()
        .new_agent();
    let mut resp = agent
        .get(url)
        .header("accept", "application/vnd.github+json")
        .header("user-agent", &format!("PoodPim/{CURRENT}"))
        .call()
        .with_context(|| format!("contacting {url}"))?;
    Ok(resp.body_mut().read_to_string()?)
}

/// The newest release tag on GitHub. A release candidate also counts release candidates, so
/// testers move rc.1 → rc.2 → the release; a release only looks at releases.
pub fn latest() -> Result<String> {
    let tags: Vec<String> = if parse(CURRENT).is_some_and(|v| v.3 == 0) {
        let all: Vec<Release> = serde_json::from_str(&get(&format!("https://api.github.com/repos/{REPO}/releases?per_page=30"))?)?;
        all.into_iter().filter(|r| !r.draft).map(|r| r.tag_name).collect()
    } else {
        let r: Release = serde_json::from_str(&get(&format!("https://api.github.com/repos/{REPO}/releases/latest"))?)?;
        vec![r.tag_name]
    };
    tags.into_iter().filter_map(|t| parse(&t).map(|v| (v, t))).max().map(|(_, t)| t).ok_or_else(|| anyhow!("no releases found"))
}

/// A newer version's tag, if there is one.
pub fn check() -> Result<Option<String>> {
    let tag = latest()?;
    Ok(is_newer(&tag, CURRENT).then_some(tag))
}

/// Where this copy is installed: PoodPim.app on macOS (when it carries install.sh), the folder
/// holding PoodPim.exe on Windows. None for a bare binary such as a dev build.
fn installed() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    if cfg!(target_os = "macos") {
        let app = exe.parent()?.parent()?.parent()?;
        app.join("Contents/Resources/install.sh").is_file().then(|| app.to_path_buf())
    } else {
        // Release builds are PoodPim.exe; `cargo build` makes poodpim.exe.
        (exe.file_name()? == "PoodPim.exe").then(|| exe.parent().map(|d| d.to_path_buf()))?
    }
}

/// Whether this copy can update or uninstall itself.
pub fn supported() -> bool {
    installed().is_some()
}

/// Installs release `tag`; the caller then calls `restart()` and quits.
///
/// macOS: starts the bundled install.sh, which waits for this app to quit, checks the new app's
/// signature, swaps it in and opens it. Windows: downloads the zip, checks it and puts the new
/// files in place itself (this can take a while; call it off the event loop). No scripts on
/// Windows: an unsigned exe starting hidden PowerShell that downloads and runs programs is what
/// antivirus behaviour engines block (Norton: IDP.HEUR.26).
pub fn install(tag: &str) -> Result<()> {
    let place = installed().ok_or_else(|| anyhow!("this copy was not installed with the installer"))?;
    #[cfg(target_os = "macos")]
    {
        if place.to_string_lossy().contains("/AppTranslocation/") {
            // macOS ran the app from a temporary read-only copy (opened straight from a download).
            bail!("ย้าย PoodPim.app ไปไว้ในโฟลเดอร์ Applications ก่อน แล้วเปิดใหม่");
        }
        mac::run_script(&place, "install.sh", &[], &[("POODPIM_VERSION", tag)], "update.log")
    }
    #[cfg(windows)]
    {
        win::install(&place, tag)
    }
}

/// After `install`: starts the new version (Windows; on macOS install.sh opens it).
pub fn restart() -> Result<()> {
    #[cfg(windows)]
    {
        let place = installed().ok_or_else(|| anyhow!("not installed"))?;
        std::process::Command::new(place.join("PoodPim.exe"))
            .env(UPDATED_ENV, "1")
            .current_dir(&place)
            .spawn()
            .context("starting the new version")?;
    }
    Ok(())
}

/// Set for the copy started by `restart()`: it waits for the old one to let go of the
/// single-instance lock instead of reporting "already running".
pub const UPDATED_ENV: &str = "POODPIM_UPDATED";

/// Removes PoodPim: the app, start at login, settings and, with `delete_model`, the model.
/// macOS: starts the bundled uninstall.sh, which waits for this app to quit. Windows: done
/// here; files Windows won't delete while this process runs are moved to the temp folder.
/// The caller quits afterwards. Windows may return a note for people: the model was to go,
/// but its folder is a link, so only the link went (macOS: uninstall.sh says so in its log).
pub fn uninstall(delete_model: bool) -> Result<Option<String>> {
    let place = installed().ok_or_else(|| anyhow!("this copy was not installed with the installer"))?;
    #[cfg(target_os = "macos")]
    {
        let model = if delete_model { "--model" } else { "--keep-model" };
        mac::run_script(&place, "uninstall.sh", &["--yes", model], &[], "uninstall.log").map(|()| None)
    }
    #[cfg(windows)]
    {
        win::uninstall(&place, delete_model)
    }
}

/// What to tell people once the uninstall is done, with `uninstall`'s note if there is one.
#[cfg(windows)]
pub fn done_text(note: Option<&str>) -> String {
    match note {
        Some(n) => format!("ลบ PoodPim ออกจากเครื่องแล้ว\n\n{n}"),
        None => "ลบ PoodPim ออกจากเครื่องแล้ว".into(),
    }
}

/// At launch (Windows): deletes the previous version's files that an update renamed to
/// `*.old` because they were in use, and keeps the Settings > Apps entry pointing at this copy
/// (an update made by an older version's installer script may have left it pointing at a
/// script that no longer ships).
pub fn clean_up_after_update() {
    #[cfg(windows)]
    if let Some(place) = installed() {
        win::remove_old_files(&place);
        win::register(&place, CURRENT);
    }
}

#[cfg(target_os = "macos")]
mod mac {
    use std::path::Path;

    use anyhow::{Context, Result, anyhow};

    /// Runs a bundled script detached from this app (it must outlive it), logging to a file.
    /// `POODPIM_APP` tells it which installed copy to work on.
    pub fn run_script(app: &Path, name: &str, args: &[&str], env: &[(&str, &str)], log: &str) -> Result<()> {
        use std::os::unix::process::CommandExt;
        let script = app.join("Contents/Resources").join(name);
        let logs = crate::platform::log_dir().ok_or_else(|| anyhow!("no folder for logs"))?;
        std::fs::create_dir_all(&logs)?;
        let out = std::fs::File::create(logs.join(log))?;
        std::process::Command::new("/bin/sh")
            .arg(&script)
            .args(args)
            .env("POODPIM_APP", app)
            .envs(env.iter().copied())
            .current_dir(std::env::temp_dir())
            .stdin(std::process::Stdio::null())
            .stdout(out.try_clone()?)
            .stderr(out)
            .process_group(0) // keeps running after this app quits
            .spawn()
            .with_context(|| format!("starting {name}"))?;
        Ok(())
    }
}

/// The platform-independent half of the Windows update (also built for tests on any OS).
#[cfg(any(windows, test))]
mod files {
    use std::io::{Cursor, Read};
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    use anyhow::{Context, Result, anyhow, bail};
    use sha2::{Digest, Sha256};

    use super::{CURRENT, REPO};

    fn download(url: &str) -> Result<Vec<u8>> {
        use ureq::tls::{TlsConfig, TlsProvider};
        let agent = ureq::Agent::config_builder()
            .tls_config(TlsConfig::builder().provider(TlsProvider::NativeTls).build())
            .timeout_global(Some(Duration::from_secs(15 * 60)))
            .build()
            .new_agent();
        let mut resp = agent
            .get(url)
            .header("user-agent", &format!("PoodPim/{CURRENT}"))
            .call()
            .with_context(|| format!("downloading {url}"))?;
        Ok(resp.body_mut().with_config().limit(200 * 1024 * 1024).read_to_vec()?)
    }

    /// Downloads the Windows zip of release `tag` and checks its SHA-256 against the `.sha256`
    /// published with it.
    pub fn download_release(tag: &str) -> Result<Vec<u8>> {
        let version = tag.trim_start_matches('v');
        let name = format!("PoodPim-{version}-windows.zip");
        let base = format!("https://github.com/{REPO}/releases/download/{tag}");
        let zip = download(&format!("{base}/{name}"))?;
        let sums = String::from_utf8(download(&format!("{base}/{name}.sha256"))?)?;
        let expected = sums.split_whitespace().next().ok_or_else(|| anyhow!("empty checksum file"))?;
        let actual: String = Sha256::digest(&zip).iter().map(|b| format!("{b:02x}")).collect();
        if !actual.eq_ignore_ascii_case(expected) {
            bail!("the download is damaged (checksum mismatch)");
        }
        Ok(zip)
    }

    /// Unpacks `zip` next to `dir` and moves each file in. Files in use (the running exe, its
    /// DLLs) can't be overwritten but can be renamed: they become `*.old`, deleted on the next
    /// start. If a file can't be moved in, the ones already replaced are put back.
    pub fn put_in_place(zip: &[u8], dir: &Path) -> Result<()> {
        let parent = dir.parent().ok_or_else(|| anyhow!("no parent folder"))?;
        let stage = parent.join(format!(".PoodPim-update-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&stage);
        std::fs::create_dir_all(&stage).context("creating the update folder")?;
        let result = unpack_and_swap(zip, &stage, dir);
        let _ = std::fs::remove_dir_all(&stage);
        result
    }

    fn unpack_and_swap(zip: &[u8], stage: &Path, dir: &Path) -> Result<()> {
        let mut archive = zip::ZipArchive::new(Cursor::new(zip)).context("reading the update")?;
        let mut files = Vec::new();
        for i in 0..archive.len() {
            let mut entry = archive.by_index(i)?;
            let path = entry.enclosed_name().ok_or_else(|| anyhow!("unsafe path in the update"))?;
            // Everything sits in a top-level PoodPim/ folder; the files are flat.
            let Ok(rel) = path.strip_prefix("PoodPim") else { bail!("unexpected file {} in the update", path.display()) };
            if entry.is_dir() || rel.as_os_str().is_empty() {
                continue;
            }
            if rel.components().count() != 1 {
                bail!("unexpected folder {} in the update", rel.display());
            }
            let mut data = Vec::with_capacity(entry.size() as usize);
            entry.read_to_end(&mut data)?;
            std::fs::write(stage.join(rel), data)?;
            files.push(rel.to_path_buf());
        }
        if !files.iter().any(|f| f.as_os_str() == "PoodPim.exe") {
            bail!("PoodPim.exe is missing from the update");
        }

        let mut replaced: Vec<(PathBuf, Option<PathBuf>)> = Vec::new();
        for f in &files {
            let target = dir.join(f);
            let old = old_name(&target);
            let _ = std::fs::remove_file(&old);
            let moved_old = if target.exists() {
                match std::fs::rename(&target, &old) {
                    Ok(()) => Some(old),
                    Err(e) => {
                        roll_back(&replaced);
                        return Err(anyhow!("can't replace {}: {e}", target.display()));
                    }
                }
            } else {
                None
            };
            if let Err(e) = std::fs::rename(stage.join(f), &target) {
                if let Some(o) = &moved_old {
                    let _ = std::fs::rename(o, &target);
                }
                roll_back(&replaced);
                return Err(anyhow!("can't put {} in place: {e}", target.display()));
            }
            replaced.push((target, moved_old));
        }
        Ok(())
    }

    fn roll_back(replaced: &[(PathBuf, Option<PathBuf>)]) {
        for (target, old) in replaced.iter().rev() {
            let _ = std::fs::remove_file(target);
            if let Some(o) = old {
                let _ = std::fs::rename(o, target);
            }
        }
    }

    fn old_name(path: &Path) -> PathBuf {
        let mut s = path.as_os_str().to_owned();
        s.push(".old");
        PathBuf::from(s)
    }

    pub fn remove_old_files(dir: &Path) {
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        for e in entries.flatten() {
            if e.path().extension().is_some_and(|x| x == "old") {
                let _ = std::fs::remove_file(e.path());
            }
        }
    }

    /// Deletes what it can (a file in use, like this run's log, stays). A link is removed as a
    /// link and never followed: what it points to (a model moved to another drive, say) stays.
    pub fn remove_all_you_can(path: &Path) {
        let Ok(meta) = std::fs::symlink_metadata(path) else { return };
        if is_link(&meta) {
            // A link to a folder (Windows: also a junction) goes with remove_dir, others as files.
            if std::fs::remove_dir(path).is_err() {
                let _ = std::fs::remove_file(path);
            }
        } else if meta.is_dir() {
            if let Ok(entries) = std::fs::read_dir(path) {
                for e in entries.flatten() {
                    remove_all_you_can(&e.path());
                }
            }
            let _ = std::fs::remove_dir(path);
        } else {
            let _ = std::fs::remove_file(path);
        }
    }

    /// What PoodPim makes in its data folder besides the model's folder: the settings, the
    /// word lists and the copies of their defaults (`<name>.orig`), the single-instance lock,
    /// OpenThai2.0's folder and its retry marker. uninstall.sh has the same list.
    pub const DATA_NAMES: [&str; 8] = [
        crate::config::FILE,
        crate::hotwords::FILE,
        "vocabulary.txt.orig",
        crate::corrections::FILE,
        "corrections.txt.orig",
        crate::app::LOCK_FILE,
        crate::model::OLD_FOLDER,
        crate::model::OLD_MARKER,
    ];

    /// Empties the data folder `data` (settings, OpenThai2.0's folder) and, with
    /// `delete_model`, removes the model and the folder too; else the model's folder stays.
    /// If `data` is a link (moved to another drive), the folder it points to may hold other
    /// files: only `DATA_NAMES` (and, with `delete_model`, the model's folder) go, and the link
    /// and that folder stay. Links inside are removed as links.
    ///
    /// Returns a note for people when the model was to go but its folder is a link: only the
    /// link went, and the model is still where it points.
    pub fn remove_data(data: &Path, delete_model: bool) -> Option<String> {
        let model = data.join(crate::model::FOLDER);
        let kept = if delete_model { link_target(&model) } else { None };
        if std::fs::symlink_metadata(data).is_ok_and(|m| is_link(&m)) {
            for name in DATA_NAMES {
                remove_all_you_can(&data.join(name));
            }
            if delete_model {
                remove_all_you_can(&model);
            }
        } else {
            if let Ok(entries) = std::fs::read_dir(data) {
                for e in entries.flatten().filter(|e| delete_model || e.file_name() != crate::model::FOLDER) {
                    remove_all_you_can(&e.path());
                }
            }
            if delete_model {
                remove_all_you_can(data);
            }
        }
        kept.map(|t| format!("เก็บโมเดลไว้ที่ {} (เป็นทางลัด จึงลบแค่ทางลัด)", t.display()))
    }

    /// Where `path` points, if it is a link (Windows: also a junction).
    fn link_target(path: &Path) -> Option<PathBuf> {
        if !is_link(&std::fs::symlink_metadata(path).ok()?) {
            return None;
        }
        let target = std::fs::canonicalize(path).or_else(|_| std::fs::read_link(path).map(|t| path.parent().unwrap_or(path).join(t))).ok()?;
        // Windows gives `\\?\C:\…`: people know it as C:\….
        let shown = target.to_string_lossy().strip_prefix(r"\\?\").map(PathBuf::from);
        Some(shown.unwrap_or(target))
    }

    /// A symbolic link, or on Windows any reparse point (a junction is one).
    fn is_link(meta: &std::fs::Metadata) -> bool {
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
            if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
                return true;
            }
        }
        meta.file_type().is_symlink()
    }
}

#[cfg(windows)]
mod win {
    use std::path::Path;

    use anyhow::{Context, Result};

    use super::REPO;
    pub use super::files::remove_old_files;

    const UNINSTALL_KEY: &str = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\PoodPim";

    /// Downloads and checks release `tag`, then puts its files in place in `dir`.
    pub fn install(dir: &Path, tag: &str) -> Result<()> {
        let zip = super::files::download_release(tag)?;
        super::files::put_in_place(&zip, dir)?;
        let version = tag.trim_start_matches('v');
        register(dir, version);
        eprintln!("updated to {version} in {}", dir.display());
        Ok(())
    }

    /// The Settings > Apps entry (also for copies unpacked from the zip by hand).
    pub fn register(dir: &Path, version: &str) {
        let exe = dir.join("PoodPim.exe");
        let ico = dir.join("PoodPim.ico");
        let icon = if ico.is_file() { ico } else { exe.clone() };
        let values = [
            ("DisplayName", "PoodPim".to_string()),
            ("DisplayVersion", version.to_string()),
            ("Publisher", "PoodPim".to_string()),
            ("DisplayIcon", icon.display().to_string()),
            ("InstallLocation", dir.display().to_string()),
            ("URLInfoAbout", format!("https://github.com/{REPO}")),
            ("UninstallString", format!("\"{}\" --uninstall", exe.display())),
        ];
        for (name, value) in values {
            let _ = crate::platform::registry_set(UNINSTALL_KEY, name, &value);
        }
    }

    /// Removes the app. The folder can't simply be deleted while this exe (and the DLLs it has
    /// loaded) run, but they can be moved: to the temp folder, which Windows cleans up.
    pub fn uninstall(dir: &Path, delete_model: bool) -> Result<Option<String>> {
        crate::platform::set_autostart(false)?;
        if let Some(start_menu) = dirs::config_dir() {
            let _ = std::fs::remove_file(start_menu.join(r"Microsoft\Windows\Start Menu\Programs\PoodPim.lnk"));
        }
        crate::platform::registry_delete_tree(UNINSTALL_KEY);

        let note = super::files::remove_data(&crate::model::app_dir(dirs::config_dir()), delete_model);
        // %LOCALAPPDATA%\poodpim: the logs and the Settings window's WebView2 data.
        if let Some(local) = dirs::data_local_dir() {
            super::files::remove_all_you_can(&crate::model::app_dir(Some(local)));
        }

        let tmp = std::env::temp_dir();
        if let Ok(entries) = std::fs::read_dir(dir) {
            for e in entries.flatten() {
                let p = e.path();
                super::files::remove_all_you_can(&p);
                if std::fs::symlink_metadata(&p).is_ok() {
                    let name = format!("poodpim-removed-{}-{}", std::process::id(), e.file_name().to_string_lossy());
                    let _ = std::fs::rename(&p, tmp.join(name));
                }
            }
        }
        std::fs::remove_dir(dir).with_context(|| format!("{} could not be removed completely", dir.display()))?;
        Ok(note)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn zip_of(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut w = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        let opts = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
        for (name, data) in entries {
            w.start_file(*name, opts).unwrap();
            w.write_all(data).unwrap();
        }
        w.finish().unwrap().into_inner()
    }

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("poodpim-test-{name}-{}", std::process::id())).join("PoodPim");
        let _ = std::fs::remove_dir_all(d.parent().unwrap());
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn update_replaces_files_and_keeps_old_ones_aside() {
        let dir = scratch("swap");
        std::fs::write(dir.join("PoodPim.exe"), "old exe").unwrap();
        std::fs::write(dir.join("config-like.txt"), "untouched").unwrap();
        let zip = zip_of(&[("PoodPim/PoodPim.exe", b"new exe"), ("PoodPim/DirectML.dll", b"dll")]);
        files::put_in_place(&zip, &dir).unwrap();
        assert_eq!(std::fs::read_to_string(dir.join("PoodPim.exe")).unwrap(), "new exe");
        assert_eq!(std::fs::read_to_string(dir.join("PoodPim.exe.old")).unwrap(), "old exe");
        assert_eq!(std::fs::read_to_string(dir.join("DirectML.dll")).unwrap(), "dll");
        assert_eq!(std::fs::read_to_string(dir.join("config-like.txt")).unwrap(), "untouched");
        files::remove_old_files(&dir);
        assert!(!dir.join("PoodPim.exe.old").exists());
        let leftovers: Vec<_> = std::fs::read_dir(dir.parent().unwrap()).unwrap().flatten().map(|e| e.file_name()).collect();
        assert_eq!(leftovers, vec![std::ffi::OsString::from("PoodPim")], "the staging folder is removed");
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    #[test]
    fn update_without_the_exe_changes_nothing() {
        let dir = scratch("noexe");
        std::fs::write(dir.join("PoodPim.exe"), "old exe").unwrap();
        let zip = zip_of(&[("PoodPim/README-TH.txt", b"x")]);
        assert!(files::put_in_place(&zip, &dir).is_err());
        assert_eq!(std::fs::read_to_string(dir.join("PoodPim.exe")).unwrap(), "old exe");
        assert!(!dir.join("README-TH.txt").exists());
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    #[test]
    fn update_refuses_paths_outside_the_folder() {
        let dir = scratch("evil");
        let zip = zip_of(&[("PoodPim/PoodPim.exe", b"new"), ("PoodPim/../../evil.txt", b"x")]);
        assert!(files::put_in_place(&zip, &dir).is_err());
        assert!(!dir.parent().unwrap().parent().unwrap().join("evil.txt").exists());
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    #[cfg(unix)]
    #[test]
    fn uninstall_removes_links_but_never_what_they_point_to() {
        use std::os::unix::fs::symlink;
        let root = scratch("links");
        let elsewhere = root.join("elsewhere");
        std::fs::create_dir_all(elsewhere.join("inner")).unwrap();
        std::fs::write(elsewhere.join("encoder.onnx"), "model").unwrap();
        std::fs::write(elsewhere.join("inner/file"), "x").unwrap();
        let data = root.join("poodpim");
        std::fs::create_dir_all(data.join("sub")).unwrap();
        std::fs::write(data.join("config.json"), "{}").unwrap();
        symlink(&elsewhere, data.join("openthai-asr")).unwrap();
        symlink(elsewhere.join("encoder.onnx"), data.join("sub/linked-file")).unwrap();
        // The data folder itself a link: only the link goes.
        let linked_data = root.join("linked-data");
        symlink(&elsewhere, &linked_data).unwrap();

        files::remove_all_you_can(&data);
        files::remove_all_you_can(&linked_data);

        assert!(std::fs::symlink_metadata(&data).is_err(), "the data folder is gone");
        assert!(std::fs::symlink_metadata(&linked_data).is_err(), "the link is gone");
        assert_eq!(std::fs::read_to_string(elsewhere.join("encoder.onnx")).unwrap(), "model");
        assert_eq!(std::fs::read_to_string(elsewhere.join("inner/file")).unwrap(), "x");
        let _ = std::fs::remove_dir_all(root.parent().unwrap());
    }

    /// A data folder at `dir` holding everything PoodPim makes (the model in its folder) and
    /// `foreign`, files PoodPim never made.
    fn fill_data(dir: &std::path::Path, foreign: &[&str]) {
        use crate::model::{FOLDER, OLD_FOLDER};
        std::fs::create_dir_all(dir.join(FOLDER)).unwrap();
        std::fs::write(dir.join(FOLDER).join("encoder.onnx"), "model").unwrap();
        for name in files::DATA_NAMES {
            if name == OLD_FOLDER {
                std::fs::create_dir_all(dir.join(name)).unwrap();
                std::fs::write(dir.join(name).join("tokens.txt"), "2.0").unwrap();
            } else {
                std::fs::write(dir.join(name), "x").unwrap();
            }
        }
        for f in foreign {
            let p = dir.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, "theirs").unwrap();
        }
    }

    fn names_in(dir: &std::path::Path) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        v.sort();
        v
    }

    #[test]
    fn data_names_cover_the_files_poodpim_writes() {
        let names = files::DATA_NAMES;
        for f in [crate::config::FILE, crate::hotwords::FILE, crate::corrections::FILE, crate::app::LOCK_FILE] {
            assert!(names.contains(&f), "{f}");
        }
        for list in [crate::hotwords::FILE, crate::corrections::FILE] {
            // The copy of the default kept beside a list (corrections::read_list_file).
            let orig = std::path::Path::new(list).with_extension("txt.orig");
            assert!(names.contains(&orig.to_str().unwrap()), "{}", orig.display());
        }
        assert!(names.contains(&crate::model::OLD_FOLDER) && names.contains(&crate::model::OLD_MARKER));
        assert!(!names.contains(&crate::model::FOLDER), "the model goes only when asked");
    }

    #[cfg(unix)]
    #[test]
    fn a_linked_data_folder_loses_only_what_poodpim_made() {
        use std::os::unix::fs::symlink;
        let root = scratch("linked-data");
        let target = root.join("drive/shared");
        fill_data(&target, &["notes.txt", "photos/cat.jpg"]);
        let data = root.join("poodpim");
        symlink(&target, &data).unwrap();

        assert_eq!(files::remove_data(&data, false), None);
        assert_eq!(names_in(&target), ["notes.txt", crate::model::FOLDER, "photos"], "the settings go, the model stays");
        assert!(std::fs::symlink_metadata(&data).unwrap().file_type().is_symlink(), "the link stays");

        assert_eq!(files::remove_data(&data, true), None);
        assert_eq!(names_in(&target), ["notes.txt", "photos"], "the model goes; what PoodPim didn't make stays");
        assert_eq!(std::fs::read_to_string(target.join("photos/cat.jpg")).unwrap(), "theirs");
        assert!(std::fs::symlink_metadata(&data).unwrap().file_type().is_symlink(), "the link stays");
        let _ = std::fs::remove_dir_all(root.parent().unwrap());
    }

    #[test]
    fn a_real_data_folder_is_emptied_or_removed() {
        let root = scratch("real-data");
        let data = root.join("poodpim");
        fill_data(&data, &["notes.txt"]);

        assert_eq!(files::remove_data(&data, false), None);
        assert_eq!(names_in(&data), [crate::model::FOLDER], "everything but the model goes");

        assert_eq!(files::remove_data(&data, true), None);
        assert!(std::fs::symlink_metadata(&data).is_err(), "the folder goes too");
        let _ = std::fs::remove_dir_all(root.parent().unwrap());
    }

    #[cfg(unix)]
    #[test]
    fn a_linked_model_folder_is_kept_where_it_points() {
        use std::os::unix::fs::symlink;
        let root = scratch("linked-model");
        let elsewhere = root.join("drive/model");
        std::fs::create_dir_all(&elsewhere).unwrap();
        std::fs::write(elsewhere.join("encoder.onnx"), "model").unwrap();
        let data = root.join("poodpim");
        std::fs::create_dir_all(&data).unwrap();
        std::fs::write(data.join("config.json"), "{}").unwrap();
        symlink(&elsewhere, data.join(crate::model::FOLDER)).unwrap();

        assert_eq!(files::remove_data(&data, false), None, "the model wasn't asked to go: nothing to say");
        let note = files::remove_data(&data, true).expect("a note that the model stays");
        let shown = elsewhere.canonicalize().unwrap();
        assert!(note.contains(&shown.display().to_string()), "{note}");
        assert!(note.contains("ทางลัด"), "{note}");
        assert!(std::fs::symlink_metadata(&data).is_err(), "the data folder and the link go");
        assert_eq!(std::fs::read_to_string(elsewhere.join("encoder.onnx")).unwrap(), "model", "the model stays");
        let _ = std::fs::remove_dir_all(root.parent().unwrap());
    }

    /// A directory junction at `link` to `target`: `mklink /J` needs no privilege.
    #[cfg(windows)]
    fn junction(link: &std::path::Path, target: &std::path::Path) {
        // cmd reads "/model" in "…\\drive/model" as a switch: give it backslashes only.
        let win = |p: &std::path::Path| p.to_string_lossy().replace('/', "\\");
        let out = std::process::Command::new("cmd").args(["/c", "mklink", "/J"]).arg(win(link)).arg(win(target)).output().unwrap();
        assert!(out.status.success(), "mklink /J: {}", String::from_utf8_lossy(&out.stderr));
    }

    /// The same checks for a junction and a directory symlink made by `make_link`.
    #[cfg(windows)]
    fn links_are_removed_not_followed(name: &str, make_link: impl Fn(&std::path::Path, &std::path::Path)) {
        let root = scratch(name);
        // A link to a model on another drive.
        let model = root.join("drive/model");
        std::fs::create_dir_all(model.join("inner")).unwrap();
        std::fs::write(model.join("encoder.onnx"), "model").unwrap();
        std::fs::write(model.join("inner/file"), "x").unwrap();
        let link = root.join("link");
        make_link(&link, &model);
        files::remove_all_you_can(&link);
        assert!(std::fs::symlink_metadata(&link).is_err(), "the link is gone");
        assert_eq!(std::fs::read_to_string(model.join("encoder.onnx")).unwrap(), "model");
        assert_eq!(std::fs::read_to_string(model.join("inner/file")).unwrap(), "x");

        // The data folder a link to a folder that holds other files: only PoodPim's go.
        let shared = root.join("drive/shared");
        fill_data(&shared, &["notes.txt", "photos/cat.jpg"]);
        let data = root.join("poodpim");
        make_link(&data, &shared);
        assert_eq!(files::remove_data(&data, true), None);
        assert!(std::fs::symlink_metadata(&data).is_ok(), "the link stays");
        assert_eq!(names_in(&shared), ["notes.txt", "photos"]);
        assert_eq!(std::fs::read_to_string(shared.join("photos/cat.jpg")).unwrap(), "theirs");

        // A real data folder whose model folder is a link: the link goes, the model stays.
        let data = root.join("real");
        fill_data(&data, &[]);
        std::fs::remove_dir_all(data.join(crate::model::FOLDER)).unwrap();
        make_link(&data.join(crate::model::FOLDER), &model);
        let note = files::remove_data(&data, true).expect("a note that the model stays");
        assert!(note.contains("drive") && note.contains("model") && !note.contains(r"\\?\"), "{note}");
        assert!(std::fs::symlink_metadata(&data).is_err(), "the data folder goes");
        assert_eq!(std::fs::read_to_string(model.join("encoder.onnx")).unwrap(), "model", "the model stays");
        let _ = std::fs::remove_dir_all(root.parent().unwrap());
    }

    #[cfg(windows)]
    #[test]
    fn uninstall_removes_junctions_but_never_what_they_point_to() {
        links_are_removed_not_followed("junction", junction);
    }

    #[cfg(windows)]
    #[test]
    fn uninstall_removes_directory_symlinks_but_never_what_they_point_to() {
        // A directory symlink needs the "create symbolic links" privilege, which Windows gives
        // without elevation only in Developer Mode: where it can't be made, this case is skipped.
        let probe = scratch("symlink-probe");
        let can = std::os::windows::fs::symlink_dir(&probe, probe.parent().unwrap().join("probe-link")).is_ok();
        let _ = std::fs::remove_dir_all(probe.parent().unwrap());
        if !can {
            eprintln!("skipped: no privilege to make a directory symlink");
            return;
        }
        links_are_removed_not_followed("dir-symlink", |link, target| std::os::windows::fs::symlink_dir(target, link).unwrap());
    }

    /// Downloads the real v1.0.1 Windows zip: `cargo test -- --ignored`.
    #[test]
    #[ignore]
    fn update_from_github_release() {
        let dir = scratch("github");
        std::fs::write(dir.join("PoodPim.exe"), "old exe").unwrap();
        let zip = files::download_release("v1.0.1").unwrap();
        files::put_in_place(&zip, &dir).unwrap();
        let exe = std::fs::metadata(dir.join("PoodPim.exe")).unwrap().len();
        assert!(exe > 10_000_000, "PoodPim.exe is {exe} bytes");
        assert!(dir.join("DirectML.dll").is_file());
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    #[test]
    fn orders_versions() {
        assert!(is_newer("v1.0.2", "1.0.1"));
        assert!(is_newer("v1.0.2", "1.0.2-rc.1"));
        assert!(is_newer("v1.0.2-rc.2", "1.0.2-rc.1"));
        assert!(is_newer("v1.0.10", "1.0.9"));
        assert!(!is_newer("v1.0.2-rc.1", "1.0.2"));
        assert!(!is_newer("v1.0.1", "1.0.2-rc.1"));
        assert!(!is_newer("v1.0.2", "1.0.2"));
        assert!(!is_newer("nightly", "1.0.0"));
        assert!(!is_newer("v1.0.3-beta", "1.0.0"));
    }
}
