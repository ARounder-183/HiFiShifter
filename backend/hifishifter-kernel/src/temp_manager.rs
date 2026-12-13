//! 临时文件统一管理模块。
//!
//! 所有 HiFiShifter 产生的临时文件统一放在 `%TEMP%/hifishifter/` 下，
//! 应用启动时自动清理上次遗留的临时文件。

use std::fs;
use std::path::{Path, PathBuf};

/// 返回 HiFiShifter 统一临时目录：`%TEMP%/hifishifter/`。
///
/// 若目录不存在会自动创建。
pub fn hifishifter_temp_dir() -> Result<PathBuf, String> {
    let dir = std::env::temp_dir().join("hifishifter");
    fs::create_dir_all(&dir).map_err(|e| format!("创建临时目录失败: {e}"))?;
    Ok(dir)
}

/// 在创建新的 synth 临时 WAV 前，删除旧的临时文件。
///
/// `old_path` 是 `runtime.synthesized_wav_path` 中保存的上一次路径。
pub fn remove_old_synth_temp(old_path: Option<&str>) {
    if let Some(p) = old_path {
        let path = Path::new(p);
        if path.exists() {
            match fs::remove_file(path) {
                Ok(()) => {
                    log::warn!(
                        "[temp_manager] removed stale synth temp file: {}",
                        path.display()
                    );
                }
                Err(e) => {
                    log::warn!(
                        "[temp_manager] failed to remove stale synth temp file: {} — {}",
                        path.display(),
                        e
                    );
                }
            }
        }
    }
}

/// 应用启动时清理遗留的临时文件。
///
/// 清理范围：
/// - `%TEMP%/hifishifter/synth_*.wav`（合成临时文件，派生缓存，可无条件清理）
/// - `%TEMP%/hifishifter/glue_*.wav`、`%TEMP%/hifishifter/import_*.*`
///   （仅清理超过 7 天的：已保存的工程会直接引用它们作为 clip 源，无条件清理
///   会弄坏最近的工程；按文件龄清理只限制无主的陈旧残留）
/// - `%TEMP%/hs_vslib_*.wav`（vslib 崩溃残留）
///
/// 注意：拖放导入（`import_audio_bytes`）早已改为落**持久目录**，不在此清理范围内。
/// 落点见 `crate::media_paths`（有工程 → `<工程目录>/<工程名>_media/`，没有 →
/// `<本地根>/unsaved/<会话>/`）。这里只兜底清理历史遗留：早期版本把 `import_*`
/// 写在 `%TEMP%/hifishifter/` 下，那些文件可能仍被**已保存的老工程**引用。
///
/// 此函数不会阻塞，内部 spawn 后台线程执行。
pub fn cleanup_stale_temp_files() {
    std::thread::spawn(|| {
        let mut total_removed = 0u64;
        let mut total_bytes = 0u64;

        // 1. 清理 %TEMP%/hifishifter/ 下的 synth_*，以及超过 7 天的
        //    glue_*.wav / import_*.*
        if let Ok(hs_dir) = hifishifter_temp_dir() {
            // synth_* 是派生缓存（可从源重建），可无条件清理。
            let (removed, bytes) = cleanup_dir_by_prefix(&hs_dir, &["synth_"]);
            total_removed += removed;
            total_bytes += bytes;
            // glue_* 与 import_* 都可能被**已保存的工程**直接引用为 clip 源
            // （glue 是烘焙文件；旧版本的拖放导入落在临时目录），无条件清理
            // 会弄坏工程 —— 按文件龄清理，只限制无主的陈旧残留。
            // 新版本的拖放导入已改落持久目录（见 `media_paths`），
            // 这里只兜底清理历史遗留。
            let (removed, bytes) =
                cleanup_dir_by_prefix_older_than(&hs_dir, &["glue_", "import_"], 7 * 24 * 3600);
            total_removed += removed;
            total_bytes += bytes;
        }

        // 2. 清理 %TEMP% 下的 hs_vslib_*.wav（进程崩溃残留）
        let sys_temp = std::env::temp_dir();
        let (removed, bytes) = cleanup_dir_by_prefix(&sys_temp, &["hs_vslib_"]);
        total_removed += removed;
        total_bytes += bytes;

        if total_removed > 0 {
            log::warn!(
                "[temp_manager] startup cleanup finished: removed {} stale temp files, freed {:.1} KB",
                total_removed,
                total_bytes as f64 / 1024.0,
            );
        }
    });
}

/// 扫描目录，删除文件名以指定前缀开头、且修改时间早于 `max_age_sec`
/// 秒之前的文件。`max_age_sec = 0` 等价于不限龄。
///
/// 返回 `(删除文件数, 释放字节数)`。
fn cleanup_dir_by_prefix_older_than(dir: &Path, prefixes: &[&str], max_age_sec: u64) -> (u64, u64) {
    let mut removed = 0u64;
    let mut bytes = 0u64;

    let entries = match fs::read_dir(dir) {
        Ok(v) => v,
        Err(_) => return (0, 0),
    };

    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let file_name = match path.file_name().and_then(|n| n.to_str()) {
            Some(n) => n,
            None => continue,
        };
        if !prefixes.iter().any(|prefix| file_name.starts_with(prefix)) {
            continue;
        }
        if max_age_sec > 0 {
            let age_ok = entry
                .metadata()
                .ok()
                .and_then(|meta| meta.modified().ok())
                .and_then(|mtime| mtime.elapsed().ok())
                .map(|elapsed| elapsed.as_secs() > max_age_sec)
                .unwrap_or(false);
            if !age_ok {
                continue;
            }
        }
        if let Ok(meta) = entry.metadata() {
            bytes += meta.len();
        }
        match fs::remove_file(&path) {
            Ok(()) => {
                removed += 1;
            }
            Err(e) => {
                // 【逐文件的失败必须限流】一次清理遍历整个临时目录：占用或权限
                // 问题会让每一条都失败，逐条 WARN 就是一次清理刷出几十行。
                crate::log_limiter::emit_limited_key(
                    log::Level::Warn,
                    "temp_manager.cleanup-failed",
                    format_args!("[temp_manager] cleanup failed: {} — {}", path.display(), e),
                );
            }
        }
    }

    (removed, bytes)
}

/// 扫描目录，删除文件名以指定前缀开头的文件。
///
/// 返回 `(删除文件数, 释放字节数)`。
fn cleanup_dir_by_prefix(dir: &Path, prefixes: &[&str]) -> (u64, u64) {
    cleanup_dir_by_prefix_older_than(dir, prefixes, 0)
}

#[cfg(test)]
mod tests {
    use super::{cleanup_dir_by_prefix, cleanup_dir_by_prefix_older_than};
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, SystemTime};

    /// 每个测试一个独立目录，用进程 id + 计数器避免并行测试互相踩踏；析构时清理。
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(label: &str) -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let dir = std::env::temp_dir().join(format!(
                "hifishifter-temp-manager-test-{}-{}-{label}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed),
            ));
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn write_file(dir: &Path, name: &str, bytes: usize) -> PathBuf {
        let path = dir.join(name);
        fs::write(&path, vec![0u8; bytes]).unwrap();
        path
    }

    /// 把文件的修改时间往回拨，模拟"陈旧残留"。
    fn age_file(path: &Path, age: Duration) {
        fs::OpenOptions::new()
            .write(true)
            .open(path)
            .unwrap()
            .set_modified(SystemTime::now() - age)
            .unwrap();
    }

    #[test]
    fn prefix_cleanup_removes_only_matching_files_and_reports_bytes() {
        let scratch = Scratch::new("prefix");
        let synth = write_file(scratch.path(), "synth_a.wav", 100);
        let other = write_file(scratch.path(), "other.wav", 7);
        fs::create_dir_all(scratch.path().join("synth_dir")).unwrap();

        let (removed, bytes) = cleanup_dir_by_prefix(scratch.path(), &["synth_"]);
        assert_eq!((removed, bytes), (1, 100));
        assert!(!synth.exists(), "匹配前缀的文件应被删除");
        assert!(other.exists(), "不匹配的文件必须保留");
        assert!(
            scratch.path().join("synth_dir").is_dir(),
            "目录即使名字匹配也不能被当作文件删除"
        );
    }

    #[test]
    fn the_age_filter_keeps_recent_files_and_removes_old_ones() {
        let scratch = Scratch::new("age");
        let old = write_file(scratch.path(), "glue_old.wav", 40);
        let recent = write_file(scratch.path(), "glue_recent.wav", 40);
        age_file(&old, Duration::from_secs(8 * 24 * 3600));

        let (removed, bytes) =
            cleanup_dir_by_prefix_older_than(scratch.path(), &["glue_"], 7 * 24 * 3600);
        assert_eq!((removed, bytes), (1, 40));
        assert!(!old.exists(), "超过 7 天的 glue_ 残留应被删除");
        assert!(recent.exists(), "新文件必须保留（可能仍被已保存工程引用）");
    }

    #[test]
    fn a_zero_max_age_disables_the_age_filter() {
        let scratch = Scratch::new("zero-age");
        let fresh = write_file(scratch.path(), "import_fresh.wav", 12);

        let (removed, _) = cleanup_dir_by_prefix_older_than(scratch.path(), &["import_"], 0);
        assert_eq!(removed, 1, "max_age_sec = 0 表示不限龄");
        assert!(!fresh.exists());
    }

    #[test]
    fn a_missing_directory_is_not_an_error() {
        let scratch = Scratch::new("missing");
        let absent = scratch.path().join("does-not-exist");
        assert_eq!(cleanup_dir_by_prefix(&absent, &["synth_"]), (0, 0));
    }
}
