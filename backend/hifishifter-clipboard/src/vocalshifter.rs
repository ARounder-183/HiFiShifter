//! VocalShifter 剪贴板解析（App 与插件共用）。
//!
//! VocalShifter 没有把数据放进系统剪贴板，而是把最近的交换内容写成
//! %TEMP%/vocalshifter_tmp 下的文件。解析器必须**逐字节保持**既有行为：
//! 这个格式没有版本号，也没有文档，唯一的规范就是 VocalShifter 自己写出来的字节。
//!
//! 【为什么放在这个 crate】App 的命令层与 ARA 插件的命令层需要**同一份**解析：
//! 插件此前根本看不到这份代码，于是"粘贴 VocalShifter 剪贴板"在插件里只会落到
//! Command unavailable。把解析下沉到格式中立的剪贴板 crate，两端调用同一个函数，
//! 才没有第二份会漂移的实现。
//!
//! 【为什么失败要分类型】"还没在 VocalShifter 里复制过"和"复制的内容坏了"对用户
//! 是两件完全不同的事：前者要做一次复制动作，后者要重新复制。一个统一的
//! clipboard_not_found 会把这两种情况说成同一句话。

use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// 每条记录 0x80 字节（16 个 little-endian f64）。
const RECORD_SIZE: usize = 0x80;
const CENTS_TO_MIDI: f64 = 1.0 / 100.0;

/// 剪贴板文件的最大字节数。
///
/// 【为什么要有上限】`.clb` 是用户可写目录里的文件；没有上限时一个被替换成
/// 几 GB 的文件会在命令线程上整份读进内存。真实工程里一分钟的数据也只有几百 KB，
/// 64 MiB 已经比任何正常交换文件大两个数量级。
pub const MAX_CLIPBOARD_BYTES: u64 = 64 * 1024 * 1024;

/// 剪贴板文件类型。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VsClipboardKind {
    /// `.clb` —— 纯参数线数据。
    PitchData,
    /// `.clb.vshp` / `.clb.vsp` —— VocalShifter 工程文件。
    Project,
}

impl VsClipboardKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            VsClipboardKind::PitchData => "pitch_data",
            VsClipboardKind::Project => "project",
        }
    }
}

/// 一个剪贴板采样点。
///
/// 字段顺序与 `.clb` 记录的偏移一一对应（见模块头）。保留全部字段而不是只留
/// 音高：`volume` / `pan` / `formant_cents` 等是参数线粘贴的输入，删掉它们
/// 等于把"非 pitch 参数粘贴"变成不可能。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VsClipboardPoint {
    pub time_sec: f64,
    pub disabled: bool,
    pub midi_pitch: f32,
    /// FRM（相对原始共振峰的音分偏移，0 = 不偏移）。
    pub formant_cents: f64,
    /// VOL（倍率，1.0 = 0 dB）。
    pub volume: f64,
    /// PAN（-1.0 = 左，0.0 = 中，1.0 = 右）。
    pub pan: f64,
    /// DYN（动态编辑倍率）。
    pub dyn_edit: f64,
    /// BRE（气息，原始值 -10000..10000）。
    pub breathiness: f64,
}

/// 解析失败的**可区分**原因。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VsClipboardError {
    /// `%TEMP%/vocalshifter_tmp` 不存在：用户从未在 VocalShifter 里复制过。
    TempDirMissing,
    /// 目录存在，但没有候选文件：复制动作没有产生文件，或文件已被清理。
    NoCandidateFile,
    /// 读文件失败（权限、被占用、路径失效）。
    Unreadable { path: String, message: String },
    /// 内容不是合法的 `.clb` 记录流。
    InvalidFormat { detail: String },
}

impl VsClipboardError {
    /// 稳定错误码：前端按它选择文案，不解析 message。
    pub fn code(&self) -> &'static str {
        match self {
            VsClipboardError::TempDirMissing | VsClipboardError::NoCandidateFile => {
                "clipboard_not_found"
            }
            VsClipboardError::Unreadable { .. } => "clipboard_io_error",
            VsClipboardError::InvalidFormat { .. } => "clipboard_invalid_format",
        }
    }

    /// 诊断用的一行说明（不进用户文案）。
    pub fn detail(&self) -> String {
        match self {
            VsClipboardError::TempDirMissing => {
                "the VocalShifter clipboard directory does not exist".to_string()
            }
            VsClipboardError::NoCandidateFile => {
                "the VocalShifter clipboard directory has no candidate file".to_string()
            }
            VsClipboardError::Unreadable { path, message } => {
                format!("cannot read {path}: {message}")
            }
            VsClipboardError::InvalidFormat { detail } => format!("invalid .clb: {detail}"),
        }
    }
}

/// 候选文件名（按修改时间取最新的一份）。
const CANDIDATES: [(&str, VsClipboardKind); 6] = [
    ("vocalshifter_tr.clb.vshp", VsClipboardKind::Project),
    ("vocalshifter_le_tr.clb.vshp", VsClipboardKind::Project),
    ("vocalshifter_tr.clb.vsp", VsClipboardKind::Project),
    ("vocalshifter_le_tr.clb.vsp", VsClipboardKind::Project),
    ("vocalshifter_id.clb", VsClipboardKind::PitchData),
    ("vocalshifter_le_id.clb", VsClipboardKind::PitchData),
];

/// 在默认临时目录里查找最新的一份剪贴板文件。
pub fn find_latest() -> Result<(PathBuf, VsClipboardKind), VsClipboardError> {
    find_latest_in(&std::env::temp_dir().join("vocalshifter_tmp"))
}

/// 在指定目录里查找最新的一份剪贴板文件（测试与诊断用）。
pub fn find_latest_in(dir: &Path) -> Result<(PathBuf, VsClipboardKind), VsClipboardError> {
    if !dir.is_dir() {
        return Err(VsClipboardError::TempDirMissing);
    }
    let mut best: Option<(PathBuf, VsClipboardKind, SystemTime)> = None;
    for (name, kind) in CANDIDATES {
        let path = dir.join(name);
        let Ok(meta) = fs::metadata(&path) else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let modified = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        match &best {
            None => best = Some((path, kind, modified)),
            Some((_, _, previous)) if modified > *previous => {
                best = Some((path, kind, modified));
            }
            _ => {}
        }
    }
    best.map(|(path, kind, _)| (path, kind))
        .ok_or(VsClipboardError::NoCandidateFile)
}

/// 解析 `.clb` 记录流。
pub fn parse(path: &Path) -> Result<Vec<VsClipboardPoint>, VsClipboardError> {
    let meta = fs::metadata(path).map_err(|error| VsClipboardError::Unreadable {
        path: path.display().to_string(),
        message: error.to_string(),
    })?;
    if meta.len() > MAX_CLIPBOARD_BYTES {
        return Err(VsClipboardError::InvalidFormat {
            detail: format!(
                "file size {} exceeds the {} byte budget",
                meta.len(),
                MAX_CLIPBOARD_BYTES
            ),
        });
    }
    let data = fs::read(path).map_err(|error| VsClipboardError::Unreadable {
        path: path.display().to_string(),
        message: error.to_string(),
    })?;
    parse_bytes(&data)
}

/// 解析一段 `.clb` 字节（便于在测试里直接构造记录）。
pub fn parse_bytes(data: &[u8]) -> Result<Vec<VsClipboardPoint>, VsClipboardError> {
    if !data.len().is_multiple_of(RECORD_SIZE) {
        return Err(VsClipboardError::InvalidFormat {
            detail: format!(
                "file size {} is not a multiple of {}",
                data.len(),
                RECORD_SIZE
            ),
        });
    }
    let read_f64 = |record: &[u8], offset: usize| -> f64 {
        f64::from_le_bytes(record[offset..offset + 8].try_into().unwrap_or([0u8; 8]))
    };
    let mut out = Vec::with_capacity(data.len() / RECORD_SIZE);
    for record in data.chunks_exact(RECORD_SIZE) {
        out.push(VsClipboardPoint {
            time_sec: read_f64(record, 0),
            disabled: (read_f64(record, 8) - 1.0).abs() < 1e-9,
            midi_pitch: (read_f64(record, 16) * CENTS_TO_MIDI) as f32,
            formant_cents: read_f64(record, 24),
            volume: read_f64(record, 32),
            pan: read_f64(record, 40),
            dyn_edit: read_f64(record, 48),
            breathiness: read_f64(record, 64),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(values: &[(usize, f64)]) -> [u8; RECORD_SIZE] {
        let mut out = [0u8; RECORD_SIZE];
        for (offset, value) in values {
            out[*offset..*offset + 8].copy_from_slice(&value.to_le_bytes());
        }
        out
    }

    fn temp_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("hfs-vs-clipboard-{}-{}", std::process::id(), name));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn every_failure_mode_has_its_own_code() {
        assert_eq!(
            VsClipboardError::TempDirMissing.code(),
            "clipboard_not_found"
        );
        assert_eq!(
            VsClipboardError::NoCandidateFile.code(),
            "clipboard_not_found"
        );
        assert_eq!(
            VsClipboardError::Unreadable {
                path: "x".into(),
                message: "y".into()
            }
            .code(),
            "clipboard_io_error"
        );
        assert_eq!(
            VsClipboardError::InvalidFormat { detail: "z".into() }.code(),
            "clipboard_invalid_format"
        );
    }

    #[test]
    fn a_missing_directory_is_distinguishable_from_an_empty_one() {
        let missing = std::env::temp_dir().join("hfs-vs-clipboard-does-not-exist");
        assert_eq!(
            find_latest_in(&missing).unwrap_err(),
            VsClipboardError::TempDirMissing
        );
        let empty = temp_dir("empty");
        assert_eq!(
            find_latest_in(&empty).unwrap_err(),
            VsClipboardError::NoCandidateFile
        );
        let _ = fs::remove_dir_all(empty);
    }

    #[test]
    fn the_newest_candidate_wins() {
        let dir = temp_dir("newest");
        fs::write(dir.join("vocalshifter_id.clb"), record(&[])).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        fs::write(dir.join("vocalshifter_le_id.clb"), record(&[])).unwrap();
        let (path, kind) = find_latest_in(&dir).unwrap();
        assert_eq!(kind, VsClipboardKind::PitchData);
        assert!(path.ends_with("vocalshifter_le_id.clb"));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn the_record_layout_is_read_field_by_field() {
        let bytes = record(&[
            (0, 1.5),
            (8, 0.0),
            (16, 6000.0),
            (24, 120.0),
            (32, 1.25),
            (40, -0.5),
            (48, 0.75),
            (64, -300.0),
        ]);
        let points = parse_bytes(&bytes).unwrap();
        assert_eq!(points.len(), 1);
        let point = points[0];
        assert_eq!(point.time_sec, 1.5);
        assert!(!point.disabled);
        assert!((point.midi_pitch - 60.0).abs() < 1e-6);
        assert_eq!(point.formant_cents, 120.0);
        assert_eq!(point.volume, 1.25);
        assert_eq!(point.pan, -0.5);
        assert_eq!(point.dyn_edit, 0.75);
        assert_eq!(point.breathiness, -300.0);
    }

    #[test]
    fn a_record_count_that_is_not_whole_is_rejected() {
        let error = parse_bytes(&[0u8; RECORD_SIZE + 1]).unwrap_err();
        assert_eq!(error.code(), "clipboard_invalid_format");
    }

    #[test]
    fn disabled_is_exactly_one() {
        let enabled = parse_bytes(&record(&[(8, 0.0)])).unwrap();
        let disabled = parse_bytes(&record(&[(8, 1.0)])).unwrap();
        assert!(!enabled[0].disabled);
        assert!(disabled[0].disabled);
    }
}
