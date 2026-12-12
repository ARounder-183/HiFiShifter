//! VocalShifter 剪贴板解析的 App 侧入口。
//!
//! 【为什么只剩一行 re-export】解析器原先住在这里，插件看不到它，于是插件里的
//! "粘贴 VocalShifter 剪贴板"只能回 Command unavailable。实现已下沉到
//! hifishifter-clipboard（格式中立的共享 crate），App 与插件调用同一个函数；
//! 本模块只保留旧名字，避免命令层出现两套 import 路径。
pub use hifishifter_clipboard::vocalshifter::{
    find_latest, parse, VsClipboardKind as ClipboardFileKind,
    VsClipboardPoint as ClipboardPitchPoint,
};
