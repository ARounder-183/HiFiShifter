//! `TimelineState` 的 **源文件完整性检查层**：工程引用的音频文件是否被外部
//! 改动/丢失的清点与判定。
//!
//! 【为什么单独一个文件】媒体身份与变更检测自成一体。方法从 `model.rs` 的
//! 巨型 `impl` 块机械搬家而来 —— 零行为变化；类型真值仍在 [`super::model`]。

use super::model::*;
use std::collections::HashSet;

impl TimelineState {
    /// 检查所有有 source_path 的 clip，使用分层策略检测外部文件变更。
    ///
    /// 收集源文件检查清单（无磁盘 IO，可在持锁状态下安全调用）。
    pub fn source_file_check_list(&self) -> Vec<SourceFileCheckItem> {
        let mut items: Vec<SourceFileCheckItem> = Vec::new();
        let mut reported_paths: HashSet<String> = HashSet::new();

        for clip in &self.clips {
            for take in &clip.takes {
                let source_path = match take.source_path.as_ref() {
                    Some(p) => p,
                    None => continue,
                };
                if reported_paths.contains(source_path) {
                    continue;
                }
                reported_paths.insert(source_path.to_string());
                items.push(SourceFileCheckItem {
                    clip_id: clip.id.clone(),
                    clip_name: clip.name.clone(),
                    source_path: source_path.to_string(),
                    source_file_mtime: take.source_file_mtime,
                    source_file_size: take.source_file_size,
                    source_file_fingerprint: take.source_file_fingerprint,
                });
            }
        }
        items
    }

    /// 对检查清单执行磁盘 IO（存在性 / 元数据 / 指纹），报告变更文件。
    pub fn evaluate_source_file_changes(
        items: &[SourceFileCheckItem],
    ) -> crate::models::CheckSourceFilesChangedPayload {
        let mut changed: Vec<crate::models::SourceFileChangePayload> = Vec::new();

        for item in items {
            let path = std::path::Path::new(&item.source_path);

            // ── 第 1 层：存在性检查 ──────────────────────────────────────
            if !path.exists() {
                changed.push(crate::models::SourceFileChangePayload {
                    clip_id: item.clip_id.clone(),
                    clip_name: item.clip_name.clone(),
                    source_path: item.source_path.clone(),
                    change: "deleted".to_string(),
                });
                continue;
            }

            // ── 第 2 层：元数据快速比对 ─────────────────────────────────
            let current_meta = std::fs::metadata(path).ok();
            let current_size = current_meta.as_ref().map(|m| m.len());
            let current_mtime = current_meta
                .as_ref()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs());

            let old_mtime = item.source_file_mtime;
            let old_size = item.source_file_size;
            let old_fp = item.source_file_fingerprint;

            // 若大小和 mtime 均与记录一致，通常可跳过。
            // 但工程文件可能保存了旧的源文件指纹：例如用户在关闭工程后手动替换了
            // 同名文件，重新打开工程时 mtime/size 会以“新文件”为基线刷新，因此
            // 元数据一致并不代表内容与工程保存时一致。只要存在指纹，就必须进入
            // 指纹验证层，用工程中保存的哈希重新判断内容是否发生变化。
            if current_size == old_size && current_mtime == old_mtime && old_fp.is_none() {
                continue;
            }

            // 旧工程既无元数据也无指纹 → 跳过检测（无法判断是否变更）
            if old_mtime.is_none() && old_size.is_none() && old_fp.is_none() {
                continue;
            }

            // ── 第 3 层：内容指纹验证 ────────────────────────────────────
            let current_fp = crate::audio_utils::compute_file_fingerprint(path);
            if current_fp.is_some() && current_fp == old_fp {
                // 内容未变，仅元数据被修改（touch、云同步等）→ 静默更新记录，不打扰用户
                // Note: 此处为只读引用，无法原地更新 clip 的元数据。
                //       元数据将在下次 reload/replace 时自然更新。
                continue;
            }

            // 内容确实发生变化
            changed.push(crate::models::SourceFileChangePayload {
                clip_id: item.clip_id.clone(),
                clip_name: item.clip_name.clone(),
                source_path: item.source_path.clone(),
                change: "modified".to_string(),
            });
        }

        crate::models::CheckSourceFilesChangedPayload { changed }
    }

    /// 第 1 层：存在性检查。
    /// 第 2 层：元数据比对（文件大小 + 修改时间），均未变 → 跳过。
    /// 第 3 层：内容指纹验证（头 64KB + 尾 64KB FNV-1a），
    ///          若指纹一致 → 仅元数据变化（如云同步/touch），静默更新；
    ///          若指纹不一致 → 内容确实被修改 → 报告 "modified"。
    ///
    /// 对 GB 级音频文件也只读取最多 128KB，IO 开销可忽略。
    pub fn check_source_files_changed(&self) -> crate::models::CheckSourceFilesChangedPayload {
        let items = self.source_file_check_list();
        Self::evaluate_source_file_changes(&items)
    }
}
