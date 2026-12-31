//! `EditorSession` 的 **参数块编辑域命令**：param block 写入、GAME 区间恢复、
//! 参数权威代次（authority step）的检查点与恢复。
//!
//! 【为什么单独一个文件】参数块的提交事务与权威语义见 `docs/param-blocks.md`；
//! 撤销面板的操作名（`checkpoint_authority_step_as`）也在这里登记。
//! 方法自 `session.rs` 的巨型 `impl` 块机械搬家而来 —— 会话语义不动。

use super::*;
/// 把 64 位十六进制的 blake3 摘要截成日志里可读的短形式。
///
/// 【为什么截】两个完整摘要并排就是 128 个字符，那会把整行挤出日志查看器的可视宽度，
/// 而这条读数的用途是"两个值相等吗" —— 前 16 个十六进制字符（64 位）足够回答它。
fn short_hash(hash: &str) -> &str {
    &hash[..hash.len().min(16)]
}

impl EditorSession {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::editor) fn set_param_block_edits(
        &self,
        root: &str,
        expected: u64,
        blocks: Vec<hifishifter_kernel::param_blocks::UserParamBlock>,
        checkpoint: bool,
        patches: Vec<hifishifter_kernel::param_blocks::ParamBlockCurvePatch>,
        expected_curve: Option<u64>,
        expected_geometry: Option<u64>,
        expected_signature: Option<&str>,
    ) -> Result<Value, String> {
        let current: hifishifter_kernel::param_blocks::ParamBlockEditSet = {
            let timeline = self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
                .clone();
            let native = root.strip_prefix(&self.namespace).unwrap_or(root);
            if let Some(document) = self.document() {
                document
                    .edits
                    .lock_or_recover_ranked(crate::sync::LockRank::Edits)
                    .param_block_edits
                    .get(native)
                    .cloned()
                    .unwrap_or_default()
            } else {
                timeline
                    .params_by_root_track
                    .get(root)
                    .map(|params| params.param_block_edits.clone())
                    .unwrap_or_default()
            }
        };
        let next = current.replace(expected, blocks)?;
        hifishifter_kernel::param_blocks::validate_curve_patches(&patches)?;
        let checkpoint = checkpoint && (next.blocks != current.blocks || !patches.is_empty());
        let _curve_revision = if let Some(document) = self.document() {
            let native = root.strip_prefix(&self.namespace).unwrap_or(root);
            document.commit_param_block_edits(
                native,
                expected,
                next.blocks.clone(),
                &patches,
                expected_curve,
                expected_geometry,
                expected_signature,
                || {
                    if checkpoint {
                        self.checkpoint_authority_step();
                    }
                },
            )?
        } else {
            let mut timeline = self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            if !patches.is_empty()
                && expected_curve != Some(self.generation.load(Ordering::Acquire))
            {
                return Err("Conflict: parameter curve changed".into());
            }
            let candidate =
                hifishifter_kernel::param_blocks::apply_curve_patches(&timeline, root, &patches)?;
            if checkpoint {
                self.checkpoint_timeline(&timeline, HistoryOp::ParamBlockEdit);
            }
            *timeline = candidate;
            if !patches.is_empty() {
                self.mark_dirty();
            }
            self.generation.load(Ordering::Acquire)
        };
        {
            let mut timeline = self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            timeline.ensure_params_for_root(root);
            timeline
                .params_by_root_track
                .get_mut(root)
                .unwrap()
                .param_block_edits = next.clone();
        }
        if patches.is_empty() {
            self.mark_metadata_dirty();
        } else {
            if self.document().is_some() {
                self.refresh_display_from_document();
                self.mark_dirty();
            }
            self.request_render();
            self.notify_timeline();
        }
        self.note_authority_step();
        self.emit_history_state();
        let view = self.param_block_view_payload(root)?;
        self.emit(
            "param_block_view_updated",
            json!({"rootTrackId":root,"view":view}),
        );
        Ok(view)
    }

    pub(in crate::editor) fn restore_game_param_block_ranges(
        &self,
        root: &str,
        ranges: &[(u32, u32)],
        checkpoint: bool,
    ) -> Result<Value, String> {
        let (current, timeline) = {
            let timeline = self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
                .clone();
            let native = root.strip_prefix(&self.namespace).unwrap_or(root);
            let current = if let Some(document) = self.document() {
                document
                    .edits
                    .lock_or_recover_ranked(crate::sync::LockRank::Edits)
                    .param_block_edits
                    .get(native)
                    .cloned()
                    .unwrap_or_default()
            } else {
                timeline
                    .params_by_root_track
                    .get(root)
                    .map(|params| params.param_block_edits.clone())
                    .unwrap_or_default()
            };
            (current, timeline)
        };
        let next = hifishifter_kernel::param_blocks::editing::restore_game_block_ranges(
            &timeline,
            root,
            &current,
            ranges,
            timeline.frame_period_ms(),
        )?;
        self.set_param_block_edits(
            root,
            current.revision,
            next.blocks,
            checkpoint,
            Vec::new(),
            None,
            None,
            None,
        )
    }

    /// 参数写入前的 undo 点：记录“写前快照”并开始一次参数手势。
    ///
    /// 【历史是唯一的一本】`ParamHistory`（文档上的 `param_history`）同时保存
    /// 宿主撤销条目的快照与本地历史位置的快照；旧 `authority_history` /
    /// 旧的两张旁路表已删除。
    ///
    /// 操作名固定是 `param_curve`；一次操作有自己名字时用
    /// `checkpoint_authority_step_as`。
    pub(in crate::editor) fn checkpoint_authority_step(&self) {
        self.checkpoint_authority_step_as(HistoryOp::ParamCurve.key());
    }

    /// 带操作名的 undo 点。
    ///
    /// 【`checkpoint` 不再是语义边界】组内的写入不再在这里开新步：组（`begin_undo_group`）
    /// 已开始时，写入只更新那一个手势的快照；没有组时这里开一个 autocommit 手势
    /// （单命令写入）。
    pub(in crate::editor) fn checkpoint_authority_step_as(&self, op: &str) {
        self.checkpoint_authority_step_with_source(
            op,
            hifishifter_kernel::state::HistorySource::Human,
            None,
        );
    }

    /// Like checkpoint_authority_step_as but records who produced the
    /// local-history step (Agent edits can then be safely undone by MCP).
    pub(in crate::editor) fn checkpoint_authority_step_with_source(
        &self,
        op: &str,
        source: hifishifter_kernel::state::HistorySource,
        detail_label: Option<String>,
    ) {
        if self.gesture_open() {
            return;
        }
        let Some(document) = self.document() else {
            return;
        };
        let Some(authority) = document.snapshot_edit_state() else {
            return;
        };
        let local_position = if self.host_history_enabled() {
            None
        } else {
            self.local_authority_checkpoint_with_source(op, &authority, source, detail_label)
        };
        document
            .param_history
            .lock_or_recover()
            .begin_gesture(op, authority, local_position, true);
    }

    /// 本地历史（无宿主撤销栈）里为一次参数手势压检查点并记下前后快照。
    fn local_authority_checkpoint(
        &self,
        op: &str,
        authority: &Arc<crate::state_channel::EditState>,
    ) -> Option<usize> {
        self.local_authority_checkpoint_with_source(
            op,
            authority,
            hifishifter_kernel::state::HistorySource::Human,
            None,
        )
    }

    fn local_authority_checkpoint_with_source(
        &self,
        op: &str,
        authority: &Arc<crate::state_channel::EditState>,
        source: hifishifter_kernel::state::HistorySource,
        detail_label: Option<String>,
    ) -> Option<usize> {
        let document = self.document()?;
        let timeline = self
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .clone();
        let mut history = self.history.lock_or_recover();
        let previous = history.position;
        let evicted = history::checkpoint_with_source(
            &mut history,
            &timeline,
            op.to_string(),
            source,
            detail_label,
            || None,
        );
        let next = history.position;
        drop(history);
        let mut steps = document.param_history.lock_or_recover();
        if evicted > 0 {
            steps.shift_local_keys(evicted);
        }
        steps.set_local_snapshot(previous, authority.clone());
        steps.set_local_snapshot(next, authority.clone());
        steps.prune_local_snapshots(hifishifter_kernel::state::model::MAX_UNDO_HISTORY + 1);
        Some(next)
    }

    /// 打开一个显式撤销组（`begin_undo_group`）。
    ///
    /// 重复 begin 是**乱序**，不是嵌套：前端必须显式传父 lease 折叠嵌套，后端不能
    /// 静默沿用上一笔的组状态（那会把两笔独立手势并成一个撤销点）。
    pub(in crate::editor) fn begin_undo_group(&self, label: &str) -> Result<(), String> {
        let mut gesture = self.gesture.lock_or_recover();
        if gesture.is_some() {
            return Err("nested gesture group while one is open".into());
        }
        *gesture = Some(label.to_owned());
        drop(gesture);
        // 任何组都可能包含参数写入（导入、音高互转、块命令…），所以组入口统一开始
        // 一次手势：没有参数写入的组在 end 时被丢弃（空手势不产生 Step / 宿主条目）。
        let Some(document) = self.document() else {
            return Ok(());
        };
        let Some(authority) = document.snapshot_edit_state() else {
            return Ok(());
        };
        let local_position = if self.host_history_enabled() {
            None
        } else {
            self.local_authority_checkpoint(label, &authority)
        };
        document.param_history.lock_or_recover().begin_gesture(
            label,
            authority,
            local_position,
            false,
        );
        Ok(())
    }

    /// 关闭显式撤销组（`end_undo_group`）。没有组时是幂等 no-op。
    pub(in crate::editor) fn end_undo_group(&self) {
        if self.gesture.lock_or_recover().take().is_some() {
            if let Some(document) = self.document() {
                document.param_history.lock_or_recover().end_gesture();
            }
        }
    }

    /// 当前本地历史位置是不是一次参数手势的落点。
    ///
    /// 【为什么还需要它】无宿主撤销栈的宿主（LocalHistory）走本地 TimelineHistory；
    /// 那里“只恢复控制数据、不回写宿主几何”的判据就是这一格。它是旧
    /// 旧位图的唯一用途，已并进 ParamHistory 的本地账。
    pub(in crate::editor) fn history_position_is_param(&self, position: usize) -> bool {
        self.document().is_some_and(|document| {
            document
                .param_history
                .lock_or_recover()
                .is_local_param_position(position)
        })
    }

    pub(in crate::editor) fn restore_authority_step(&self, target: usize) -> Option<bool> {
        let document = self.document()?;
        let snapshot = document
            .param_history
            .lock_or_recover()
            .local_snapshot(target)?;
        let authority = snapshot.authority.clone();
        let blocks = snapshot.param_block_edits.clone();
        let hash_before = authority.content_hash();
        match document.replace_authority_with_edits(authority, Some(blocks)) {
            Ok(curve_changed) => {
                let hash_after = document
                    .edits
                    .lock_or_recover_ranked(crate::sync::LockRank::Edits)
                    .authority
                    .content_hash();
                log::info!(
                    "[undo] verify target={target} hash_before={} hash_after={} equal={} curve_changed={curve_changed}",
                    short_hash(&hash_before),
                    short_hash(&hash_after),
                    hash_before == hash_after,
                );
                self.refresh_display_from_document();
                if curve_changed {
                    self.request_render();
                } else {
                    self.mark_metadata_dirty();
                }
                let layouts = document
                    .edits
                    .lock_or_recover_ranked(crate::sync::LockRank::Edits)
                    .param_block_edits
                    .clone();
                for root in layouts.keys() {
                    if let Ok(view) =
                        self.param_block_view_payload(&format!("{}{root}", self.namespace))
                    {
                        self.emit(
                            "param_block_view_updated",
                            json!({"rootTrackId":format!("{}{root}",self.namespace),"view":view}),
                        );
                    }
                }
                Some(curve_changed)
            }
            Err(error) => {
                log::warn!("[ara] parameter history restore failed: {error}");
                None
            }
        }
    }
}
