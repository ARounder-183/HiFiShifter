//! `EditorSession` 的 **参数块编辑域命令**：param block 写入、GAME 区间恢复、
//! 参数权威代次（authority step）的检查点与恢复。
//!
//! 【为什么单独一个文件】参数块的提交事务与权威语义见 `docs/param-blocks.md`；
//! 撤销面板的操作名（`checkpoint_authority_step_as`）也在这里登记。
//! 方法自 `session.rs` 的巨型 `impl` 块机械搬家而来 —— 会话语义不动。

use super::*;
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
            let timeline = self.timeline.lock_or_recover().clone();
            let native = root.strip_prefix(&self.namespace).unwrap_or(root);
            if let Some(document) = self.document() {
                document
                    .edits
                    .lock_or_recover()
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
            let mut timeline = self.timeline.lock_or_recover();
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
            let mut timeline = self.timeline.lock_or_recover();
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
            self.render_requested.store(true, Ordering::Release);
            self.notify_timeline();
        }
        self.note_authority_step();
        self.emit(
            "history_state",
            crate::editor::commands::history_state(self),
        );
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
            let timeline = self.timeline.lock_or_recover().clone();
            let native = root.strip_prefix(&self.namespace).unwrap_or(root);
            let current = if let Some(document) = self.document() {
                document
                    .edits
                    .lock_or_recover()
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

    /// 参数写入前的 undo 点：先把当前 authority 挂到当前位置，再把新步的占位
    /// 也填成“写入前”的权威；写入成功后再用 `note_authority_step` 覆盖新步。
    ///
    /// 操作名固定是 `param_curve`；一次操作有自己名字时用
    /// `checkpoint_authority_step_as`。
    pub(in crate::editor) fn checkpoint_authority_step(&self) {
        self.checkpoint_authority_step_as(HistoryOp::ParamCurve.key());
    }

    /// 带操作名的 undo 点。
    ///
    /// 【为什么需要】撤销面板按这个 key 显示"这一步做了什么"（词典里
    /// `history_op_<key>`）。`HistoryOp::HostPitchImport` / `HostPitchExport` 与它们的
    /// 五语系文案一直存在，但此前没有任何调用点用它们 —— 于是"导入 REAPER Take
    /// 音高"在撤销面板里显示成"参数曲线"，用户回退时看不出自己退回的是哪一步。
    pub(in crate::editor) fn checkpoint_authority_step_as(&self, op: &str) {
        if self.suppress_history.load(Ordering::Acquire) {
            return;
        }
        let Some(authority) = self.authority_step_snapshot() else {
            return;
        };
        let timeline = self.timeline.lock_or_recover().clone();
        let mut history = self.history.lock_or_recover();
        let previous = history.position;
        history::checkpoint(&mut history, &timeline, op.to_string(), || None);
        let next = history.position;
        drop(history);
        let mut steps = self.authority_history.lock_or_recover();
        steps.insert(previous, authority.clone());
        steps.insert(next, authority);
        // 历史分支被截断时，旧 index 的快照已无意义；保留有界即可。
        let keep_from = next.saturating_sub(1);
        steps.retain(|index, _| *index + 100 >= keep_from);
        drop(steps);
        if let Some(document) = self.document() {
            let blocks = document.edits.lock_or_recover().param_block_edits.clone();
            let mut layouts = self.block_edit_history.lock_or_recover();
            layouts.insert(previous, blocks.clone());
            layouts.insert(next, blocks);
            layouts.retain(|index, _| *index + 100 >= keep_from);
        }
    }

    pub(in crate::editor) fn restore_authority_step(&self, target: usize) -> Option<bool> {
        let authority = self
            .authority_history
            .lock_or_recover()
            .get(&target)
            .cloned();
        let authority = authority?;
        let document = self.document()?;
        let blocks = self
            .block_edit_history
            .lock_or_recover()
            .get(&target)
            .cloned();
        match document.replace_authority_with_edits(authority, blocks) {
            Ok(curve_changed) => {
                self.refresh_display_from_document();
                if curve_changed {
                    self.render_requested.store(true, Ordering::Release);
                } else {
                    self.mark_metadata_dirty();
                }
                let layouts = document.edits.lock_or_recover().param_block_edits.clone();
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
