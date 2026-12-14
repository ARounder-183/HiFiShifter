//! `EditorSession` 的 **参数块编辑域命令**：param block 写入、GAME 区间恢复、
//! 参数权威代次（authority step）的检查点与恢复。
//!
//! 【为什么单独一个文件】参数块的提交事务与权威语义见 `docs/param-blocks.md`；
//! 撤销面板的操作名（`checkpoint_authority_step_as`）也在这里登记。
//! 方法自 `session.rs` 的巨型 `impl` 块机械搬家而来 —— 会话语义不动。

use super::*;
/// 把按**历史位置**索引的旁路表的键整体左移 `evicted` 格。
///
/// 【为什么必须做】`authority_history` / `block_edit_history` 的键是"插入那一刻的历史
/// 位置"，而历史到达上限之后每打一次点都会从头部淘汰一条 —— `position` 自己跟着减一，
/// 于是"键与 position 一起左移"在表面上看起来什么都没变。但键是**绝对**数字：淘汰
/// E 条之后，键 `k` 描述的是当前第 `k - E` 步。不左移就是每一步都错位一格，而撤销
/// 正是去读它们（用户看到的是"撤销跳到 100 步以前的那一笔"）。
fn shift_history_keys<T>(map: &mut std::collections::BTreeMap<usize, T>, evicted: usize) {
    if evicted == 0 {
        return;
    }
    let mut shifted = std::collections::BTreeMap::new();
    for (index, value) in std::mem::take(map) {
        // 【小于淘汰数的键直接丢掉】它们指向的那几步已经不在历史里了。
        if let Some(next) = index.checked_sub(evicted) {
            shifted.insert(next, value);
        }
    }
    *map = shifted;
}

/// 把 64 位十六进制的 blake3 摘要截成日志里可读的短形式。
///
/// 【为什么截】两个完整摘要并排就是 128 个字符，那会把整行挤出日志查看器的可视宽度，
/// 而这条读数的用途是"两个值相等吗" —— 前 16 个十六进制字符（64 位）足够回答它。
fn short_hash(hash: &str) -> &str {
    &hash[..hash.len().min(16)]
}

/// 把旁路表剪到与时间线上限同长（多出来的最旧几条再也撤不到）。
///
/// 【为什么不用 `index + 100 >= keep_from` 那种判据】它在 `position` 饱和到上限之后
/// **恒为真**，于是从此再也不剪枝，而撤销正是去读那些残留的键。
fn prune_history_keys<T>(map: &mut std::collections::BTreeMap<usize, T>) {
    let limit = hifishifter_kernel::state::model::MAX_UNDO_HISTORY + 1;
    while map.len() > limit {
        let Some(oldest) = map.keys().next().copied() else {
            break;
        };
        map.remove(&oldest);
    }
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
        // 【淘汰条数必须传下去】见 `history::checkpoint` 的返回值说明：位置会左移，
        // 而按位置索引的旁路表不会自己跟着移。旧实现用 `retain(|index| *index + 100 >=
        // keep_from)` 兜底 —— 那个判据在 `next` 饱和到 100 之后**恒为真**，于是从此
        // 再也不剪枝，而撤销正是去读那些错位的键。
        let evicted = history::checkpoint(&mut history, &timeline, op.to_string(), || None);
        let next = history.position;
        drop(history);
        let blocks = self
            .document()
            .map(|document| document.edits.lock_or_recover().param_block_edits.clone());
        {
            let mut steps = self.authority_history.lock_or_recover();
            shift_history_keys(&mut steps, evicted);
            steps.insert(previous, authority.clone());
            steps.insert(next, authority);
            prune_history_keys(&mut steps);
        }
        if let Some(blocks) = blocks {
            let mut layouts = self.block_edit_history.lock_or_recover();
            shift_history_keys(&mut layouts, evicted);
            layouts.insert(previous, blocks.clone());
            layouts.insert(next, blocks);
            prune_history_keys(&mut layouts);
        }
        // 【记下"这一步是参数手势"】见 `param_positions` 的说明：撤销按钮靠它决定
        // 这一下该由插件撤（有权威快照、不需要宿主）还是交给宿主（item 编辑之类）。
        {
            let mut positions = self.param_positions.lock_or_recover();
            if evicted > 0 {
                while positions
                    .front()
                    .is_some_and(|position| *position < evicted)
                {
                    positions.pop_front();
                }
                for position in positions.iter_mut() {
                    *position -= evicted;
                }
            }
            positions.push_back(next);
            while positions.len() > hifishifter_kernel::state::model::MAX_UNDO_HISTORY + 1 {
                positions.pop_front();
            }
        }
        self.publish_param_history_routing();
    }

    /// 把"这一下该谁撤"推给文档（视图层要同步答案，不能跨线程问会话）。
    ///
    /// 【为什么推而不是拉】`client.rs` 在**同一条线程**上要把 `undo_timeline` 分流成
    /// "插件撤"或"宿主撤"，而会话在另一条线程上。唯一可同步读的地方是文档里的原子量。
    ///
    /// 【为什么两个布尔就够】视图层只需要回答"这一下归谁"；归插件时具体撤到哪一步由
    /// 会话在命令里算（`position - 1`），那是它本来就有的信息。
    pub(in crate::editor) fn publish_param_history_routing(&self) {
        let Some(document) = self.document() else {
            return;
        };
        let position = self.history.lock_or_recover().position;
        let positions = self.param_positions.lock_or_recover();
        // 【判据是"当前这一步是参数手势"，不是"参数历史非空"】用户刚改过 item 时
        // 参数历史仍然非空，但这一下该撤的是那条 item 编辑 —— 撤曲线会让用户觉得
        // "按了撤销，动的却是别的地方"。
        //
        // 【为什么要交出整张位置表】`history_seek` 问的是"任意目标位置归谁"，
        // 两个布尔答不了；文档把位置表收成位图，于是两种问法都是 O(1) 无锁读。
        let snapshot: Vec<usize> = positions.iter().copied().collect();
        drop(positions);
        document.note_param_history_routing(position, &snapshot);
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
        // 【本节的唯一真正验收】要装回去的那一份与装回去之后文档里的那一份必须逐字相同。
        // 此前现场出现过 `[param] restore range=[161,162)` —— 也就是"只撤了 1 帧"，
        // 而任何一条日志都说不出它是不是该撤的全部。两个哈希放在一起，那类失败在读数里
        // 就不可能被误读成成功。
        let hash_before = authority.content_hash();
        match document.replace_authority_with_edits(authority, blocks) {
            Ok(curve_changed) => {
                let hash_after = document.edits.lock_or_recover().authority.content_hash();
                log::info!(
                    "[undo] verify target={target} hash_before={} hash_after={} equal={} curve_changed={curve_changed}",
                    short_hash(&hash_before),
                    short_hash(&hash_after),
                    hash_before == hash_after,
                );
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
