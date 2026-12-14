//! 参数编辑的**撤销日志**（WP-4）。
//!
//! # 为什么需要它
//!
//! 参数曲线是**插件私有状态**。此前"让宿主替我们保存"的路线完全依赖一个未经验证的
//! 前提：宿主会在 `Undo_EndBlock2` 那一刻为每个组件调用 `getState`，判据是我们有没有
//! `setDirty`。实测（REAPER 7.85，53 个实例存活）否定它：`Undo_EndBlock2` 只要
//! 4–5 ms，`extra_flags=0` 时 0 ms —— 它没有碰任何插件。现场 5 h 20 m 里 12 次关块、
//! **0 次** `[undo] snapshot scope=document`，即 `encode_state` 从未被调用。
//!
//! 结论：撤销条目确实被创建了（标签也进了宿主的栈），但**内容里没有我们的数据**。
//! 所以插件必须自己保管撤销数据。
//!
//! # 用什么当触发器
//!
//! 宿主撤销游标（`Undo_GetCurEntry` + `Undo_GetUndoState`）。它一定存在、一定随用户的
//! Ctrl+Z 变化，而且与"宿主存不存插件状态"完全解耦。
//!
//! # 映射关系
//!
//! 每条记录是"宿主索引 `k` 这一笔**之后**的编辑权威"。于是
//!
//! > 游标停在 `k` ⇒ 我们的状态 = 索引 ≤ `k` 的**最后一条**记录的快照
//!
//! 这条映射天然处理"用户撤销的是别人的条目"：那些条目不在日志里，`k` 落回我们最近的
//! 记录，状态不变。
//!
//! # 为什么还要记 `host_state`
//!
//! 宿主的撤销栈在回退点截断：用户撤销到 `k` 之后再编辑，新条目会**占用** `k+1`。
//! 只看索引会把新条目当成我们的旧条目，于是把一段已经被撤销的曲线"复活"。状态标识是
//! 宿主给的、逐条目唯一的值 —— 索引相同而标识不同，就说明那一条已经被顶掉了。

use std::collections::VecDeque;
use std::sync::Arc;

use crate::state_channel::EditState;

/// 日志能记多少条。
///
/// 【为什么是有界】每条持有一份文档级 `EditState`（曲线 + 参数块 + 淡化）。无界等于把
/// 用户工程的历史整份搬进内存。64 步足够覆盖"画几笔再撤回"的全部真实用法；溢出时丢最旧
/// 的一条 —— 而丢掉的那条的**快照会接任基线**，所以"撤销到最旧记录之前"仍然给出正确的
/// 状态，只是再往前撤不动了。
pub(crate) const JOURNAL_CAPACITY: usize = 64;

/// 一条记录：宿主撤销栈上的一个条目 + 它**之后**的编辑权威。
pub(crate) struct JournalEntry {
    /// 关块之后 `Undo_GetCurEntry` 的读数。
    pub host_entry: i32,
    /// 同一刻 `Undo_GetUndoState` 的读数（宿主逐条目唯一，用于识别"被顶掉的条目"）。
    pub host_state: i32,
    /// 关块那一刻的**文档级**编辑权威。
    pub snapshot: Arc<EditState>,
    /// 手势名（`param_curve` …），只用于日志。
    pub label: String,
}

/// 游标读数：宿主索引 + 状态标识。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CursorReading {
    pub entry: i32,
    pub state: i32,
}

/// 一次待应用的撤销目标。
pub(crate) struct UndoApply {
    /// 触发它的游标读数（应用成功后记成"已应用"）。
    pub cursor: CursorReading,
    /// 要装回权威的那一份。
    pub snapshot: Arc<EditState>,
    /// 这一份是哪一笔（只用于日志）。
    pub label: String,
    /// 解析到的目标标识：命中的条目索引；基线为 `None`。
    ///
    /// 【为什么需要它】游标在一次撤销里会经过多个位置，而它们可能解析到**同一个**目标
    /// （用户撤销的是别人的条目）。用"目标"去重，才能做到"每个目标只应用一次"。
    pub target: Option<i32>,
}

/// 有界撤销日志。**纯数据结构**：不碰文档、不碰宿主，全部判定都可单测。
#[derive(Default)]
pub(crate) struct UndoJournal {
    entries: VecDeque<JournalEntry>,
    /// 最旧记录**之前**的状态（"撤销掉第一笔"要回到的那一份）。
    baseline: Option<Arc<EditState>>,
    /// 最近一次开块**之前**抓到的权威；下一次 [`Self::record`] 会把它当成基线。
    pre_block: Option<Arc<EditState>>,
    /// 已经应用到的游标（去重）。
    applied: Option<CursorReading>,
    /// 上一次**成功**应用的目标（同目标不重复应用）。
    last_target: Option<Option<i32>>,
    /// 待应用的目标（应用失败时留着，下一拍重试）。
    pending: Option<CursorReading>,
    /// 因为"超出可撤销范围"而放弃的次数（调用方据此说一次，不刷屏）。
    unresolved: u64,
}

impl UndoJournal {
    /// 还需要一份"第一笔之前"的基线吗（调用方据此决定要不要抓快照）。
    pub(crate) fn needs_baseline(&self) -> bool {
        self.entries.is_empty() && self.pre_block.is_none()
    }

    /// 记下"一个撤销块正要开"这一刻的权威。
    ///
    /// 【为什么在开块时抓】[`Self::record`] 在关块时跑，那时权威已经是**编辑之后**的。
    /// 而"撤销掉第一笔"要回到的是编辑**之前**的那一份 —— 只有开块那一刻还拿得到它。
    ///
    /// 【为什么只留第一份】一次手势里的多笔写入共用一个块；后到的"开块前"快照与第一份
    /// 是同一个状态（块还没关，权威没变），再存一份只是白占内存。
    pub(crate) fn note_block_open(&mut self, pre: Arc<EditState>) {
        if self.pre_block.is_none() {
            self.pre_block = Some(pre);
        }
    }

    /// 关块之后记一条。`post` 是关块那一刻的文档级权威。
    pub(crate) fn record(&mut self, cursor: CursorReading, post: Arc<EditState>, label: &str) {
        // 【回退点截断】宿主会把新条目写进被撤销掉的位置；我们这里的旧记录必须一起
        // 作废，否则同一个索引上会同时存在"旧的那一笔"与"新的那一笔"。
        while self
            .entries
            .back()
            .is_some_and(|entry| entry.host_entry >= cursor.entry)
        {
            self.entries.pop_back();
        }
        if self.entries.is_empty() {
            // 第一笔（或回退点之后的第一笔）：基线就是开块前的那一份。
            //
            // 【为什么不回落到旧基线】旧的基线描述的是"很久以前某条记录之前"。回退点
            // 之后重新开始记时，用户此刻的状态才是新的起点；沿用旧基线会让"再撤一步"
            // 跳回一个早已不存在的状态。抓不到就当作没有基线（宁可撤不动，不可撤错）。
            self.baseline = self.pre_block.take();
        } else {
            self.pre_block = None;
        }
        self.entries.push_back(JournalEntry {
            host_entry: cursor.entry,
            host_state: cursor.state,
            snapshot: post,
            label: label.to_owned(),
        });
        while self.entries.len() > JOURNAL_CAPACITY {
            // 【溢出时基线接任】丢掉最旧的一条之后，"撤销到它之前"仍然要给出正确的
            // 状态 —— 那正是它自己的快照（它之后的状态由下一条承担）。
            if let Some(dropped) = self.entries.pop_front() {
                self.baseline = Some(dropped.snapshot);
            }
        }
        // 刚记下的这一笔就是当前状态：不需要再"应用"一次。
        self.applied = Some(cursor);
        self.last_target = Some(Some(cursor.entry));
        self.pending = None;
    }

    /// 观察一次游标读数（宿主线程每拍读一次）。
    pub(crate) fn observe(&mut self, cursor: CursorReading) {
        if self.applied == Some(cursor) {
            return;
        }
        // 【还没有任何可撤销的记录】那就只是跟着游标走，不产生待应用的目标。
        // 没有这一条，每一份工程打开时都会报一次"超出可撤销范围"。
        if self.entries.is_empty() && self.baseline.is_none() {
            self.applied = Some(cursor);
            return;
        }
        // 【被顶掉的条目】索引相同、状态标识不同 ⇒ 那一条已经不是我们的那一条了。
        if let Some(position) = self
            .entries
            .iter()
            .position(|entry| entry.host_entry == cursor.entry)
        {
            if self.entries[position].host_state != cursor.state {
                self.entries.truncate(position);
                // 基线仍然有效：它描述的是"最旧记录之前"，与这一条无关。
            }
        }
        self.pending = Some(cursor);
    }

    /// 取出待应用的目标并解析出它对应的快照。
    ///
    /// 【三种返回】`(None, false)` = 没有待应用的东西（或目标与上次相同，已跳过）；
    /// `(Some(apply), false)` = 该应用；`(None, true)` = 有待应用的目标但**超出可撤销
    /// 范围**（日志被截断 / 宿主换了工程）。后者要留一条读数，不能静默。
    pub(crate) fn take_pending(&mut self) -> (Option<UndoApply>, bool) {
        let Some(cursor) = self.pending.take() else {
            return (None, false);
        };
        match self.resolve(cursor.entry) {
            Some((snapshot, label, target)) => {
                // 【同一个目标只应用一次】游标在一次撤销里会经过多个位置，而它们可能
                // 解析到同一个目标（用户撤销的是别人的条目）。重复应用是一次全量合入
                // 加一次全根重合成 —— 53 个实例上那是几百毫秒的宿主卡顿。
                if self.last_target == Some(target) {
                    self.applied = Some(cursor);
                    return (None, false);
                }
                (
                    Some(UndoApply {
                        cursor,
                        snapshot,
                        label,
                        target,
                    }),
                    false,
                )
            }
            None => {
                self.unresolved = self.unresolved.saturating_add(1);
                // 【记住这个游标】不记的话每一拍都会重试同一次无解的解析。
                self.applied = Some(cursor);
                (None, true)
            }
        }
    }

    /// 游标停在 `entry` 时，我们该处于的状态。
    fn resolve(&self, entry: i32) -> Option<(Arc<EditState>, String, Option<i32>)> {
        if let Some(found) = self
            .entries
            .iter()
            .rev()
            .find(|candidate| candidate.host_entry <= entry)
        {
            return Some((
                found.snapshot.clone(),
                found.label.clone(),
                Some(found.host_entry),
            ));
        }
        // 游标在我们记录的第一笔之前：回到基线（"第一笔之前"的那一份）。
        self.baseline
            .clone()
            .map(|snapshot| (snapshot, "baseline".to_owned(), None))
    }

    /// 应用成功之后推进水位。
    pub(crate) fn note_applied(&mut self, apply: &UndoApply) {
        self.applied = Some(apply.cursor);
        self.last_target = Some(apply.target);
    }

    /// 应用失败（revision 冲突 / 时间线还没发布）⇒ 目标留着，下一拍重试。
    pub(crate) fn requeue(&mut self, apply: &UndoApply) {
        if self.pending.is_none() {
            self.pending = Some(apply.cursor);
        }
    }

    /// 待应用的目标还在吗（调用方据此决定要不要做一次重活）。
    pub(crate) fn has_pending(&self) -> bool {
        self.pending.is_some()
    }

    /// 这一代日志一共放弃过多少次"超出可撤销范围"。
    pub(crate) fn unresolved(&self) -> u64 {
        self.unresolved
    }

    /// 记录条数（诊断读数）。
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// 清空（文档关闭 / 宿主换工程）。
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.baseline = None;
        self.pre_block = None;
        self.applied = None;
        self.last_target = None;
        self.pending = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot(tag: u64) -> Arc<EditState> {
        let mut state = EditState::default();
        state.revision = tag;
        Arc::new(state)
    }

    fn cursor(entry: i32) -> CursorReading {
        CursorReading {
            entry,
            // 状态标识取一个与索引无关的值，模拟宿主的"逐条目唯一"。
            state: entry * 7 + 1,
        }
    }

    /// **游标序列必须翻译成正确的应用序列，而且每个目标只应用一次。**
    ///
    /// 【为什么这条是 WP-4 的核心不变量】撤销的全部正确性都压在"游标 → 快照"这条映射
    /// 上。一次 Ctrl+Z 之后宿主可能连续给出多个读数（重绘、其它插件的条目），把它们
    /// 逐条翻译成一次全量合入就是 53 个实例上的几百毫秒卡顿。
    #[test]
    fn the_cursor_sequence_applies_each_target_once() {
        let mut journal = UndoJournal::default();
        journal.note_block_open(snapshot(0));
        journal.record(cursor(2), snapshot(2), "param_curve");
        journal.record(cursor(3), snapshot(3), "param_curve");
        journal.record(cursor(4), snapshot(4), "param_curve");
        // 撤销两笔：4 → 2。
        journal.observe(cursor(3));
        let (first, unresolved) = journal.take_pending();
        let first = first.expect("游标 3 必须解析到第 3 条");
        assert!(!unresolved);
        assert_eq!(first.target, Some(3));
        assert_eq!(first.snapshot.revision, 3);
        journal.note_applied(&first);
        // 同一位置再看一次：不重复应用。
        journal.observe(cursor(3));
        assert!(journal.take_pending().0.is_none());
        // 再撤一笔，到我们第一笔之前 ⇒ 基线。
        journal.observe(cursor(1));
        let (second, _) = journal.take_pending();
        let second = second.expect("游标 1 必须解析到基线");
        assert_eq!(second.target, None);
        assert_eq!(second.snapshot.revision, 0, "基线是编辑之前的那一份");
        journal.note_applied(&second);
        // 重做回到 4：目标又变了，必须应用。
        journal.observe(cursor(4));
        let (third, _) = journal.take_pending();
        assert_eq!(third.expect("重做必须应用").target, Some(4));
    }

    /// **超出容量之后仍然能撤销最近 64 步，而且不会错乱。**
    ///
    /// 【为什么钉住】溢出时丢最旧的一条，而"撤销到最旧记录之前"必须仍然给出**正确**的
    /// 状态 —— 那由被丢掉那一条自己的快照接任基线。写错这一步的后果是"撤到第 65 步时
    /// 曲线跳回一个很早的状态"，而它只在长时间编辑之后才出现。
    #[test]
    fn an_overflowing_journal_still_undoes_the_last_sixty_four_steps() {
        let mut journal = UndoJournal::default();
        journal.note_block_open(snapshot(0));
        for entry in 1..=(JOURNAL_CAPACITY as i32 + 8) {
            journal.record(cursor(entry), snapshot(entry as u64), "param_curve");
        }
        assert_eq!(journal.len(), JOURNAL_CAPACITY);
        // 最旧保留的那一条是 9（1..=72 里丢掉前 8 条）。
        let oldest = 9;
        journal.observe(cursor(oldest));
        let (apply, unresolved) = journal.take_pending();
        let apply = apply.expect("最旧保留的一条必须还能撤销");
        assert!(!unresolved);
        assert_eq!(apply.target, Some(oldest));
        assert_eq!(apply.snapshot.revision, oldest as u64);
        // 再往前一步 ⇒ 基线（= 被丢掉那一条的快照），而不是"没有答案"。
        journal.observe(cursor(oldest - 1));
        let (apply, unresolved) = journal.take_pending();
        let apply = apply.expect("溢出之后基线仍然必须给出答案");
        assert!(!unresolved);
        assert_eq!(apply.target, None);
        assert_eq!(
            apply.snapshot.revision,
            (oldest - 1) as u64,
            "基线必须是「最旧保留记录之前」的那一份"
        );
    }

    /// **索引相同、状态标识不同 ⇒ 那一条已经被顶掉了，不得被"复活"。**
    ///
    /// 【现场形状】撤销一笔 → 在宿主里做一次别的编辑（宿主截断栈并占用同一个索引）→
    /// 再撤销。只看索引会把新条目当成我们的旧条目，于是把一段已经被撤销的曲线装回去。
    #[test]
    fn a_replaced_entry_is_dropped_instead_of_resurrected() {
        let mut journal = UndoJournal::default();
        journal.note_block_open(snapshot(0));
        journal.record(cursor(2), snapshot(2), "param_curve");
        // 宿主在索引 2 上换了一条**别的**条目。
        let replaced = CursorReading {
            entry: 2,
            state: 999,
        };
        journal.observe(replaced);
        let (apply, unresolved) = journal.take_pending();
        // 被顶掉之后日志里已经没有那一条了，只剩基线。
        assert!(!unresolved, "还有基线可回，不算超出范围");
        let apply = apply.expect("必须回落到基线");
        assert_eq!(apply.target, None);
        assert_eq!(apply.snapshot.revision, 0);
    }

    /// **一份从未记录过的日志不得产生任何应用，也不得报"超出范围"。**
    #[test]
    fn a_journal_without_records_never_reports_an_apply() {
        let mut journal = UndoJournal::default();
        for entry in [0, 1, 2, 5] {
            journal.observe(cursor(entry));
            let (apply, unresolved) = journal.take_pending();
            assert!(apply.is_none());
            assert!(!unresolved, "打开工程时不得报「超出可撤销范围」");
        }
        assert_eq!(journal.unresolved(), 0);
    }

    /// 应用失败时目标必须留着（下一拍重试），不能静默丢弃。
    #[test]
    fn a_failed_apply_is_retried_on_the_next_tick() {
        let mut journal = UndoJournal::default();
        journal.note_block_open(snapshot(0));
        journal.record(cursor(1), snapshot(1), "param_curve");
        journal.observe(cursor(0));
        let (apply, _) = journal.take_pending();
        let apply = apply.expect("游标 0 必须解析到基线");
        journal.requeue(&apply);
        assert!(journal.has_pending(), "失败的目标必须留着");
        let (again, _) = journal.take_pending();
        assert_eq!(
            again.expect("下一拍必须重试").target,
            None,
            "重试的仍然是同一个目标"
        );
    }
}
