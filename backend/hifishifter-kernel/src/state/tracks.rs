//! `TimelineState` 的 **轨道命令层**：增删、移动、复制、排序、树形结构归一化、
//! 状态选择，以及 root track 的解析与音量投算。
//!
//! 【为什么单独一个文件】轨道树的递归操作（normalize/walk/place）自成一体。
//! 方法从 `model.rs` 的巨型 `impl` 块机械搬家而来 —— 零行为变化；类型真值
//! 仍在 [`super::model`]。

use super::model::*;
use std::collections::HashMap;

/// 一条轨道的**有效输出状态**（含父链音量、静音与 solo 的最终结果）。
///
/// 这是“轨道推子/静音/solo 如何作用于声音”的唯一语义。App 播放快照、离线
/// 混音与 MIDI 试听都必须从同一份结果取值 —— 三处各写一份父子链与 solo
/// 优先规则，迟早会出现“推子一样、试听却不一样响”的相位差。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackOutputGain {
    /// 沿父链逐节点钳制后相乘的线性增益。
    pub gain: f32,
    /// 父链静音与 solo 规则合并后的最终静音。
    pub muted: bool,
    /// 当前工程存在 solo 时，该轨道是否属于被 solo 的分支。
    pub solo_ok: bool,
}

/// 计算全部轨道的有效输出状态。
///
/// 规则与音频引擎历史实现逐字一致：
/// - 增益沿 parent 链相乘（folder 推子天然串联）；
/// - 任一祖先静音即静音；
/// - 存在任何 solo 时，只有被 solo 的分支可听；且 solo 覆盖自身/祖先的 mute。
pub fn compute_track_output_gains(tracks: &[Track]) -> HashMap<String, TrackOutputGain> {
    let by_id: HashMap<&str, &Track> = tracks.iter().map(|t| (t.id.as_str(), t)).collect();
    let any_solo = tracks.iter().any(|t| t.solo);
    let mut out = HashMap::with_capacity(tracks.len());

    for track in tracks {
        let mut gain = 1.0f32;
        let mut muted = false;
        let mut soloed = false;
        let mut cursor = Some(track.id.as_str());
        let mut safety = 0usize;
        while let Some(id) = cursor {
            let Some(node) = by_id.get(id) else {
                break;
            };
            gain *= crate::gain::clamp_gain(node.volume);
            muted |= node.muted;
            soloed |= node.solo;
            cursor = node.parent_id.as_deref();
            safety += 1;
            if safety > 2048 {
                break;
            }
        }
        out.insert(
            track.id.clone(),
            TrackOutputGain {
                gain,
                muted: if any_solo && soloed { false } else { muted },
                solo_ok: !any_solo || soloed,
            },
        );
    }
    out
}

impl TimelineState {
    pub(super) fn root_track_kind(&self, root_track_id: &str) -> SynthPipelineKind {
        self.tracks
            .iter()
            .find(|track| track.id == root_track_id)
            .map(|track| SynthPipelineKind::from_track_algo(&track.pitch_analysis_algo))
            .unwrap_or(SynthPipelineKind::WorldVocoder)
    }

    pub fn resolve_root_track_id(&self, track_id: &str) -> Option<String> {
        if track_id.trim().is_empty() {
            return None;
        }
        let mut cur = track_id.to_string();
        let mut safety = 0;
        loop {
            let parent = self
                .tracks
                .iter()
                .find(|t| t.id == cur)
                .and_then(|t| t.parent_id.clone());
            match parent {
                Some(p) if !p.trim().is_empty() => {
                    cur = p;
                }
                _ => return Some(cur),
            }
            safety += 1;
            if safety > 2048 {
                return Some(cur);
            }
        }
    }

    /// 一次性构建 `track_id -> root_track_id` 映射。
    ///
    /// 【为什么需要】[`Self::resolve_root_track_id`] 每次调用都要沿 parent 链走
    /// 一遍，每跳一次 `to_string` 分配加一次对 `tracks` 的线性 `find`。它在
    /// **按 clip** 的热循环里被反复调用（`build_snapshot`、
    /// `handle_update_timeline`、`schedule_stretch_jobs`），于是整段成本是
    /// O(clips × tracks × depth)。这里一次建表，后续查询 O(1)。
    ///
    /// 【与 `resolve_root_track_id` 的关系】两者语义**必须**一致，由
    /// `tests/root_track_map.rs` 逐例对拍守住。注意 `resolve_root_track_id` 对
    /// **未知** track_id 返回的是它自己（而不是 `None`），因此消费方要写
    /// `map.get(id).copied().unwrap_or(id)` 才是逐字等价。
    ///
    /// 【环】parent 链成环时 `resolve_root_track_id` 靠 `safety > 2048` 才停下，
    /// 落点取决于循环次数的奇偶，本身就没有可依赖的语义；本函数在**重访**时立即
    /// 停在环内当前节点，保证构表一定终止。
    pub fn root_track_map(&self) -> HashMap<&str, &str> {
        let by_id: HashMap<&str, &Track> = self.tracks.iter().map(|t| (t.id.as_str(), t)).collect();
        let mut roots: HashMap<&str, &str> = HashMap::with_capacity(self.tracks.len());
        for track in &self.tracks {
            // 沿 parent 链上行；路径上的每个节点都写进表里（共享同一根），
            // 因此整棵树的构表成本是 O(tracks) 而不是 O(tracks × depth)。
            let mut path: Vec<&str> = Vec::new();
            let mut cur = track.id.as_str();
            let root = loop {
                if let Some(&known) = roots.get(cur) {
                    break known;
                }
                if path.contains(&cur) {
                    break cur;
                }
                path.push(cur);
                match by_id.get(cur).and_then(|t| t.parent_id.as_deref()) {
                    // 父节点**不需要真实存在**：`resolve_root_track_id` 会把
                    // `parent_id` 直接当成下一个 cur，下一轮 `find` 找不到才停 ——
                    // 于是"父缺失"时它返回的是**那个缺失父的 id**，而不是子节点自己。
                    // 这里必须逐字复刻，否则子轨道参数会挂到不同的根上。
                    Some(parent) if !parent.trim().is_empty() => {
                        cur = parent;
                    }
                    _ => break cur,
                }
            };
            for id in path {
                roots.insert(id, root);
            }
        }
        roots
    }

    /// 轨道有效推子增益：沿 parent 链逐节点相乘（与渲染端
    /// `compute_track_gains` 的音量部分同款）。供 REAPER 包络导出的
    /// "绝对值 = 链式增益 × 曲线" 与导入的相对化除法使用。
    pub fn effective_track_volume(&self, track_id: &str) -> f32 {
        let mut gain = 1.0f32;
        let mut cur: Option<String> = Some(track_id.to_string());
        let mut safety = 0usize;
        while let Some(id) = cur {
            let Some(node) = self.tracks.iter().find(|t| t.id == id) else {
                break;
            };
            gain *= crate::gain::clamp_gain(node.volume);
            cur = node.parent_id.clone();
            safety += 1;
            if safety > 256 {
                break;
            }
        }
        gain
    }

    /// 轨道顺序的单一事实来源：`tracks` Vec 的顺序 == UI 显示顺序（树形 DFS）。
    ///
    /// - 同级排序键 = (order, 归一化前的 Vec 下标)：对历史数据 / 归一化前的
    ///   临时 order 值也能得到稳定确定的结果；
    /// - 孤儿（parent 不存在）、环、超深链（>64 层）的轨道兜底为根轨道；
    /// - 归一化后每个 `order` = 同级序号（0-based），`next_track_order`
    ///   收敛为 `tracks.len() + 1`。
    ///
    /// 所有改变轨道集合 / 层级 / 顺序的入口（增删移克隆、导入、粘贴、
    /// 工程加载、撤销恢复）都必须在收尾调用一次。此后所有消费方**直接按
    /// Vec 顺序**读取显示顺序（REAPER 导出、粘贴轨道映射、payload 构造），
    /// 不再各自按 `order` 排序。
    /// 合并外部导入的轨道（REAPER / VocalShifter 导入与剪贴板粘贴共用）：
    /// 导入轨道的 order 统一置为"现有根级数量"（同级排序键相同 → 归一化时
    /// 按 Vec 序稳定排在既有根之后），随后 normalize_track_vec 重写全部
    /// 同级序号。抽取为单一入口，防止四处合并规则分叉。
    pub fn append_imported_tracks(&mut self, tracks: Vec<Track>) {
        if tracks.is_empty() {
            return;
        }
        let root_base = self.tracks.iter().filter(|t| t.parent_id.is_none()).count() as i32;
        for mut track in tracks {
            track.order = root_base;
            self.tracks.push(track);
        }
        self.normalize_track_vec();
    }

    pub fn normalize_track_vec(&mut self) {
        let total = self.tracks.len();
        if total == 0 {
            return;
        }

        // 1) 同级分组：parent_id → 归一化前的 Vec 下标列表。
        let mut children_of: HashMap<Option<String>, Vec<usize>> = HashMap::new();
        for (idx, t) in self.tracks.iter().enumerate() {
            children_of
                .entry(t.parent_id.clone())
                .or_default()
                .push(idx);
        }
        // 2) 同级排序键 = (order, 归一化前 Vec 下标)。
        for siblings in children_of.values_mut() {
            siblings.sort_by_key(|&idx| (self.tracks[idx].order, idx));
        }

        // 3) 根级 = parent 为空 + 兜底（parent 指向不存在轨道的孤儿）。
        //    孤儿的悬空 parent_id 直接修复为 None（作为真根参与 DFS）：
        //    否则"Vec 顺序 == 显示顺序"不变式在三处消费者之间破裂 ——
        //    normalize 把孤儿按根排序、visual_track_ids 完全丢掉它、
        //    build_track_payload 把它追加到末尾，同一份数据呈现三种顺序。
        //    （parent 存在但成环 / 超深的轨道在 DFS 后统一兜底为根。）
        let mut roots: Vec<usize> = children_of
            .get(&None::<String>)
            .cloned()
            .unwrap_or_default();
        let mut orphan_indices: Vec<usize> = Vec::new();
        for (idx, t) in self.tracks.iter().enumerate() {
            if let Some(pid) = t.parent_id.as_deref() {
                if !self.tracks.iter().any(|p| p.id == pid) {
                    orphan_indices.push(idx);
                }
            }
        }
        roots.extend_from_slice(&orphan_indices);
        roots.sort_by_key(|&idx| (self.tracks[idx].order, idx));
        roots.dedup();
        for &idx in &orphan_indices {
            self.tracks[idx].parent_id = None;
        }

        let mut new_vec: Vec<Track> = Vec::with_capacity(total);
        let mut visited = vec![false; total];
        let mut sibling_rank: HashMap<Option<String>, i32> = HashMap::new();

        fn walk(
            idx: usize,
            depth: u32,
            tracks: &[Track],
            children_of: &HashMap<Option<String>, Vec<usize>>,
            visited: &mut [bool],
            sibling_rank: &mut HashMap<Option<String>, i32>,
            out: &mut Vec<Track>,
        ) {
            if depth > 64 || visited[idx] {
                return;
            }
            visited[idx] = true;
            let mut track = tracks[idx].clone();
            // 同级序号按 DFS 访问顺序连续分配（同 parent 的子轨道在 DFS 中
            // 连续访问，故计数器按 parent 键累计即可）。
            let rank = sibling_rank.entry(track.parent_id.clone()).or_insert(0);
            track.order = *rank;
            *rank += 1;
            out.push(track);
            if depth < 64 {
                let child_key = tracks[idx].id.clone();
                if let Some(children) = children_of.get(&Some(child_key)) {
                    for &child in children {
                        walk(
                            child,
                            depth + 1,
                            tracks,
                            children_of,
                            visited,
                            sibling_rank,
                            out,
                        );
                    }
                }
            }
        }

        for root in roots {
            walk(
                root,
                0,
                &self.tracks,
                &children_of,
                &mut visited,
                &mut sibling_rank,
                &mut new_vec,
            );
        }
        // 兜底：环 / 超深等不可达轨道按 (order, 原下标) 追加为根。
        // 同样修复悬空引用：不可达子树的挂链整体拍平为独立根，保证
        // visual_track_ids / build_track_payload 与 Vec 顺序一致。
        let mut leftovers: Vec<usize> = (0..total).filter(|&idx| !visited[idx]).collect();
        leftovers.sort_by_key(|&idx| (self.tracks[idx].order, idx));
        for &idx in &leftovers {
            self.tracks[idx].parent_id = None;
        }
        for idx in leftovers {
            walk(
                idx,
                0,
                &self.tracks,
                &children_of,
                &mut visited,
                &mut sibling_rank,
                &mut new_vec,
            );
        }

        self.tracks = new_vec;
        self.next_track_order = self.tracks.len() as i32 + 1;
    }

    /// 把 `track_id` 安插到其同级序列的 `target_index` 位（0-based，
    /// 不含自身计数——与前端 `computeDropSpec` 的语义一致）：
    /// 重写同级 order 后归一化，物理重排整个 Vec。
    fn place_track_among_siblings(&mut self, track_id: &str, target_index: usize) {
        let parent_id = self
            .tracks
            .iter()
            .find(|t| t.id == track_id)
            .and_then(|t| t.parent_id.clone());
        let own_idx = match self.tracks.iter().position(|t| t.id == track_id) {
            Some(idx) => idx,
            None => return,
        };
        // 同级（不含自身），按当前显示顺序（order, Vec 下标）稳定排序。
        let mut siblings: Vec<usize> = self
            .tracks
            .iter()
            .enumerate()
            .filter(|&(_, t)| t.parent_id == parent_id && t.id != track_id)
            .map(|(idx, _)| idx)
            .collect();
        siblings.sort_by_key(|&idx| (self.tracks[idx].order, idx));
        let target_index = target_index.min(siblings.len());
        siblings.insert(target_index, own_idx);
        for (rank, idx) in siblings.iter().enumerate() {
            self.tracks[*idx].order = rank as i32;
        }
        self.normalize_track_vec();
    }

    pub fn add_track(
        &mut self,
        name: Option<String>,
        parent_track_id: Option<String>,
        index: Option<usize>,
    ) -> String {
        let id = new_id("track");
        let order = self.next_track_order;
        self.next_track_order += 1;

        // 调色板第一个颜色就是灰色（初始 Main 轨道色）：新建工程 Main = 灰
        // （palette[0]），此后添加的轨道按 蓝 → 紫 → … → 红 → 灰 → … 循环。
        let color = track_palette_color(self.tracks.len());

        let track = Track {
            id: id.clone(),
            name: name.unwrap_or_else(|| "Track".to_string()),
            parent_id: parent_track_id,
            order,
            muted: false,
            solo: false,
            volume: 1.0,

            compose_enabled: false,
            pitch_analysis_algo: PitchAnalysisAlgo::default(),
            color,
        };
        self.tracks.push(track);

        // 归一化：order 字段重写为同级序号、Vec 重排为 DFS 显示顺序。
        // 指定了插入位置时先按该位置安插同级序号。
        if let Some(i) = index {
            self.place_track_among_siblings(&id, i);
        } else {
            self.normalize_track_vec();
        }

        self.selected_track_id = Some(id.clone());
        id
    }

    /// 批量建出一整棵轨道子树，返回新建轨道的 id（按输入下标）。
    ///
    /// 【为什么必须批量】`add_track` 每建一条都跑一次 `normalize_track_vec`，而它要
    /// 重排整个 Vec、重写全部 order —— 建 N 条就是 O(N²) 次比较，外加 N 次
    /// `TimelineStatePayload` 全量快照的 IPC 往返（前端只能串行 await，因为
    /// `normalize_track_vec` 的孤儿修复要求父先于子存在）。建 48 条轨道因此是 48 次
    /// 全量快照。本方法在整棵树建完后只归一化一次，往返降到 1 次。
    ///
    /// 【为什么用下标而不是 id 描述父】调用方在建之前不可能知道新轨道的 id。用
    /// 下标描述整棵树，一次调用就能描述完。代价：**父必须排在子之前**（DFS 先序），
    /// 否则 `parent_index` 指向尚未创建的下标，会被当作根轨道。
    ///
    /// 【落点】`insert_index` 是整棵树的第一条根轨道在**根级**的目标位置，后续根轨道
    /// 依次紧随其后（`place_track_among_siblings` 的语义是"同级第 index 位"）。
    pub fn add_track_tree(
        &mut self,
        nodes: &[TrackTreeNode],
        insert_index: Option<usize>,
    ) -> Vec<String> {
        let mut ids: Vec<String> = Vec::with_capacity(nodes.len());
        let mut root_indices: Vec<usize> = Vec::new();
        for (index, node) in nodes.iter().enumerate() {
            let id = new_id("track");
            let order = self.next_track_order;
            self.next_track_order += 1;
            let parent_id = match node.parent_index {
                Some(parent) if parent < index => ids.get(parent).cloned(),
                _ => None,
            };
            if parent_id.is_none() {
                root_indices.push(index);
            }
            let color = track_palette_color(self.tracks.len());
            self.tracks.push(Track {
                id: id.clone(),
                name: node.name.clone(),
                parent_id,
                order,
                muted: false,
                solo: false,
                volume: 1.0,
                compose_enabled: false,
                pitch_analysis_algo: PitchAnalysisAlgo::default(),
                color,
            });
            ids.push(id);
        }

        // 一次归一化（见方法头注释）。根轨道此时按输入顺序排在末尾。
        self.normalize_track_vec();

        // 整棵树的根级落点：把根轨道按顺序安插到 `insert_index` 起的位置。
        if let Some(base) = insert_index {
            for (offset, node_index) in root_indices.iter().enumerate() {
                let id = ids[*node_index].clone();
                self.place_track_among_siblings(&id, base + offset);
            }
        }

        // 选中第一条根轨道。`add_track` 会把选中设成"最后建的那条"（通常是某个
        // 子轨道），对"我刚导入的东西在哪"这个问题给不出答案。
        if let Some(first_root) = root_indices.first() {
            self.selected_track_id = Some(ids[*first_root].clone());
        }
        ids
    }

    /// 克隆轨道：
    /// - 普通子轨道：创建新子轨道（同 parent），克隆所有 clip
    /// - 根轨道：创建整个轨道组（根 + 后代），克隆所有 clip + params_by_root_track
    ///
    /// 克隆体安插在源轨道显示位置之后一位；同级序号与 Vec 顺序由
    /// `normalize_track_vec` 统一重写（无需移位启发式，也不产生 order 冲突）。
    pub fn duplicate_track(&mut self, track_id: &str) -> Vec<String> {
        use std::collections::HashMap;

        let source = match self.tracks.iter().find(|t| t.id == track_id) {
            Some(t) => t.clone(),
            None => return vec![],
        };

        let is_root = source.parent_id.is_none();

        if is_root {
            // ── 根轨道：收集整棵子树 ──
            let mut all_ids = vec![track_id.to_string()];
            let mut idx = 0;
            while idx < all_ids.len() {
                let cur = all_ids[idx].clone();
                for child in self
                    .tracks
                    .iter()
                    .filter(|t| t.parent_id.as_deref() == Some(cur.as_str()))
                    .map(|t| t.id.clone())
                    .collect::<Vec<_>>()
                {
                    all_ids.push(child);
                }
                idx += 1;
                if idx > 4096 {
                    break;
                }
            }

            // old_id → new_id 映射
            let id_map: HashMap<String, String> = all_ids
                .iter()
                .map(|old| (old.clone(), new_id("track")))
                .collect();

            let mut new_track_ids = Vec::new();

            // 克隆轨道。order 暂拷源值（归一化时统一重写为同级序号）。
            for old_id in &all_ids {
                let src_track = match self.tracks.iter().find(|t| &t.id == old_id) {
                    Some(t) => t,
                    None => continue,
                };
                let new_tid = id_map[old_id].clone();
                let new_parent = src_track
                    .parent_id
                    .as_ref()
                    .and_then(|pid| id_map.get(pid))
                    .cloned();

                let mut cloned = src_track.clone();
                cloned.id = new_tid.clone();
                cloned.parent_id = new_parent;
                cloned.order = src_track.order;
                // 根轨道名称加 " (Copy)" 后缀
                if old_id == track_id {
                    cloned.name = format!("{} (Copy)", cloned.name);
                }
                self.tracks.push(cloned);
                new_track_ids.push(new_tid);
            }

            // 克隆所有 clip
            let clips_to_clone: Vec<Clip> = self
                .clips
                .iter()
                .filter(|c| all_ids.contains(&c.track_id))
                .cloned()
                .collect();
            for clip in clips_to_clone {
                let new_cid = new_id("clip");
                let new_tid = id_map[&clip.track_id].clone();
                let mut cloned = clip;
                cloned.id = new_cid;
                cloned.track_id = new_tid;
                self.clips.push(cloned);
            }

            // 克隆 params_by_root_track
            let new_root_id = id_map[track_id].clone();
            if let Some(params) = self.params_by_root_track.get(track_id).cloned() {
                self.params_by_root_track
                    .insert(new_root_id.clone(), params);
            }

            // 克隆根安插到源根显示位置之后一位（Vec 序 == 显示序，不变式）。
            let source_rank = self
                .tracks
                .iter()
                .take_while(|t| t.id != track_id)
                .filter(|t| t.parent_id.is_none())
                .count();
            self.place_track_among_siblings(&new_root_id, source_rank + 1);

            self.selected_track_id = Some(new_root_id);
            new_track_ids
        } else {
            // ── 普通子轨道：只克隆单个轨道 + 其 clip ──
            // 源轨道在同级显示序列（Vec 序，不变式）中的位置。
            let parent_id = source.parent_id.clone();
            let source_rank = self
                .tracks
                .iter()
                .filter(|t| t.parent_id == parent_id)
                .position(|t| t.id == track_id)
                .unwrap_or(0);

            let new_tid = new_id("track");

            let mut cloned = source.clone();
            cloned.id = new_tid.clone();
            cloned.name = format!("{} (Copy)", cloned.name);
            cloned.order = source.order;
            self.tracks.push(cloned);

            // 克隆 clip
            let clips_to_clone: Vec<Clip> = self
                .clips
                .iter()
                .filter(|c| c.track_id == track_id)
                .cloned()
                .collect();
            for clip in clips_to_clone {
                let new_cid = new_id("clip");
                let mut cloned = clip;
                cloned.id = new_cid;
                cloned.track_id = new_tid.clone();
                self.clips.push(cloned);
            }

            // 安插到源轨道之后一位（同级序号重写 + 归一化）。
            self.place_track_among_siblings(&new_tid, source_rank + 1);

            self.selected_track_id = Some(new_tid.clone());
            vec![new_tid]
        }
    }

    /// 克隆轨道并把克隆子树放置到指定位置（目标父级 + 同级 index）。
    ///
    /// 用于“复制拖动”修饰键下的轨道头拖拽：克隆内容与 `duplicate_track`
    /// 一致（根轨道含整棵子树），随后把克隆子树移动到用户拖放的位置。
    /// 目标位置以“不含被拖拽源轨道”的当前树为基准计算（前端
    /// `computeDropSpec` 的语义），因此不存在自嵌套环。
    pub fn duplicate_track_to(
        &mut self,
        track_id: &str,
        parent_track_id: Option<String>,
        target_index: usize,
    ) -> Vec<String> {
        let new_ids = self.duplicate_track(track_id);
        if let Some(new_root) = new_ids.first().cloned() {
            self.move_track(&new_root, target_index, parent_track_id);
        }
        new_ids
    }

    fn reorder_siblings(&mut self, track_id: &str, target_index: usize) {
        // 同级序号重写 + Vec 物理重排（单一事实来源见 normalize_track_vec）。
        self.place_track_among_siblings(track_id, target_index);
    }

    pub fn remove_track(&mut self, track_id: &str) {
        // 守卫：如果目标是根轨道且只剩最后一个根轨道，禁止删除。
        let target = self.tracks.iter().find(|t| t.id == track_id);
        let is_root = target.is_some_and(|t| t.parent_id.is_none());
        if is_root {
            let root_count = self.tracks.iter().filter(|t| t.parent_id.is_none()).count();
            if root_count <= 1 {
                return;
            }
        }

        // BFS 收集要删除的轨道及其所有后代。
        let mut to_remove = vec![track_id.to_string()];
        let mut idx = 0;
        while idx < to_remove.len() {
            let cur = to_remove[idx].clone();
            for child in self
                .tracks
                .iter()
                .filter(|t| t.parent_id.as_deref() == Some(cur.as_str()))
                .map(|t| t.id.clone())
                .collect::<Vec<_>>()
            {
                to_remove.push(child);
            }
            idx += 1;
        }

        // Remove clips belonging to the removed tracks.
        let remove_set: std::collections::HashSet<&str> =
            to_remove.iter().map(|s| s.as_str()).collect();
        self.clips
            .retain(|c| !remove_set.contains(c.track_id.as_str()));

        self.tracks.retain(|t| !remove_set.contains(t.id.as_str()));

        if self.selected_track_id.as_deref() == Some(track_id) {
            self.selected_track_id = self.tracks.first().map(|t| t.id.clone());
        }
        if let Some(cid) = self.selected_clip_id.clone() {
            if !self.clips.iter().any(|c| c.id == cid) {
                self.selected_clip_id = None;
            }
        }
        // 关闭同级序号空洞，维持“Vec 顺序 == 显示顺序”不变式。
        self.normalize_track_vec();
    }

    pub fn move_track(
        &mut self,
        track_id: &str,
        target_index: usize,
        parent_track_id: Option<String>,
    ) {
        // 环与存在性校验：parent 必须存在，且不能是 track_id 自身或其后代。
        // 否则后续按 parent 链的遍历（如导出排序的递归 DFS）会无限递归
        // 直至栈溢出，且坏数据会随撤销历史/保存文件持久化。
        if let Some(ref pid) = parent_track_id {
            if pid == track_id {
                return;
            }
            if !self.tracks.iter().any(|t| t.id == *pid) {
                return;
            }
            let mut cursor = pid.clone();
            let mut safety = 0;
            loop {
                let next = self
                    .tracks
                    .iter()
                    .find(|t| t.id == cursor)
                    .and_then(|t| t.parent_id.clone());
                match next {
                    Some(p) => {
                        if p == track_id {
                            // pid 位于 track_id 的子树内 → 会成环，拒绝移动。
                            return;
                        }
                        cursor = p;
                    }
                    None => break,
                }
                safety += 1;
                if safety > self.tracks.len() {
                    // 既有数据已存在环，同样拒绝移动。
                    return;
                }
            }
        }
        if let Some(t) = self.tracks.iter_mut().find(|t| t.id == track_id) {
            t.parent_id = parent_track_id;
        }
        // 同级安插 + Vec 归一化（含新 parent 下的显示位置）。
        self.reorder_siblings(track_id, target_index);
    }

    pub fn set_track_state(
        &mut self,
        track_id: &str,
        muted: Option<bool>,
        solo: Option<bool>,
        volume: Option<f32>,
        compose_enabled: Option<bool>,
        pitch_analysis_algo: Option<PitchAnalysisAlgo>,
        color: Option<String>,
        name: Option<String>,
    ) {
        if let Some(t) = self.tracks.iter_mut().find(|t| t.id == track_id) {
            if let Some(v) = muted {
                t.muted = v;
            }
            if let Some(v) = solo {
                t.solo = v;
            }
            if let Some(v) = volume {
                t.volume = crate::gain::clamp_gain(v);
            }

            if let Some(v) = compose_enabled {
                t.compose_enabled = v;
            }
            if let Some(v) = pitch_analysis_algo {
                t.pitch_analysis_algo = v;
            }
            if let Some(v) = color {
                t.color = v;
            }
            if let Some(v) = name {
                let trimmed = v.trim().to_string();
                if !trimmed.is_empty() {
                    t.name = trimmed;
                }
            }
        }
    }

    pub fn select_track(&mut self, track_id: &str) {
        if self.tracks.iter().any(|t| t.id == track_id) {
            self.selected_track_id = Some(track_id.to_string());
        }
    }

    /// 与 build_track_payload 一致的 DFS 可视顺序（自上而下的轨道 id 列表）。
    pub(super) fn visual_track_ids(&self) -> Vec<String> {
        let mut by_parent: HashMap<Option<String>, Vec<&Track>> = HashMap::new();
        for t in &self.tracks {
            by_parent.entry(t.parent_id.clone()).or_default().push(t);
        }
        for group in by_parent.values_mut() {
            group.sort_by_key(|t| t.order);
        }

        let mut out: Vec<String> = Vec::with_capacity(self.tracks.len());
        fn walk(
            t: &Track,
            by_parent: &HashMap<Option<String>, Vec<&Track>>,
            out: &mut Vec<String>,
        ) {
            out.push(t.id.clone());
            if let Some(children) = by_parent.get(&Some(t.id.clone())) {
                for child in children {
                    walk(child, by_parent, out);
                }
            }
        }
        if let Some(roots) = by_parent.get(&None) {
            for root in roots {
                walk(root, &by_parent, &mut out);
            }
        }
        out
    }
}
