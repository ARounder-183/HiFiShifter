//! 原线（`pitch_orig`）的唯一表示、唯一组装入口与唯一写入口。
//!
//! 【为什么需要这个模块】上一轮把「原线是哪一份」存成了一个字段（`pitch_state`），
//! 而那个字段没有任何一个生产者负责维护：显示合成每轮用 `..Default::default()` 重建
//! 数组，把它重置成「没有」；同时布局键被**没有参与组装**的两处代码盖上「当前布局」。
//! 于是现场同时出现两个相反的报障 —— 前端**一条虚线都没有**，而渲染用的参考 F0
//! 永远停在旧布局。
//!
//! 这一轮把两条都变成**结构上不可能**：
//!
//! 1. **三态是推导的**（[`original_pitch_state`]）。它不是字段，于是没有任何一处
//!    "忘记维护"的余地。输入只有四样：曲线、内容键、布局键、当前布局。
//! 2. **曲线与布局键是不可分割的一对**（[`PitchBaseline`]）。[`apply_assembled_pitch`]
//!    是**唯一**同时写它们的函数；[`invalidate_layout`] 是**唯一**允许把布局键置空
//!    的函数（且它保留曲线与内容键 ⇒ 状态是 `Stale` 而不是 `Absent`）。
//!
//! 【与 `param_authority::RootBaseline` 的分工】`RootBaseline` 是**显示合成**的输入
//! （曲线 + 轨道设置 + 帧网格），它由这份模块的产物填充；本模块只回答"原线是哪一份、
//! 它属不属于当前布局"。两者不共用字段，避免又一次"一个字段两种含义"。

use std::collections::BTreeMap;

use crate::state::{monotonic_ms, OriginalPitchState, TimelineState, TrackParamsState};

/// 一条根轨的原线：曲线与「它属于哪一份布局」是不可分割的一对。
///
/// 【为什么不是两个字段】「曲线」与「布局键」分开存，就一定会出现「键是新的、曲线是
/// 旧的」。现场两处盖章（`install_document_params` / `refresh_analysis_baseline_for_root`）
/// 都源于这个可分离性。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PitchBaseline {
    /// 按工程帧索引的原始 F0（0 = 该帧没有值）。
    pub curve: Vec<f32>,
    /// 内容键（[`crate::pitch_analysis::build_root_pitch_key`]）：只回答"要不要重跑分析"。
    pub content_key: Option<String>,
    /// 布局键（[`crate::pitch_analysis::build_root_pitch_layout_key`]）：回答"这条曲线
    /// 是按哪一份 clip 摆放组装的"。
    pub layout_key: Option<String>,
    /// 组装时刻（进程内单调毫秒，只用于诊断读数）。
    pub assembled_at_ms: u64,
}

impl PitchBaseline {
    /// 有没有一条**可画**的曲线（空曲线与无内容键都算"没有"）。
    pub fn is_absent(&self) -> bool {
        self.curve.is_empty() || self.content_key.is_none()
    }

    /// 相对**当前布局**的三态。纯函数，不读任何存储字段。
    pub fn state(&self, current_layout: &str) -> OriginalPitchState {
        original_pitch_state(
            &self.curve,
            self.content_key.as_deref(),
            self.layout_key.as_deref(),
            current_layout,
        )
    }
}

/// 原线三态：**推导**，不存储。
///
/// 【为什么 `Stale` 是"可以画"而不是"没有"】曲线描述的是上一份布局：旧位置上有值、
/// 新位置上是 0。整条不画会让用户以为分析失败了；照常画（前端降透明度）才是事实。
/// 而 `Absent` 是真的没有：从未组装成功过，渲染门禁必须等。
///
/// 【`since_ms` 的语义】三态推导之后没有"进入 Stale 的时刻"可存 —— 这里给的是
/// **本次读到不匹配的时刻**。它只用于诊断读数（前端只取三态本身），因此"晚一点"
/// 不影响任何判定。
pub fn original_pitch_state(
    curve: &[f32],
    content_key: Option<&str>,
    layout_key: Option<&str>,
    current_layout: &str,
) -> OriginalPitchState {
    if curve.is_empty() || content_key.is_none() {
        return OriginalPitchState::Absent;
    }
    if layout_key != Some(current_layout) {
        return OriginalPitchState::Stale {
            since_ms: monotonic_ms(),
        };
    }
    OriginalPitchState::Ready
}

/// 从一份参数表读出它的原线（显示数组的视角）。
///
/// 【为什么需要它】读边界拿到的是一整份 `TrackParamsState`（权威合成之后的显示数组），
/// 而三态只关心其中三样。抽成函数是为了让"读哪三个字段"只有一处定义 —— 上一轮
/// 就是因为读的是一个**第四样**（一个专用字段），才被合成路径重置成默认值。
pub fn baseline_of(params: &TrackParamsState) -> PitchBaseline {
    PitchBaseline {
        curve: params.pitch_orig.clone(),
        content_key: params.pitch_orig_key.clone(),
        layout_key: params.pitch_layout_key.clone(),
        assembled_at_ms: 0,
    }
}

/// 一份参数表相对当前布局的三态。
pub fn state_of(params: &TrackParamsState, current_layout: &str) -> OriginalPitchState {
    original_pitch_state(
        &params.pitch_orig,
        params.pitch_orig_key.as_deref(),
        params.pitch_layout_key.as_deref(),
        current_layout,
    )
}

/// **唯一的写入点**：曲线、内容键、布局键**同时**写。
///
/// 【为什么必须原子】三者描述的是同一件事（"这一份曲线属于这一份内容、这一份布局"）。
/// 分开写就必然存在一个中间状态，而那个中间状态会被读到：键新曲线旧 ⇒ 永远不重组装；
/// 曲线新键旧 ⇒ 永远在重组装。两者都不可恢复。
pub fn apply_assembled_pitch(entry: &mut TrackParamsState, baseline: &PitchBaseline) {
    entry.pitch_orig = baseline.curve.clone();
    entry.pitch_orig_key = baseline.content_key.clone();
    entry.pitch_layout_key = baseline.layout_key.clone();
    entry.pitch_assembly_partial = false;
}

/// **唯一的作废点**：只把布局键清空。
///
/// 【为什么不清内容键】内容键回答的是"曲线描述的是不是这份内容"，而布局变化**不改变
/// 内容**（[`crate::pitch_analysis::build_root_pitch_key`] 明确不写工程位置）。清掉它
/// 等于把一次纯几何变化说成"要重跑分析"，渲染门禁会为它等一整轮分析。
pub fn invalidate_layout(entry: &mut TrackParamsState) {
    entry.pitch_layout_key = None;
}

/// 一次组装的结果。
#[derive(Clone, Debug)]
pub struct Assembly {
    /// 曲线 + 内容键 + 布局键（原子的一份）。
    pub baseline: PitchBaseline,
    /// 是否**全部**命中内容缓存。未全量命中时曲线里缺缓存的段是 0，不得写进显示数组。
    pub all_cache_hit: bool,
    /// 本根是否有活跃的音高调整（渲染门禁用）。
    pub has_pitch_adjustment: bool,
}

/// 按**当前布局**从内容缓存组装一条根轨的原线。
///
/// 【为什么是纯函数式】输入只有时间线（几何 + 轨道设置）与内容缓存。绝不读用户编辑、
/// 绝不读显示数组 —— 那正是"用户编辑被固化成原始值"的入口。
///
/// 返回 `None` 只在内容缓存不可用时（当前实现永远返回 `Some`，保留兜底）。
pub fn assemble(timeline: &TimelineState, root: &str) -> Option<Assembly> {
    let (curve, all_cache_hit, has_pitch_adjustment) =
        crate::pitch_analysis::schedule::assemble_pitch_orig_from_cache(timeline, root)?;
    Some(Assembly {
        baseline: PitchBaseline {
            curve,
            content_key: Some(crate::pitch_analysis::build_root_pitch_key(timeline, root)),
            layout_key: Some(crate::pitch_analysis::build_root_pitch_layout_key(
                timeline, root,
            )),
            assembled_at_ms: monotonic_ms(),
        },
        all_cache_hit,
        has_pitch_adjustment,
    })
}

/// 文档级唯一组装器：每条根轨最多一份 [`PitchBaseline`]。
///
/// 【它解决什么】"这条根现在有没有一份**属于当前布局**的原线"必须是一个可判定的
/// 事实，而不是若干字段的拼凑。持有这个类型的一方（插件侧是 `DocumentSession`）
/// 因此只有两种操作：`assemble` 与 `insert`（后者用于"编辑器会话发布了它自己算好的
/// 那一份"，因为文档视图的 `source_path` 是 ARA 的 persistent id，读不了内容缓存）。
#[derive(Clone, Debug, Default)]
pub struct PitchLedger {
    roots: BTreeMap<String, PitchBaseline>,
}

impl PitchLedger {
    /// 按当前布局组装并落库；返回是否真的产生了变化。
    pub fn assemble(&mut self, timeline: &TimelineState, root: &str) -> bool {
        let Some(assembly) = assemble(timeline, root) else {
            return false;
        };
        self.insert(root, assembly.baseline)
    }

    /// 落库一份**已经组装好**的基线（唯一写入口）。
    pub fn insert(&mut self, root: &str, baseline: PitchBaseline) -> bool {
        match self.roots.get(root) {
            Some(old) if *old == baseline => false,
            _ => {
                self.roots.insert(root.to_owned(), baseline);
                true
            }
        }
    }

    pub fn get(&self, root: &str) -> Option<&PitchBaseline> {
        self.roots.get(root)
    }

    /// 这条根相对当前布局的三态。
    pub fn state(&self, root: &str, current_layout: &str) -> OriginalPitchState {
        self.roots
            .get(root)
            .map(|baseline| baseline.state(current_layout))
            .unwrap_or(OriginalPitchState::Absent)
    }

    /// 只保留这些根（实例作用域的存档载荷用）。
    pub fn retain_roots(&mut self, allowed: &std::collections::BTreeSet<String>) {
        self.roots.retain(|root, _| allowed.contains(root));
    }

    pub fn iter(&self) -> impl Iterator<Item = (&String, &PitchBaseline)> {
        self.roots.iter()
    }

    pub fn len(&self) -> usize {
        self.roots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.roots.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(curve: Vec<f32>, content: &str, layout: &str) -> TrackParamsState {
        TrackParamsState {
            pitch_orig: curve,
            pitch_orig_key: Some(content.to_owned()),
            pitch_layout_key: Some(layout.to_owned()),
            ..Default::default()
        }
    }

    /// **不变量：三态只由四个输入决定，与任何存储字段无关。**
    #[test]
    fn the_state_is_a_pure_function_of_the_curve_and_the_two_keys() {
        let ready = params(vec![100.0, 200.0], "content", "layout-a");
        assert_eq!(state_of(&ready, "layout-a"), OriginalPitchState::Ready);
        assert!(
            matches!(
                state_of(&ready, "layout-b"),
                OriginalPitchState::Stale { .. }
            ),
            "布局变了必须是 Stale，不是 Absent"
        );
        let absent = params(vec![], "content", "layout-a");
        assert_eq!(state_of(&absent, "layout-a"), OriginalPitchState::Absent);
        let no_key = params(vec![100.0], "", "layout-a");
        let mut no_key = no_key;
        no_key.pitch_orig_key = None;
        assert_eq!(state_of(&no_key, "layout-a"), OriginalPitchState::Absent);
    }

    /// **不变量：写入是原子的 —— 曲线、内容键、布局键一起换。**
    #[test]
    fn applying_a_baseline_replaces_all_three_at_once() {
        let mut entry = params(vec![100.0], "content", "layout-a");
        entry.pitch_assembly_partial = true;
        let baseline = PitchBaseline {
            curve: vec![300.0],
            content_key: Some("content-2".into()),
            layout_key: Some("layout-b".into()),
            assembled_at_ms: 7,
        };
        apply_assembled_pitch(&mut entry, &baseline);
        assert_eq!(entry.pitch_orig, vec![300.0]);
        assert_eq!(entry.pitch_orig_key.as_deref(), Some("content-2"));
        assert_eq!(entry.pitch_layout_key.as_deref(), Some("layout-b"));
        assert!(!entry.pitch_assembly_partial, "组装完成必须复位等待标记");
    }

    /// **不变量：作废只丢布局键，曲线与内容键都留着。**
    #[test]
    fn invalidating_the_layout_keeps_the_curve() {
        let mut entry = params(vec![100.0], "content", "layout-a");
        invalidate_layout(&mut entry);
        assert_eq!(entry.pitch_orig_key.as_deref(), Some("content"));
        assert!(
            !entry.pitch_orig.is_empty(),
            "曲线必须留着，否则线会整条消失"
        );
        assert!(matches!(
            state_of(&entry, "layout-b"),
            OriginalPitchState::Stale { .. }
        ));
    }

    /// 账本只保留被允许的根。
    #[test]
    fn the_ledger_prunes_to_the_allowed_roots() {
        let mut ledger = PitchLedger::default();
        ledger.insert(
            "a",
            PitchBaseline {
                curve: vec![1.0],
                content_key: Some("c".into()),
                layout_key: Some("l".into()),
                assembled_at_ms: 0,
            },
        );
        ledger.insert("b", PitchBaseline::default());
        ledger.retain_roots(&std::collections::BTreeSet::from(["a".to_owned()]));
        assert_eq!(ledger.len(), 1);
        assert!(ledger.get("b").is_none());
    }
}
