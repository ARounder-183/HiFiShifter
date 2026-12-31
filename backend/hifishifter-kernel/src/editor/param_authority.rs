//! 项目时间的参数编辑权威。
//!
//! 这里只存用户**显式编辑**的稀疏 run；显示数组永远由
//! `(当前分析基线 + 本权威)` 纯函数合成。源域曲线、锚层、差分捕获都不属于
//! 这一层——它们会让“这一笔钉在哪个几何上”变成第二份真相。
//!
//! 关键边界：
//! * `values` 只含非默认值；pitch 0 / tension 0 / dyn −1 / volume 1.0 都是“未编辑”；
//! * `placement` 是项目秒，允许非 1:1 的 `seconds_per_frame`，拉伸只改放置、不重采样；
//! * 所有写入口都以 `(start_frame, values, present)` 显式表达意图，绝不从显示数组差分；
//! * `revision` 单调递增，前端据此丢弃在途旧响应。

use crate::state::{Clip, TrackParamsState};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const PITCH_EDIT: &str = "pitch_edit";
pub const TENSION_EDIT: &str = "tension_edit";
pub const EXTRA_DYN: &str = "extra:dyn";
pub const EXTRA_VOLUME: &str = "extra:volume";
pub const EXTRA_BREATH_GAIN: &str = "extra:breath_gain";

/// The default parameter-frame grid period shared by every curve surface.
pub const DEFAULT_FRAME_PERIOD_MS: f64 = 5.0;
const MAX_RUN_VALUES: usize = 1_000_000;
const MAX_RUNS_PER_PARAM: usize = 65_536;

/// 时间比较的量化余量（秒）。
///
/// 【为什么不是更小】这些秒来自宿主 f64 与模型 f32 的往返，1e-7 量级的相对误差是
/// 常态而不是编辑；比它更小的余量会把一次"没有变化"判成变化。
const EPS: f64 = 1e-9;

/// 帧位置空间的量化余量（格）。
///
/// 【为什么单独一份】`(sec - start) / spf` 会把秒的余量按帧周期放大：以 5 ms 为
/// 例，1e-9 秒在位置空间是 2e-7 格。用秒的余量去判"这一格在不在窗口里"，边界上
/// 就会随机偏一格。
const POS_EPS: f64 = 1e-9;

/// `sec` 是否落在**半开**窗口 `[start, end)` 内。
///
/// 【为什么"有没有编辑"只能有一条判据】run 存的是**格**：第 i 个 value 描述
/// `[start + i·spf, start + (i+1)·spf)` 这一格。把它当成"只在样本时刻上有效"，
/// 最后一格就无人覆盖 —— 一次拉伸之后新时长比 `(n−1)·spf` 正好长出一格，那一帧
/// 回落到基线（用户看到的"边缘的帧变回原始值"）。反过来，把窗口当成**闭**区间，
/// 又会把窗口终点那一格（属于下一段素材）也搬走。两种错法是同一个问题的两侧，
/// 因此只在这里定义一次。
pub(crate) fn window_covers(sec: f64, start: f64, end: f64) -> bool {
    sec.is_finite() && end > start && sec >= start - EPS && sec < end - EPS
}

fn default_frame_period_ms() -> f64 {
    DEFAULT_FRAME_PERIOD_MS
}

/// 一个参数键的默认值（“未编辑”语义）。
///
/// 这个函数是唯一默认值表：写路径、校验、显示都无法各自解释“什么算编辑”。
pub fn default_value_for_key(key: &str) -> f32 {
    match key {
        PITCH_EDIT | TENSION_EDIT => 0.0,
        EXTRA_DYN => -1.0,
        EXTRA_VOLUME | EXTRA_BREATH_GAIN => 1.0,
        _ => 0.0,
    }
}

/// `true` = 这个样本表达的是用户编辑，而不是“回到基线”。
pub fn is_edited_value(key: &str, value: f32, default_value: f32) -> bool {
    if !value.is_finite() {
        return false;
    }
    match key {
        PITCH_EDIT | TENSION_EDIT => value != 0.0,
        EXTRA_DYN => value >= 0.0,
        EXTRA_VOLUME | EXTRA_BREATH_GAIN => (value - 1.0).abs() > 1e-6,
        _ => (value - default_value).abs() > 1e-6,
    }
}

/// 把 UI 参数名规范化为权威键。
pub fn canonical_param_key(param: &str) -> String {
    match param {
        "pitch" | PITCH_EDIT => PITCH_EDIT.to_owned(),
        "tension" | TENSION_EDIT => TENSION_EDIT.to_owned(),
        "dyn" | EXTRA_DYN => EXTRA_DYN.to_owned(),
        "volume" | EXTRA_VOLUME => EXTRA_VOLUME.to_owned(),
        "breath_gain" | EXTRA_BREATH_GAIN => EXTRA_BREATH_GAIN.to_owned(),
        other if other.starts_with("extra:") => other.to_owned(),
        other => format!("extra:{other}"),
    }
}

/// 权威键 → 前端/内核参数名。
pub fn api_param_name(key: &str) -> &str {
    match key {
        PITCH_EDIT => "pitch",
        TENSION_EDIT => "tension",
        EXTRA_DYN => "dyn",
        EXTRA_VOLUME => "volume",
        EXTRA_BREATH_GAIN => "breath_gain",
        other => other.strip_prefix("extra:").unwrap_or(other),
    }
}

/// GUI / 分组**可编辑**的曲线集合（不含分析派生数组）。
fn editable_display_curves(params: &TrackParamsState) -> Vec<(String, &[f32])> {
    let mut curves = vec![
        (PITCH_EDIT.to_owned(), params.pitch_edit.as_slice()),
        (TENSION_EDIT.to_owned(), params.tension_edit.as_slice()),
    ];
    curves.extend(
        params
            .extra_curves
            .iter()
            .map(|(key, values)| (format!("extra:{key}"), values.as_slice())),
    );
    curves
}

/// 从一份显示参数里取某个权威键对应的数组。
fn display_curve<'a>(params: &'a TrackParamsState, key: &str) -> Option<&'a [f32]> {
    match key {
        PITCH_EDIT => Some(params.pitch_edit.as_slice()),
        TENSION_EDIT => Some(params.tension_edit.as_slice()),
        other => other
            .strip_prefix("extra:")
            .and_then(|name| params.extra_curves.get(name))
            .map(Vec::as_slice),
    }
}

/// 两帧是否算"用户改过"（浮点尾差不该造出一条 run）。
fn differs(a: f32, b: f32) -> bool {
    !a.is_finite() || !b.is_finite() || (a - b).abs() > 1e-4
}

/// 一条 run 在项目时间轴上的放置。
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct RunPlacement {
    /// 第 0 个 value 的工程秒。
    pub start_sec: f64,
    /// 每个 value 占用的工程秒；创建时 = frame_period_ms / 1000。
    pub seconds_per_frame: f64,
}

impl RunPlacement {
    /// 最后一个样本的时刻（**不含**它自己那一格的长度）。
    pub fn end_sec(&self, value_count: usize) -> f64 {
        self.start_sec + value_count.saturating_sub(1) as f64 * self.seconds_per_frame
    }

    /// 半开区间终点：最后一个样本之后一格。
    pub fn span_end_sec(&self, value_count: usize) -> f64 {
        self.start_sec + value_count as f64 * self.seconds_per_frame
    }

    /// 这个放置（`value_count` 格）是否覆盖 `sec`。
    pub fn covers(&self, sec: f64, value_count: usize) -> bool {
        window_covers(sec, self.start_sec, self.span_end_sec(value_count))
    }
}

/// 一条显式编辑 run。
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct PlacedRun {
    /// 诊断/去重。几何切分后仍沿用原 id 的后缀只在诊断里体现。
    pub id: u64,
    /// 同一帧重叠时后写者胜。
    pub seq: u64,
    /// 只含显式编辑值；绝不存默认值/原始值。
    pub values: Vec<f32>,
    pub placement: RunPlacement,
}

impl PlacedRun {
    pub fn new(id: u64, seq: u64, values: Vec<f32>, placement: RunPlacement) -> Self {
        Self {
            id,
            seq,
            values,
            placement,
        }
    }

    pub fn end_sec(&self) -> f64 {
        self.placement.end_sec(self.values.len())
    }

    pub fn span_end_sec(&self) -> f64 {
        self.placement.span_end_sec(self.values.len())
    }

    /// 在某个工程秒处线性插值；这条 run 不覆盖这一秒时返回 None。
    ///
    /// 【覆盖口径】第 i 个 value 拥有第 i **格**，最后一格里保持末值 —— 不是
    /// "末值只在它自己那一瞬有效"。判据见 [`window_covers`]：与几何切分、目标
    /// 范围清理共用同一个半开区间，"哪一秒有编辑"因此在全链路只有一个答案。
    pub fn value_at_project_sec(&self, sec: f64) -> Option<f32> {
        if !sec.is_finite() || self.values.is_empty() || self.placement.seconds_per_frame <= 0.0 {
            return None;
        }
        if !self.placement.covers(sec, self.values.len()) {
            return None;
        }
        let pos = (sec - self.placement.start_sec) / self.placement.seconds_per_frame;
        let last = self.values.len() - 1;
        let lo = pos.floor().max(0.0) as usize;
        if lo >= last {
            return self.values.last().copied();
        }
        let hi = lo + 1;
        let t = (pos - lo as f64).clamp(0.0, 1.0) as f32;
        Some(self.values[lo] * (1.0 - t) + self.values[hi] * t)
    }

    /// 切出与半开窗口 `[lo, hi)` 相交的**格**。切点按格边界取整。
    ///
    /// 【为什么 hi 要退一格】窗口终点就是下一格的起点：恰好落在 `hi` 上的样本属于
    /// 窗口**之外**。不退这一格，复制一段 `[a, b)` 就会把 `b` 处那一格也带走 ——
    /// 粘贴结果比源长一格，而"长出来的那一格"正是下一段素材的编辑。
    ///
    /// 结果保留原始 value 字节；边界样本不重采样，因此不会在多次几何操作里累积误差。
    pub fn slice_by_project_sec(&self, lo: f64, hi: f64) -> Option<PlacedRun> {
        if self.values.is_empty() || hi - EPS < lo {
            return None;
        }
        let spf = self.placement.seconds_per_frame;
        let first = ((lo - self.placement.start_sec) / spf - POS_EPS)
            .ceil()
            .max(0.0) as usize;
        let last = ((hi - EPS - self.placement.start_sec) / spf).floor();
        if !last.is_finite() || last < first as f64 {
            return None;
        }
        let last = (last as usize).min(self.values.len() - 1);
        if first > last {
            return None;
        }
        Some(PlacedRun {
            id: self.id,
            seq: self.seq,
            values: self.values[first..=last].to_vec(),
            placement: RunPlacement {
                start_sec: self.placement.start_sec + first as f64 * spf,
                seconds_per_frame: spf,
            },
        })
    }
}

/// 每条根轨的显式编辑集合。
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct RootParamAuthority {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub runs: BTreeMap<String, Vec<PlacedRun>>,
}

impl RootParamAuthority {
    pub fn is_empty(&self) -> bool {
        self.runs.values().all(Vec::is_empty)
    }

    pub fn run_count(&self) -> usize {
        self.runs.values().map(Vec::len).sum()
    }

    pub fn sample_count(&self) -> usize {
        self.runs
            .values()
            .flat_map(|runs| runs.iter())
            .map(|run| run.values.len())
            .sum()
    }

    pub fn has_edits(&self, key: &str) -> bool {
        self.runs.get(key).is_some_and(|runs| !runs.is_empty())
    }
}

/// 参数编辑权威。每条根轨一份，项目时间域，单调 revision。
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ParamAuthority {
    #[serde(default = "default_frame_period_ms")]
    pub frame_period_ms: f64,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub roots: BTreeMap<String, RootParamAuthority>,
    #[serde(default)]
    pub revision: u64,
    #[serde(default)]
    pub next_seq: u64,
}

impl Default for ParamAuthority {
    fn default() -> Self {
        Self {
            frame_period_ms: DEFAULT_FRAME_PERIOD_MS,
            roots: BTreeMap::new(),
            revision: 0,
            next_seq: 1,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuthoritySanitizeReport {
    pub dropped_runs: usize,
    pub dropped_samples: usize,
}

/// 单条 run 的校验错误。
#[derive(Clone, Debug, PartialEq)]
pub struct InvalidRun {
    pub reason: String,
}

impl ParamAuthority {
    pub fn frame_period_sec(&self) -> f64 {
        self.frame_period_ms / 1000.0
    }

    pub fn is_pristine(&self) -> bool {
        self.roots.values().all(RootParamAuthority::is_empty)
    }

    pub fn root(&self, root: &str) -> Option<&RootParamAuthority> {
        self.roots.get(root)
    }

    pub fn root_mut(&mut self, root: &str) -> &mut RootParamAuthority {
        self.roots.entry(root.to_owned()).or_default()
    }

    pub fn run_count(&self) -> usize {
        self.roots.values().map(RootParamAuthority::run_count).sum()
    }

    pub fn sample_count(&self) -> usize {
        self.roots
            .values()
            .map(RootParamAuthority::sample_count)
            .sum()
    }

    /// 序列化内容哈希。用于 I5/I7/I8 这类“操作前后权威必须逐字相同”的断言。
    pub fn content_hash(&self) -> String {
        let bytes = serde_json::to_vec(self).unwrap_or_default();
        blake3::hash(&bytes).to_hex().to_string()
    }

    /// 全量校验。默认值/NaN/超长 run 都返回错误；调用方可以改用 `Self::sanitize`
    /// 做逐 run 隔离。
    pub fn validate(&self) -> Result<(), String> {
        if !self.frame_period_ms.is_finite() || !(0.1..=1000.0).contains(&self.frame_period_ms) {
            return Err("invalid authority frame period".into());
        }
        for (root, authority) in &self.roots {
            for (key, runs) in &authority.runs {
                if runs.len() > MAX_RUNS_PER_PARAM {
                    return Err(format!("too many runs for {root}/{key}"));
                }
                let default_value = default_value_for_key(key);
                for run in runs {
                    validate_run(key, run, default_value)
                        .map_err(|error| format!("{root}/{key}: {}", error.reason))?;
                }
            }
        }
        Ok(())
    }

    /// 逐 run 隔离坏数据：坏 run 被丢弃，其所在根轨与其它参数不受影响。
    pub fn sanitize(&mut self) -> AuthoritySanitizeReport {
        let mut report = AuthoritySanitizeReport {
            dropped_runs: 0,
            dropped_samples: 0,
        };
        if !self.frame_period_ms.is_finite() || !(0.1..=1000.0).contains(&self.frame_period_ms) {
            self.frame_period_ms = DEFAULT_FRAME_PERIOD_MS;
        }
        let mut max_seq = self.next_seq.max(1);
        for authority in self.roots.values_mut() {
            for (key, runs) in &mut authority.runs {
                let default_value = default_value_for_key(key);
                runs.retain(|run| {
                    let ok = validate_run(key, run, default_value).is_ok();
                    if !ok {
                        report.dropped_runs += 1;
                        report.dropped_samples += run.values.len();
                    } else {
                        max_seq = max_seq.max(run.seq.saturating_add(1));
                    }
                    ok
                });
                normalize_runs(runs);
            }
            authority.runs.retain(|_, runs| !runs.is_empty());
        }
        self.roots.retain(|_, authority| !authority.is_empty());
        self.next_seq = max_seq.max(1);
        report
    }

    /// 区间替换写：`present[i] == false` 表示该帧回到基线（删除编辑）。
    ///
    /// 这是唯一写入口。它先切掉所有与 `[start_frame, start_frame+len)` 相交的旧 run，
    /// 再按连续 `present=true` 段创建新 run；不读 `pitch_orig`，也不做整条数组差分。
    pub fn write_range(
        &mut self,
        root: &str,
        param: &str,
        start_frame: usize,
        values: &[f32],
        present: &[bool],
        default_value: f32,
    ) -> Result<u64, String> {
        if values.len() != present.len() {
            return Err("values/present length mismatch".into());
        }
        if values.is_empty() {
            return Ok(self.revision);
        }
        if values.len() > MAX_RUN_VALUES {
            return Err("parameter write exceeds frame budget".into());
        }
        let key = canonical_param_key(param);
        let fp = self.frame_period_sec();
        if !fp.is_finite() || fp <= 0.0 {
            return Err("invalid authority frame period".into());
        }
        let start_sec = start_frame as f64 * fp;
        let end_sec = (start_frame.saturating_add(values.len())) as f64 * fp;
        let existing = self
            .roots
            .get(root)
            .and_then(|authority| authority.runs.get(&key))
            .cloned()
            .unwrap_or_default();
        let before = runs_signature(&existing);
        let mut replaced = Vec::new();
        for run in existing {
            split_outside_range(run, start_sec, end_sec, &mut replaced);
        }
        let mut changed = before != runs_signature(&replaced);

        let mut i = 0usize;
        while i < values.len() {
            if !present[i] || !is_edited_value(&key, values[i], default_value) {
                i += 1;
                continue;
            }
            let begin = i;
            while i + 1 < values.len()
                && present[i + 1]
                && is_edited_value(&key, values[i + 1], default_value)
            {
                i += 1;
            }
            let seq = self.alloc_seq();
            replaced.push(PlacedRun::new(
                seq,
                seq,
                values[begin..=i].to_vec(),
                RunPlacement {
                    start_sec: start_sec + begin as f64 * fp,
                    seconds_per_frame: fp,
                },
            ));
            changed = true;
            i += 1;
        }
        normalize_runs(&mut replaced);
        let authority = self.roots.entry(root.to_owned()).or_default();
        if replaced.is_empty() {
            authority.runs.remove(&key);
        } else {
            authority.runs.insert(key, replaced);
        }
        if authority.is_empty() {
            self.roots.remove(root);
        }
        if changed {
            self.bump_revision();
        }
        Ok(self.revision)
    }

    /// 删除区间内所有编辑（右键重置/初始化）。
    ///
    /// 【为什么返回值带 `changed`】调用方据此决定"要不要压撤销点、要不要重渲染"。
    /// 旧实现只回 revision，于是"什么都没擦"与"擦掉一条"在下游长得一模一样 ——
    /// 空操作也会压一步撤销（用户按下去什么都不会发生）。
    ///
    /// 【为什么不受 `project_sec` 限制】run 活在**工程时间**，与 clip 无关。用户
    /// 完全可以在最后一个 clip 之后再画一条线（写入路径一直允许），那么他也必须
    /// 能把那条线擦掉。区间上限只有"一次请求最多擦多少帧"。
    pub fn restore_range(
        &mut self,
        root: &str,
        param: &str,
        start_frame: usize,
        frame_count: usize,
    ) -> (u64, bool) {
        if frame_count == 0 {
            return (self.revision, false);
        }
        let key = canonical_param_key(param);
        let fp = self.frame_period_sec();
        let start_sec = start_frame as f64 * fp;
        let end_sec = start_frame.saturating_add(frame_count) as f64 * fp;
        let Some(authority) = self.roots.get_mut(root) else {
            return (self.revision, false);
        };
        let Some(runs) = authority.runs.get_mut(&key) else {
            return (self.revision, false);
        };
        let before = runs_signature(runs);
        let mut kept = Vec::new();
        for run in runs.drain(..) {
            split_outside_range(run, start_sec, end_sec, &mut kept);
        }
        normalize_runs(&mut kept);
        *runs = kept;
        let changed = before != runs_signature(runs);
        if runs.is_empty() {
            authority.runs.remove(&key);
        }
        if authority.is_empty() {
            self.roots.remove(root);
        }
        if changed {
            self.bump_revision();
        }
        (self.revision, changed)
    }

    /// 这个区间里有没有任何 run（"这次重置会不会真的改东西"）。
    ///
    /// 【为什么不看显示数组】`pitch_edit` / `tension_edit` 都是派生缓存；"有没有编辑"
    /// 只由 run 回答。用显示数组判断会让"基线恰好等于某个值"被当成编辑。
    pub fn has_runs_in(
        &self,
        root: &str,
        param: &str,
        start_frame: usize,
        frame_count: usize,
    ) -> bool {
        if frame_count == 0 {
            return false;
        }
        let key = canonical_param_key(param);
        let fp = self.frame_period_sec();
        if !fp.is_finite() || fp <= 0.0 {
            return false;
        }
        let lo = start_frame as f64 * fp;
        let hi = start_frame.saturating_add(frame_count) as f64 * fp;
        self.roots
            .get(root)
            .and_then(|authority| authority.runs.get(&key))
            .is_some_and(|runs| {
                runs.iter().any(|run| {
                    !run.values.is_empty()
                        && run.span_end_sec() > lo + EPS
                        && run.placement.start_sec < hi - EPS
                })
            })
    }

    /// 只保留给定根上的 run（逐实例存档裁剪用）。
    ///
    /// 【为什么需要它】组件状态是**逐实例**的存档：一个实例只服务它被分配的轨道，
    /// 因此它写出的载荷只能带这些根。不裁剪会让一个实例把另一个实例的参数写进自己的
    /// 存档，恢复时再灌回错误的轨。
    pub fn retain_roots(&mut self, keep: &std::collections::BTreeSet<String>) {
        let before = self.roots.len();
        self.roots.retain(|root, _| keep.contains(root));
        if self.roots.len() != before {
            self.bump_revision();
        }
    }

    /// 把"客户端交上来的显示数组"折回权威（**工程时间**差分）。
    ///
    /// 【为什么这是取代图集 `capture()` 的正确形式】图集把显示数组当成**源域**曲线的
    /// 来源，于是它必须再解一次"这段显示对应哪段源" —— 而那正是分割 / 倒放 / 循环下
    /// 解不对的那一步。权威本身就活在工程时间上：显示数组与 `compose_root_view` 的差，
    /// 就是用户改的那几帧，位置一一对应，不需要任何映射。
    ///
    /// 只比较**可编辑**曲线（`pitch_edit` / `tension_edit` / `extra:*`）；分析派生数组
    /// 不是用户输入，永远不参与。
    ///
    /// 【"改回默认值"怎么表达】`write_range` 的 `present` 位为 false 就表示"这一帧回到
    /// 基线"，它同时会把该帧上已有的 run 切掉。所以判据只需 `is_edited_value`：
    /// 值等于默认 ⇒ 不写（并清除），否则写入。
    ///
    /// 返回写入的**区间数**（连续改动的帧段）。
    pub fn absorb_display(
        &mut self,
        root: &str,
        incoming: &TrackParamsState,
        baseline: &RootBaseline,
        geometry_revision: u64,
    ) -> Result<usize, String> {
        let current = compose_root_view(root, self, baseline, geometry_revision);
        let mut spans = 0usize;
        for (key, values) in editable_display_curves(incoming) {
            let Some(before) = display_curve(&current.params, &key) else {
                continue;
            };
            if values.len() != before.len() {
                // 长度不同说明客户端与后端不是同一份工程（或帧率变了）。整段丢弃比
                // 按较短的一侧硬对齐安全：后者会把曲线尾部静默截断。
                continue;
            }
            let default = default_value_for_key(&key);
            let mut index = 0usize;
            while index < values.len() {
                if !differs(values[index], before[index]) {
                    index += 1;
                    continue;
                }
                let begin = index;
                while index + 1 < values.len() && differs(values[index + 1], before[index + 1]) {
                    index += 1;
                }
                let end = index + 1;
                let span = &values[begin..end];
                let present = span
                    .iter()
                    .map(|value| is_edited_value(&key, *value, default))
                    .collect::<Vec<_>>();
                self.write_range(root, &key, begin, span, &present, default)?;
                spans += 1;
                index = end;
            }
        }
        Ok(spans)
    }

    /// 把一份"只有显示数组"的旧载荷折算成稀疏 run。
    ///
    /// # 为什么需要它
    ///
    /// v4 及更早的存档把用户曲线存在 `params.pitch_edit` / `tension_edit` /
    /// `extra_curves` 里，`authority` 可能是空的。v5 只写权威；读旧档时那一份
    /// **唯一**的用户数据必须先搬进权威，否则"打开旧工程 → 存档一次 → 用户画的线
    /// 消失"。这不是兼容性洁癖：那条曲线没有任何别的副本可以重建。
    ///
    /// # 三条判据
    ///
    /// 1. 只搬**可编辑**曲线（分析派生数组永不参与）；
    /// 2. 帧率不一致就**不搬**：显示数组的下标只有在"一帧 = `frame_period_ms` 毫秒"
    ///    成立时才是工程位置，帧率不同意味着这份载荷来自别的构建，猜位置比丢掉更糟；
    /// 3. `write_range` 是唯一写入口：它自己会把"回到默认值的帧"切成 run 边界。
    ///
    /// 返回搬进去的曲线条数。
    pub fn adopt_legacy_display(
        &mut self,
        root: &str,
        params: &TrackParamsState,
    ) -> Result<usize, String> {
        let source_period = params.frame_period_ms;
        if !source_period.is_finite() || (source_period - self.frame_period_ms).abs() > 1e-6 {
            return Err(format!(
                "legacy params frame period {source_period} ms does not match the authority's {} ms",
                self.frame_period_ms
            ));
        }
        let mut adopted = 0usize;
        for (key, values) in editable_display_curves(params) {
            if values.is_empty() {
                continue;
            }
            let default = default_value_for_key(&key);
            // 【为什么按 1M 帧切窗】`write_range` 单次最多收 `MAX_RUN_VALUES` 个样本。
            // 不切窗时一条 83 分钟以上的旧曲线会整条搬不进来 —— 而"搬不进来"在这里
            // 只有一个后果：存档把它丢掉。宁可变成一串 run，也不能静默丢数据。
            for (window, chunk) in values.chunks(MAX_RUN_VALUES).enumerate() {
                let present = vec![true; chunk.len()];
                self.write_range(
                    root,
                    &key,
                    window.saturating_mul(MAX_RUN_VALUES),
                    chunk,
                    &present,
                    default,
                )?;
            }
            adopted += 1;
        }
        Ok(adopted)
    }

    /// 把一批**工程时间**曲线切片搬到另一个工程窗口（复制 / 粘贴）。
    ///
    /// 【为什么入参是切片而不是窗口】粘贴的源窗口可能已经不存在了（跨工程、源片段已
    /// 删除）。剪贴板带着它复制那一刻的 run 切片走，粘贴时只做一次线性重映射 —— 与
    /// `GeometryOp::Copy` 同一条公式，只是数据来自剪贴板而不是当前权威。
    ///
    /// 【为什么目标窗口先清】与复制同一语义：粘贴是"这一段现在归这份数据"，旧内容必须
    /// 让位。否则两次粘贴会叠出两条互相覆盖的曲线，而"谁赢"取决于 run 的 `seq`。
    ///
    /// 返回落下的 run 条数。
    pub fn place_runs_from_window(
        &mut self,
        target_root: &str,
        source: (f64, f64),
        target: (f64, f64),
        runs: &BTreeMap<String, Vec<PlacedRun>>,
    ) -> usize {
        let (source_start, source_end) = source;
        let (target_start, target_end) = target;
        let source_span = source_end - source_start;
        let target_span = target_end - target_start;
        if !source_span.is_finite()
            || !target_span.is_finite()
            || source_span <= 0.0
            || target_span <= 0.0
            || !target_start.is_finite()
        {
            return 0;
        }
        let scale = target_span / source_span;
        let mut placed = 0usize;
        let mut incoming: BTreeMap<String, Vec<PlacedRun>> = BTreeMap::new();
        for (key, slices) in runs {
            for run in slices {
                let seq = self.next_seq.max(1);
                self.next_seq = seq.saturating_add(1);
                incoming
                    .entry(key.clone())
                    .or_default()
                    .push(PlacedRun::new(
                        seq,
                        seq,
                        run.values.clone(),
                        RunPlacement {
                            start_sec: target_start
                                + (run.placement.start_sec - source_start) * scale,
                            seconds_per_frame: run.placement.seconds_per_frame * scale,
                        },
                    ));
                placed += 1;
            }
        }
        let target_authority = self.root_mut(target_root);
        for existing in target_authority.runs.values_mut() {
            let mut kept = Vec::new();
            for run in existing.drain(..) {
                split_outside_range(run, target_start, target_end, &mut kept);
            }
            *existing = kept;
        }
        for (key, mut placed_runs) in incoming {
            target_authority
                .runs
                .entry(key)
                .or_default()
                .append(&mut placed_runs);
        }
        target_authority.runs.retain(|_, runs| !runs.is_empty());
        self.roots.retain(|_, authority| !authority.is_empty());
        self.bump_revision();
        placed
    }

    /// 取某个工程窗口内的全部 run **切片**（剪贴板用）。
    ///
    /// 【为什么返回切片而不是整条 run】窗口之外的部分不该被复制走 —— 一条 run 可能
    /// 横跨整段工程。`slice_by_project_sec` 已经保证边界样本不重采样，因此"复制一次
    /// 再粘贴"不会让曲线在多次往返里漂移。
    ///
    /// 【为什么按 `(start_sec, seq, id)` 排序】调用方要把这些片段重新落到目标窗口，
    /// 而重叠裁决依赖顺序。源里本来就是按这个顺序排的，照搬即可 —— 重新排序会让
    /// "后写者胜"的结论在复制前后不一致。
    ///
    /// 【为什么用秒而不是帧】剪贴板的窗口来自宿主几何（工程秒），帧号是另一套坐标；
    /// 在这里转换一次，调用方就不必再关心 `frame_period`。
    pub fn runs_in_window(
        &self,
        root: &str,
        param: &str,
        lo_sec: f64,
        hi_sec: f64,
    ) -> Vec<PlacedRun> {
        if !lo_sec.is_finite() || !hi_sec.is_finite() || hi_sec < lo_sec {
            return Vec::new();
        }
        let key = canonical_param_key(param);
        let Some(runs) = self
            .roots
            .get(root)
            .and_then(|authority| authority.runs.get(&key))
        else {
            return Vec::new();
        };
        let mut slices = runs
            .iter()
            .filter_map(|run| run.slice_by_project_sec(lo_sec, hi_sec))
            .collect::<Vec<_>>();
        slices.sort_by_key(|run| (run.placement.start_sec.to_bits(), run.seq, run.id));
        slices
    }

    /// 把一段编辑**克隆**到另一个工程窗口（宿主分割 / 复制）。
    ///
    /// 【为什么放在权威层而不是图集】分割谱系原本由 `ParameterAtlas` 的
    /// `copy_seeds` / `split_parents` 承担 —— 那是第二套编辑表示。权威本身就能
    /// 表达"这段曲线现在也存在于那个窗口"，只要按帧采样一次再写回。
    ///
    /// 【为什么按帧采样而不是搬 run】源窗口可能横跨多条 run、也可能被 `seq` 覆盖过；
    /// 采样是唯一能把这些情况收敛成一条新 run 的做法，且结果与用户看到的一致。
    /// 重叠裁决沿用 `write_range` 的规则（目标区间先被切掉）。
    pub fn inherit_range(
        &mut self,
        root: &str,
        param: &str,
        source_start_frame: usize,
        source_frames: usize,
        target_start_frame: usize,
        target_frames: usize,
    ) -> u64 {
        if source_frames == 0 || target_frames == 0 {
            return self.revision;
        }
        let key = canonical_param_key(param);
        let fp = self.frame_period_sec();
        if !fp.is_finite() || fp <= 0.0 {
            return self.revision;
        }
        let Some(runs) = self
            .roots
            .get(root)
            .and_then(|authority| authority.runs.get(&key))
            .cloned()
        else {
            return self.revision;
        };
        let frames = target_frames.min(source_frames);
        let mut values = vec![0.0_f32; frames];
        let mut present = vec![false; frames];
        let mut any = false;
        for (index, slot) in values.iter_mut().enumerate() {
            let sec = (source_start_frame.saturating_add(index)) as f64 * fp;
            // 后写者胜：与 `compose_root_view` 的 `seq` 规则一致。
            let mut hit: Option<(u64, f32)> = None;
            for run in &runs {
                let Some(value) = run.value_at_project_sec(sec) else {
                    continue;
                };
                if hit.is_none_or(|(seq, _)| run.seq >= seq) {
                    hit = Some((run.seq, value));
                }
            }
            if let Some((_, value)) = hit {
                *slot = value;
                present[index] = true;
                any = true;
            }
        }
        if !any {
            return self.revision;
        }
        let default = default_value_for_key(&key);
        if self
            .write_range(root, param, target_start_frame, &values, &present, default)
            .is_err()
        {
            return self.revision;
        }
        self.revision
    }

    fn alloc_seq(&mut self) -> u64 {
        let seq = self.next_seq.max(1);
        self.next_seq = self.next_seq.saturating_add(1).max(seq + 1);
        seq
    }

    fn bump_revision(&mut self) {
        self.revision = self.revision.saturating_add(1);
    }

    /// 重映射根轨身份。唯一映射搬移整份权威；旧根保留为空时删除。
    pub fn remap_roots(&mut self, mapping: &BTreeMap<String, String>) {
        let mut moved = BTreeMap::new();
        for (old, authority) in std::mem::take(&mut self.roots) {
            let target = mapping.get(&old).cloned().unwrap_or(old);
            if let Some(existing) = moved.get_mut(&target) {
                merge_root_authorities(existing, authority);
            } else {
                moved.insert(target, authority);
            }
        }
        self.roots = moved;
        self.roots.retain(|_, authority| !authority.is_empty());
        self.bump_revision();
    }
}

/// 合成输出：显示数组 + 编辑位图。
#[derive(Clone, Debug)]
pub struct RootParamView {
    pub root: String,
    pub params: TrackParamsState,
    /// 与 params 逐帧对齐；没有条目的参数 = 全部 false。
    pub edited: BTreeMap<String, Vec<bool>>,
    pub authority_revision: u64,
    pub baseline_revision: u64,
    pub geometry_revision: u64,
}

impl RootParamView {
    pub fn edited_mask(&self, param: &str) -> Vec<bool> {
        let key = canonical_param_key(param);
        let count = self
            .params
            .pitch_edit
            .len()
            .max(self.params.tension_edit.len())
            .max(
                self.params
                    .extra_curves
                    .values()
                    .map(Vec::len)
                    .max()
                    .unwrap_or(0),
            );
        self.edited
            .get(&key)
            .map(|mask| {
                let mut out = mask.clone();
                out.resize(count, false);
                out
            })
            .unwrap_or_else(|| vec![false; count])
    }

    pub fn view_hash(&self) -> String {
        let bytes = serde_json::to_vec(&(
            &self.params,
            &self.edited,
            self.authority_revision,
            self.baseline_revision,
            self.geometry_revision,
        ))
        .unwrap_or_default();
        blake3::hash(&bytes).to_hex().to_string()
    }
}

/// 一条根轨的分析基线。
///
/// 【它是什么】`pitch_orig` / `dyn_orig` 是**按工程帧索引**的数组，由内容缓存按当前
/// clip 布局同步组装而来（见 `DocumentSession::baseline_for`）。它**不是**"分析结果
/// 快照"：分析结果按内容寻址缓存，基线是"内容缓存 × 当前布局"的纯函数。
///
/// 【为什么必须带 `layout_key`】没有它，"移动了 clip"与"基线仍然有效"无法区分。
/// 旧实现只在 `!baseline_is_ready()` 时发布一次，于是移动之后基线永远描述旧布局：
/// 旧位置留着原曲线、新位置 `pitch_orig = 0`（渲染器判定"无源 F0"而直通原音）。
///
/// 【为什么删掉 `pitch_target`】它的值来自 `params.pitch_edit`（显示数组，含用户
/// 编辑），是"用户编辑变成基线"的入口；而 `compose_clip_params` 从不切它。显示层的
/// "未编辑帧"本来就该等于 `pitch_orig`。
#[derive(Clone, Debug, Default)]
pub struct RootBaseline {
    pub frame_period_ms: f64,
    /// 这份数组是按哪一份 clip 布局排出来的（`build_root_pitch_layout_key`）。
    pub layout_key: Option<String>,
    /// 内容键（`build_root_pitch_key`）：只回答"要不要重跑分析"。
    pub content_key: Option<String>,
    pub pitch_orig: Vec<f32>,
    pub dyn_orig: Vec<f32>,
    /// 历史遗留字段（内核 `project.rs` 明确它从未参与渲染），只随存档搬运。
    pub tension_orig: Vec<f32>,
    pub pitch_key: Option<String>,
    pub dyn_key: Option<String>,
    pub ready: bool,
    pub revision: u64,
    /// 分析未完成时保留上一份完整基线；该标记只用于 UI 提示，不参与合成。
    pub analysis_pending: bool,
    /// **不属于帧网格**的轨道设置（声码器静态参数：`breath_enabled` /
    /// `synth_mode` / `hifigan_tension` …）。
    ///
    /// 【为什么它住在基线里】`compose_root_view` 的输入只有"权威 + 基线"，而它
    /// 输出的 `TrackParamsState` 必须是一份**完整**的轨道参数视图 —— 曲线由权威
    /// 逐帧覆写，设置则由基线原样搬运。此前基线只搬曲线，`display()` 用
    /// `..Default::default()` 把 `extra_params` 留成空表，于是每一次显示合成都
    /// 把用户打开的开关抹掉，`gate_hifigan_effect_curves` 随即剥离气声 / 张力 /
    /// 怒音三条曲线（"这三个参数完全无效"）。
    ///
    /// 【新增设置的规矩】任何"用户设置、不随几何变化、不参与帧网格"的字段都必须
    /// 进 `display()` 的搬运清单，否则它会以同样的方式在下一次合成里消失。
    pub extra_params: BTreeMap<String, f64>,
}

impl RootBaseline {
    pub fn from_params(params: &TrackParamsState) -> Self {
        Self {
            frame_period_ms: if params.frame_period_ms.is_finite() && params.frame_period_ms > 0.0 {
                params.frame_period_ms
            } else {
                DEFAULT_FRAME_PERIOD_MS
            },
            // 【布局键随参数表走】它由**组装者**写进 `TrackParamsState`
            // （见 `crate::editor::pitch_ledger::apply_assembled_pitch`），这里原样搬运。
            //
            // 【为什么上一轮是 `None`】当时的注释写着"布局键只有组装者知道，由
            // `baseline_for` 在第一次用到时重建一次"。那个假设在 ARA 形态下不成立：
            // 文档时间线的 `source_path` 是宿主的 persistent id，内容缓存按真实路径
            // 建键，`baseline_for` 永远重建不出东西 —— 于是"第一次"永远不会到来，
            // 基线永久停在"未知布局"，而下游把它当成"就是当前布局"。
            layout_key: params.pitch_layout_key.clone(),
            content_key: params.pitch_orig_key.clone(),
            pitch_orig: params.pitch_orig.clone(),
            dyn_orig: params.dyn_orig.clone(),
            tension_orig: params.tension_orig.clone(),
            pitch_key: params.pitch_orig_key.clone(),
            dyn_key: params.dyn_orig_key.clone(),
            ready: !params.pitch_orig.is_empty()
                || params.pitch_edit.iter().any(|value| *value > 0.0)
                || !params.dyn_orig.is_empty()
                || !params.tension_orig.is_empty(),
            revision: 1,
            analysis_pending: false,
            // 【轨道设置随基线走】它们不是曲线，但显示数组必须带上它们 —— 见字段文档。
            extra_params: params
                .extra_params
                .iter()
                .map(|(key, value)| (key.clone(), *value))
                .collect(),
        }
    }

    /// 给这份基线打上布局键 —— **只允许测试夹具使用**。
    ///
    /// 【为什么生产路径不允许】"把布局键盖成当前布局"正是这一轮要杀掉的缺陷：
    /// 曲线是按旧布局组装的，键却写成新的，于是组装器认为"已经是最新的"，永远不再
    /// 重组装。生产路径的布局键只有一个来源：组装时一起算出来的那一个。
    #[cfg(test)]
    pub fn with_layout_for_tests(mut self, layout_key: String) -> Self {
        self.layout_key = Some(layout_key);
        self
    }

    /// 从**显示数组**反推一份基线。
    ///
    /// 【只给测试夹具与旧捕获路径用】生产路径的基线必须来自内容缓存（`baseline_for`）。
    /// 这里会把 `pitch_edit` 当成 `pitch_orig` 填进去 —— 那正是"用户编辑被固化成
    /// 原始值"的形状，绝不能出现在在线路径上。
    pub fn from_display(params: &TrackParamsState) -> Self {
        let mut baseline = Self::from_params(params);
        if baseline.pitch_orig.is_empty() && !params.pitch_edit.is_empty() {
            baseline.pitch_orig = params.pitch_edit.clone();
        }
        if baseline.dyn_orig.is_empty() {
            if let Some(curve) = params.extra_curves.get("dyn") {
                if curve.iter().any(|value| *value >= 0.0) {
                    baseline.dyn_orig = curve.clone();
                }
            }
        }
        baseline.ready = true;
        baseline
            .pitch_key
            .get_or_insert_with(|| "display".to_owned());
        baseline.dyn_key.get_or_insert_with(|| "display".to_owned());
        baseline.revision = 1;
        baseline
    }

    pub fn from_timeline(timeline: &crate::state::TimelineState) -> BTreeMap<String, Self> {
        timeline
            .params_by_root_track
            .iter()
            .map(|(root, params)| (root.clone(), Self::from_params(params)))
            .collect()
    }

    pub fn frame_count(&self) -> usize {
        self.pitch_orig
            .len()
            .max(self.dyn_orig.len())
            .max(self.tension_orig.len())
    }

    pub fn is_ready(&self) -> bool {
        self.ready
            && self.frame_period_ms.is_finite()
            && (0.1..=1000.0).contains(&self.frame_period_ms)
            && (self.pitch_key.is_some() || !self.pitch_orig.is_empty())
    }

    pub fn is_ready_for(&self, key: &str) -> bool {
        match key {
            PITCH_EDIT => self.is_ready(),
            EXTRA_DYN => self.ready && self.dyn_key.is_some(),
            TENSION_EDIT => self.ready,
            _ => self.ready,
        }
    }

    /// 基线层的显示数组：未编辑帧就是派生原始值。
    ///
    /// 【不变量：这里必须搬运"不属于帧网格的轨道设置"】`..Default::default()` 的
    /// 语义是"其余字段一律回默认值"，它只对**派生缓存**成立。轨道设置不是派生缓存：
    /// 把它们留在默认值上，就等于在每一次显示合成里把用户的选择清空一次。
    /// 当前的搬运清单只有两项 —— `extra_params`（声码器静态参数）与
    /// `frame_period_ms`（帧网格本身）。任何新的轨道设置都必须进这份清单，
    /// 并由 `scripts/checks/check-effect-params-survive-compose.py` 看住。
    pub fn display(&self) -> TrackParamsState {
        let count = self.frame_count();
        let pitch_orig = self.pitch_orig.clone();
        let mut params = TrackParamsState {
            frame_period_ms: self.frame_period_ms,
            pitch_orig: pitch_orig.clone(),
            dyn_orig: self.dyn_orig.clone(),
            tension_orig: self.tension_orig.clone(),
            pitch_orig_key: self.pitch_key.clone(),
            // 【布局键必须原样带出】它是"这条曲线属于哪一份布局"的唯一答案，而三态
            // 由它推导（见 `crate::editor::pitch_ledger`）。上一轮这里被
            // `..Default::default()` 一起清零，于是前端永远读到 `Absent` —— 用户
            // 报的"ARA 插件版根本无法展示原始音高参数线"就是这一行。
            pitch_layout_key: self.layout_key.clone(),
            dyn_orig_key: self.dyn_key.clone(),
            extra_params: self
                .extra_params
                .iter()
                .map(|(key, value)| (key.clone(), *value))
                .collect(),
            ..Default::default()
        };
        // 0 是“未编辑”的唯一哨兵；目标曲线由 `compose_root_view` 的 run 覆写。
        // 不能再把 pitch_orig 整条复制进来 —— 那会把基线伪装成用户所有权。
        params.pitch_edit = vec![0.0; count];
        params.tension_edit = vec![0.0; count];
        params
            .extra_curves
            .insert("dyn".to_owned(), vec![-1.0; count]);
        params
    }
}

/// 一条 run 可能覆盖到的帧下标区间 `[lo, hi)`（**保守上界**）。
///
/// 【为什么需要它】`compose_root_view` 的语义是"每个 run 逐帧问一次
/// `value_at_project_sec`"，而那条函数对窗口外的帧直接返回 `None`。按整条工程
/// 帧数逐帧问，成本就是 `帧数 × run 数` —— 一个纯粹由写法造成的二次方：它不改变
/// 任何一个数值，只把"滚一下界面"变成几百毫秒的合成。
///
/// 【为什么可以放宽】返回的是**超集**：区间之外的帧照旧由
/// `value_at_project_sec` 的 `covers` 判据过滤掉。多扫几帧不影响正确性，少扫一帧
/// 会让编辑线缺一段 —— 所以两端各留了一格余量。
fn run_frame_window(run: &PlacedRun, frame_period_ms: f64, count: usize) -> std::ops::Range<usize> {
    if count == 0 {
        return 0..0;
    }
    let fp = frame_period_ms.max(0.1);
    let to_frame = |sec: f64| sec * 1000.0 / fp;
    let lo = to_frame(run.placement.start_sec).floor();
    // `span_end_sec` 是半开区间终点：最后一格仍然属于这条 run，故向上取整再 +1。
    let hi = to_frame(run.span_end_sec()).ceil() + 1.0;
    if !lo.is_finite() || !hi.is_finite() || hi <= 0.0 {
        return 0..0;
    }
    let lo = (lo.max(0.0) as usize).min(count);
    let hi = (hi.max(0.0) as usize).min(count);
    lo..hi.max(lo)
}

/// 由权威 + 基线合成唯一显示视图。纯函数：不读设置、不写状态、不依赖调用顺序。
pub fn compose_root_view(
    root: &str,
    authority: &ParamAuthority,
    baseline: &RootBaseline,
    geometry_revision: u64,
) -> RootParamView {
    let mut params = baseline.display();
    let fp = if authority.frame_period_ms.is_finite() && authority.frame_period_ms > 0.0 {
        authority.frame_period_ms
    } else {
        baseline.frame_period_ms
    };
    // 权威 run 可以比分析基线更长（先画线、后分析，或冷启动只有存档 run）。
    // 显示帧数必须由两者共同决定，否则 compose 会在 run 的第一帧前就 break。
    let authority_frames = authority
        .root(root)
        .map(|root_authority| {
            root_authority
                .runs
                .values()
                .flat_map(|runs| runs.iter())
                // 【为什么用 span_end 而不是 last sample】run 存的是**格**：最后一格
                // 一直铺到 `span_end_sec`。按末样本定长度会让视图少一格 —— 拉伸之后的
                // 那一帧根本没有下标可写，用户看到"边缘的帧变回原始值"。
                .map(|run| (run.span_end_sec() * 1000.0 / fp.max(0.1)).ceil() as usize)
                .max()
                .unwrap_or(0)
        })
        .unwrap_or(0);
    // 【上限】run 的工程位置来自存档/宿主，理论上可以很大；显示数组必须按
    // 真实工程帧数分配，绝不能由一条越界的 run 决定长度（否则一次恢复就能
    // 申请出数 GB）。1M 帧与内核既有的"参数帧预算"同量级。
    const MAX_VIEW_FRAMES: usize = 1_000_000;
    let count = baseline
        .frame_count()
        .max(params.pitch_edit.len())
        .max(params.tension_edit.len())
        .max(authority_frames)
        .min(MAX_VIEW_FRAMES);
    if count > 0 {
        params.pitch_edit.resize(count, 0.0);
        params.tension_edit.resize(count, 0.0);
        params
            .extra_curves
            .insert("dyn".to_owned(), vec![-1.0; count]);
    }
    let mut edited: BTreeMap<String, Vec<bool>> = BTreeMap::new();
    let Some(root_authority) = authority.roots.get(root) else {
        params.pitch_edit_user_modified = false;
        return RootParamView {
            root: root.to_owned(),
            params,
            edited,
            authority_revision: authority.revision,
            baseline_revision: baseline.revision,
            geometry_revision,
        };
    };
    for (key, runs) in &root_authority.runs {
        if count == 0 {
            break;
        }
        let mut ordered = runs.iter().collect::<Vec<_>>();
        ordered.sort_by_key(|run| (run.seq, run.id));
        let mask = edited
            .entry(key.clone())
            .or_insert_with(|| vec![false; count]);
        for run in ordered {
            // 【只扫这条 run 覆盖的帧】见 [`run_frame_window`]：此前是 `0..count`，
            // 于是合成成本是「工程帧数 × run 数」。24 万帧（20 分钟 @ 5 ms）配 64 条
            // 编辑 run，单次合成在 debug 构建里就要 215 ms —— 而它挂在**每一次**参数
            // 取数上（GUI 的每一次缩放 / 滚动都会走这条路）。窗口化之后成本回到
            // 「工程帧数 + Σ run 跨度」，与工程长度解耦。
            for frame in run_frame_window(run, fp, count) {
                let sec = frame as f64 * fp / 1000.0;
                let Some(mut value) = run.value_at_project_sec(sec) else {
                    continue;
                };
                if !is_edited_value(key, value, default_value_for_key(key)) {
                    continue;
                }
                match key.as_str() {
                    PITCH_EDIT => params.pitch_edit[frame] = value,
                    TENSION_EDIT => params.tension_edit[frame] = value,
                    EXTRA_DYN => {
                        value = value.max(0.0);
                        params
                            .extra_curves
                            .entry("dyn".to_owned())
                            .or_insert_with(|| vec![-1.0; count])[frame] = value;
                    }
                    other => {
                        let name = other.strip_prefix("extra:").unwrap_or(other).to_owned();
                        params
                            .extra_curves
                            .entry(name)
                            .or_insert_with(|| vec![default_value_for_key(other); count])[frame] =
                            value;
                    }
                }
                mask[frame] = true;
            }
        }
    }
    params.pitch_edit_user_modified = root_authority.has_edits(PITCH_EDIT);
    RootParamView {
        root: root.to_owned(),
        params,
        edited,
        authority_revision: authority.revision,
        baseline_revision: baseline.revision,
        geometry_revision,
    }
}

/// 从根视图切出 Clip 局部数组。切窗而不重建曲线，是 App 根数组语义的直接对应。
pub fn compose_clip_params(
    view: &RootParamView,
    clip: &Clip,
    frame_period_ms: f64,
) -> TrackParamsState {
    let fp = if frame_period_ms.is_finite() && frame_period_ms > 0.0 {
        frame_period_ms
    } else {
        view.params.frame_period_ms
    };
    // 【切窗必须与写入同源】根数组的片段内容由 `schedule.rs` 写在
    // `round(start)` 起的那几帧上；这里用 `floor` 切，渲染器拿到的基线就整体早一帧
    // （表现为"原始线"与音频差 5 ms，且在 App 路径才出现 —— ARA 路径 start 恒为 0）。
    let (start, end) = crate::frame_grid::clip_frame_window(clip.start_sec, clip.length_sec, fp);
    let slice = |values: &[f32], pad: f32| -> Vec<f32> {
        (start..end)
            .map(|index| values.get(index).copied().unwrap_or(pad))
            .collect()
    };
    // 【空数组的语义是“这一层没有基线”，不是一列零】clip 局部数组是渲染器
    // 判断“是否有原始值”的唯一入口：把空的 dyn_orig 补成 0 会让 DYN 的 -1
    // 哨兵解析到 0 dB，整条 clip 被静音；pitch_orig 补零也会让“缺 F0”伪装成
    // 合法源曲线。非空但较短的曲线仍按 0 补齐，避免越界采样。
    let slice_optional = |values: &[f32]| -> Vec<f32> {
        if values.is_empty() {
            Vec::new()
        } else {
            slice(values, 0.0)
        }
    };
    let mut out = TrackParamsState {
        frame_period_ms: fp,
        pitch_orig: slice_optional(&view.params.pitch_orig),
        pitch_edit: slice(&view.params.pitch_edit, 0.0),
        pitch_edit_user_modified: view.params.pitch_edit_user_modified,
        tension_orig: slice_optional(&view.params.tension_orig),
        tension_edit: slice(&view.params.tension_edit, 0.0),
        ..Default::default()
    };
    out.dyn_orig = slice_optional(&view.params.dyn_orig);
    for (key, curve) in &view.params.extra_curves {
        out.extra_curves.insert(
            key.clone(),
            slice(curve, default_value_for_key(&canonical_param_key(key))),
        );
    }
    out.extra_params = view.params.extra_params.clone();
    out
}

fn validate_run(key: &str, run: &PlacedRun, default_value: f32) -> Result<(), InvalidRun> {
    if run.values.is_empty() {
        return Err(InvalidRun {
            reason: "empty run".into(),
        });
    }
    if run.values.len() > MAX_RUN_VALUES {
        return Err(InvalidRun {
            reason: "run exceeds frame budget".into(),
        });
    }
    if !run.placement.start_sec.is_finite() || run.placement.start_sec < 0.0 {
        return Err(InvalidRun {
            reason: "invalid run start".into(),
        });
    }
    if !run.placement.seconds_per_frame.is_finite() || run.placement.seconds_per_frame <= 0.0 {
        return Err(InvalidRun {
            reason: "invalid run seconds_per_frame".into(),
        });
    }
    if run
        .values
        .iter()
        .any(|value| !value.is_finite() || value.abs() > 10000.0)
    {
        return Err(InvalidRun {
            reason: "non-finite or out-of-range value".into(),
        });
    }
    if run
        .values
        .iter()
        .any(|value| !is_edited_value(key, *value, default_value))
    {
        return Err(InvalidRun {
            reason: "run contains a default / unedited value".into(),
        });
    }
    Ok(())
}

fn runs_signature(runs: &[PlacedRun]) -> Vec<(u64, u64, usize, u64, u64)> {
    runs.iter()
        .map(|run| {
            (
                run.id,
                run.seq,
                run.values.len(),
                run.placement.start_sec.to_bits(),
                run.placement.seconds_per_frame.to_bits(),
            )
        })
        .collect()
}

fn normalize_runs(runs: &mut Vec<PlacedRun>) {
    runs.sort_by_key(|run| (run.placement.start_sec.to_bits(), run.seq, run.id));
    runs.dedup_by(|a, b| {
        a.id == b.id && a.seq == b.seq && a.placement == b.placement && a.values == b.values
    });
}

/// 切掉 run 与 `[lo, hi)` 相交的样本；区间外的左右残段保留。
fn split_outside_range(run: PlacedRun, lo: f64, hi: f64, out: &mut Vec<PlacedRun>) {
    if run.values.is_empty() {
        return;
    }
    let run_lo = run.placement.start_sec;
    let run_hi = run.span_end_sec();
    if run_hi <= lo + EPS || run_lo >= hi - EPS {
        out.push(run);
        return;
    }
    if let Some(left) = run.slice_by_project_sec(run_lo, lo - EPS) {
        if left.end_sec() < lo - EPS {
            out.push(left);
        }
    }
    if let Some(right) = run.slice_by_project_sec(hi, run_hi) {
        if right.placement.start_sec >= hi - EPS {
            out.push(right);
        }
    }
}

fn merge_root_authorities(target: &mut RootParamAuthority, source: RootParamAuthority) {
    for (key, mut runs) in source.runs {
        target.runs.entry(key).or_default().append(&mut runs);
    }
    for runs in target.runs.values_mut() {
        normalize_runs(runs);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn baseline(count: usize) -> RootBaseline {
        RootBaseline {
            frame_period_ms: 5.0,
            pitch_orig: vec![60.0; count],
            dyn_orig: vec![0.5; count],
            tension_orig: vec![0.0; count],
            pitch_key: Some("pitch".into()),
            dyn_key: Some("dyn".into()),
            ready: true,
            revision: 1,
            analysis_pending: false,

            ..Default::default()
        }
    }

    /// 剪贴板取窗口：只交出与窗口相交的那一段，边界样本不丢也不重采样。
    #[test]
    fn runs_in_window_hands_out_exactly_the_intersecting_slice() {
        let mut authority = ParamAuthority::default();
        // 显式钉住帧周期：本用例的窗口算术全部以 10 ms 为单位。
        authority.frame_period_ms = 10.0;
        // 20 帧 × 10 ms = 工程 [0.0, 0.2)。
        authority
            .write_range("root", "pitch", 0, &[61.0; 20], &[true; 20], 0.0)
            .unwrap();
        // 窗口 [0.05, 0.12) ⇒ 帧 5..=11，共 7 个样本。
        //
        // 【为什么终点那一格不算】帧 12 覆盖 [0.12, 0.13)，那是窗口**之外**的
        // 下一段素材。把端点当闭区间，复制一段 [a, b) 就会把 b 处那一格也带走，
        // 粘贴结果比源长一格 —— 用户看到的正是"复制之后末尾多出一帧"。
        let slice = authority.runs_in_window("root", "pitch", 0.05, 0.12);
        assert_eq!(slice.len(), 1);
        assert_eq!(slice[0].values.len(), 7, "窗口终点那一格属于下一段素材");
        assert!((slice[0].placement.start_sec - 0.05).abs() < 1e-9);
        assert_eq!(slice[0].values, vec![61.0; 7]);
        // 窗口完全在 run 之外 ⇒ 什么都不交。
        assert!(authority
            .runs_in_window("root", "pitch", 0.5, 0.6)
            .is_empty());
        // 反向 / 非有限窗口不 panic，也不交东西。
        assert!(authority
            .runs_in_window("root", "pitch", 0.6, 0.5)
            .is_empty());
        assert!(authority
            .runs_in_window("root", "pitch", f64::NAN, 0.5)
            .is_empty());
    }

    /// **一格一值**：run 覆盖 `[start, start + n·spf)`，最后一格里保持末值。
    ///
    /// 【为什么这条必须存在】把覆盖区间当成"样本时刻"（`[start, start + (n−1)·spf]`）
    /// 时，最后一格没有归属：一次拉伸把它放大成一整帧，那一帧就落回基线 —— 用户
    /// 报的"边缘的帧变回原始值"。反方向也不能越界：终点之后的第一格属于下一段素材。
    #[test]
    fn a_run_owns_its_last_cell_and_nothing_after_it() {
        let mut authority = ParamAuthority::default();
        authority.frame_period_ms = 10.0;
        authority
            .write_range(
                "root",
                "pitch",
                0,
                &[61.0, 62.0, 63.0, 64.0],
                &[true; 4],
                0.0,
            )
            .unwrap();
        let run = &authority.roots["root"].runs["pitch_edit"][0];
        assert_eq!(run.value_at_project_sec(0.0), Some(61.0), "首格");
        assert_eq!(
            run.value_at_project_sec(0.035),
            Some(64.0),
            "末格里保持末值"
        );
        assert_eq!(
            run.value_at_project_sec(0.0399),
            Some(64.0),
            "末格的最后一瞬仍是末值"
        );
        assert_eq!(
            run.value_at_project_sec(0.04),
            None,
            "终点之后的第一格属于下一段素材"
        );
        // 视图长度必须容得下末格：4 格 × 10 ms ⇒ 至少 4 帧。
        let view = compose_root_view("root", &authority, &baseline(0), 0);
        assert!(
            view.params.pitch_edit.len() >= 4,
            "视图少了末格：{:?}",
            view.params.pitch_edit
        );
        assert_eq!(&view.params.pitch_edit[..4], &[61.0, 62.0, 63.0, 64.0]);
    }

    #[test]
    fn empty_authority_displays_the_current_baseline() {
        let authority = ParamAuthority::default();
        let view = compose_root_view("root", &authority, &baseline(8), 0);
        // 0 = 未编辑；显示/渲染出口回退到 pitch_orig，不在编辑层复制基线。
        assert_eq!(view.params.pitch_edit, vec![0.0; 8]);
        assert_eq!(view.params.tension_edit, vec![0.0; 8]);
        assert_eq!(view.params.extra_curves["dyn"], vec![-1.0; 8]);
        assert!(!view.params.pitch_edit_user_modified);
    }

    #[test]
    fn write_pitch_and_dyn_composes_mask_and_display() {
        let mut authority = ParamAuthority::default();
        authority
            .write_range(
                "root",
                "pitch",
                2,
                &[64.0, 65.0, 66.0],
                &[true, true, true],
                0.0,
            )
            .unwrap();
        authority
            .write_range("root", "dyn", 4, &[0.25], &[true], -1.0)
            .unwrap();
        let view = compose_root_view("root", &authority, &baseline(8), 3);
        assert_eq!(&view.params.pitch_edit[2..5], &[64.0, 65.0, 66.0]);
        assert_eq!(view.params.extra_curves["dyn"][4], 0.25);
        assert_eq!(
            view.edited_mask("pitch"),
            [false, false, true, true, true, false, false, false]
        );
        assert_eq!(
            view.edited_mask("dyn"),
            [false, false, false, false, true, false, false, false]
        );
        assert!(view.params.pitch_edit_user_modified);
        assert_eq!(view.authority_revision, authority.revision);
        assert_eq!(view.geometry_revision, 3);
    }

    #[test]
    fn default_values_do_not_create_runs() {
        let mut authority = ParamAuthority::default();
        authority
            .write_range(
                "root",
                "pitch",
                0,
                &[0.0, 5.0, 0.0],
                &[true, true, true],
                0.0,
            )
            .unwrap();
        assert_eq!(authority.root("root").unwrap().runs[PITCH_EDIT].len(), 1);
        authority.restore_range("root", "pitch", 0, 10);
        assert!(authority.roots.is_empty());
    }

    #[test]
    fn later_seq_wins_on_overlap_and_replacement_removes_old_edits() {
        let mut authority = ParamAuthority::default();
        authority
            .write_range("root", "pitch", 0, &[61.0, 62.0, 63.0], &[true; 3], 0.0)
            .unwrap();
        authority
            .write_range("root", "pitch", 1, &[70.0], &[true], 0.0)
            .unwrap();
        let view = compose_root_view("root", &authority, &baseline(5), 0);
        assert_eq!(&view.params.pitch_edit[..3], &[61.0, 70.0, 63.0]);
        assert!(view.edited_mask("pitch")[0]);
    }

    #[test]
    fn restore_returns_frames_to_baseline_and_preserves_surrounding_edits() {
        let mut authority = ParamAuthority::default();
        authority
            .write_range("root", "pitch", 0, &[61.0; 6], &[true; 6], 0.0)
            .unwrap();
        authority.restore_range("root", "pitch", 2, 2);
        let view = compose_root_view("root", &authority, &baseline(8), 0);
        assert_eq!(
            &view.params.pitch_edit[..6],
            &[61.0, 61.0, 0.0, 0.0, 61.0, 61.0]
        );
        assert_eq!(
            view.edited_mask("pitch")[..6],
            [true, true, false, false, true, true]
        );
    }

    #[test]
    fn empty_range_is_noop_and_oversize_is_rejected() {
        let mut authority = ParamAuthority::default();
        let revision = authority.revision;
        assert_eq!(
            authority
                .write_range("root", "pitch", 3, &[], &[], 0.0)
                .unwrap(),
            revision
        );
        let values = vec![61.0; MAX_RUN_VALUES + 1];
        let present = vec![true; MAX_RUN_VALUES + 1];
        assert!(authority
            .write_range("root", "pitch", 0, &values, &present, 0.0)
            .is_err());
        assert_eq!(authority.revision, revision);
    }

    #[test]
    fn content_hash_is_stable_and_revision_is_monotonic() {
        let mut authority = ParamAuthority::default();
        let before = authority.content_hash();
        authority
            .write_range("root", "pitch", 0, &[61.0], &[true], 0.0)
            .unwrap();
        assert_ne!(before, authority.content_hash());
        let revision = authority.revision;
        authority.restore_range("none", "pitch", 0, 10);
        assert_eq!(authority.revision, revision, "no-op restore must not bump");
        authority.restore_range("root", "pitch", 0, 1);
        assert!(authority.revision > revision);
    }

    /// 【第三轮 K1】clip 之外（工程任意位置）的 run 必须能被擦掉。
    ///
    /// 旧实现的夹取把"最后一个 clip 之后"变成不可擦区；用户报的"右键拖拽回弹"
    /// 就是这条的直接后果。
    #[test]
    fn restore_outside_every_clip_erases_the_run() {
        let mut authority = ParamAuthority::default();
        // 帧 2000 = 10 s（fp=5ms），远超任何"clip 终点"。
        authority
            .write_range("root", "pitch", 2000, &[61.0; 10], &[true; 10], 0.0)
            .unwrap();
        assert!(authority.has_runs_in("root", "pitch", 2000, 10));
        let (revision, changed) = authority.restore_range("root", "pitch", 2000, 10);
        assert!(changed, "擦掉一条真实存在的 run 必须报告 changed");
        assert!(revision > 0);
        assert!(authority.roots.is_empty());
        assert!(!authority.has_runs_in("root", "pitch", 2000, 10));
    }

    /// 【第三轮 K2】区间越界到"工程尾之后"仍然是合法擦除域。
    #[test]
    fn restore_beyond_project_end_is_not_a_noop() {
        let mut authority = ParamAuthority::default();
        authority
            .write_range("root", "pitch", 500_000, &[70.0], &[true], 0.0)
            .unwrap();
        let (_, changed) = authority.restore_range("root", "pitch", 500_000, 1);
        assert!(changed);
        assert!(authority.is_pristine());
    }

    /// 【第三轮 K3】重复擦除是幂等的，第二次必须报 `changed == false`。
    #[test]
    fn restore_is_idempotent_and_reports_changed() {
        let mut authority = ParamAuthority::default();
        authority
            .write_range("root", "pitch", 0, &[61.0; 4], &[true; 4], 0.0)
            .unwrap();
        let (first_rev, first) = authority.restore_range("root", "pitch", 0, 4);
        assert!(first);
        let (second_rev, second) = authority.restore_range("root", "pitch", 0, 4);
        assert!(!second, "第二次擦同一个区间不能再报告 changed");
        assert_eq!(first_rev, second_rev, "no-op 不得推进 revision");
    }

    /// 【第三轮 K4】整条轨一个 clip 都没有时，run 仍然要显示出来。
    ///
    /// `baseline.frame_count() == 0` 是"这条轨没有任何分析结果"，不是"没有可显示的帧"。
    #[test]
    fn compose_keeps_runs_outside_clips_visible() {
        let mut authority = ParamAuthority::default();
        authority
            .write_range("root", "pitch", 100, &[55.0, 56.0, 57.0], &[true; 3], 0.0)
            .unwrap();
        let empty = RootBaseline {
            frame_period_ms: 5.0,
            ready: true,
            pitch_key: Some("k".into()),
            ..Default::default()
        };
        let view = compose_root_view("root", &authority, &empty, 0);
        assert!(view.params.pitch_edit.len() >= 103);
        assert_eq!(&view.params.pitch_edit[100..103], &[55.0, 56.0, 57.0]);
        assert_eq!(&view.edited_mask("pitch")[100..103], &[true, true, true]);
    }

    /// 【第三轮 K5】写一笔再擦同一笔，权威回到 pristine（不留空根、不留空 run）。
    #[test]
    fn write_then_restore_round_trip_leaves_no_runs() {
        let mut authority = ParamAuthority::default();
        authority
            .write_range("root", "pitch", 10, &[61.0, 62.0], &[true, true], 0.0)
            .unwrap();
        let (_, changed) = authority.restore_range("root", "pitch", 10, 2);
        assert!(changed);
        assert!(authority.is_pristine(), "空根必须被清掉");
        assert_eq!(authority.roots.len(), 0);
    }

    /// 【第三轮 K6】空区间 / 不存在的根一律 `false`，绝不误报。
    #[test]
    fn has_runs_in_is_false_for_an_empty_range() {
        let mut authority = ParamAuthority::default();
        authority
            .write_range("root", "pitch", 0, &[61.0], &[true], 0.0)
            .unwrap();
        assert!(!authority.has_runs_in("root", "pitch", 0, 0));
        assert!(!authority.has_runs_in("missing", "pitch", 0, 10));
        assert!(!authority.has_runs_in("root", "tension", 0, 10));
        assert!(authority.has_runs_in("root", "pitch", 0, 1));
    }

    /// 【第三轮 K7】宿主分割：父段的重叠部分克隆给子段，并按新偏移重新放置。
    #[test]
    fn inherit_range_copies_the_overlap_and_offsets_it() {
        let mut authority = ParamAuthority::default();
        // 父段：帧 100..200 一条 61.0 的 run（0.5 s .. 1.0 s）。
        authority
            .write_range("root", "pitch", 100, &[61.0; 100], &[true; 100], 0.0)
            .unwrap();
        // 子段从父段的 150 帧处切出（0.75 s），搬到 0.25 s。
        let revision = authority.inherit_range("root", "pitch", 150, 50, 50, 50);
        assert!(revision > 0);
        let runs = &authority.root("root").unwrap().runs[PITCH_EDIT];
        assert_eq!(runs.len(), 2, "父段与子段各一条");
        // 子段落在帧 50..100，值逐帧相同。
        let child = runs
            .iter()
            .find(|run| (run.placement.start_sec - 0.25).abs() < 1e-9)
            .expect("子段必须落在 0.25 s");
        assert_eq!(child.values.len(), 50);
        assert!(child.values.iter().all(|value| *value == 61.0));
    }

    /// **轨道设置必须活着穿过显示合成**（第五轮 P1）。
    ///
    /// 【回归对象】`RootBaseline::display()` 用 `..Default::default()` 重建
    /// `TrackParamsState`，`extra_params` 因此每次合成后都是空表。提交闸
    /// （`accept_workspace_edits_with_groups`）把合成结果整份写回编辑权威，
    /// 于是用户打开的开关在下一次提交时被自己抹掉 —— 而
    /// `gate_hifigan_effect_curves` 读不到 `breath_enabled` 就把气声 / 张力 /
    /// 怒音三条曲线一起剥离，用户看到的是"这三个参数完全无效"。
    #[test]
    fn compose_root_view_preserves_static_track_params() {
        let mut base = baseline(8);
        base.extra_params.insert("breath_enabled".into(), 1.0);
        base.extra_params.insert("synth_mode".into(), 2.0);
        // 空权威：没有曲线覆写，视图**只有**基线能提供内容 —— 设置最容易被丢掉的一档。
        let view = compose_root_view("root", &ParamAuthority::default(), &base, 0);
        assert_eq!(
            view.params.extra_params.len(),
            2,
            "显示合成丢了轨道设置：{:?}",
            view.params.extra_params
        );
        assert_eq!(view.params.extra_params.get("breath_enabled"), Some(&1.0));
        assert_eq!(view.params.extra_params.get("synth_mode"), Some(&2.0));

        // 有曲线覆写时同样不许丢：曲线走权威，设置走基线，两条路互不覆盖。
        let mut authority = ParamAuthority::default();
        authority
            .write_range("root", "pitch", 0, &[61.0; 4], &[true; 4], 0.0)
            .unwrap();
        let view = compose_root_view("root", &authority, &base, 0);
        assert_eq!(view.params.extra_params.get("breath_enabled"), Some(&1.0));
        assert_eq!(&view.params.pitch_edit[..4], &[61.0; 4]);
    }

    /// 从**参数表**反推基线时也要带上设置（冷恢复第一帧走这条路）。
    #[test]
    fn a_baseline_built_from_params_keeps_the_track_settings() {
        let params = TrackParamsState {
            frame_period_ms: 5.0,
            extra_params: std::collections::HashMap::from([
                ("breath_enabled".to_string(), 1.0),
                ("hifigan_tension".to_string(), 1.0),
            ]),
            ..Default::default()
        };
        let base = RootBaseline::from_params(&params);
        assert_eq!(base.extra_params.len(), 2);
        let view = compose_root_view("root", &ParamAuthority::default(), &base, 0);
        assert_eq!(view.params.extra_params, params.extra_params);
    }

    #[test]
    fn a_bad_run_is_quarantined_alone() {
        let mut authority = ParamAuthority::default();
        authority
            .write_range("root", "pitch", 0, &[61.0], &[true], 0.0)
            .unwrap();
        authority.root_mut("root").runs.insert(
            "pitch_edit".into(),
            vec![PlacedRun::new(
                9,
                9,
                vec![0.0],
                RunPlacement {
                    start_sec: 0.0,
                    seconds_per_frame: 0.005,
                },
            )],
        );
        let report = authority.sanitize();
        assert_eq!(report.dropped_runs, 1);
        assert!(authority.roots.is_empty());
    }
    /// **不变量：扫描窗口只由 run 自己决定，与工程长度无关。**
    ///
    /// 这条用例钉住的是"合成成本不再随工程长度增长"这件事的形状：一条 100 s 处的
    /// 10 格 run，在一百万帧的工程里只应扫到它自己那 10 格（加一格余量）。区间算宽
    /// 只是白扫，算窄就会少画一段编辑线 —— 两种都不会报错，只会在现场表现为
    /// "某一段的编辑值变回原始值"。
    #[test]
    fn the_run_scan_window_is_bounded_by_the_run() {
        let run = PlacedRun::new(
            1,
            1,
            vec![1.0; 10],
            RunPlacement {
                start_sec: 100.0,
                seconds_per_frame: 0.01,
            },
        );
        let window = run_frame_window(&run, 10.0, 1_000_000);
        assert_eq!(window.start, 10_000);
        assert_eq!(window.end, 10_011, "10 格 + 1 格余量");
    }

    /// **不变量：窗口化扫描不改变任何一个数值。**
    ///
    /// 参考实现是旧写法（每个 run 逐帧全扫）。两者必须逐帧相同 —— 包括起点不在格上
    /// 的 run、与帧周期不一致的采样间隔（要求插值）、以及同一参数上的多条 run。
    #[test]
    fn the_windowed_run_scan_matches_a_full_scan() {
        let frames = 400usize;
        let fp = 10.0f64; // 100 帧 / 秒
        let baseline = RootBaseline {
            frame_period_ms: fp,
            pitch_orig: vec![100.0; frames],
            ready: true,
            ..Default::default()
        };
        let runs = vec![
            // 起点 0.55 s 不在格上（格点是 0.56 s），覆盖到 0.85 s。
            PlacedRun::new(
                1,
                1,
                vec![120.0; 30],
                RunPlacement {
                    start_sec: 0.55,
                    seconds_per_frame: 0.01,
                },
            ),
            // 紧接其后的一段，验证"上一条刚结束、下一条立刻开始"。
            PlacedRun::new(
                2,
                2,
                vec![80.0; 60],
                RunPlacement {
                    start_sec: 2.0,
                    seconds_per_frame: 0.01,
                },
            ),
            // 采样间隔 5 ms（比帧网格细一倍）：必须走插值。
            PlacedRun::new(
                3,
                3,
                vec![90.0, 110.0, 130.0],
                RunPlacement {
                    start_sec: 3.0,
                    seconds_per_frame: 0.005,
                },
            ),
        ];
        let mut root = RootParamAuthority::default();
        root.runs.insert(PITCH_EDIT.to_owned(), runs.clone());
        let mut authority = ParamAuthority::default();
        authority.frame_period_ms = fp;
        authority.roots.insert("root".to_owned(), root);

        let view = compose_root_view("root", &authority, &baseline, 0);

        // 参考实现：旧写法（每个 run 从 0 扫到 count）。
        let mut expected = vec![0.0f32; frames];
        let mut mask = vec![false; frames];
        let mut ordered = runs.iter().collect::<Vec<_>>();
        ordered.sort_by_key(|run| (run.seq, run.id));
        for run in ordered {
            for frame in 0..frames {
                let sec = frame as f64 * fp / 1000.0;
                let Some(value) = run.value_at_project_sec(sec) else {
                    continue;
                };
                if !is_edited_value(PITCH_EDIT, value, default_value_for_key(PITCH_EDIT)) {
                    continue;
                }
                expected[frame] = value;
                mask[frame] = true;
            }
        }
        assert_eq!(view.params.pitch_edit, expected);
        assert_eq!(view.edited.get(PITCH_EDIT), Some(&mask));
    }
}
