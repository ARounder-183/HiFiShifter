//! Pure fake-stereo channel scan planning — shared by the App and the headless
//! editor service.
//!
//! Moved from the App's `commands::channel_scan` (the lock-free collect/plan
//! half). The App keeps its Tauri-driven apply/background pass and re-exports
//! these types so existing `crate::commands::channel_scan::*` paths keep working.

use std::path::Path;

use crate::channel_decision;
use crate::channel_policy::{self, ChannelResolution, ChannelScanOutcome};
use crate::config::ChannelImportPolicy;

/// 一个候选 Take 的最小快照（不克隆波形预览等大字段）。
#[derive(Debug, Clone)]
pub struct ScanTarget {
    pub clip_id: String,
    pub take_id: String,
    pub name: String,
    pub source_path: Option<String>,
    pub source_channels: Option<u16>,
    pub region: Option<(f64, f64)>,
    /// Take 上持久化的内容指纹（判定档案要比对的那一份）。
    pub fingerprint: Option<u64>,
    pub policy_sig: u64,
}

/// 候选筛选的副产物：**为什么**没有候选。
///
/// "0 个 Take" 必须是可解释的，否则这个命令在出问题时就是一个黑箱：选区与后端
/// 对不上、选中的 Clip 确实没有音频源、全都已被用户封印 —— 三种完全不同的
/// 情况在界面上长得一模一样（都是 0），用户只能看到"功能什么都不做"。
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ScanEligibility {
    /// 工程里的 Clip 总数（不受选区筛选影响）。
    ///
    /// 用来区分两件完全不同的事：**工程本身是空的**，还是**选区与工程对不上**。
    /// 只看"命中 0 个"会把后者误报成前者、或反过来，并且都像是在怪用户的选区。
    pub project_clips: usize,
    /// 命中筛选条件的 Clip 数。
    pub matched_clips: usize,
    /// 这些 Clip 里被检查的 Take 总数。
    pub takes_seen: usize,
    /// 因**没有音频源**而跳过的 Take 数。
    pub skipped_no_source: usize,
    /// 因**可信的用户封印**而跳过的 Take 数（只有自动扫描会跳过）。
    pub skipped_user_seal: usize,
    /// 带着用户封印、但被**显式命令**纳入判定的 Take 数。
    pub overrode_user_seal: usize,
}

/// [`collect_targets`] 的结果：候选 + 筛选统计。
pub struct TargetSelection {
    pub targets: Vec<ScanTarget>,
    pub eligibility: ScanEligibility,
}

/// Take 的音频源路径 —— 与**渲染路径**读的是同一份数据。
///
/// # 为什么必须与渲染路径对齐
///
/// 引擎、音高编辑、混音一律读 `Clip.source_path`（active take 的同名投影，由
/// [`crate::state::ClipTake::apply_to_clip`] 维护）；而扫描过去只读 Take 自己的
/// 字段。两者一旦不同步（旧版序列化、归档快照、派生路径），就会出现最坏的一种
/// 不一致：**用户听得到声音，扫描却认为这个 Take 没有音频源** —— 于是"扫描
/// 假立体声并转换"静默地什么都不做，状态栏永远显示 0 个 Take。
///
/// 因此这里按渲染语义解析：Take 自己的路径优先；缺位时**只有 active Take**
/// 退回 Clip 投影（投影就是它的路径）。inactive Take 不能退回 —— 投影是 active
/// Take 的，借用它会把两个不同素材混为一谈。
pub fn take_audio_source(
    clip: &crate::state::Clip,
    take: &crate::state::ClipTake,
) -> Option<String> {
    let own = take
        .source_path
        .as_deref()
        .map(str::trim)
        .filter(|path| !path.is_empty());
    if let Some(path) = own {
        return Some(path.to_string());
    }
    let is_active = clip.active_take_id.as_deref() == Some(take.id.as_str());
    if !is_active {
        return None;
    }
    clip.source_path
        .as_deref()
        .map(str::trim)
        .filter(|path| !path.is_empty())
        .map(str::to_string)
}

/// 持锁阶段：收集候选 Take。
///
/// `only_clip_ids` 为 `Some` 时只收这些 Clip（手动扫描的选区）；`None` = 整个
/// 工程。`include_settled` 为 `true` 时连"已定论"的 Take 也收（手动重新扫描：
/// 用户显式要求重判），否则只收 [`channel_decision::needs_auto_scan`] 认可的
/// 候选（后台扫描：只补没结论的）。
///
/// `respect_user_seal` 决定**用户的声道模式选择能不能否决这次扫描**：
/// - `true`（自动扫描）：带可信封印的 Take 一律跳过 —— 后台流程绝不该悄悄
///   推翻用户的选择；
/// - `false`（显式命令）：封印不否决，但会被记成 [`ScanEligibility::overrode_user_seal`]
///   以便如实汇报。用户此刻点的是"扫描假立体声并转换"，那本身就是一条更新的、
///   更具体的指令，不该被一条旧设置挡掉（而且折叠只在 L≈R 成立时才发生，
///   之后仍可一步撤销）。
pub fn collect_targets(
    timeline: &crate::state::TimelineState,
    only_clip_ids: Option<&std::collections::HashSet<String>>,
    policy: &ChannelImportPolicy,
    include_settled: bool,
    respect_user_seal: bool,
) -> TargetSelection {
    let policy_sig = policy.detect_options().signature();
    let mut targets = Vec::new();
    let mut eligibility = ScanEligibility {
        project_clips: timeline.clips.len(),
        ..ScanEligibility::default()
    };
    for clip in &timeline.clips {
        if let Some(filter) = only_clip_ids {
            if !filter.contains(&clip.id) {
                continue;
            }
        }
        eligibility.matched_clips += 1;

        // `takes` 为空时，**投影本身就是那个唯一的 Take**：与
        // `sync_take_from_flat` 的物化规则逐字段一致（同一个 id、同一份媒体
        // 信息）。不能把它当作"没有音频" —— 渲染路径照样会用投影里的路径出声，
        // 而扫描若因此跳过，就又回到"有声但扫不到"。
        let synthesized;
        let takes: &[crate::state::ClipTake] = if clip.takes.is_empty() {
            synthesized = [crate::state::ClipTake::from_clip(clip)];
            &synthesized
        } else {
            &clip.takes
        };

        for take in takes {
            eligibility.takes_seen += 1;
            // 音频源按**渲染语义**解析（见 `take_audio_source`）。
            let Some(source_path) = take_audio_source(clip, take) else {
                eligibility.skipped_no_source += 1;
                continue;
            };
            // 用户封印：自动扫描一律让路；显式命令不否决，但如实记账。
            let user_sealed = take
                .channel_decision
                .is_some_and(channel_decision::ChannelDecisionRecord::is_trusted_user_seal);
            if user_sealed {
                if respect_user_seal {
                    eligibility.skipped_user_seal += 1;
                    continue;
                }
                eligibility.overrode_user_seal += 1;
            }
            let region = channel_policy::take_consumption_region(take);
            let region_q = crate::stereo_detect::quantize_region(region);
            if !include_settled
                && !channel_decision::needs_auto_scan(
                    take.channel_decision,
                    take.source_file_fingerprint,
                    policy_sig,
                    region_q,
                )
            {
                continue;
            }
            targets.push(ScanTarget {
                clip_id: clip.id.clone(),
                take_id: take.id.clone(),
                name: take.name.clone(),
                source_path: Some(source_path),
                source_channels: take.source_channels,
                region,
                fingerprint: take.source_file_fingerprint,
                policy_sig,
            });
        }
    }
    TargetSelection {
        targets,
        eligibility,
    }
}

/// 一个候选的判定结果。
pub struct PlannedTarget {
    pub target: ScanTarget,
    pub outcome: ChannelScanOutcome,
    pub resolution: ChannelResolution,
    /// 判定证据；仅当 `want_details` 且结论为真立体声时有值。
    pub detail: Option<crate::stereo_detect::VerdictDetail>,
}

/// 锁外阶段：判定全部候选（**会解码**）。
///
/// 按源文件分组执行（`scan_sources_grouped`）：同一音频被多个 Take 引用是常态，
/// 分组后解码量与**文件数**成正比而不是引用数。
///
/// `want_details` 为真时，对结论为"真立体声"的 Take 补取一次证据（超差样本占比 /
/// 最大差）。那次查询**必定命中判定缓存**（分组扫描刚写入），因此不产生额外解码；
/// 后台扫描不需要证据，传 `false` 以免做无谓的缓存查找。
pub fn plan(
    targets: Vec<ScanTarget>,
    policy: &ChannelImportPolicy,
    want_details: bool,
) -> Vec<PlannedTarget> {
    let opts = policy.detect_options();
    let requests: Vec<channel_policy::ScanRequest<'_>> = targets
        .iter()
        .map(|target| channel_policy::ScanRequest {
            source_path: target.source_path.as_deref().map(Path::new),
            source_channels: target.source_channels,
            region: target.region,
        })
        .collect();
    let outcomes = channel_policy::scan_sources_grouped(&requests, policy);

    targets
        .into_iter()
        .enumerate()
        .map(|(index, target)| {
            let outcome = outcomes
                .get(index)
                .copied()
                .unwrap_or(ChannelScanOutcome::Pending);
            let ctx = channel_policy::DecisionContext {
                fingerprint: target.fingerprint,
                policy_sig: target.policy_sig,
                region_q: crate::stereo_detect::quantize_region(target.region),
            };
            let detail = if want_details && outcome == ChannelScanOutcome::TrueStereo {
                target.source_path.as_deref().map(|path| {
                    crate::stereo_detect::verdict_for_file_detailed(
                        Path::new(path),
                        target.region,
                        &opts,
                    )
                })
            } else {
                None
            };
            let resolution = outcome.resolution(policy, ctx);
            PlannedTarget {
                target,
                outcome,
                resolution,
                detail,
            }
        })
        .collect()
}
