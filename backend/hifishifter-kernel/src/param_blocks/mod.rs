//! 参数块的唯一模型：Take 源域身份 + Track 用户覆盖层 + 派生投影视图。
//!
//! 职责：本模块是 App、ARA、VST Capture 共用的唯一参数块实现。
//! 关系：曲线仍由 `editor::param_authority` 以 root 工程帧为权威；本模块只负责
//! 离散分段的身份、编辑与显示投影。
//! 维护约束：`ParamBlockView` 永远不是权威；保存工程前必须清空。任何旧版
//! 绝对帧块模型、merge/interval 记录都不得在这里复活。

pub mod base;
pub mod compose;
pub mod editing;
pub mod layout;
pub mod projection;
pub mod types;
pub mod validate;

pub use compose::{compose_param_block_view, project_single_user_block};
pub use editing::DeletedParamBlockSnapshot;
pub use types::{
    merge_game_baseline, BaseCover, BlockGeometry, BlockLabel, GameBlockBaseline,
    ParamBlockEditSet, ParamBlockView, ProjectedBlockKind, ProjectedMember, ProjectedParamBlock,
    RootSpan, TakeKey, TakeSpan, UserParamBlock,
};
pub use validate::{validate_edit_set, validate_view};

use serde::{Deserialize, Serialize};

/// 参数曲线补丁：与块布局在同一事务提交。
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ParamBlockCurvePatch {
    pub param: String,
    pub start_frame: u32,
    pub values: Vec<f32>,
}

/// 素材身份摘要：一段分析结果属于**哪个源**。
///
/// 【为什么住在 param_blocks】块的唯一身份是"哪个 Take 的哪一段源区间"
/// （`TakeKey` / `TakeSpan`）。音节分析同样是**源域**派生物，判断它是否仍然
/// 属于当前 Take 需要同一套身份判据 —— 命令层（分析落库）与历史恢复（撤销时
/// 搬运分析）共用这一份，才不会各自漂移。
///
/// 【为什么不含源窗口】Slip / Trim 只改窗口，不换素材，分析结果依然有效；
/// 只有路径 / 指纹 / 大小 / 时长 / 采样率 / 帧周期变了才算换了源。
pub fn source_digest(clip: &crate::state::Clip, frame_period_ms: f64) -> String {
    let mut hasher = blake3::Hasher::new();
    // 【版本号为什么升到 v2】摘要的**组成**变了（从"视图相关的路径 + 文件元数据"改成
    // "视图无关的内容身份"）。不升版本就会拿旧口径写下的摘要去比新口径算出的摘要，
    // 结论永远是"换了源" —— 每次加载都白重算一遍音节分析。
    hasher.update(b"take_syllable_v2_content_identity");
    // 【身份只有一份】见 [`crate::state::ClipContentIdentity`]：音节分析是**源域**派生物，
    // 判断它是否仍属于当前 Take 必须用与内容键同一份身份 —— 否则同一条 clip 在
    // "有没有被物化过"两种形态下会得出两个摘要（现场：每次重载都重跑一遍 GAME）。
    if let Some(identity) = clip.resolved_content_identity() {
        hasher.update(identity.token().as_bytes());
        // 【代次从注册表读】见 `pitch_clip::content_generation`：它是唯一权威。
        hasher.update(&crate::pitch_clip::content_generation(identity.token()).to_le_bytes());
    } else {
        hasher.update(clip.source_path.as_deref().unwrap_or("").as_bytes());
        hasher.update(&clip.source_file_fingerprint.unwrap_or(0).to_le_bytes());
    }
    hasher.update(&clip.source_file_size.unwrap_or(0).to_le_bytes());
    hasher.update(&clip.source_file_mtime.unwrap_or(0).to_le_bytes());
    hasher.update(&clip.duration_frames.unwrap_or(0).to_le_bytes());
    hasher.update(&clip.source_sample_rate.unwrap_or(0).to_le_bytes());
    hasher.update(&((frame_period_ms.max(0.1) * 1000.0).round() as u32).to_le_bytes());
    hasher.finalize().to_hex().to_string()
}

pub fn validate_curve_patches(patches: &[ParamBlockCurvePatch]) -> Result<(), String> {
    let mut total = 0usize;
    for patch in patches {
        total = total.saturating_add(patch.values.len());
        if patch.param.is_empty()
            || patch.param.len() > 128
            || total > 1_000_000
            || patch.start_frame as usize + patch.values.len() > 1_000_000
            || patch.values.iter().any(|value| !value.is_finite())
        {
            return Err("Invalid: parameter block curve patch".into());
        }
    }
    Ok(())
}

pub fn apply_curve_patches(
    timeline: &crate::state::TimelineState,
    root: &str,
    patches: &[ParamBlockCurvePatch],
) -> Result<crate::state::TimelineState, String> {
    validate_curve_patches(patches)?;
    struct Candidate(std::sync::Mutex<crate::state::TimelineState>);
    impl crate::editor::ParamHost for Candidate {
        fn timeline(&self) -> &std::sync::Mutex<crate::state::TimelineState> {
            &self.0
        }
        fn checkpoint_timeline(&self, _: &crate::state::TimelineState, _: crate::state::HistoryOp) {
        }
        fn mark_dirty(&self) {}
        fn publish_timeline(&self, _: crate::state::TimelineState) {}
    }
    let candidate = Candidate(std::sync::Mutex::new(timeline.clone()));
    for patch in patches {
        let result = crate::editor::params::set_param_frames_with_present(
            &candidate,
            root.to_owned(),
            patch.param.clone(),
            patch.start_frame,
            patch.values.clone(),
            Some(vec![true; patch.values.len()]),
            Some(false),
        );
        if result["ok"] != true {
            return Err(result["error"]
                .as_str()
                .unwrap_or("block curve edit failed")
                .into());
        }
    }
    Ok(candidate.0.into_inner().unwrap())
}

/// 判断两份时间线是否只在参数块编辑/视图上不同。
///
/// 【用途】纯块边界编辑不触发音频重渲染：音频指纹比较时把编辑集与派生视图
/// 一起剥掉；两者都不参与声音。
pub fn timeline_equal_except_blocks(
    left: &crate::state::TimelineState,
    right: &crate::state::TimelineState,
) -> bool {
    let strip = |mut snapshot: crate::state::TimelineState| {
        for params in snapshot.params_by_root_track.values_mut() {
            params.param_block_edits = ParamBlockEditSet::empty();
            params.param_block_view = None;
        }
        snapshot
            .params_by_root_track
            .retain(|_, params| !params.is_empty_project_data());
        serde_json::to_value(snapshot).ok()
    };
    strip(left.clone()) == strip(right.clone())
}
