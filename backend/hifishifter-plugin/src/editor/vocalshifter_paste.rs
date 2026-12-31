//! 插件里的 VocalShifter 剪贴板粘贴（参数线路径）。
//!
//! 【为什么这条命令必须存在】桌面端有它、插件端没有，于是同一份快捷键在插件里
//! 只会得到一句 Command unavailable。插件不能"建轨 + 导入媒体"，但它完全能写
//! 自己的参数曲线 —— 这正是 VocalShifter 剪贴板最常用的那部分（音高线、音量、
//! 声像、共振峰）。能做到的那一半必须真的做到，剩下的一半要给出**可解释的**拒绝。
//!
//! 【写路径】只经 params::set_param_frames_with_present：它落在 ParamAuthority
//! 的唯一写入口（write_range）上，显示数组由 materialize_views_locked 自然派生。
//! 这里**不**直接改 params_by_root_track —— 那条路会在下一次投影时被覆盖。

use hifishifter_kernel::editor::clipboard_paste::{plan_paste, PastePoint};
use hifishifter_kernel::editor::{params, ParamSelectionWindow, SelectionFrameRange};
use hifishifter_kernel::state::PitchAnalysisAlgo;
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct PasteArgs {
    selection_ranges: Vec<SelectionFrameRange>,
    active_param: Option<String>,
}

/// 粘贴一次剪贴板内容。
pub(crate) fn paste_vocalshifter_clipboard(
    session: &super::session::EditorSession,
    input: &Value,
) -> Result<Value, String> {
    let args: PasteArgs = serde_json::from_value(input.clone())
        .map_err(|error| format!("invalid clipboard arguments: {error}"))?;
    let (path, kind) = match hifishifter_clipboard::vocalshifter::find_latest() {
        Ok(found) => found,
        Err(error) => {
            log::debug!("[vocalshifter] {}", error.detail());
            return Ok(json!({"ok": false, "error": error.code()}));
        }
    };
    if kind == hifishifter_clipboard::vocalshifter::VsClipboardKind::Project {
        // 如实拒绝：工程粘贴要建轨、建 item、导入媒体，这三件事在插件里都没有
        // 宿主入口。返回稳定错误码，前端据此给"请改为复制参数线"的操作提示。
        return Ok(json!({
            "ok": false,
            "error": "clipboard_scope_unsupported",
            "hint": "copy parameter data instead of a project",
        }));
    }
    let points = match hifishifter_clipboard::vocalshifter::parse(&path) {
        Ok(points) => points,
        Err(error) => {
            log::debug!("[vocalshifter] {}", error.detail());
            return Ok(json!({"ok": false, "error": error.code()}));
        }
    };

    let selection = if args.selection_ranges.is_empty() {
        None
    } else {
        Some(args.selection_ranges)
    };
    let window = ParamSelectionWindow::new(selection, None, None);

    let param = match args.active_param.as_deref().unwrap_or("pitch") {
        // 旧版 NSF-HiFiGAN 专有参数名：按共通音量参数处理。
        "hifigan_volume" => "volume",
        other => other,
    };

    let (track_id, root, frame_period_ms, max_frames, algorithm) = {
        let mut timeline = session
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        let Some(track_id) = timeline.selected_track_id.clone() else {
            return Ok(json!({"ok": false, "error": "no_pitch_line_selected"}));
        };
        let Some(root) = timeline.resolve_root_track_id(&track_id) else {
            return Ok(json!({"ok": false, "error": "no_pitch_line_selected"}));
        };
        timeline.ensure_params_for_root(&root);
        let max_frames = timeline
            .params_by_root_track
            .get(&root)
            .map(|params| params.pitch_edit.len())
            .unwrap_or(0);
        let algorithm = timeline
            .tracks
            .iter()
            .find(|track| track.id == root)
            .map(|track| track.pitch_analysis_algo.clone());
        (
            track_id,
            root,
            timeline.frame_period_ms().max(0.1),
            max_frames,
            algorithm,
        )
    };

    if !param_is_supported(param, algorithm.as_ref()) {
        return Ok(json!({"ok": false, "error": "param_not_applicable"}));
    }

    let plan = plan_paste(
        &to_paste_points(&points, param),
        frame_period_ms,
        &window,
        max_frames,
    );
    if plan.is_empty() {
        return Ok(json!({"ok": true, "updated": 0, "filled": 0}));
    }
    let mut result = params::set_param_frames_with_present(
        session,
        track_id,
        param.to_owned(),
        plan.start_frame as u32,
        plan.values,
        Some(plan.present),
        Some(true),
    );
    if result.get("ok").and_then(Value::as_bool) == Some(false) {
        return Ok(result);
    }
    result["updated"] = json!(plan.updated);
    result["filled"] = json!(plan.filled);
    log::debug!(
        "[vocalshifter] pasted root={root} param={param} start={} updated={} filled={}",
        plan.start_frame,
        plan.updated,
        plan.filled
    );
    Ok(result)
}

/// 非 pitch 参数的可用性判据（与桌面端同一份）。
///
/// volume / pan / dyn 是混音阶段施加的通用参数，任何算法都成立；
/// formant_shift_cents 只在 vslib 与 nsf-hifigan 两条链路上有意义；
/// 其余曲线只有 vslib 认识 —— 插件不随附 vslib，因此它们恒不可用。
fn param_is_supported(param: &str, algorithm: Option<&PitchAnalysisAlgo>) -> bool {
    match param {
        "pitch" | "volume" | "pan" | "dyn" => true,
        "formant_shift_cents" => matches!(
            algorithm,
            Some(PitchAnalysisAlgo::VocalShifterVslib) | Some(PitchAnalysisAlgo::NsfHifiganOnnx)
        ),
        _ => matches!(algorithm, Some(PitchAnalysisAlgo::VocalShifterVslib)),
    }
}

/// 剪贴板点 → 规划器的锚点。
///
/// 【为什么 disabled 在非 pitch 参数上直接丢弃】禁用点表达的是"这一帧不要编辑"。
/// pitch 的基线是原始音高线，写入 present=false 正好回到它；其它曲线的基线是
/// 默认值，present=false 会把用户已有的曲线擦成默认值 —— 那不是"不编辑"。
fn to_paste_points(
    points: &[hifishifter_clipboard::vocalshifter::VsClipboardPoint],
    param: &str,
) -> Vec<PastePoint> {
    points
        .iter()
        .filter(|point| param == "pitch" || !point.disabled)
        .filter_map(|point| {
            let value = match param {
                "pitch" => {
                    if !point.midi_pitch.is_finite() {
                        return None;
                    }
                    if point.midi_pitch == 0.0 {
                        0.0
                    } else {
                        point.midi_pitch.clamp(1.0, 127.0)
                    }
                }
                "formant_shift_cents" => point.formant_cents as f32,
                "volume" => point.volume as f32,
                "pan" => point.pan as f32,
                "dyn" => point.dyn_edit as f32,
                "breathiness" => point.breathiness as f32,
                _ => return None,
            };
            if !value.is_finite() {
                return None;
            }
            Some(PastePoint {
                time_sec: point.time_sec,
                value,
                disabled: point.disabled && param == "pitch",
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pitch_is_always_supported_and_vslib_only_curves_are_not() {
        assert!(param_is_supported("pitch", None));
        assert!(param_is_supported("volume", None));
        assert!(!param_is_supported("tension", None));
        assert!(!param_is_supported("breathiness", None));
    }

    #[test]
    fn disabled_points_only_turn_into_present_false_for_pitch() {
        let point = hifishifter_clipboard::vocalshifter::VsClipboardPoint {
            time_sec: 1.0,
            disabled: true,
            midi_pitch: 60.0,
            formant_cents: 100.0,
            volume: 0.5,
            pan: 0.0,
            dyn_edit: 1.0,
            breathiness: 0.0,
        };
        let pitch = to_paste_points(std::slice::from_ref(&point), "pitch");
        assert!(pitch[0].disabled);
        assert!(to_paste_points(std::slice::from_ref(&point), "volume").is_empty());
    }
}
