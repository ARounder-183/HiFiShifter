//! 原GUI分割命令只写所属REAPER item；整批预检、宿主Undo、真实两段回流共同决定成功。
use super::HostClipTarget;
use crate::editor::session::EditorSession;
use crate::host::geometry::{host_value_compatible, HostClipGeometry};
use crate::render::{
    document::DocumentSession,
    extension::{ExtensionOwner, RenderDirtyReason},
};
use crate::sync::{MutexExt, DOCUMENT_TRANSACTION};
use hifishifter_kernel::state::Clip;
use serde_json::{json, Value};
use std::sync::Arc;

pub(crate) struct SplitPlan {
    clips: Vec<(String, Clip)>,
    position: f64,
}
pub(crate) struct SplitReceipt {
    pairs: Vec<(HostClipGeometry, HostClipGeometry)>,
}

impl EditorSession {
    /// 使用当前GUI身份规划；不在私有timeline中生成与宿主无关的UUID。
    pub(crate) fn plan_host_split(
        &self,
        command: &str,
        input: &Value,
    ) -> Result<SplitPlan, String> {
        let position = input["splitSec"]
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or("finite splitSec required")?;
        let ids = if command == "split_clip" {
            vec![input["clipId"].as_str().ok_or("clipId missing")?.to_owned()]
        } else {
            input["clipIds"]
                .as_array()
                .ok_or("clipIds missing")?
                .iter()
                .map(|v| v.as_str().map(str::to_owned).ok_or("invalid clipId"))
                .collect::<Result<Vec<_>, _>>()?
        };
        if ids.is_empty() || ids.len() > 512 {
            return Err("split batch must contain 1..512 clips".into());
        }
        let timeline = self
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        let mut seen = std::collections::HashSet::new();
        let mut clips = Vec::new();
        for id in ids {
            if !seen.insert(id.clone()) {
                return Err("duplicate clip in split batch".into());
            }
            let clip = timeline
                .clips
                .iter()
                .find(|clip| clip.id == id)
                .ok_or("unknown GUI clip")?;
            if position <= clip.start_sec + 1e-6
                || position >= clip.start_sec + clip.length_sec - 1e-6
            {
                return Err("split position must be inside every selected clip".into());
            }
            let native = id
                .strip_prefix(&self.namespace)
                .ok_or("clip belongs to another editor session")?
                .to_owned();
            clips.push((native, clip.clone()));
        }
        Ok(SplitPlan { clips, position })
    }
}

/// 整批当前源窗口/倍率均吻合才开始分割；失败保留真实宿主Undo而不伪造成功。
pub(crate) fn execute(
    owner: &Arc<ExtensionOwner>,
    plan: SplitPlan,
    authorized: &impl Fn() -> bool,
) -> Result<SplitReceipt, String> {
    let document = owner.editor_document()?;
    if !owner
        .project_history_host()
        .is_some_and(|host| host.can_split_clips())
    {
        return Err("host split capability unavailable".into());
    }
    let mut targets: Vec<HostClipTarget> = Vec::new();
    for (native, before) in &plan.clips {
        if !authorized() {
            return Err(format!(
                "host split: {}",
                crate::editor::errors::LEASE_REVOKED.message
            ));
        }
        let target = owner.host_edit_target(native)?.current(authorized)?;
        let g = &target.geometry;
        if !g.markers.is_empty() {
            return Err("nonlinear host split is not supported".into());
        }
        // 【源窗口必须换到正向域再比】`g.source_start_sec` 是宿主镜像域（倒放时
        // D_STARTOFFS = D − 正向终点），而 `before.source_start_sec` 来自编辑器时间线
        // （正向域）。直接比会让**每一个倒放 clip 的分割**都被判成"宿主变了"。
        let host_source_start = super::host_edit::host_forward_window_start(
            g,
            hifishifter_kernel::state::clip_source_media_duration_sec(before),
        )
        // 【拿不到窗口 ⇒ 拒绝分割】见 `host_edit` 的同一条：两个坐标系的值不能互比。
        .ok_or(
            "the host take window is not resolvable (direction or mirror axis missing);              refresh the plugin window before splitting a reversed take",
        )?;
        if [
            (g.start_sec, before.start_sec),
            (g.duration_sec, before.length_sec),
            (host_source_start, before.source_start_sec),
            (g.playback_rate, before.playback_rate as f64),
        ]
        .iter()
        .any(|(a, b)| !host_value_compatible(*a, *b))
        {
            return Err("host clip changed before split; refresh required".into());
        }
        if targets
            .first()
            .is_some_and(|first| !first.same_project(&target))
        {
            return Err("split batch spans multiple projects".into());
        }
        if targets
            .iter()
            .any(|other| other.geometry.item_id == g.item_id)
        {
            return Err("duplicate host item in split batch".into());
        }
        targets.push(target);
    }
    let mut pairs = Vec::new();
    let total = targets.len();
    for target in targets {
        // 【批内失败必须如实说"已经改了几条"】宿主的分割 API 一次只切一个 item，
        // 没有"预演"这一步 —— 第 N 条失败时，前 N-1 条**已经真的切开了**。
        // 旧实现把错误原样往上抛，调用方于是把它显示成"分割失败"，而工程其实已经
        // 变了一半。这里把已完成数带上，并指出恢复手段。
        //
        // 【为什么不在失败时自动撤销】整批在同一个宿主 Undo 块里（见
        // `client.rs` 的 `begin_request`），所以**一次**撤销就能回退整批。但撤销
        // 必须在块**关闭之后**发，而块由调用方持有；在这里盲发一次
        // `Undo_DoUndo` 有可能落在块内被宿主拒绝，或退掉用户上一步真正的编辑。
        // 因此回滚动作留给用户，错误文案把话说明白。
        let done = pairs.len();
        let pair = target
            .split_at(plan.position, authorized)
            .map_err(|error| {
                format!(
                "host split failed after {done} of {total} item(s) were already split: {error}; \
                 one undo step in the host reverts the batch"
            )
            })?;
        // 【曲线不需要任何处理】分割在工程时间上不移动任何东西 —— 两半的 run 一个字节
        // 都没变，界面上"分割点两侧都有线"是**默认结果**，不是一次继承。此前这里要
        // `split_seed` + `register_split`，是因为曲线存在源域、按 item 索引；那份表示
        // 已经随图集一起删除。
        //
        // 这里只需要推进一次 revision，让"编辑代次"表达"用户确实做了一次操作"
        // （撤销点、自动渲染的重算都由它驱动）。
        {
            let _transaction = document
                .transaction
                .lock_or_recover_named(DOCUMENT_TRANSACTION, crate::sync::LockRank::Transaction);
            let mut edits = document
                .edits
                .lock_or_recover_ranked(crate::sync::LockRank::Edits);
            edits.revision = edits
                .revision
                .checked_add(1)
                .ok_or("edit revision exhausted")?;
        }
        // 媒体派生谱系：右半段没有自己的 region，但它的源与父段**同一个文件**，
        // 而父段已被 ARA 授权。记下这条边，右半段就能立刻显示波形，而不是停在
        // "等待 REAPER 提供音频"的占位里（见 `DocumentSession::split_media_from`）。
        document
            .split_media_from
            .lock_or_recover()
            .insert(pair.1.item_id.clone(), pair.0.item_id.clone());
        pairs.push(pair);
    }
    // 分割同样是一次宿主写回：两半的几何必须立刻重新采集，右半段的媒体身份
    // （`split_media_from`）也只有在呈现代次推进后才会被投影出来。
    ExtensionOwner::note_host_write_completed(&document);
    owner.refresh_host_transport();
    document.notify_render_input_changed(RenderDirtyReason::UserEdit);
    Ok(SplitReceipt { pairs })
}

impl SplitReceipt {
    /// 左右两段均按真实GUID解析，并确认源窗口/长度回流后，才填原GUI的选中右段回执。
    pub(crate) fn matches(
        &self,
        document: &DocumentSession,
        namespace: &str,
        payload: &mut Value,
    ) -> bool {
        let mut created = Vec::new();
        for (left, right) in &self.pairs {
            for (is_right, g) in [(false, left), (true, right)] {
                let Some(native) = document.gui_clip_for_host_item(&g.item_id) else {
                    return false;
                };
                let id = format!("{namespace}{native}");
                let Some(clip) = payload["clips"]
                    .as_array()
                    .and_then(|clips| clips.iter().find(|clip| clip["id"] == id))
                else {
                    return false;
                };
                if [
                    ("start_sec", g.start_sec),
                    ("length_sec", g.duration_sec),
                    ("source_start_sec", g.source_start_sec),
                    ("playback_rate", g.playback_rate),
                ]
                .iter()
                .any(|(key, expected)| {
                    clip[*key]
                        .as_f64()
                        .is_none_or(|actual| !host_value_compatible(actual, *expected))
                }) {
                    return false;
                }
                if is_right {
                    created.push(id);
                }
            }
        }
        payload["created_clip_ids"] = json!(created);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// 边界、重复、外会话与旧源窗口均在写入前失败，规划不能修改私有模型。
    #[test]
    fn host_split_planning_rejects_invalid_batches_without_mutation() {
        let (_model, owner, _id) = crate::editor::session::tests::fixture();
        let editor = owner.editor_session().unwrap();
        editor.ensure_loaded(false).unwrap();
        let clip = editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .clips[0]
            .clone();
        let mid = clip.start_sec + clip.length_sec / 2.;
        assert!(editor
            .plan_host_split("split_clip", &json!({"clipId":clip.id,"splitSec":mid}))
            .is_ok());
        for position in [clip.start_sec, clip.start_sec + clip.length_sec] {
            assert!(editor
                .plan_host_split("split_clip", &json!({"clipId":clip.id,"splitSec":position}))
                .is_err());
        }
        assert!(editor
            .plan_host_split(
                "split_clips_at",
                &json!({"clipIds":[clip.id,clip.id],"splitSec":mid})
            )
            .is_err());
        assert_eq!(
            editor
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
                .clips
                .len(),
            1
        );
        editor.close();
    }
    /// 真正经过raw SplitMediaItem绑定取得新GUID；源起点按倍率推进，不改私有timeline冒充回流。
    #[test]
    fn host_split_native_returns_distinct_item_guids_and_keeps_source_window() {
        let (model, owner, _id) = crate::editor::session::tests::fixture();
        let document = model.session();
        let host = crate::host::reaper::MockHost::new();
        host.enable_split();
        host.clear_markers();
        host.set_value("D_POSITION", 0.);
        host.set_value("D_LENGTH", 4. / 44100.);
        host.set_value("D_PLAYRATE", 1.);
        host.set_value("D_STARTOFFS", 0.);
        unsafe {
            owner.bind_host_adapter(host.context());
        }
        owner.refresh_host_transport();
        let editor = owner.editor_session().unwrap();
        editor.ensure_loaded(false).unwrap();
        let clip = editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .clips[0]
            .clone();
        let plan = editor
            .plan_host_split(
                "split_clip",
                &json!({"clipId":clip.id,"splitSec":2./44100.}),
            )
            .unwrap();
        host.reset();
        let receipt = execute(&owner, plan, &|| document.is_alive()).unwrap();
        let (left, right) = &receipt.pairs[0];
        assert_ne!(left.item_id, right.item_id);
        assert!((left.duration_sec - 2. / 44100.).abs() < 1e-10);
        assert!((right.source_start_sec - 2. / 44100.).abs() < 1e-10);
        assert_eq!(
            host.calls()
                .iter()
                .filter(|name| *name == "split-item")
                .count(),
            1
        );
        assert_eq!(
            editor
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
                .clips
                .len(),
            1,
            "fixture未模拟ARA创建，不能假装已看见两段"
        );
        document.close();
    }
}
