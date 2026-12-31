//! A Tauri-free document runtime: the edit-relevant slice of the App's
//! `AppState` plus the shared `McpControl` state.
//!
//! The headless `HeadlessSession` wraps this type (and overrides the
//! project-lifecycle callbacks), while the App adapts its `AppState` through
//! `TauriRuntimeHost`. The default `EditorHost` implementation here is the
//! "document only" host used by tests and as the base of the headless host.

use crate::control::McpControl;
use crate::draft::Failure;
use crate::host::{EditorHost, HistoryJumpOutcome};
use hifishifter_kernel::config::UiSettings;
use hifishifter_kernel::models::ProjectMetaPayload;
use hifishifter_kernel::project::ProjectFile;
use hifishifter_kernel::state::{
    history_depths_of, now_unix_ms, param_selection_restore_for, HistoryJumpIntent, HistoryOp,
    HistorySource, ProjectState, TimelineHistory, TimelineState,
};
use hifishifter_mcp::{ProjectAction, TransportRequest, ViewRequest};
use serde_json::{json, Value};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// The document half of an editor host: timeline + history + project record +
/// settings. No audio device, no window, no Tauri handle.
pub struct DocumentRuntime {
    pub timeline: Mutex<TimelineState>,
    pub timeline_history: Mutex<TimelineHistory>,
    pub project: Mutex<ProjectState>,
    pub ui_settings: Arc<UiSettings>,
    pub timeline_version: AtomicU64,
    pub param_curve_revision: AtomicU64,
    pub suppress_checkpoints: AtomicBool,
    pub control: McpControl,
    pub session_id: String,
    /// Revision notifications emitted by the executor (kept for tests).
    pub notifications: Mutex<Vec<String>>,
    /// Optional content-derived revision override (the headless `hifs1:...`
    /// revision). Used by history CAS so the document-only host computes the
    /// same revision as its outer `HeadlessSession`.
    pub revision_override: Option<RevisionOverride>,
}

/// Content-derived revision callback used by history CAS.
pub type RevisionOverride = Arc<dyn Fn(&TimelineState) -> String + Send + Sync>;

impl Default for DocumentRuntime {
    fn default() -> Self {
        Self {
            timeline: Mutex::new(TimelineState::default()),
            timeline_history: Mutex::new(TimelineHistory::default()),
            project: Mutex::new(ProjectState::default()),
            ui_settings: Arc::new(UiSettings::default()),
            timeline_version: AtomicU64::new(0),
            param_curve_revision: AtomicU64::new(0),
            suppress_checkpoints: AtomicBool::new(false),
            control: McpControl::default(),
            session_id: crate::control::DEFAULT_SESSION_ID.to_owned(),
            notifications: Mutex::new(Vec::new()),
            revision_override: None,
        }
    }
}

impl DocumentRuntime {
    pub fn with_session_id(session_id: impl Into<String>) -> Self {
        Self {
            session_id: session_id.into(),
            ..Self::default()
        }
    }

    pub fn bump_timeline_version(&self) -> u64 {
        self.param_curve_revision.fetch_add(1, Ordering::AcqRel);
        self.timeline_version
            .fetch_add(1, Ordering::AcqRel)
            .saturating_add(1)
    }

    pub fn project_meta_payload(&self) -> ProjectMetaPayload {
        let p = self
            .project
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        ProjectMetaPayload {
            name: p.name,
            path: p.path.as_deref().map(crate::path_safety::display_path_str),
            dirty: p.dirty,
            recent: p
                .recent
                .iter()
                .map(|path| crate::path_safety::display_path_str(path))
                .collect(),
            notes_markdown: p.notes_markdown,
            base_scale: p.base_scale,
            use_custom_scale: p.use_custom_scale,
            custom_scale: p.custom_scale,
            beats_per_bar: p.beats_per_bar,
            time_signature_denominator: p.time_signature_denominator,
            grid_size: p.grid_size,
            stretch_algorithm_override: p.stretch_algorithm_override,
            hifigan_mel_stretch_override: p.hifigan_mel_stretch_override,
            save_undo_history: p.save_undo_history,
        }
    }

    pub fn history_state_json(&self) -> Value {
        let h = self
            .timeline_history
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (undo_depth, redo_depth) = history_depths_of(&h);
        let can_undo_agent = h.position > 0
            && h.records.get(h.position - 1).is_some_and(|record| {
                record.source == hifishifter_kernel::state::HistorySource::Agent
            });
        let can_redo_agent = h
            .records
            .get(h.position + 1)
            .is_some_and(|record| record.source == hifishifter_kernel::state::HistorySource::Agent);
        let started_at_ms = if h.started_at_ms == 0 {
            now_unix_ms()
        } else {
            h.started_at_ms
        };
        let records: Vec<Value> = if h.records.is_empty() {
            vec![
                json!({ "label": null, "atMs": started_at_ms, "source": "human", "detailLabel": null }),
            ]
        } else {
            h.records
                .iter()
                .map(|record| {
                    json!({
                        "label": record.label,
                        "atMs": record.at_ms,
                        "source": record.source.as_str(),
                        "detailLabel": record.detail_label,
                    })
                })
                .collect()
        };
        json!({
            "ok": true,
            "position": h.position,
            "undoDepth": undo_depth,
            "redoDepth": redo_depth,
            "canUndoAgent": can_undo_agent,
            "canRedoAgent": can_redo_agent,
            "scope": "session",
            "session_id": self.session_id,
            "records": records,
        })
    }

    pub fn checkpoint_timeline_with_source(
        &self,
        snapshot: &TimelineState,
        op: HistoryOp,
        source: HistorySource,
        detail_label: Option<String>,
    ) {
        if self.suppress_checkpoints.load(Ordering::Acquire) {
            self.mark_project_dirty();
            return;
        }
        {
            let mut h = self
                .timeline_history
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let notes = self
                .project
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .notes_markdown
                .clone();
            hifishifter_kernel::editor::history::checkpoint_with_source(
                &mut h,
                snapshot,
                op.key().to_string(),
                source,
                detail_label,
                || Some(notes.clone()),
            );
        }
        self.bump_timeline_version();
        self.mark_project_dirty();
    }

    pub fn set_history_position_guarded(
        &self,
        target: usize,
        intent: HistoryJumpIntent,
        expected: Option<(&str, &str)>,
    ) -> HistoryJumpOutcome {
        let instance = expected
            .map(|(_, instance)| instance)
            .unwrap_or(self.control.instance_id.as_str());
        let mut tl = self.timeline.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((revision, instance)) = expected {
            let current = self
                .revision_override
                .as_ref()
                .map(|revision| revision(&tl))
                .unwrap_or_else(|| crate::editor::revision_for_history(self, &tl, instance));
            if current != revision {
                return HistoryJumpOutcome::RevisionConflict {
                    expected: revision.to_string(),
                    current,
                };
            }
        }
        let mut h = self
            .timeline_history
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if h.records.is_empty() {
            return HistoryJumpOutcome::Empty;
        }
        if target >= h.records.len() || target == h.position {
            return HistoryJumpOutcome::InvalidPosition;
        }
        let current_position = h.position;
        if let Some(current) = h.records.get_mut(current_position) {
            current.state = Some(tl.clone());
            if current.notes_markdown.is_none() {
                current.notes_markdown = Some(
                    self.project
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .notes_markdown
                        .clone(),
                );
            }
        }
        let Some(mut next_state) = h.records.get(target).and_then(|r| r.state.clone()) else {
            return HistoryJumpOutcome::SnapshotMissing;
        };
        carry_analysis_forward(&tl, &mut next_state, tl.frame_period_ms());
        // Keep per-root block-edit revisions monotonic across the jump.
        let roots: std::collections::BTreeSet<String> = tl
            .params_by_root_track
            .keys()
            .chain(next_state.params_by_root_track.keys())
            .cloned()
            .collect();
        for root in roots.iter() {
            if !next_state.tracks.iter().any(|track| track.id == *root) {
                continue;
            }
            let target_rev = next_state
                .params_by_root_track
                .get(root)
                .map(|params| params.param_block_edits.revision)
                .unwrap_or(0);
            let live_rev = tl
                .params_by_root_track
                .get(root)
                .map(|params| params.param_block_edits.revision)
                .unwrap_or(0);
            let entry = next_state
                .params_by_root_track
                .entry(root.clone())
                .or_default();
            entry.param_block_edits.revision = entry
                .param_block_edits
                .revision
                .max(target_rev)
                .max(live_rev)
                .saturating_add(1);
        }
        for params in next_state.params_by_root_track.values_mut() {
            params.param_block_view = None;
        }
        let layout_only =
            hifishifter_kernel::param_blocks::timeline_equal_except_blocks(&tl, &next_state);
        *tl = next_state;
        h.position = target;
        let target_notes = h.records.get(target).and_then(|r| r.notes_markdown.clone());
        if let Some(notes) = target_notes {
            self.project
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .notes_markdown = notes;
        }
        let _ = param_selection_restore_for(&h, target, intent);
        drop(h);
        if !layout_only {
            self.bump_timeline_version();
        }
        {
            let mut p = self.project.lock().unwrap_or_else(|e| e.into_inner());
            self.sync_project_record_from_tempo_map(&mut tl, &mut p);
        }
        let revision = self
            .revision_override
            .as_ref()
            .map(|revision| revision(&tl))
            .unwrap_or_else(|| crate::editor::revision_for_history(self, &tl, instance));
        HistoryJumpOutcome::Applied { revision }
    }

    pub fn sync_project_record_from_tempo_map(&self, tl: &mut TimelineState, p: &mut ProjectState) {
        let Some(first) = tl
            .tempo_map
            .as_ref()
            .and_then(|points| points.first())
            .cloned()
        else {
            return;
        };
        let mut changed = false;
        let bpm = first.bpm.clamp(10.0, 960.0);
        if (tl.bpm - bpm).abs() > 1e-9 {
            tl.bpm = bpm;
            changed = true;
        }
        let beats = first.numerator.unwrap_or(4).clamp(1, 32);
        if p.beats_per_bar != beats {
            p.beats_per_bar = beats;
            changed = true;
        }
        let denominator = match first.denominator {
            Some(d) if matches!(d, 1 | 2 | 4 | 8 | 16 | 32) => d,
            _ => p.time_signature_denominator,
        };
        if p.time_signature_denominator != denominator {
            p.time_signature_denominator = denominator;
            changed = true;
        }
        if let Some(scale) = first.scale.as_ref() {
            if let Some(key) = scale.key.as_deref() {
                if p.base_scale != key || p.use_custom_scale {
                    p.base_scale = key.to_string();
                    p.use_custom_scale = false;
                    p.custom_scale = None;
                    changed = true;
                }
                if let Some(notes) = hifishifter_kernel::state::scale_notes_for_key(key) {
                    tl.project_scale_notes = notes;
                }
            } else if let Some(notes) = scale.notes.as_ref() {
                let mut normalized: Vec<u8> = notes.iter().map(|n| n % 12).collect();
                normalized.sort_unstable();
                normalized.dedup();
                if !normalized.is_empty() {
                    let name = scale
                        .name
                        .clone()
                        .filter(|n| !n.trim().is_empty())
                        .unwrap_or_else(|| "Custom Scale".to_string());
                    let same = p.use_custom_scale
                        && p.custom_scale.as_ref().map(|c| (&c.name, &c.notes))
                            == Some((&name, &normalized));
                    if !same {
                        p.custom_scale = Some(hifishifter_kernel::project::CustomScale {
                            id: p
                                .custom_scale
                                .as_ref()
                                .map(|c| c.id.clone())
                                .unwrap_or_else(|| hifishifter_kernel::state::new_id("cs")),
                            name,
                            notes: normalized.clone(),
                        });
                        p.use_custom_scale = true;
                        changed = true;
                    }
                    tl.project_scale_notes = normalized;
                }
            }
        }
        if changed {
            p.dirty = true;
        }
    }
}

fn carry_analysis_forward(
    live: &TimelineState,
    restored: &mut TimelineState,
    frame_period_ms: f64,
) {
    for clip in &mut restored.clips {
        let Some(live_clip) = live.clips.iter().find(|item| item.id == clip.id) else {
            continue;
        };
        let digest = hifishifter_kernel::param_blocks::source_digest(clip, frame_period_ms);
        for take in &mut clip.takes {
            let Some(live_take) = live_clip.takes.iter().find(|item| item.id == take.id) else {
                continue;
            };
            let Some(analysis) = live_take.syllable_analysis.clone() else {
                continue;
            };
            if analysis.source_digest != digest {
                continue;
            }
            take.syllable_analysis = Some(analysis);
            if take.game_block_baseline.is_none() {
                take.game_block_baseline = live_take.game_block_baseline.clone();
            }
        }
    }
}

impl EditorHost for DocumentRuntime {
    fn timeline(&self) -> &Mutex<TimelineState> {
        &self.timeline
    }
    fn timeline_history(&self) -> &Mutex<TimelineHistory> {
        &self.timeline_history
    }
    fn project(&self) -> &Mutex<ProjectState> {
        &self.project
    }
    fn ui_settings(&self) -> Arc<UiSettings> {
        self.ui_settings.clone()
    }
    fn project_meta_payload(&self) -> ProjectMetaPayload {
        DocumentRuntime::project_meta_payload(self)
    }
    fn timeline_version(&self) -> u64 {
        self.timeline_version.load(Ordering::Acquire)
    }
    fn param_curve_revision(&self) -> u64 {
        self.param_curve_revision.load(Ordering::Acquire)
    }
    fn bump_timeline_version(&self) -> u64 {
        DocumentRuntime::bump_timeline_version(self)
    }
    fn mark_project_dirty(&self) {
        self.project.lock().unwrap_or_else(|e| e.into_inner()).dirty = true;
    }
    fn history_state_json(&self) -> Value {
        DocumentRuntime::history_state_json(self)
    }
    fn set_history_position_guarded(
        &self,
        target: usize,
        intent: HistoryJumpIntent,
        expected: Option<(&str, &str)>,
    ) -> HistoryJumpOutcome {
        DocumentRuntime::set_history_position_guarded(self, target, intent, expected)
    }
    fn checkpoint_timeline_with_source(
        &self,
        snapshot: &TimelineState,
        op: HistoryOp,
        source: HistorySource,
        detail_label: Option<String>,
    ) {
        DocumentRuntime::checkpoint_timeline_with_source(self, snapshot, op, source, detail_label)
    }
    fn suppress_checkpoints(&self) -> bool {
        self.suppress_checkpoints.load(Ordering::Acquire)
    }
    fn sync_project_record_from_tempo_map(&self, tl: &mut TimelineState, p: &mut ProjectState) {
        DocumentRuntime::sync_project_record_from_tempo_map(self, tl, p)
    }
    fn control(&self) -> &McpControl {
        &self.control
    }
    fn session_id(&self) -> &str {
        &self.session_id
    }
    fn notify_project_changed(&self, revision: &str) {
        self.notifications
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(revision.to_string());
    }
    fn notify_notebook_changed(&self, revision: &str) {
        self.notifications
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(format!("notebook:{revision}"));
    }
    fn schedule_pitch_analysis(&self, _root_track_id: &str) {}
    fn request_clip_pitch_analysis(&self) {}
    fn request_view(&self, _request: ViewRequest) -> Value {
        capability_unavailable("hfs_editor_view")
    }
    fn transport(&self, _request: &TransportRequest) -> Value {
        capability_unavailable("hfs_transport")
    }
    fn playback_state(&self) -> Result<Value, Failure> {
        Ok(json!({
            "ok": true,
            "is_playing": false,
            "position_sec": 0.0,
            "duration_sec": 0.0,
            "surface": "headless"
        }))
    }
    fn project_action(&self, _action: &ProjectAction) -> Result<Value, Failure> {
        Err(Failure::new(
            hifishifter_mcp::McpErrorCode::McpHostCapabilityUnavailable.as_str(),
            "project lifecycle actions are unavailable on this host",
        ))
    }
    fn onnx_status(&self) -> Value {
        json!({ "available": false, "surface": "headless" })
    }
    fn vslib_status(&self) -> Value {
        json!({ "compiled": false, "available": false })
    }
    fn build_project_file_snapshot(&self, path: &Path, name: &str) -> ProjectFile {
        // Do NOT rewrite `tl.project_sec` here: headless revisions are content-derived,
        // so a save that silently changed the timeline would make the revision returned
        // by `hifs edit --save-as` disagree with the reopened file.
        let tl = self
            .timeline
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let p = self
            .project
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let base_scale = hifishifter_kernel::state::normalize_scale_key(&p.base_scale);
        let custom_scale = p.custom_scale.clone().map(|s| s.normalized());
        let beats_per_bar = p.beats_per_bar.clamp(1, 32);
        let time_signature_denominator =
            if matches!(p.time_signature_denominator, 1 | 2 | 4 | 8 | 16 | 32) {
                p.time_signature_denominator
            } else {
                4
            };
        let grid_size =
            hifishifter_kernel::config::TimelineSnapSettings::normalize_grid_size(&p.grid_size);
        let tl_saved = hifishifter_kernel::project::prepare_timeline_for_project_save(tl, path);
        let mut pf = ProjectFile::new(
            name.to_string(),
            tl_saved,
            base_scale,
            beats_per_bar,
            time_signature_denominator,
            grid_size,
        );
        pf.use_custom_scale = p.use_custom_scale && custom_scale.is_some();
        pf.custom_scale = custom_scale;
        pf.notes_markdown = p.notes_markdown;
        pf.notebook_assets = p.notebook_assets;
        pf.save_undo_history = p.save_undo_history;
        let ui = self.ui_settings.clone();
        pf.synth_config.stretch_algorithm_override = Some(
            p.stretch_algorithm_override
                .unwrap_or(ui.default_stretch_algorithm),
        );
        pf.synth_config.hifigan_mel_stretch_override = Some(
            p.hifigan_mel_stretch_override
                .unwrap_or(ui.default_hifigan_mel_stretch),
        );
        pf
    }
}

fn capability_unavailable(tool: &str) -> Value {
    json!({
        "ok": false,
        "code": hifishifter_mcp::McpErrorCode::McpHostCapabilityUnavailable.as_str(),
        "message": format!("{tool} is not available on the headless surface"),
        "details": { "surface": "headless", "capability": tool }
    })
}
