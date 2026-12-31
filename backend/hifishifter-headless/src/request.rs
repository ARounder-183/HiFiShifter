//! Small helpers for inspecting or patching shared `EditorRequest` payloads at
//! the CLI layer (overwrite authorization and explicit output paths).

use hifishifter_mcp::{EditorRequest, ProjectAction};
use std::path::PathBuf;

/// The request's own `overwrite` flag, when its type has one.
pub fn request_overwrite(request: &EditorRequest) -> Option<bool> {
    match request {
        EditorRequest::ExportAudio(r) => r.overwrite,
        EditorRequest::RenderPreview(r) => r.overwrite,
        EditorRequest::ExportMidi(r) => r.overwrite,
        EditorRequest::ExportPitchMidi(r) => r.overwrite,
        EditorRequest::Project(p) => match &p.action {
            ProjectAction::SaveAs { overwrite, .. } => *overwrite,
            _ => None,
        },
        _ => None,
    }
}

/// Force the request's own `overwrite` flag on. Does nothing for request
/// types that do not carry one.
pub fn set_request_overwrite(request: &mut EditorRequest, value: bool) {
    match request {
        EditorRequest::ExportAudio(r) => r.overwrite = Some(value),
        EditorRequest::RenderPreview(r) => r.overwrite = Some(value),
        EditorRequest::ExportMidi(r) => r.overwrite = Some(value),
        EditorRequest::ExportPitchMidi(r) => r.overwrite = Some(value),
        EditorRequest::Project(p) => {
            if let ProjectAction::SaveAs { overwrite, .. } = &mut p.action {
                *overwrite = Some(value);
            }
        }
        _ => {}
    }
}

/// Apply the CLI single-gate overwrite rule: `--overwrite` OR the request's
/// own `overwrite: true`. Returns whether overwrite is effectively allowed and
/// normalizes the request flag so the shared path-safety checks accept it.
pub fn apply_cli_overwrite(request: &mut EditorRequest, cli_overwrite: bool) -> bool {
    let effective = cli_overwrite || request_overwrite(request).unwrap_or(false);
    if effective {
        set_request_overwrite(request, true);
    }
    effective
}

/// Output paths named by an EditorRequest. The CLI treats these as explicit
/// user actions and grants their parent directories to the session.
pub fn request_output_paths(request: &EditorRequest) -> Vec<PathBuf> {
    fn push(out: &mut Vec<PathBuf>, raw: &str) {
        if !raw.trim().is_empty() {
            out.push(PathBuf::from(raw));
        }
    }
    let mut out = Vec::new();
    match request {
        EditorRequest::ExportAudio(r) => {
            push(&mut out, &r.output_path);
            if let Some(value) = &r.split_tracks_dir {
                push(&mut out, value);
            }
            if let Some(value) = &r.collect_media_dir {
                push(&mut out, value);
            }
            if let Some(value) = &r.project_copy_path {
                push(&mut out, value);
            }
        }
        EditorRequest::RenderPreview(r) => {
            if let Some(value) = &r.output_wav_path {
                push(&mut out, value);
            }
        }
        EditorRequest::ExportMidi(r) => push(&mut out, &r.output_path),
        EditorRequest::ExportPitchMidi(r) => push(&mut out, &r.output_path),
        EditorRequest::Save(r) => push(&mut out, &r.path),
        EditorRequest::Project(p) => {
            if let ProjectAction::SaveAs { path, .. } = &p.action {
                push(&mut out, path);
            }
        }
        _ => {}
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use hifishifter_mcp::ExportAudioRequest;

    fn export(overwrite: Option<bool>) -> EditorRequest {
        EditorRequest::ExportAudio(ExportAudioRequest {
            output_path: "D:/out/a.wav".into(),
            start_sec: 0.0,
            end_sec: 1.0,
            track_ids: vec!["t".into()],
            split_tracks_dir: None,
            sample_rate: None,
            apply_pitch_edit: None,
            overwrite,
            collect_media_dir: None,
            expected_revision: None,
            library_id: None,
            phrase_ids: None,
            project_copy_path: None,
            format: None,
            quality: None,
            track_selection: None,
            peak_guard_dbfs: None,
        })
    }

    #[test]
    fn cli_overwrite_is_a_single_gate() {
        let mut request = export(None);
        assert!(!apply_cli_overwrite(&mut request, false));
        assert_eq!(request_overwrite(&request), None);

        let mut request = export(None);
        assert!(apply_cli_overwrite(&mut request, true));
        assert_eq!(request_overwrite(&request), Some(true));

        let mut request = export(Some(true));
        assert!(apply_cli_overwrite(&mut request, false));
        assert_eq!(request_overwrite(&request), Some(true));
    }

    #[test]
    fn request_output_paths_lists_every_output_field() {
        let request = EditorRequest::ExportAudio(ExportAudioRequest {
            output_path: "D:/out/a.wav".into(),
            start_sec: 0.0,
            end_sec: 1.0,
            track_ids: vec!["t".into()],
            split_tracks_dir: Some("D:/out/split".into()),
            sample_rate: None,
            apply_pitch_edit: None,
            overwrite: None,
            collect_media_dir: Some("D:/out/media".into()),
            expected_revision: None,
            library_id: None,
            phrase_ids: None,
            project_copy_path: Some("D:/out/copy.hshp".into()),
            format: None,
            quality: None,
            track_selection: None,
            peak_guard_dbfs: None,
        });
        let paths = request_output_paths(&request);
        assert_eq!(paths.len(), 4);
    }
}
