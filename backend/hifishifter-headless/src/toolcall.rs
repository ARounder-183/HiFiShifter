//! Map an MCP tool name + argument object to the shared `EditorRequest`.

use hifishifter_mcp::*;
use serde_json::Value;

fn parse<T: serde::de::DeserializeOwned>(tool: &str, args: Value) -> Result<T, String> {
    let args = if args.is_null() {
        serde_json::json!({})
    } else {
        args
    };
    serde_json::from_value(args).map_err(|error| format!("invalid arguments for {tool}: {error}"))
}

/// Build an `EditorRequest` from a shared tool name and its MCP arguments.
pub fn editor_request_from_tool(tool: &str, args: Value) -> Result<EditorRequest, String> {
    Ok(match tool {
        "hfs_get_context" => EditorRequest::Context,
        "hfs_get_edit_capabilities" => EditorRequest::Capabilities(parse(tool, args)?),
        "hfs_set_workspace" => EditorRequest::Workspace(parse(tool, args)?),
        "hfs_query" => EditorRequest::Query(parse(tool, args)?),
        "hfs_edit" => EditorRequest::Edit(parse(tool, args)?),
        "hfs_history" => EditorRequest::History(parse(tool, args)?),
        "hfs_transport" => EditorRequest::Transport(parse(tool, args)?),
        "hfs_save_project" => EditorRequest::Save(parse(tool, args)?),
        "hfs_settings" => EditorRequest::Settings(parse(tool, args)?),
        "hfs_editor_view" => EditorRequest::View(parse(tool, args)?),
        "hfs_wait_ready" => EditorRequest::Wait(parse(tool, args)?),
        "hfs_render_preview" => EditorRequest::RenderPreview(parse(tool, args)?),
        "hfs_notebook" => EditorRequest::Notebook(parse(tool, args)?),
        "hfs_voicebank_open" => EditorRequest::VoicebankOpen(parse(tool, args)?),
        "hfs_voicebank_query" => EditorRequest::VoicebankQuery(parse(tool, args)?),
        "hfs_plan_arrangement" => EditorRequest::PlanArrangement(parse(tool, args)?),
        "hfs_plan_syllables" => EditorRequest::PlanSyllables(parse(tool, args)?),
        "hfs_plan_reference_pitch" => EditorRequest::PlanReferencePitch(parse(tool, args)?),
        "hfs_compare_preview" => EditorRequest::ComparePreview(parse(tool, args)?),
        "hfs_export_audio" => EditorRequest::ExportAudio(parse(tool, args)?),
        "hfs_voicebank_review" => EditorRequest::VoicebankReview(parse(tool, args)?),
        "hfs_get_guide" => EditorRequest::Guide(parse(tool, args)?),
        "hfs_export_midi" => EditorRequest::ExportMidi(parse(tool, args)?),
        "hfs_export_pitch_midi" => EditorRequest::ExportPitchMidi(parse(tool, args)?),
        "hfs_preview_pitch_midi_export" => {
            EditorRequest::PreviewPitchMidiExport(parse(tool, args)?)
        }
        "hfs_project" => EditorRequest::Project(parse(tool, args)?),
        "hfs_list_targets" => EditorRequest::ListTargets(parse(tool, args)?),
        "hfs_use_target" => EditorRequest::UseTarget(parse(tool, args)?),
        "hfs_validate" => EditorRequest::Validate(parse(tool, args)?),
        other => return Err(format!("unknown tool '{other}'")),
    })
}

/// All shared tool names, sorted.
pub fn tool_names() -> Vec<String> {
    let schemas = hifishifter_mcp::server::export_contract_schemas();
    schemas
        .get("tools")
        .and_then(Value::as_object)
        .map(|tools| tools.keys().cloned().collect())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_tool_maps_to_editor_request() {
        let request =
            editor_request_from_tool("hfs_validate", serde_json::json!({ "check_media": true }))
                .unwrap();
        match request {
            EditorRequest::Validate(validate) => assert_eq!(validate.check_media, Some(true)),
            other => panic!("unexpected request: {other:?}"),
        }
    }

    #[test]
    fn pitch_midi_export_tools_map_to_editor_requests_with_defaults() {
        let export = editor_request_from_tool(
            "hfs_export_pitch_midi",
            serde_json::json!({
                "tracks": [{
                    "track_id": "track-1",
                    "root_track_id": "track-1",
                    "start_sec": 0.0,
                    "end_sec": 1.0
                }],
                "output_path": "D:/out/pitch.mid"
            }),
        )
        .unwrap();
        match export {
            EditorRequest::ExportPitchMidi(request) => {
                assert_eq!(request.tracks.len(), 1);
                assert_eq!(
                    request.segmentation_mode,
                    hifishifter_mcp::PitchMidiSegmentationMode::Auto
                );
                assert!(!request.export_slides_as_pitch_bend);
                assert!(!request.move_export_region_to_start);
            }
            other => panic!("unexpected request: {other:?}"),
        }
        let preview = editor_request_from_tool(
            "hfs_preview_pitch_midi_export",
            serde_json::json!({"tracks": []}),
        )
        .unwrap();
        assert!(matches!(
            preview,
            EditorRequest::PreviewPitchMidiExport(request) if request.tracks.is_empty()
        ));
    }

    #[test]
    fn unknown_tool_is_an_error() {
        let error = editor_request_from_tool("hfs_nope", serde_json::json!({})).unwrap_err();
        assert!(error.contains("unknown tool"));
    }

    #[test]
    fn every_shared_tool_name_is_mapped() {
        let names = tool_names();
        assert_eq!(names.len(), 29);
        for name in names {
            if let Err(error) = editor_request_from_tool(&name, serde_json::json!({})) {
                assert!(!error.contains("unknown tool"), "{name}: {error}");
            }
        }
    }
}
