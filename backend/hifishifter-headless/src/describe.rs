//! `hfs describe`: machine-readable capability manifest.

use serde_json::{json, Value};

pub const OPERATIONS: [&str; 47] = [
    "create_track", "patch_track", "move_track", "duplicate_track", "remove_track", "import_clip",
    "import_candidate_takes", "patch_clip", "move_clip", "split_clip", "remove_clip", "set_active_take",
    "rename_take", "duplicate_take", "remove_take", "pack_takes", "explode_takes", "duplicate_clips",
    "group_clips", "write_curve", "restore_curve", "set_static", "transform_curve", "set_tempo",
    "set_project_length", "set_param_blocks", "create_midi_clip", "edit_midi_take", "set_midi_pitch_source",
    "quantize_midi_take", "transpose_midi_take", "legato_midi_take", "import_midi_take", "replace_midi_take",
    "set_midi_preview", "attach_midi_pitch_source", "bake_midi_pitch_source", "glue_clips",
    "close_track_gaps", "replace_clip_source", "set_clip_take_reversed", "set_clip_take_channel_mode",
    "remove_clip_silence", "scan_fake_stereo", "split_midi_clip_tracks", "apply_syllable_plan",
    "apply_arrangement_plan",
];

pub const QUERY_KINDS: [&str; 18] = [
    "timeline", "beat_position", "tracks", "clips", "curve", "static", "param_blocks", "settings",
    "playback", "history", "render", "notebook", "ledger", "phrases", "midi_take", "midi_notes",
    "midi_expression", "midi_file",
];

pub const CURVE_TRANSFORMS: [&str; 12] = [
    "shift", "flatten_to_note", "shift_to_note", "contour", "vibrato", "tilt", "smooth", "scale",
    "invert", "quantize", "set", "copy",
];

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// Build the `hfs describe` payload.
pub fn describe_value(with_schemas: bool) -> Value {
    let schemas = hifishifter_mcp::server::export_contract_schemas();
    let canonical = serde_json::to_string(&schemas).unwrap_or_default();
    let schema_hash = sha256_hex(canonical.as_bytes());
    let tool_names: Vec<String> = schemas
        .get("tools")
        .and_then(Value::as_object)
        .map(|tools| tools.keys().cloned().collect())
        .unwrap_or_default();
    let mut tools: Vec<Value> = tool_names
        .iter()
        .map(|name| {
            let mut entry = json!({ "name": name });
            if with_schemas {
                entry["input_schema"] = schemas["tools"][name].clone();
            }
            entry
        })
        .collect();
    tools.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
    let error_codes = schemas
        .get("error_codes")
        .and_then(|schema| schema.get("enum"))
        .cloned()
        .unwrap_or_else(|| json!([]));
    json!({
        "schema": "hfs-headless/1",
        "protocol_version": 1,
        "version": env!("CARGO_PKG_VERSION"),
        "surface": "headless",
        "project_file_version": hifishifter_kernel::project::CURRENT_PROJECT_FILE_VERSION,
        "tool_schema_sha256": schema_hash,
        "error_codes": error_codes,
        "tools": tools,
        "operations": OPERATIONS.as_slice(),
        "query_kinds": QUERY_KINDS,
        "curve_transforms": CURVE_TRANSFORMS,
        "limits": {
            "frame_period_ms": 5.0,
            "playback_rate": [0.1, 10.0],
            "max_export_pcm_bytes": hifishifter_mcp::MAX_EXPORT_PCM_BYTES,
            "max_preview_duration_sec": 30.0,
        },
        "models": { "status": "resolved_on_demand" },
        "commands": ["describe","validate","probe","query","edit","render","preview","project new","batch","verify","tool","guide","mcp","version"],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn describe_lists_contract_counts() {
        let value = describe_value(false);
        assert_eq!(value["schema"], "hfs-headless/1");
        assert_eq!(value["surface"], "headless");
        assert_eq!(value["protocol_version"], 1);
        assert_eq!(value["operations"].as_array().unwrap().len(), 47);
        assert_eq!(value["query_kinds"].as_array().unwrap().len(), 18);
        assert_eq!(value["curve_transforms"].as_array().unwrap().len(), 12);
        let tools = value["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 26);
        assert!(tools.iter().any(|tool| tool["name"] == "hfs_validate"));
        assert!(tools.iter().all(|tool| tool.get("input_schema").is_none()));
        let hash = value["tool_schema_sha256"].as_str().unwrap();
        assert_eq!(hash.len(), 64);
        assert!(hash.chars().all(|c| c.is_ascii_hexdigit()));
        let codes = value["error_codes"].as_array().unwrap();
        assert!(codes.iter().any(|c| c == "BATCH_VARIABLE_UNRESOLVED"));
        assert!(codes.iter().any(|c| c == "OUTPUT_EXISTS"));
    }

    #[test]
    fn describe_with_schemas_includes_input_schema() {
        let value = describe_value(true);
        let tools = value["tools"].as_array().unwrap();
        let edit = tools.iter().find(|tool| tool["name"] == "hfs_edit").unwrap();
        assert!(edit.get("input_schema").is_some());
    }

    #[test]
    fn describe_names_are_unique() {
        use std::collections::HashSet;
        assert_eq!(OPERATIONS.iter().copied().collect::<HashSet<_>>().len(), OPERATIONS.len());
        assert_eq!(QUERY_KINDS.iter().copied().collect::<HashSet<_>>().len(), QUERY_KINDS.len());
        assert_eq!(CURVE_TRANSFORMS.iter().copied().collect::<HashSet<_>>().len(), CURVE_TRANSFORMS.len());
    }
}
