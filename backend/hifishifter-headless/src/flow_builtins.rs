//! Built-in flows compiled into the `hifs` binary.
//!
//! Each entry is a normal `.hifs` text flow. There is no separate built-in
//! format: built-ins use the same parser, parameter validation and compiler as
//! user flow files.

use crate::cli_i18n;
use crate::flow::{
    parse_flow_text, summary_for, FlowDefinition, FlowError, FlowSummary, LoadedFlow,
};
use serde_json::json;
use std::sync::OnceLock;

pub struct EmbeddedFlow {
    pub id: &'static str,
    pub file: &'static str,
    pub source: &'static str,
    pub title_key: &'static str,
    pub summary_key: &'static str,
    pub requires: &'static [&'static str],
}

pub const FLOW_BUILTINS: &[EmbeddedFlow] = &[
    EmbeddedFlow {
        id: "flatten-to-note",
        file: "flatten-to-note.hifs",
        source: include_str!("../flow-definitions/flatten-to-note.hifs"),
        title_key: "cli.flow.flatten_to_note.title",
        summary_key: "cli.flow.flatten_to_note.summary",
        requires: &["pitch_analysis"],
    },
    EmbeddedFlow {
        id: "vibrato",
        file: "vibrato.hifs",
        source: include_str!("../flow-definitions/vibrato.hifs"),
        title_key: "cli.flow.vibrato.title",
        summary_key: "cli.flow.vibrato.summary",
        requires: &["pitch_analysis"],
    },
    EmbeddedFlow {
        id: "flatten-to-note-vibrato",
        file: "flatten-to-note-vibrato.hifs",
        source: include_str!("../flow-definitions/flatten-to-note-vibrato.hifs"),
        title_key: "cli.flow.flatten_to_note_vibrato.title",
        summary_key: "cli.flow.flatten_to_note_vibrato.summary",
        requires: &["pitch_analysis"],
    },
    EmbeddedFlow {
        id: "pitch-shift",
        file: "pitch-shift.hifs",
        source: include_str!("../flow-definitions/pitch-shift.hifs"),
        title_key: "cli.flow.pitch_shift.title",
        summary_key: "cli.flow.pitch_shift.summary",
        requires: &["pitch_analysis"],
    },
    EmbeddedFlow {
        id: "parallel-harmony",
        file: "parallel-harmony.hifs",
        source: include_str!("../flow-definitions/parallel-harmony.hifs"),
        title_key: "cli.flow.parallel_harmony.title",
        summary_key: "cli.flow.parallel_harmony.summary",
        requires: &["pitch_analysis"],
    },
];

fn locale_key(id: &str, suffix: &str) -> String {
    format!("cli.flow.{}.{}", id.replace('-', "_"), suffix)
}

fn definition_for(embedded: &EmbeddedFlow) -> Result<FlowDefinition, FlowError> {
    let mut definition = parse_flow_text(embedded.source, embedded.file)?;
    definition.id = Some(embedded.id.to_string());
    definition.name = Some(embedded.id.to_string());
    for param in &mut definition.params {
        param.description_key = Some(locale_key(embedded.id, &format!("param.{}", param.name)));
    }
    Ok(definition)
}

pub fn ids() -> Vec<String> {
    FLOW_BUILTINS
        .iter()
        .map(|embedded| embedded.id.to_string())
        .collect()
}

pub fn is_builtin(id: &str) -> bool {
    FLOW_BUILTINS.iter().any(|embedded| embedded.id == id)
}

fn embedded(id: &str) -> Option<&'static EmbeddedFlow> {
    FLOW_BUILTINS.iter().find(|embedded| embedded.id == id)
}

fn summary_for_embedded(embedded: &EmbeddedFlow, definition: &FlowDefinition) -> FlowSummary {
    let locale = cli_i18n::active_locale();
    let requires: Vec<String> = embedded
        .requires
        .iter()
        .map(|value| (*value).to_string())
        .collect();
    summary_for(
        definition,
        embedded.id,
        &cli_i18n::t(locale, embedded.title_key),
        &cli_i18n::t(locale, embedded.summary_key),
        &requires,
    )
}

pub fn load(id: &str) -> Result<LoadedFlow, FlowError> {
    let Some(embedded) = embedded(id) else {
        let available = ids();
        return Err(FlowError::invalid(
            "flow_unknown",
            format!("unknown flow '{id}'; available: {}", available.join(", ")),
            json!({ "flow": id, "available": available }),
        ));
    };
    let definition = definition_for(embedded)?;
    let summary = summary_for_embedded(embedded, &definition);
    Ok(LoadedFlow {
        definition,
        summary,
        source: id.to_string(),
    })
}

pub fn list() -> Result<Vec<FlowSummary>, FlowError> {
    FLOW_BUILTINS
        .iter()
        .map(|embedded| {
            let definition = definition_for(embedded)?;
            Ok(summary_for_embedded(embedded, &definition))
        })
        .collect()
}

/// Parse all built-ins once for tests and library-level diagnostics.
pub fn load_all() -> Result<Vec<FlowDefinition>, FlowError> {
    FLOW_BUILTINS.iter().map(definition_for).collect()
}

static _BUILTIN_IDS: OnceLock<Vec<String>> = OnceLock::new();

pub fn cached_ids() -> &'static [String] {
    _BUILTIN_IDS.get_or_init(ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtins_are_in_declared_order() {
        assert_eq!(
            ids(),
            vec![
                "flatten-to-note",
                "vibrato",
                "flatten-to-note-vibrato",
                "pitch-shift",
                "parallel-harmony",
            ]
        );
    }

    #[test]
    fn all_builtins_parse_and_compile_operations() {
        let definitions = load_all().expect("built-ins must parse");
        for definition in definitions {
            let params = crate::flow::resolve_flow_params(&definition, &[]).unwrap();
            let manifest = crate::flow::compile_flow_definition(
                &definition,
                &params,
                std::path::Path::new("."),
            )
            .unwrap();
            assert_eq!(manifest.jobs.len(), 1);
            assert_eq!(manifest.jobs[0].id, "preview");
            let operations = manifest.jobs[0].steps[0].arguments["operations"]
                .as_array()
                .unwrap();
            assert!(!operations.is_empty());
        }
    }

    #[test]
    fn builtins_compile_the_same_operations_as_the_old_recipe_templates() {
        let definitions = load_all().expect("built-ins must parse");
        let compile = |id: &str| -> Vec<serde_json::Value> {
            let definition = definitions
                .iter()
                .find(|definition| definition.id.as_deref() == Some(id))
                .unwrap();
            let params = crate::flow::resolve_flow_params(definition, &[]).unwrap();
            let manifest = crate::flow::compile_flow_definition(
                definition,
                &params,
                std::path::Path::new("."),
            )
            .unwrap();
            assert_eq!(manifest.jobs.len(), 1);
            assert_eq!(manifest.jobs[0].id, "preview");
            manifest.jobs[0].steps[0].arguments["operations"]
                .as_array()
                .unwrap()
                .clone()
        };

        let flatten = compile("flatten-to-note");
        assert_eq!(flatten.len(), 1);
        assert_eq!(
            flatten[0],
            json!({
                "kind": "transform_curve",
                "track_id": "main",
                "param": "pitch",
                "start_sec": 0,
                "end_sec": "{{input.duration_sec}}",
                "transform": {"mode": "flatten_to_note", "target_midi": "{{vars.target_midi}}"},
                "include_unvoiced": true
            })
        );

        let vibrato = compile("vibrato");
        assert_eq!(vibrato.len(), 1);
        assert_eq!(vibrato[0]["start_sec"], "{{vars.vib_start}}");
        assert_eq!(vibrato[0]["end_sec"], "{{vars.vib_end}}");
        assert_eq!(
            vibrato[0]["transform"],
            json!({
                "mode": "vibrato",
                "rate_hz": "{{vars.rate_hz}}",
                "depth": "{{vars.depth}}",
                "attack_sec": "{{vars.vib_fade}}",
                "release_sec": "{{vars.vib_fade}}",
                "phase_deg": 90
            })
        );
        assert_eq!(vibrato[0]["include_unvoiced"], true);

        let combined = compile("flatten-to-note-vibrato");
        assert_eq!(combined.len(), 2);
        assert_eq!(combined[0], flatten[0]);
        assert_eq!(combined[1]["transform"]["mode"], "vibrato");
        assert_eq!(combined[1]["start_sec"], "{{vars.vib_start}}");
        assert_eq!(combined[1]["end_sec"], "{{vars.vib_end}}");

        let shift = compile("pitch-shift");
        assert_eq!(shift.len(), 1);
        assert_eq!(
            shift[0]["transform"],
            json!({"mode": "shift", "amount": "{{vars.semitones}}"})
        );

        let harmony = compile("parallel-harmony");
        assert_eq!(harmony.len(), 3);
        assert_eq!(
            harmony[0],
            json!({
                "kind": "create_track",
                "client_id": "harmony",
                "name": "Harmony",
                "compose_enabled": true,
                "volume": "{{vars.harmony_volume}}"
            })
        );
        assert_eq!(
            harmony[1],
            json!({
                "kind": "import_clip",
                "client_id": "harmony_clip",
                "track_id": "harmony",
                "path": "{{input.path}}",
                "start_sec": 0
            })
        );
        assert_eq!(harmony[2]["track_id"], "harmony");
        assert_eq!(
            harmony[2]["transform"],
            json!({"mode": "shift", "amount": "{{vars.semitones}}"})
        );
    }
}
