//! Snapshot gate for the committed CLI JSON Schemas under `docs/schemas/`.
//!
//! Run with `HFS_UPDATE_SCHEMAS=1 cargo test -p hifishifter-headless --test schema_snapshot`
//! after intentionally changing the CLI envelope, batch manifest or report types.

use hifishifter_headless::batch::{BatchManifest, BatchReport, OutputsManifest};
use hifishifter_headless::envelope::{FailureEnvelope, SuccessEnvelope};
use serde_json::json;
use std::path::PathBuf;

fn schemas_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("docs")
        .join("schemas")
}

fn assert_or_write_snapshot(filename: &str, expected: &serde_json::Value) {
    let dir = schemas_dir();
    let path = dir.join(filename);
    let rendered = format!("{}\n", serde_json::to_string_pretty(expected).unwrap());

    if std::env::var("HFS_UPDATE_SCHEMAS").as_deref() == Ok("1") {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(&path, &rendered).unwrap();
        return;
    }

    let on_disk = std::fs::read_to_string(&path).unwrap_or_else(|error| {
        panic!(
            "Missing schema snapshot {}: {error}. Regenerate with HFS_UPDATE_SCHEMAS=1 cargo test -p hifishifter-headless --test schema_snapshot",
            path.display()
        )
    });
    assert_eq!(
        on_disk.replace("\r\n", "\n"),
        rendered,
        "Schema drift detected in {}. Regenerate with HFS_UPDATE_SCHEMAS=1 cargo test -p hifishifter-headless --test schema_snapshot",
        path.display()
    );
}

#[test]
fn headless_cli_json_schemas_match_snapshots() {
    let envelope = json!({
        "success": schemars::schema_for!(SuccessEnvelope),
        "failure": schemars::schema_for!(FailureEnvelope),
    });
    assert_or_write_snapshot("hifs-headless-envelope.schema.json", &envelope);

    let batch = schemars::schema_for!(BatchManifest);
    assert_or_write_snapshot(
        "hifs-headless-batch.schema.json",
        &serde_json::to_value(batch).unwrap(),
    );

    let report = schemars::schema_for!(BatchReport);
    assert_or_write_snapshot(
        "hifs-headless-report.schema.json",
        &serde_json::to_value(report).unwrap(),
    );

    let outputs = schemars::schema_for!(OutputsManifest);
    assert_or_write_snapshot(
        "hifs-headless-outputs.schema.json",
        &serde_json::to_value(outputs).unwrap(),
    );

    let flow = schemars::schema_for!(hifishifter_headless::flow::FlowDefinition);
    assert_or_write_snapshot(
        "hifs-flow.schema.json",
        &serde_json::to_value(flow).unwrap(),
    );
}
