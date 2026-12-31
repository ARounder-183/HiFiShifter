//! End-to-end CLI tests for the \`hifs\` binary.
//!
//! Every test runs the real binary in a fresh temp directory with isolated
//! HIFISHIFTER_CONFIG_DIR / HIFISHIFTER_LOG_DIR, so user settings and the
//! shared file log never leak into assertions.

use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const BIN: &str = env!("CARGO_BIN_EXE_hifs");

struct Fx {
    dir: tempfile::TempDir,
    /// Separate from `dir`: directory snapshots compare the whole `dir` tree.
    logs: tempfile::TempDir,
}

struct Out {
    status: i32,
    stdout: String,
    stderr: String,
}

impl Out {
    fn json(&self) -> Value {
        serde_json::from_str(&self.stdout).unwrap_or_else(|error| {
            panic!(
                "stdout is not JSON ({error}): {:?}\nstderr: {:?}",
                self.stdout, self.stderr
            )
        })
    }
}

impl Fx {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let logs = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("config")).unwrap();
        Self { dir, logs }
    }

    fn p(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    fn s(&self, name: &str) -> String {
        self.p(name).to_string_lossy().to_string()
    }

    fn write(&self, name: &str, text: &str) -> String {
        let path = self.p(name);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(&path, text).unwrap();
        path.to_string_lossy().to_string()
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut cmd = self.command_without_json(args);
        // These tests read the machine contract: opt in explicitly, the same
        // way an agent or script does. Text-mode tests use run_text.
        if args.first() != Some(&"__complete")
            && !args
                .iter()
                .any(|arg| *arg == "--json" || *arg == "--pretty")
        {
            cmd.arg("--json");
        }
        cmd
    }

    fn command_without_json(&self, args: &[&str]) -> Command {
        let mut cmd = Command::new(BIN);
        cmd.args(args)
            .current_dir(self.dir.path())
            .env("HIFISHIFTER_CONFIG_DIR", self.p("config"))
            .env("HIFISHIFTER_LOG_DIR", self.logs.path())
            .env("HIFISHIFTER_LANG", "zh-CN")
            .stdin(Stdio::null());
        cmd
    }

    fn run_text(&self, args: &[&str]) -> Out {
        self.output(self.command_without_json(args).output().unwrap())
    }

    fn run(&self, args: &[&str]) -> Out {
        self.output(self.command(args).output().unwrap())
    }

    fn run_with_stdin(&self, args: &[&str], input: &str) -> Out {
        let mut child = self
            .command(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(input.as_bytes())
            .unwrap();
        let output = child.wait_with_output().unwrap();
        self.output(output)
    }

    fn output(&self, output: Output) -> Out {
        Out {
            status: output.status.code().unwrap_or(-1),
            stdout: String::from_utf8_lossy(&output.stdout).to_string(),
            stderr: String::from_utf8_lossy(&output.stderr).to_string(),
        }
    }
}

fn write_sine_wav(path: &Path, seconds: f32) {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 44100,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec).unwrap();
    let total = (44100.0 * seconds) as u32;
    for i in 0..total {
        let t = i as f32 / 44100.0;
        let value = (2.0 * std::f32::consts::PI * 220.0 * t).sin() * 0.2;
        writer
            .write_sample((value * i16::MAX as f32) as i16)
            .unwrap();
    }
    writer.finalize().unwrap();
}

fn write_sine_wav_sr(path: &Path, seconds: f32, sample_rate: u32) {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec).unwrap();
    let total = (sample_rate as f32 * seconds) as u32;
    for i in 0..total {
        let t = i as f32 / sample_rate as f32;
        let value = (2.0 * std::f32::consts::PI * 220.0 * t).sin() * 0.2;
        writer
            .write_sample((value * i16::MAX as f32) as i16)
            .unwrap();
    }
    writer.finalize().unwrap();
}

fn write_silent_wav(path: &Path, seconds: f32) {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 44100,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec).unwrap();
    let total = (44100.0 * seconds) as u32;
    for _ in 0..total {
        writer.write_sample(0i16).unwrap();
    }
    writer.finalize().unwrap();
}

/// A 2 second tone whose middle second (0.5..1.5 s) is digital silence.
fn write_tone_with_silent_middle(path: &Path) {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 44100,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec).unwrap();
    let total = 44100u32 * 2;
    for i in 0..total {
        let t = i as f32 / 44100.0;
        let value = if (0.5..1.5).contains(&t) {
            0.0
        } else {
            (2.0 * std::f32::consts::PI * 220.0 * t).sin() * 0.2
        };
        writer
            .write_sample((value * i16::MAX as f32) as i16)
            .unwrap();
    }
    writer.finalize().unwrap();
}

fn new_project(fx: &Fx, name: &str, seconds: f64) -> String {
    let path = fx.s(&format!("{name}.hshp"));
    let out = fx.run(&[
        "project",
        "new",
        &path,
        "--name",
        name,
        "--bpm",
        "120",
        "--project-sec",
        &seconds.to_string(),
    ]);
    assert_eq!(out.status, 0, "project new failed: {}", out.stdout);
    path
}

/// A 1-second clip on a "Voice" track, saved to disk.
fn project_with_clip(fx: &Fx) -> String {
    let project = new_project(fx, "song", 2.0);
    write_sine_wav(&fx.p("tone.wav"), 1.0);
    let ops = json!([
        {"kind": "create_track", "client_id": "voice", "name": "Voice"},
        {"kind": "import_clip", "client_id": "clip", "track_id": "voice", "path": fx.s("tone.wav"), "start_sec": 0.0}
    ]);
    let ops_path = fx.write("ops.json", &ops.to_string());
    let out = fx.run(&["edit", &project, "--operations", &ops_path, "--save"]);
    assert_eq!(out.status, 0, "edit failed: {}", out.stdout);
    project
}

fn assert_success_envelope(value: &Value, command: &str) {
    assert_eq!(value["schema"], "hifs-headless/1");
    assert_eq!(value["ok"], true, "expected ok=true: {value}");
    assert_eq!(value["command"], command);
    assert!(
        value.get("result").is_some(),
        "success envelope needs result: {value}"
    );
    assert!(value["warnings"].is_array());
    assert!(value["elapsed_ms"].is_number());
}

fn assert_failure_envelope(value: &Value, command: &str) {
    assert_eq!(value["schema"], "hifs-headless/1");
    assert_eq!(value["ok"], false, "expected ok=false: {value}");
    assert_eq!(value["command"], command);
    assert!(value["code"].is_string());
    assert!(value["message"].is_string());
    assert!(
        value["details"].is_object(),
        "details must always be an object: {value}"
    );
    assert!(value["warnings"].is_array());
    assert!(value["elapsed_ms"].is_number());
}

fn directory_snapshot(root: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    fn walk(dir: &Path, out: &mut Vec<(PathBuf, Vec<u8>)>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries {
            let entry = entry.unwrap();
            let path = entry.path();
            if path.is_dir() {
                walk(&path, out);
            } else if path.is_file() {
                let bytes = std::fs::read(&path).unwrap_or_default();
                out.push((path, bytes));
            }
        }
    }
    let mut out = Vec::new();
    walk(root, &mut out);
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

// ---------------------------------------------------------------- AC-01 / help

#[test]
fn help_is_self_describing() {
    let fx = Fx::new();
    let top = fx.run(&["--help"]);
    assert_eq!(top.status, 0);
    for command in [
        "describe",
        "validate",
        "probe",
        "query",
        "edit",
        "render",
        "preview",
        "batch",
        "flow",
        "verify",
        "tool",
        "guide",
        "mcp",
        "wait-ready",
        "version",
    ] {
        assert!(top.stdout.contains(command), "--help must list {command}");
    }
    for args in [
        vec!["describe", "--help"],
        vec!["validate", "--help"],
        vec!["query", "--help"],
        vec!["edit", "--help"],
        vec!["render", "--help"],
        vec!["batch", "--help"],
        vec!["flow", "--help"],
        vec!["flow", "run", "--help"],
        vec!["verify", "--help"],
        vec!["tool", "call", "--help"],
        vec!["project", "new", "--help"],
        vec!["mcp", "--help"],
        vec!["wait-ready", "--help"],
    ] {
        let out = fx.run(&args);
        assert_eq!(out.status, 0, "help failed: {:?}", args);
        assert!(out.stdout.contains("Usage:"), "{:?}: no Usage line", args);
        assert!(out.stdout.contains("示例:"), "{:?}: no examples", args);
        assert!(
            out.stdout.contains("退出码"),
            "{:?}: no exit-code footer",
            args
        );
    }
    let query_help = fx.run(&["query", "--help"]).stdout;
    for kind in ["timeline", "beat_position", "midi_file"] {
        assert!(query_help.contains(kind), "query --help must list {kind}");
    }
    assert!(query_help.contains("--start-sec"));
}

#[test]
fn render_and_preview_help_documents_no_prepare_render() {
    let fx = Fx::new();
    for command in ["render", "preview"] {
        let out = fx.run(&[command, "--help"]);
        assert_eq!(out.status, 0, "{command} --help: {}", out.stderr);
        assert!(
            out.stdout.contains("--no-prepare-render"),
            "{command} --help must document the one-shot auto-prepare opt-out: {}",
            out.stdout
        );
    }
}

// ---------------------------------------------------------------- AC-02 envelope

#[test]
fn every_command_emits_one_envelope() {
    let fx = Fx::new();
    let project = project_with_clip(&fx);

    let version = fx.run(&["version"]);
    assert_success_envelope(&version.json(), "version");

    let describe = fx.run(&["describe"]);
    assert_success_envelope(&describe.json(), "describe");

    let validate = fx.run(&["validate", &project]);
    assert_success_envelope(&validate.json(), "validate");

    let query = fx.run(&["query", &project, "--kind", "timeline"]);
    let value = query.json();
    assert_success_envelope(&value, "query");
    assert!(value["project"]["revision"].is_string());

    let probe = fx.run(&["probe", &fx.s("tone.wav")]);
    assert_success_envelope(&probe.json(), "probe");

    let list = fx.run(&["tool", "list"]);
    let value = list.json();
    assert_success_envelope(&value, "tool list");
    assert!(value["result"]["tools"].is_array());

    let schema = fx.run(&["tool", "schema", "hfs_edit"]);
    assert_success_envelope(&schema.json(), "tool schema");

    // Failure envelope shape.
    let missing = fx.run(&["query", &project, "--kind", "nope"]);
    assert_eq!(missing.status, 2);
    assert_failure_envelope(&missing.json(), "query");

    // Usage error is a JSON envelope too (stdout), exit 2.
    let usage = fx.run(&["query", "--definitely-not-a-flag"]);
    assert_eq!(usage.status, 2);
    let value = usage.json();
    assert_failure_envelope(&value, "query");
    assert_eq!(value["code"], "INVALID_ARGUMENT");
    assert_eq!(value["details"]["kind"], "usage");
}

// ---------------------------------------------------------------- AC-05 request file

#[test]
fn missing_request_file_reports_the_path_not_a_json_parse_error() {
    let fx = Fx::new();
    let project = project_with_clip(&fx);
    let missing = fx.s("nope/request.json");
    let out = fx.run(&["query", &project, "--request", &missing]);
    assert_eq!(out.status, 2, "{}", out.stdout);
    let value = out.json();
    assert_eq!(value["code"], "INVALID_ARGUMENT");
    let message = value["message"].as_str().unwrap();
    assert!(message.contains("cannot read request file"), "{message}");
    assert!(message.contains("nope"), "{message}");
    assert_eq!(value["details"]["path"], missing);
}

// ---------------------------------------------------------------- AC-06 query window

#[test]
fn query_seconds_window_maps_by_kind() {
    let fx = Fx::new();
    let project = project_with_clip(&fx);

    let direct = fx.run(&[
        "query",
        &project,
        "--kind",
        "beat_position",
        "--start-sec",
        "0",
        "--end-sec",
        "1",
    ]);
    assert_eq!(direct.status, 0, "{}", direct.stdout);
    let request = fx.write(
        "q.json",
        &json!({"kind": "beat_position", "project_start_sec": 0.0, "project_end_sec": 1.0})
            .to_string(),
    );
    let via_request = fx.run(&["query", &project, "--request", &request]);
    assert_eq!(via_request.status, 0, "{}", via_request.stdout);
    assert_eq!(direct.json()["result"], via_request.json()["result"]);

    // Time flags are rejected for kinds that have no window.
    let bad = fx.run(&[
        "query",
        &project,
        "--kind",
        "timeline",
        "--start-sec",
        "0",
        "--end-sec",
        "1",
    ]);
    assert_eq!(bad.status, 2);
    let value = bad.json();
    assert_eq!(value["code"], "INVALID_ARGUMENT");
    assert!(value["details"]["accepted_kinds"].is_array());

    // Frame-based kind: start/end seconds map to 5 ms frames (and a valid track id succeeds).
    let tracks = fx.run(&["query", &project, "--kind", "tracks"]).json();
    let track_id = tracks["result"]["data"].as_array().unwrap()[0]["id"]
        .as_str()
        .unwrap()
        .to_string();
    let curve = fx.run(&[
        "query",
        &project,
        "--kind",
        "curve",
        "--track-id",
        &track_id,
        "--param",
        "pitch",
        "--start-sec",
        "0",
        "--end-sec",
        "1",
    ]);
    assert_eq!(curve.status, 0, "{}", curve.stdout);
}

// ---------------------------------------------------------------- AC-07 dry-run revision

#[test]
fn dry_run_checks_the_expected_revision() {
    let fx = Fx::new();
    let project = project_with_clip(&fx);
    let ops = fx.write(
        "ops.json",
        r#"[{"kind":"create_track","client_id":"x","name":"X"}]"#,
    );
    let out = fx.run(&[
        "edit",
        &project,
        "--operations",
        &ops,
        "--dry-run",
        "--expected-revision",
        "hifs1:0000000000000000",
    ]);
    assert_eq!(out.status, 4, "{}", out.stdout);
    let value = out.json();
    assert_eq!(value["code"], "REVISION_CONFLICT");
    assert_eq!(value["details"]["dry_run"], true);

    let ok = fx.run(&["edit", &project, "--operations", &ops, "--dry-run"]);
    assert_eq!(ok.status, 0, "{}", ok.stdout);
    assert_eq!(ok.json()["result"]["dry_run"], true);
}

// ---------------------------------------------------------------- AC-08 overwrite single gate

#[test]
fn cli_overwrite_is_a_single_gate() {
    let fx = Fx::new();
    let project = project_with_clip(&fx);
    let out_wav = fx.s("out.wav");

    // First export creates the file.
    let first = fx.run(&["render", &project, "--tracks", "all", "--output", &out_wav]);
    assert_eq!(first.status, 0, "{}", first.stdout);

    // No overwrite → denied.
    let denied = fx.run(&["render", &project, "--tracks", "all", "--output", &out_wav]);
    assert_eq!(denied.status, 4, "{}", denied.stdout);
    assert_eq!(denied.json()["code"], "MCP_OVERWRITE_DENIED");

    // Only the flag → allowed.
    let flag_only = fx.run(&[
        "--overwrite",
        "render",
        &project,
        "--tracks",
        "all",
        "--output",
        &out_wav,
    ]);
    assert_eq!(flag_only.status, 0, "{}", flag_only.stdout);

    // Only the request field → allowed.
    let tracks = fx.run(&["query", &project, "--kind", "tracks"]).json();
    let track_id = tracks["result"]["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|track| track["name"] == "Voice")
        .unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();
    let request = fx.write(
        "export.json",
        &json!({
            "output_path": out_wav,
            "start_sec": 0.0,
            "end_sec": 1.0,
            "track_ids": [track_id],
            "overwrite": true
        })
        .to_string(),
    );
    let request_only = fx.run(&["render", &project, "--request", &request]);
    assert_eq!(request_only.status, 0, "{}", request_only.stdout);

    // Both → allowed.
    let both = fx.run(&[
        "--overwrite",
        "render",
        &project,
        "--tracks",
        "all",
        "--output",
        &out_wav,
    ]);
    assert_eq!(both.status, 0, "{}", both.stdout);
}

// ---------------------------------------------------------------- AC-09 verify

#[test]
fn render_manifest_verifies_and_tampering_fails() {
    let fx = Fx::new();
    let project = project_with_clip(&fx);
    let out_wav = fx.s("out.wav");
    let manifest = fx.s("out.outputs.json");
    let out = fx.run(&[
        "render",
        &project,
        "--tracks",
        "all",
        "--output",
        &out_wav,
        "--manifest",
        &manifest,
    ]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    assert!(out.json()["result"]["manifest_path"].is_string());

    let verified = fx.run(&["verify", &manifest]);
    assert_eq!(verified.status, 0, "{}", verified.stdout);
    assert_eq!(verified.json()["result"]["checked"], 1);

    // Tamper the wav → verify must fail with exit 3.
    let mut bytes = std::fs::read(&out_wav).unwrap();
    bytes[100] ^= 0xFF;
    std::fs::write(&out_wav, &bytes).unwrap();
    let failed = fx.run(&["verify", &manifest]);
    assert_eq!(failed.status, 3, "{}", failed.stdout);
    let value = failed.json();
    assert_eq!(value["code"], "VALIDATION_FAILED");
    assert!(!value["result"]["failures"].as_array().unwrap().is_empty());

    // A random JSON is INVALID_ARGUMENT, never a silent "checked:0 ok:true".
    let other = fx.write("other.json", r#"{"hello": "world"}"#);
    let other_out = fx.run(&["verify", &other]);
    assert_eq!(other_out.status, 2, "{}", other_out.stdout);
    assert_eq!(other_out.json()["code"], "INVALID_ARGUMENT");
}

#[test]
fn verify_deep_dispatches_per_output_format() {
    let fx = Fx::new();
    let project = project_with_clip(&fx);
    let out_wav = fx.s("out.wav");
    let out_mp3 = fx.s("out.mp3");
    let manifest = fx.s("out.outputs.json");
    let wav_run = fx.run(&[
        "render",
        &project,
        "--tracks",
        "all",
        "--output",
        &out_wav,
        "--manifest",
        &manifest,
    ]);
    assert_eq!(wav_run.status, 0, "{}", wav_run.stdout);
    let mp3_run = fx.run(&["render", &project, "--tracks", "all", "--output", &out_mp3]);
    assert_eq!(mp3_run.status, 0, "{}", mp3_run.stdout);

    let mp3_result = &mp3_run.json()["result"];
    let mut combined: Value =
        serde_json::from_str(&std::fs::read_to_string(&manifest).unwrap()).unwrap();
    combined["outputs"].as_array_mut().unwrap().push(json!({
        "path": out_mp3,
        "bytes": mp3_result["bytes_written"],
        "sha256": mp3_result["sha256"],
        "frames": mp3_result["sample_frames_exported"],
        "sample_rate": mp3_result["sample_rate"],
        "channels": mp3_result["channels"],
        "format": mp3_result["format"],
    }));
    std::fs::write(&manifest, combined.to_string()).unwrap();

    let verified = fx.run(&["verify", &manifest, "--deep"]);
    assert_eq!(verified.status, 0, "{}", verified.stdout);
    assert_eq!(verified.json()["result"]["checked"], 2);
    assert!(verified.json()["result"]["failures"]
        .as_array()
        .unwrap()
        .is_empty());

    // A corrupt MP3 is reported as a MP3 header problem, never as a WAV header problem.
    let mut bytes = std::fs::read(&out_mp3).unwrap();
    bytes.fill(0);
    std::fs::write(&out_mp3, &bytes).unwrap();
    let failed = fx.run(&["verify", &manifest, "--deep"]);
    assert_eq!(failed.status, 3, "{}", failed.stdout);
    let failures = failed.json()["result"]["failures"].clone();
    let text = failures.to_string();
    assert!(!text.contains("wav_header_unreadable"), "{text}");
    assert!(text.contains("mp3_header_unreadable"), "{text}");

    // Unknown formats are unsupported, not silently treated as WAV.
    let other = fx.write("other.bin", "not audio");
    let unknown = fx.write(
        "unknown.json",
        &json!({
            "schema": "hifs-headless-outputs/1",
            "outputs": [{"path": other, "format": "ogg"}]
        })
        .to_string(),
    );
    let rejected = fx.run(&["verify", &unknown, "--deep"]);
    assert_eq!(rejected.status, 3, "{}", rejected.stdout);
    assert_eq!(
        rejected.json()["result"]["failures"][0]["code"],
        "UNSUPPORTED_OUTPUT_FORMAT"
    );
}

// ---------------------------------------------------------------- R2-10 verify clipping coverage

#[test]
fn verify_deep_clipping_coverage_does_not_read_unknown_as_zero() {
    let fx = Fx::new();
    let clipped_path = fx.p("clipped.wav");
    {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 44_100,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut writer = hound::WavWriter::create(&clipped_path, spec).unwrap();
        for index in 0..4410 {
            writer
                .write_sample(if index % 2 == 0 { 1.25_f32 } else { -1.25_f32 })
                .unwrap();
        }
        writer.finalize().unwrap();
    }
    let clipped_bytes = std::fs::read(&clipped_path).unwrap();
    let clipped_manifest = fx.write(
        "clipped.outputs.json",
        &json!({
            "schema": "hifs-headless-outputs/1",
            "outputs": [{
                "path": clipped_path.to_string_lossy(),
                "bytes": clipped_bytes.len(),
                "sha256": hifishifter_editor_service::path_safety::sha256_bytes(&clipped_bytes),
                "format": "wav"
            }]
        })
        .to_string(),
    );
    let out = fx.run(&["verify", &clipped_manifest, "--deep"]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let value = out.json();
    let warnings = value["result"]["warnings"].as_array().unwrap();
    let warning = warnings
        .iter()
        .find(|warning| warning["code"] == "OUTPUT_CLIPPED")
        .unwrap_or_else(|| {
            panic!("PCM scan must surface clipping without a clipped field: {value}")
        });
    assert_eq!(warning["clipped_samples"], 4410, "{value}");
    assert_eq!(warning["clipping_source"], "pcm_scan");
    assert!(warning["peak_linear"].as_f64().unwrap() > 1.2);
    assert_eq!(value["result"]["clipping_coverage"]["clipped"], "complete");

    // A quiet WAV without a clipped field is verified clean, not unknown.
    write_sine_wav(&fx.p("quiet.wav"), 0.5);
    let quiet_path = fx.p("quiet.wav");
    let quiet_bytes = std::fs::read(&quiet_path).unwrap();
    let quiet_manifest = fx.write(
        "quiet.outputs.json",
        &json!({
            "schema": "hifs-headless-outputs/1",
            "outputs": [{
                "path": quiet_path.to_string_lossy(),
                "bytes": quiet_bytes.len(),
                "sha256": hifishifter_editor_service::path_safety::sha256_bytes(&quiet_bytes),
                "format": "wav"
            }]
        })
        .to_string(),
    );
    let out = fx.run(&["verify", &quiet_manifest, "--deep"]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let value = out.json();
    assert!(
        value["result"]["warnings"].as_array().unwrap().is_empty(),
        "{value}"
    );
    assert_eq!(value["result"]["clipping_coverage"]["clipped"], "complete");

    // A lossy output without a clipped field cannot be PCM-scanned: the gap is
    // reported as CLIPPING_UNVERIFIED instead of silently looking clean.
    let project = project_with_clip(&fx);
    let out_mp3 = fx.s("out.mp3");
    let rendered = fx.run(&["render", &project, "--tracks", "all", "--output", &out_mp3]);
    assert_eq!(rendered.status, 0, "{}", rendered.stdout);
    let mp3_result = rendered.json()["result"].clone();
    let mp3_manifest = fx.write(
        "mp3.outputs.json",
        &json!({
            "schema": "hifs-headless-outputs/1",
            "outputs": [{
                "path": out_mp3,
                "bytes": mp3_result["bytes_written"],
                "sha256": mp3_result["sha256"],
                "format": "mp3"
            }]
        })
        .to_string(),
    );
    let out = fx.run(&["verify", &mp3_manifest, "--deep"]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let value = out.json();
    assert!(
        value["result"]["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|warning| warning["code"] == "CLIPPING_UNVERIFIED"),
        "{value}"
    );
    assert_eq!(value["result"]["clipping_coverage"]["clipped"], "partial");

    // Without --deep the clipping state is explicitly not checked.
    let out = fx.run(&["verify", &clipped_manifest]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    assert_eq!(
        out.json()["result"]["clipping_coverage"]["clipped"],
        "not_checked"
    );

    // The new warning code is registered in describe's error-code details.
    let describe = fx.run(&["describe"]).json();
    assert!(
        describe["result"]["error_code_details"]
            .as_array()
            .unwrap()
            .iter()
            .any(|detail| detail["code"] == "CLIPPING_UNVERIFIED"),
        "describe must document CLIPPING_UNVERIFIED"
    );
}

// ---------------------------------------------------------------- AC-10 / AC-11 batch

#[test]
fn batch_fail_fast_marks_skipped_and_keeps_partial_outputs() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("tone.wav"), 1.0);

    let manifest = json!({
        "schema": "hifs-headless-batch/1",
        "workspace": fx.s("out"),
        "jobs": [
            {
                "id": "a",
                "project": {"kind": "scratch", "name": "a"},
                "input_audio": fx.s("tone.wav"),
                "steps": [
                    {"tool": "hfs_export_audio", "arguments": {"track_ids": ["missing"], "start_sec": 0, "end_sec": 1, "output_path": "a.wav"}}
                ]
            },
            {
                "id": "b",
                "project": {"kind": "scratch", "name": "b"},
                "input_audio": fx.s("tone.wav"),
                "steps": []
            }
        ]
    });
    let path = fx.write("batch.json", &manifest.to_string());
    let out = fx.run(&["batch", &path, "--fail-fast"]);
    assert_eq!(out.status, 6, "{}", out.stdout);
    let value = out.json();
    assert_eq!(value["code"], "BATCH_FAILED");
    let report = &value["result"];
    assert_eq!(report["summary"]["skipped"], 1);
    assert_eq!(report["summary"]["failed"], 1);
    assert_eq!(report["jobs"][1]["skipped"], true);
    assert_eq!(report["jobs"][1]["code"], "BATCH_SKIPPED");
}

#[test]
fn batch_partial_failure_keeps_outputs_and_steps() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("tone.wav"), 1.0);
    let manifest = json!({
        "schema": "hifs-headless-batch/1",
        "workspace": fx.s("out"),
        "jobs": [{
            "id": "a",
            "project": {"kind": "scratch", "name": "a"},
            "input_audio": fx.s("tone.wav"),
            "steps": [
                {"tool": "hfs_edit", "save_as": "edit", "arguments": {"operations": [
                    {"kind": "create_track", "client_id": "v", "name": "V"},
                    {"kind": "import_clip", "client_id": "c", "track_id": "v", "path": "{{input.path}}", "start_sec": 0}
                ]}},
                {"tool": "hfs_export_audio", "arguments": {"track_ids": "{{edit.created_track_ids}}", "start_sec": 0, "end_sec": 1, "output_path": "a.wav"}},
                {"tool": "hfs_nope", "arguments": {}}
            ]
        }]
    });
    let path = fx.write("batch.json", &manifest.to_string());
    let out = fx.run(&["batch", &path]);
    assert_eq!(out.status, 6, "{}", out.stdout);
    let report = &out.json()["result"];
    let job = &report["jobs"][0];
    assert_eq!(job["ok"], false);
    assert!(job["steps"].as_array().unwrap().len() >= 2);
    let outputs = job["outputs"].as_array().unwrap();
    assert!(
        !outputs.is_empty(),
        "partial outputs must be reported: {job}"
    );
    assert!(outputs[0]["path"].as_str().unwrap().ends_with("a.wav"));
    assert!(outputs[0]["sha256"].is_string());
}

// ---------------------------------------------------------------- AC-12 describe --check

#[test]
fn describe_check_is_read_only() {
    let fx = Fx::new();
    let missing = fx.s("no-such-workspace");
    let out = fx.run(&["describe", "--check", "--workspace", &missing]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let value = out.json();
    assert_eq!(value["result"]["check"]["workspace_exists"], false);
    assert_eq!(value["result"]["check"]["ok"], false);
    assert!(value["result"]["check"]["reasons"]
        .as_array()
        .unwrap()
        .iter()
        .any(|r| r == "workspace_missing"));
    assert!(
        !Path::new(&missing).exists(),
        "describe --check must not create the workspace"
    );
}

#[test]
fn describe_check_reports_runtime_capabilities() {
    let fx = Fx::new();
    let out = fx.run(&["describe", "--check"]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let runtime = &out.json()["result"]["check"]["runtime"];
    assert_eq!(runtime["os"], std::env::consts::OS);
    assert_eq!(runtime["arch"], std::env::consts::ARCH);
    assert!(
        runtime["onnx"].is_object(),
        "runtime.onnx must mirror algorithm_status.hifigan: {runtime}"
    );
    assert!(runtime["onnx"]["compiled"].is_boolean());
    assert!(runtime["onnx"]["available"].is_boolean());
    assert!(runtime["onnx"]["epChoice"].is_string());
    assert!(
        runtime["vslib"].is_object(),
        "runtime.vslib must mirror algorithm_status.vslib: {runtime}"
    );
    assert!(runtime["vslib"]["compiled"].is_boolean());
    let caps = runtime["platform_capabilities"]
        .as_array()
        .expect("platform_capabilities array");
    if cfg!(target_os = "windows") {
        assert!(
            caps.iter().any(|c| c == "directml"),
            "windows must advertise directml: {runtime}"
        );
    }
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        assert!(
            caps.iter().any(|c| c == "coreml"),
            "macOS arm64 must advertise coreml: {runtime}"
        );
        assert!(
            caps.iter().any(|c| c == "webgpu"),
            "macOS arm64 must advertise webgpu: {runtime}"
        );
    }
    if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        assert!(
            caps.iter().any(|c| c == "webgpu"),
            "linux x86_64 must advertise webgpu: {runtime}"
        );
    }
}

// ---------------------------------------------------------------- AC-13 settings

#[test]
fn settings_are_applied_and_the_digest_tracks_them() {
    let fx = Fx::new();
    // default_stretch_algorithm: soundtouch in the user config.
    std::fs::write(
        fx.p("config").join("app_config.json"),
        r#"{"ui":{"defaultStretchAlgorithm":"soundtouch"}}"#,
    )
    .unwrap();
    let user = fx.run(&["describe"]);
    let value = user.json();
    let digest = value["result"]["settings"]["digest"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(value["result"]["settings"]["source"], "user");
    assert_eq!(value["result"]["settings"]["applied"], true);

    // --isolated must use code defaults: a different digest.
    let isolated = fx.run(&["--isolated", "describe"]);
    let iso_value = isolated.json();
    assert_eq!(iso_value["result"]["settings"]["source"], "isolated");
    assert_ne!(iso_value["result"]["settings"]["digest"], digest);
}

// ---------------------------------------------------------------- AC-14 version

#[test]
fn version_is_the_product_version() {
    let fx = Fx::new();
    let out = fx.run(&["version"]);
    let value = out.json();
    assert_eq!(value["result"]["version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(value["result"]["protocol_version"], 1);
    let describe = fx.run(&["describe"]).json();
    assert_eq!(describe["result"]["version"], env!("CARGO_PKG_VERSION"));
}

// ---------------------------------------------------------------- AC-15 / AC-16 describe

#[test]
fn describe_exposes_operations_and_discovery_fields() {
    let fx = Fx::new();
    let out = fx.run(&["describe", "--operation", "transform_curve"]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let value = out.json();
    assert_eq!(value["result"]["name"], "transform_curve");
    assert!(value["result"]["schema"].is_object());
    assert!(value["result"]["required"]
        .as_array()
        .unwrap()
        .iter()
        .any(|v| v == "transform"));
    assert!(value["result"]["example"].is_object());

    let unknown = fx.run(&["describe", "--operation", "nope"]);
    assert_eq!(unknown.status, 2);
    assert_eq!(unknown.json()["code"], "INVALID_ARGUMENT");

    let kind = fx.run(&["describe", "--query-kind", "curve"]);
    assert_eq!(kind.status, 0, "{}", kind.stdout);
    assert_eq!(kind.json()["result"]["kind"], "curve");

    let full = fx.run(&["describe"]).json();
    let result = &full["result"];
    assert!(result["paths"]["workspace"].is_string());
    assert!(result["settings"]["digest"].is_string());
    assert!(result["capabilities"].is_array());
    assert!(result["command_details"].is_array());
    assert!(result["error_code_details"].is_array());
    for code in [
        "VALIDATION_FAILED",
        "INTERNAL_ERROR",
        "BATCH_SKIPPED",
        "BATCH_FAILED",
    ] {
        assert!(
            result["error_code_details"]
                .as_array()
                .unwrap()
                .iter()
                .any(|d| d["code"] == code),
            "missing error code {code}"
        );
    }
    assert!(result["error_code_details"]
        .as_array()
        .unwrap()
        .iter()
        .all(|d| d["exit_class"].is_number()));
}

// ---------------------------------------------------------------- AC-17 batch --check

#[test]
fn batch_check_validates_without_executing() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("tone.wav"), 1.0);
    let manifest = json!({
        "schema": "hifs-headless-batch/1",
        "jobs": [{
            "id": "a",
            "input_audio": fx.s("tone.wav"),
            "project": {"kind": "scratch", "name": "preflight"},
            "steps": [{"tool": "hfs_edit", "arguments": {"operations": [
                {"kind": "create_track", "client_id": "voice", "name": "Voice"}
            ]}}]
        }]
    });
    let path = fx.write("batch.json", &manifest.to_string());
    let out = fx.run(&["batch", &path, "--check"]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let value = out.json();
    assert_eq!(value["result"]["check"], true);
    assert_eq!(value["result"]["preflight"]["verdict"], "passed");
    assert_eq!(value["result"]["preflight"]["checked_steps"], 1);

    // A typo field must name the JSON pointer.
    let bad = json!({"schema": "hifs-headless-batch/1", "jobs": [{"id": "a", "steps": [], "workspce": "x"}]});
    let bad_path = fx.write("bad.json", &bad.to_string());
    let bad_out = fx.run(&["batch", &bad_path, "--check"]);
    assert_eq!(bad_out.status, 4, "{}", bad_out.stdout);
    let value = bad_out.json();
    assert_eq!(value["ok"], false);
    assert_eq!(value["code"], "PREFLIGHT_BLOCKED");
    assert_eq!(
        value["result"]["errors"][0]["details"]["pointer"],
        "/jobs/0/workspce"
    );
}

// ---------------------------------------------------------------- AC-18 operations stdin

#[test]
fn edit_reads_operations_from_stdin() {
    let fx = Fx::new();
    let project = new_project(&fx, "song", 2.0);
    let ops = r#"[{"kind":"create_track","client_id":"v","name":"V"}]"#;
    let out = fx.run_with_stdin(&["edit", &project, "--operations", "-", "--save"], ops);
    assert_eq!(out.status, 0, "{}", out.stdout);
    assert!(!out.json()["result"]["created_track_ids"]
        .as_array()
        .unwrap()
        .is_empty());
}

// ---------------------------------------------------------------- AC-19 request output authorization

#[test]
fn render_request_output_path_is_auto_authorized() {
    let fx = Fx::new();
    let project = project_with_clip(&fx);
    // A directory far outside the workspace.
    let far = tempfile::tempdir().unwrap();
    let out_wav = far.path().join("far.wav").to_string_lossy().to_string();

    // Find the real root track id.
    let tracks = fx.run(&["query", &project, "--kind", "tracks"]).json();
    let track_id = tracks["result"]["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|track| track["name"] == "Voice")
        .unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();
    let request = fx.write(
        "export.json",
        &json!({
            "output_path": out_wav,
            "start_sec": 0.0,
            "end_sec": 1.0,
            "track_ids": [track_id]
        })
        .to_string(),
    );
    let out = fx.run(&["render", &project, "--request", &request]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    assert!(Path::new(&out_wav).exists());
}

// ---------------------------------------------------------------- AC-20 jobs determinism

#[test]
fn batch_jobs_two_matches_jobs_one() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("tone.wav"), 1.0);
    let manifest = json!({
        "schema": "hifs-headless-batch/1",
        "workspace": fx.s("out"),
        "jobs": [
            {"id": "a", "input_audio": fx.s("tone.wav"), "steps": [{"tool": "hfs_get_context", "arguments": {}}]},
            {"id": "b", "input_audio": fx.s("tone.wav"), "steps": [{"tool": "hfs_get_context", "arguments": {}}]}
        ]
    });
    let path = fx.write("batch.json", &manifest.to_string());
    let one = fx.run(&["batch", &path, "--jobs", "1"]);
    let two = fx.run(&["batch", &path, "--jobs", "2"]);
    assert_eq!(one.status, 0, "{}", one.stdout);
    assert_eq!(two.status, 0, "{}", two.stdout);
    let one_value = one.json();
    let two_value = two.json();
    let one_jobs = one_value["result"]["jobs"].as_array().unwrap();
    let two_jobs = two_value["result"]["jobs"].as_array().unwrap();
    let ids_one: Vec<_> = one_jobs.iter().map(|j| j["id"].as_str().unwrap()).collect();
    let ids_two: Vec<_> = two_jobs.iter().map(|j| j["id"].as_str().unwrap()).collect();
    assert_eq!(ids_one, ids_two);

    let zero = fx.run(&["batch", &path, "--jobs", "0"]);
    assert_eq!(zero.status, 2);
}

// ---------------------------------------------------------------- AC-22 manifest refuses project

#[test]
fn render_manifest_refuses_to_overwrite_the_project_file() {
    let fx = Fx::new();
    let project = project_with_clip(&fx);
    let before = std::fs::read(&project).unwrap();
    let out_wav = fx.s("out.wav");
    let out = fx.run(&[
        "render",
        &project,
        "--tracks",
        "all",
        "--output",
        &out_wav,
        "--manifest",
        &project,
    ]);
    assert_ne!(out.status, 0, "{}", out.stdout);
    let value = out.json();
    assert!(
        value["code"] == "MCP_OVERWRITE_DENIED" || value["code"] == "OUTPUT_EXISTS",
        "unexpected code: {value}"
    );
    assert_eq!(
        std::fs::read(&project).unwrap(),
        before,
        "project file must be untouched"
    );
}

// ---------------------------------------------------------------- AC-23 mcp loopback

#[test]
fn mcp_http_rejects_non_loopback_addresses() {
    let fx = Fx::new();
    let out = fx.run(&["mcp", "--http", "0.0.0.0:9000"]);
    assert_eq!(out.status, 2, "{}", out.stdout);
    assert_eq!(out.json()["code"], "INVALID_ARGUMENT");
    assert_eq!(out.json()["details"]["reason"], "non_loopback");
}

// ---------------------------------------------------------------- R3 mcp http auth

fn spawn_hifs_mcp_http(fx: &Fx, extra_args: &[&str], env: &[(&str, &str)]) -> std::process::Child {
    let mut command = Command::new(BIN);
    command
        .arg("mcp")
        .arg("--http")
        .arg("127.0.0.1:0")
        .args(extra_args)
        .current_dir(fx.dir.path())
        .env("HIFISHIFTER_CONFIG_DIR", fx.p("config"))
        .env("HIFISHIFTER_LOG_DIR", fx.logs.path())
        .env("HIFISHIFTER_LANG", "zh-CN")
        .env_remove("HIFS_MCP_HTTP_TOKEN")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (key, value) in env {
        command.env(key, value);
    }
    command.spawn().unwrap()
}

fn read_stderr_until(
    reader: &mut BufReader<std::process::ChildStderr>,
    until: impl Fn(&str) -> bool,
) -> Vec<String> {
    let mut lines = Vec::new();
    loop {
        let mut line = String::new();
        let read = reader.read_line(&mut line).unwrap();
        if read == 0 {
            panic!("hifs mcp exited before the expected stderr line; got {lines:?}");
        }
        lines.push(line.trim_end().to_string());
        if until(lines.last().unwrap()) {
            return lines;
        }
    }
}

fn mcp_http_port(url: &str) -> u16 {
    let rest = url.strip_prefix("http://127.0.0.1:").expect("loopback url");
    rest.split('/').next().unwrap().parse().unwrap()
}

fn raw_mcp_http_response(port: u16, authorization: Option<&str>) -> String {
    let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .unwrap();
    let body = r#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}"#;
    let mut request = format!(
        "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nAccept: application/json, text/event-stream\r\nConnection: close\r\nContent-Length: {}\r\n",
        body.len()
    );
    if let Some(token) = authorization {
        request.push_str(&format!("Authorization: Bearer {token}\r\n"));
    }
    request.push_str("\r\n");
    request.push_str(body);
    stream.write_all(request.as_bytes()).unwrap();
    let mut response = String::new();
    let _ = stream.read_to_string(&mut response);
    response
}

#[test]
fn mcp_http_generates_a_bearer_token_and_rejects_unauthenticated_requests() {
    let fx = Fx::new();
    let mut child = spawn_hifs_mcp_http(&fx, &[], &[]);
    let mut reader = BufReader::new(child.stderr.take().unwrap());
    let lines = read_stderr_until(&mut reader, |line| line.contains("mcp_http_listening"));
    let info: Value = serde_json::from_str(lines.last().unwrap()).unwrap();
    assert_eq!(info["event"], "mcp_http_listening");
    assert_eq!(info["auth"], "bearer");
    let token = info["token"].as_str().unwrap();
    assert_eq!(token.len(), 64);
    let url = info["url"].as_str().unwrap();
    assert!(
        url.starts_with("http://127.0.0.1:") && url.ends_with("/mcp"),
        "{url}"
    );
    let port = mcp_http_port(url);

    let allowed = hifishifter_mcp::server::probe_local_initialize(
        port,
        Some(token),
        std::time::Duration::from_secs(5),
    );
    assert_eq!(allowed["ok"], true, "{allowed}");
    let missing = hifishifter_mcp::server::probe_local_initialize(
        port,
        None,
        std::time::Duration::from_secs(5),
    );
    assert_eq!(missing["code"], "MCP_UNAUTHORIZED", "{missing}");
    assert_eq!(missing["http_status"], 401, "{missing}");
    let wrong = hifishifter_mcp::server::probe_local_initialize(
        port,
        Some("wrong-token"),
        std::time::Duration::from_secs(5),
    );
    assert_eq!(wrong["code"], "MCP_UNAUTHORIZED", "{wrong}");

    let raw = raw_mcp_http_response(port, None);
    assert!(raw.starts_with("HTTP/1.1 401"), "{raw}");
    assert!(
        raw.to_ascii_lowercase()
            .contains("www-authenticate: bearer"),
        "{raw}"
    );

    let _ = child.kill();
    let _ = child.wait();
}

#[test]
fn mcp_http_token_file_and_http_info_share_one_connection_description() {
    let fx = Fx::new();
    let token = "a".repeat(40);
    let token_path = fx.write("http.token", &format!("{token}\n"));
    let info_path = fx.s("http-info.json");
    let mut child = spawn_hifs_mcp_http(
        &fx,
        &["--http-token-file", &token_path, "--http-info", &info_path],
        &[],
    );
    let mut reader = BufReader::new(child.stderr.take().unwrap());
    let lines = read_stderr_until(&mut reader, |line| line.contains("hifs mcp listening on"));
    assert!(
        lines
            .iter()
            .all(|line| !line.contains("mcp_http_listening")),
        "a provided token must not be echoed: {lines:?}"
    );
    assert!(
        lines.iter().all(|line| !line.contains(&token)),
        "a provided token must not be echoed: {lines:?}"
    );

    let info: Value = serde_json::from_str(&std::fs::read_to_string(&info_path).unwrap()).unwrap();
    assert_eq!(info["event"], "mcp_http_listening");
    assert_eq!(info["auth"], "bearer");
    assert_eq!(info["token"], token.as_str());
    let url = info["url"].as_str().unwrap();
    assert!(
        lines.iter().any(|line| line.contains(url)),
        "listening line: {lines:?}"
    );
    let port = mcp_http_port(url);
    let allowed = hifishifter_mcp::server::probe_local_initialize(
        port,
        Some(&token),
        std::time::Duration::from_secs(5),
    );
    assert_eq!(allowed["ok"], true, "{allowed}");
    let missing = hifishifter_mcp::server::probe_local_initialize(
        port,
        None,
        std::time::Duration::from_secs(5),
    );
    assert_eq!(missing["code"], "MCP_UNAUTHORIZED", "{missing}");

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&info_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }

    let _ = child.kill();
    let _ = child.wait();
}

#[test]
fn mcp_http_env_token_authenticates_without_echo() {
    let fx = Fx::new();
    let token = "b".repeat(48);
    let mut child = spawn_hifs_mcp_http(&fx, &[], &[("HIFS_MCP_HTTP_TOKEN", token.as_str())]);
    let mut reader = BufReader::new(child.stderr.take().unwrap());
    let lines = read_stderr_until(&mut reader, |line| line.contains("hifs mcp listening on"));
    assert!(
        lines
            .iter()
            .all(|line| !line.contains("mcp_http_listening")),
        "an env token must not be echoed: {lines:?}"
    );
    assert!(
        lines.iter().all(|line| !line.contains(&token)),
        "an env token must not be echoed: {lines:?}"
    );
    let url = lines.last().unwrap().split_whitespace().last().unwrap();
    let port = mcp_http_port(url);
    let allowed = hifishifter_mcp::server::probe_local_initialize(
        port,
        Some(&token),
        std::time::Duration::from_secs(5),
    );
    assert_eq!(allowed["ok"], true, "{allowed}");
    let missing = hifishifter_mcp::server::probe_local_initialize(
        port,
        None,
        std::time::Duration::from_secs(5),
    );
    assert_eq!(missing["code"], "MCP_UNAUTHORIZED", "{missing}");
    let _ = child.kill();
    let _ = child.wait();
}

#[test]
fn mcp_http_token_file_errors_are_structured() {
    let fx = Fx::new();
    let missing = fx.s("missing.token");
    let out = fx.run(&[
        "mcp",
        "--http",
        "127.0.0.1:0",
        "--http-token-file",
        &missing,
    ]);
    assert_eq!(out.status, 2, "{}", out.stdout);
    assert_eq!(out.json()["code"], "INVALID_ARGUMENT");
    assert_eq!(out.json()["details"]["reason"], "http_token_unreadable");

    let short = fx.write("short.token", "too-short\n");
    let out = fx.run(&["mcp", "--http", "127.0.0.1:0", "--http-token-file", &short]);
    assert_eq!(out.status, 2, "{}", out.stdout);
    assert_eq!(out.json()["code"], "INVALID_ARGUMENT");
    assert_eq!(out.json()["details"]["reason"], "http_token_too_short");
}

// ---------------------------------------------------------------- AC-26 guide cli

#[test]
fn guide_cli_prints_the_manual() {
    let fx = Fx::new();
    let out = fx.run(&["guide", "cli"]);
    assert_eq!(out.status, 0);
    assert!(out.stdout.contains("Headless CLI"));
    assert!(out.stdout.contains("5 分钟"));
    let topics = fx.run(&["guide"]);
    assert!(topics.stdout.contains("cli"));
}

// ---------------------------------------------------------------- AC-03 exit codes

#[test]
fn exit_code_classes_have_fixtures() {
    let fx = Fx::new();
    let project = project_with_clip(&fx);

    let ok = fx.run(&["version"]);
    assert_eq!(ok.status, 0);

    let usage = fx.run(&["query"]);
    assert_eq!(usage.status, 2);

    // 3: verify fails on a missing file.
    let manifest = fx.write(
        "outputs.json",
        &json!({"schema": "hifs-headless-outputs/1", "outputs": [{"path": fx.s("missing.wav"), "sha256": "00"}]}).to_string(),
    );
    let validation = fx.run(&["verify", &manifest]);
    assert_eq!(validation.status, 3);

    // 4: a stale expected revision.
    let ops = fx.write(
        "ops.json",
        r#"[{"kind":"create_track","client_id":"x","name":"X"}]"#,
    );
    let conflict = fx.run(&[
        "edit",
        &project,
        "--operations",
        &ops,
        "--dry-run",
        "--expected-revision",
        "hifs1:0000000000000000",
    ]);
    assert_eq!(conflict.status, 4);

    // 5: unknown clip.
    let not_found = fx.run(&[
        "query",
        &project,
        "--kind",
        "midi_take",
        "--clip-id",
        "nope",
    ]);
    assert_eq!(not_found.status, 5);
    assert_eq!(not_found.json()["code"], "CLIP_NOT_FOUND");

    // 6: batch with a failing job.
    let batch = fx.write(
        "batch.json",
        &json!({"schema": "hifs-headless-batch/1", "jobs": [{"id": "a", "steps": [{"tool": "hfs_nope", "arguments": {}}]}]}).to_string(),
    );
    let partial = fx.run(&["batch", &batch]);
    assert_eq!(partial.status, 6);

    // 7: a capability only the GUI App MCP has.
    let unsupported = fx.run(&["tool", "call", "hfs_editor_view"]);
    assert_eq!(unsupported.status, 7);
    assert_eq!(
        unsupported.json()["code"],
        "MCP_HOST_CAPABILITY_UNAVAILABLE"
    );

    // 8: no normal CLI path produces an internal error, so the class is pinned
    // through describe's error_code_details.
    let describe = fx.run(&["describe"]).json();
    let details = describe["result"]["error_code_details"].as_array().unwrap();
    let internal = details
        .iter()
        .find(|detail| detail["code"] == "INTERNAL_ERROR")
        .unwrap();
    assert_eq!(internal["exit_class"], 8);
}

#[test]
fn preflight_error_codes_and_exit_classes_agree_with_describe() {
    let fx = Fx::new();
    let describe = fx.run(&["describe"]).json();
    let details = describe["result"]["error_code_details"]
        .as_array()
        .unwrap()
        .clone();
    let class_of = |code: &str| -> i64 {
        details
            .iter()
            .find(|detail| detail["code"] == code)
            .unwrap_or_else(|| panic!("describe.error_code_details lacks {code}"))["exit_class"]
            .as_i64()
            .unwrap()
    };

    let blocked = json!({
        "schema": "hifs-headless-batch/1",
        "jobs": [{
            "id": "blocked",
            "project": {"kind": "scratch", "name": "preflight"},
            "steps": [{"tool": "hfs_edit", "arguments": {"operations": [
                {"kind": "create_track", "client_id": "voice", "name": "Voice"},
                {"kind": "transform_curve", "track_id": "voice", "param": "formant_shift_cents",
                 "start_sec": 0.0, "end_sec": 0.1, "transform": {"mode": "set", "value": 0.0}}
            ]}}]
        }]
    });
    let blocked_path = fx.write("blocked-class.json", &blocked.to_string());
    let blocked_out = fx.run(&["batch", &blocked_path, "--check"]);
    assert_eq!(blocked_out.json()["code"], "PREFLIGHT_BLOCKED");
    assert_eq!(blocked_out.status as i64, class_of("PREFLIGHT_BLOCKED"));

    let incomplete = json!({
        "schema": "hifs-headless-batch/1",
        "jobs": [{
            "id": "incomplete",
            "project": {"kind": "scratch", "name": "preflight"},
            "steps": [{"tool": "hfs_render_preview", "arguments": {"start_sec": 0.0, "end_sec": 1.0}}]
        }]
    });
    let incomplete_path = fx.write("incomplete-class.json", &incomplete.to_string());
    let incomplete_out = fx.run(&["batch", &incomplete_path, "--check"]);
    assert_eq!(incomplete_out.json()["code"], "PREFLIGHT_INCOMPLETE");
    assert_eq!(
        incomplete_out.status as i64,
        class_of("PREFLIGHT_INCOMPLETE")
    );
    assert_eq!(incomplete_out.status, 4);

    let passed = json!({
        "schema": "hifs-headless-batch/1",
        "jobs": [{
            "id": "passed",
            "project": {"kind": "scratch", "name": "preflight"},
            "steps": [{"tool": "hfs_edit", "arguments": {"operations": [
                {"kind": "create_track", "client_id": "voice", "name": "Voice"}
            ]}}]
        }]
    });
    let passed_path = fx.write("passed-class.json", &passed.to_string());
    let passed_out = fx.run(&["batch", &passed_path, "--check"]);
    assert_eq!(passed_out.status, 0, "{}", passed_out.stdout);
    assert!(passed_out.json().get("code").is_none());
}

// ---------------------------------------------------------------- AC-04 timeout

#[test]
fn timeout_cancels_a_long_render() {
    let fx = Fx::new();
    let project = new_project(&fx, "long", 600.0);
    write_sine_wav_sr(&fx.p("long.wav"), 600.0, 8000);
    let ops = json!([
        {"kind": "create_track", "client_id": "v", "name": "V"},
        {"kind": "import_clip", "client_id": "c", "track_id": "v", "path": fx.s("long.wav"), "start_sec": 0.0}
    ]);
    let ops_path = fx.write("ops.json", &ops.to_string());
    let edited = fx.run(&["edit", &project, "--operations", &ops_path, "--save"]);
    assert_eq!(edited.status, 0, "{}", edited.stdout);

    let out_wav = fx.s("long-out.wav");
    let started = std::time::Instant::now();
    let out = fx.run(&[
        "--timeout",
        "1",
        "render",
        &project,
        "--tracks",
        "all",
        "--output",
        &out_wav,
    ]);
    let elapsed = started.elapsed();
    assert_eq!(out.status, 1, "{}", out.stdout);
    let value = out.json();
    assert_eq!(value["code"], "MCP_CANCELLED");
    assert_eq!(value["details"]["reason"], "timeout");
    assert_eq!(value["details"]["timeout_secs"], 1);
    assert!(
        elapsed.as_secs_f64() < 30.0,
        "timeout did not stop the render: {elapsed:?}"
    );
    assert!(
        !Path::new(&out_wav).exists(),
        "a cancelled export must not leave a partial output"
    );
}

// ---------------------------------------------------------------- AC-21 consistency

#[test]
fn query_help_possible_values_match_describe() {
    let fx = Fx::new();
    let help = fx.run(&["query", "--help"]).stdout;
    let describe = fx.run(&["describe"]).json();
    let kinds = describe["result"]["query_kinds"].as_array().unwrap();
    assert_eq!(kinds.len(), 18);
    for kind in kinds {
        let name = kind.as_str().unwrap();
        assert!(
            help.contains(name),
            "query --help is missing query kind {name}"
        );
    }
    let operations = describe["result"]["operations"].as_array().unwrap();
    assert_eq!(operations.len(), 47);
    let detail = fx
        .run(&["describe", "--operation", "transform_curve"])
        .json();
    assert_eq!(detail["result"]["name"], "transform_curve");
}

// ---------------------------------------------------------------- read-only project root

#[test]
fn project_outside_the_workspace_is_still_readable() {
    let fx = Fx::new();
    let other = tempfile::tempdir().unwrap();
    let project = other
        .path()
        .join("other.hshp")
        .to_string_lossy()
        .to_string();
    let created = fx.run(&["project", "new", &project, "--name", "other"]);
    assert_eq!(created.status, 0, "{}", created.stdout);

    // The project directory is only a read root; query still works from a
    // different workspace (cwd), because add_project_root grants read access.
    let out = fx.run(&["query", &project, "--kind", "timeline"]);
    assert_eq!(out.status, 0, "{}", out.stdout);
}

// ---------------------------------------------------------------- five-locale CLI copy

#[test]
fn cli_help_and_hints_follow_the_selected_locale() {
    let fx = Fx::new();
    for (locale, label) in [
        ("zh-CN", "示例:"),
        ("zh-TW", "範例:"),
        ("en-US", "Examples:"),
        ("ja-JP", "例:"),
        ("ko-KR", "예:"),
    ] {
        let out = fx.run(&["--lang", locale, "query", "--help"]);
        assert_eq!(out.status, 0, "{locale}: {}", out.stderr);
        assert!(
            out.stdout.contains(label),
            "{locale} help has no localized example label"
        );
        assert!(
            out.stdout.contains("--lang <LOCALE>") || locale == "zh-CN",
            "{locale} help should show the global --lang flag"
        );
        for key in hifishifter_headless::cli_i18n::catalog_keys(
            hifishifter_headless::cli_i18n::Locale::ZhCn,
        ) {
            assert!(
                !out.stdout.contains(key),
                "{locale} query help leaks message key {key}"
            );
        }
        let top = fx.run(&["--lang", locale, "--help"]);
        assert_eq!(top.status, 0, "{locale}: {}", top.stderr);
        for key in hifishifter_headless::cli_i18n::catalog_keys(
            hifishifter_headless::cli_i18n::Locale::ZhCn,
        ) {
            assert!(
                !top.stdout.contains(key),
                "{locale} top-level help leaks message key {key}"
            );
        }
    }

    let english = fx.run(&["--lang", "en-US", "describe", "--operation", "nope"]);
    assert_eq!(english.status, 2);
    let value = english.json();
    assert_eq!(value["code"], "INVALID_ARGUMENT");
    assert!(
        value["hint"]
            .as_str()
            .unwrap_or("")
            .contains("Unknown operation kind 'nope'"),
        "hint was not localized: {}",
        value["hint"]
    );
    assert!(!value["hint"].as_str().unwrap_or("").contains("未知"));
    let japanese_hint = fx.run(&["--lang", "ja-JP", "describe", "--operation", "nope"]);
    assert!(
        japanese_hint.json()["hint"]
            .as_str()
            .unwrap_or("")
            .contains("不明な operation kind"),
        "{}",
        japanese_hint.stdout
    );

    let japanese = fx.run(&["--lang", "ja-JP", "describe"]);
    assert_eq!(japanese.json()["result"]["locale"], "ja-JP");
}

// ---------------------------------------------------------------- shell completions

#[test]
fn shell_completions_are_generated_from_the_command_tree() {
    let fx = Fx::new();
    for shell in ["bash", "zsh", "powershell", "fish"] {
        let out = fx.run(&["completions", shell]);
        assert_eq!(out.status, 0, "{shell}: {}", out.stderr);
        assert!(
            out.stdout.contains("__complete"),
            "{shell} script must call the hidden completer"
        );
        assert!(
            !out.stdout.contains("\"schema\""),
            "{shell} output must be a script, not an envelope"
        );
    }

    let subcommands = fx.run(&["__complete", "que"]);
    assert_eq!(subcommands.status, 0);
    assert!(subcommands.stdout.lines().any(|line| line == "query"));

    let flags = fx.run(&["__complete", "query", "--k"]);
    assert!(
        flags.stdout.lines().any(|line| line == "--kind"),
        "{}",
        flags.stdout
    );
}

// ---------------------------------------------------------------- log level and progress

#[test]
fn log_level_writes_json_lines_to_stderr_only() {
    let fx = Fx::new();
    let out = fx.run(&["--log-level", "medium", "describe"]);
    assert_eq!(out.status, 0);
    assert!(
        serde_json::from_str::<Value>(&out.stdout).is_ok(),
        "stdout must stay one JSON envelope"
    );
    assert!(
        out.stderr
            .lines()
            .any(|line| line.contains("\"level\":\"info\"")),
        "info log line missing: {:?}",
        out.stderr
    );

    let quiet = fx.run(&["--log-level", "off", "describe"]);
    assert_eq!(quiet.status, 0);
    assert!(
        !quiet.stderr.contains("\"level\""),
        "off must silence logs: {:?}",
        quiet.stderr
    );
}

#[test]
fn file_log_uses_the_shared_format_banner_and_footer() {
    let fx = Fx::new();
    let out = fx.run(&["--log-level", "medium", "version"]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let log = std::fs::read_to_string(fx.logs.path().join("hifs.log")).unwrap();
    assert!(log.contains("==== HiFiShifter CLI v"), "{log}");
    assert!(log.contains("log started at"), "{log}");
    assert!(
        log.contains("session=") && log.contains("verbosity=medium") && log.contains("source=cli"),
        "{log}"
    );
    assert!(
        log.contains("[INFO ] hifishifter_headless::cli_log: hifs v"),
        "the CLI startup line must use the shared record format: {log}"
    );
    assert!(log.contains("==== HiFiShifter session "), "{log}");
    assert!(log.contains("reason=exit"), "{log}");
}

#[test]
fn log_level_off_creates_no_file_and_log_file_overrides_are_honoured() {
    let fx = Fx::new();
    let out = fx.run(&["--log-level", "off", "version"]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    assert!(
        std::fs::read_dir(fx.logs.path()).unwrap().next().is_none(),
        "--log-level off must not create any log file"
    );

    let fx = Fx::new();
    let custom = fx.s("custom-hifs.log");
    let out = fx.run(&[
        "--log-level",
        "medium",
        "--log-file",
        custom.as_str(),
        "version",
    ]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    assert!(std::fs::read_to_string(&custom)
        .unwrap()
        .contains("log started at"));
    assert!(!fx.logs.path().join("hifs.log").exists());

    let fx = Fx::new();
    let out = fx.run(&["--log-level", "medium", "--log-file=-", "version"]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    assert!(!fx.logs.path().join("hifs.log").exists());
    assert!(
        !out.stderr.is_empty(),
        "stderr JSON Lines must stay enabled"
    );
}

#[test]
fn version_and_describe_report_commit_identity() {
    let fx = Fx::new();
    let value = fx.run(&["version"]).json();
    let result = &value["result"];
    assert!(result.get("commit").is_some(), "{value}");
    assert!(result.get("commitShort").is_some(), "{value}");
    assert!(result["dirty"].is_boolean(), "{value}");
    if let (Some(full), Some(short)) = (result["commit"].as_str(), result["commitShort"].as_str()) {
        assert!(full.starts_with(short), "{value}");
    }
    let describe = fx.run(&["describe"]).json();
    assert_eq!(describe["result"]["commitShort"], result["commitShort"]);
    let text = fx.run(&["--version"]);
    assert_eq!(text.status, 0);
    assert!(
        text.stdout.contains(env!("CARGO_PKG_VERSION")),
        "{}",
        text.stdout
    );
    if let Some(short) = result["commitShort"].as_str() {
        assert!(text.stdout.contains(short), "{}", text.stdout);
    }
}

#[test]
fn progress_events_are_json_lines_on_stderr() {
    let fx = Fx::new();
    let out = fx.run(&["--progress", "stderr", "describe"]);
    assert_eq!(out.status, 0);
    let events: Vec<Value> = out
        .stderr
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .filter(|value| value["event"].is_string())
        .collect();
    assert!(
        events.iter().any(|event| event["event"] == "start"),
        "{:?}",
        out.stderr
    );
    assert!(
        events.iter().any(|event| event["event"] == "finish"),
        "{:?}",
        out.stderr
    );
    assert!(serde_json::from_str::<Value>(&out.stdout).is_ok());
}

// ---------------------------------------------------------------- agent contract preflight

fn track_id_by_name(fx: &Fx, project: &str, name: &str) -> String {
    let tracks = fx.run(&["query", project, "--kind", "tracks"]).json();
    tracks["result"]["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|track| track["name"] == name)
        .unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string()
}

#[test]
fn dry_run_reports_preflight_and_compose_remedy_is_executable() {
    let fx = Fx::new();
    let project = project_with_clip(&fx);
    let track_id = track_id_by_name(&fx, &project, "Voice");
    let original = json!([{
        "kind": "transform_curve",
        "track_id": track_id,
        "param": "formant_shift_cents",
        "start_sec": 0.0,
        "end_sec": 0.1,
        "transform": {"mode": "set", "value": 0.0}
    }]);
    let ops = fx.write("ops.json", &original.to_string());
    let out = fx.run(&["edit", &project, "--operations", &ops, "--dry-run"]);
    assert_eq!(out.status, 4, "{}", out.stdout);
    let value = out.json();
    assert_eq!(value["code"], "PARAM_DISABLED", "{}", value);
    let details = &value["details"];
    assert_eq!(details["reason"], "compose_disabled", "{}", value);
    let remedies = details["remedies"].as_array().expect("remedies array");
    assert!(!remedies.is_empty());
    let remedy = &remedies[0];
    assert_eq!(remedy["kind"], "insert_operations_before");
    assert_eq!(remedy["operation_index"], 0);
    assert_eq!(remedy["requires_user_confirmation"], false);
    let repair = remedy["operations"].as_array().unwrap();
    assert_eq!(repair.len(), 1);
    assert_eq!(repair[0]["kind"], "patch_track");
    assert_eq!(repair[0]["track_id"], track_id);
    assert_eq!(repair[0]["patch"]["compose_enabled"], true);

    let mut fixed: Vec<Value> = repair.clone();
    fixed.extend(original.as_array().unwrap().clone());
    let fixed_path = fx.write("fixed.json", &json!(fixed).to_string());
    let ok = fx.run(&["edit", &project, "--operations", &fixed_path, "--dry-run"]);
    assert_eq!(ok.status, 0, "{}", ok.stdout);
    let value = ok.json();
    assert_eq!(value["result"]["dry_run"], true);
    assert_eq!(value["result"]["preflight"]["mode"], "semantic_preflight");
    assert_eq!(value["result"]["preflight"]["verdict"], "passed");
    assert_eq!(value["result"]["preflight"]["action"], "execute");
    assert_eq!(value["result"]["preflight"]["checked_steps"], 1);
    assert_eq!(value["result"]["preflight"]["unverified_steps"], json!([]));
    let executed = fx.run(&["edit", &project, "--operations", &fixed_path, "--save"]);
    assert_eq!(executed.status, 0, "{}", executed.stdout);
    assert_eq!(executed.json()["ok"], true);
}

#[test]
fn batch_check_blocks_compose_disabled_and_passes_after_remedy() {
    let fx = Fx::new();
    let operations = json!([
        {"kind": "create_track", "client_id": "voice", "name": "Voice"},
        {"kind": "transform_curve", "track_id": "voice", "param": "formant_shift_cents",
         "start_sec": 0.0, "end_sec": 0.1, "transform": {"mode": "set", "value": 0.0}}
    ]);
    let manifest = json!({
        "schema": "hifs-headless-batch/1",
        "jobs": [{
            "id": "preflight",
            "project": {"kind": "scratch", "name": "preflight"},
            "steps": [{"tool": "hfs_edit", "arguments": {"operations": operations}}]
        }]
    });
    let path = fx.write("blocked.json", &manifest.to_string());
    let out = fx.run(&["batch", &path, "--check"]);
    assert_eq!(out.status, 4, "{}", out.stdout);
    let value = out.json();
    assert_eq!(value["ok"], false);
    assert_eq!(value["code"], "PREFLIGHT_BLOCKED");
    let result = &value["result"];
    assert_eq!(result["preflight"]["verdict"], "blocked");
    assert_eq!(result["preflight"]["action"], "fix_first");
    assert_eq!(result["preflight"]["checked_steps"], 1);
    assert_eq!(result["jobs"][0]["ok"], false);
    assert_eq!(result["jobs"][0]["steps"][0]["ok"], false);
    assert_eq!(result["jobs"][0]["steps"][0]["verdict"], "blocked");
    let error = &result["errors"][0];
    assert_eq!(error["code"], "PARAM_DISABLED", "{}", value);
    assert_eq!(error["details"]["reason"], "compose_disabled");
    assert_eq!(error["details"]["step"], 0);
    let remedy = &error["details"]["remedies"][0];
    assert_eq!(remedy["kind"], "insert_operations_before");
    assert_eq!(remedy["operation_index"], 1);
    let repair = remedy["operations"].as_array().unwrap();
    assert_eq!(repair[0]["kind"], "patch_track");
    // A scratch project generates random IDs. The remedy must use the
    // request's client alias so it is valid again in a fresh execution.
    assert_eq!(repair[0]["track_id"], "voice");
    assert_eq!(repair[0]["patch"]["compose_enabled"], true);

    let mut fixed_operations = operations.as_array().unwrap().clone();
    let index = remedy["operation_index"].as_u64().unwrap() as usize;
    fixed_operations.splice(index..index, repair.clone());
    let fixed_manifest = json!({
        "schema": "hifs-headless-batch/1",
        "jobs": [{
            "id": "preflight",
            "project": {"kind": "scratch", "name": "preflight"},
            "steps": [{"tool": "hfs_edit", "arguments": {"operations": fixed_operations}}]
        }]
    });
    let fixed_path = fx.write("fixed.json", &fixed_manifest.to_string());
    let checked = fx.run(&["batch", &fixed_path, "--check"]);
    assert_eq!(checked.status, 0, "{}", checked.stdout);
    let value = checked.json();
    assert_eq!(value["result"]["preflight"]["verdict"], "passed");
    assert_eq!(value["result"]["preflight"]["action"], "execute");
    assert_eq!(value["result"]["preflight"]["checked_steps"], 1);
    assert_eq!(value["result"]["jobs"][0]["steps"][0]["verdict"], "passed");

    let executed = fx.run(&["batch", &fixed_path]);
    assert_eq!(executed.status, 0, "{}", executed.stdout);
    assert_eq!(executed.json()["result"]["ok"], true);
}

#[test]
fn batch_check_is_incomplete_for_unverified_steps_and_has_no_side_effects() {
    let fx = Fx::new();
    let manifest = json!({
        "schema": "hifs-headless-batch/1",
        "jobs": [{
            "id": "render",
            "project": {"kind": "scratch", "name": "preflight"},
            "steps": [
                {"tool": "hfs_edit", "arguments": {"operations": [
                    {"kind": "create_track", "client_id": "voice", "name": "Voice"}
                ]}},
                {"tool": "hfs_render_preview", "arguments": {"start_sec": 0.0, "end_sec": 1.0}}
            ]
        }]
    });
    let path = fx.write("render.json", &manifest.to_string());
    let before = directory_snapshot(fx.dir.path());
    let out = fx.run(&["batch", &path, "--check"]);
    assert_eq!(out.status, 4, "{}", out.stdout);
    let value = out.json();
    assert_eq!(value["ok"], false);
    assert_eq!(value["code"], "PREFLIGHT_INCOMPLETE");
    let result = &value["result"];
    assert_eq!(result["preflight"]["verdict"], "incomplete");
    assert_eq!(result["preflight"]["action"], "execute_and_verify");
    assert_eq!(result["preflight"]["checked_steps"], 1);
    assert_eq!(result["preflight"]["unverified_steps"][0]["step"], 1);
    assert_eq!(
        result["preflight"]["unverified_steps"][0]["reason"],
        "external_side_effect_not_simulated"
    );
    let step = &result["jobs"][0]["steps"][1];
    assert_eq!(step["ok"], false);
    assert_eq!(step["verdict"], "incomplete");
    assert_eq!(step["checked"], false);
    assert_eq!(step["simulated"], false);
    assert!(result["errors"].as_array().unwrap().is_empty());
    let after = directory_snapshot(fx.dir.path());
    assert_eq!(before, after, "--check must not create or change any file");
}

#[test]
fn batch_check_summary_counts_verdicts_and_caps_errors() {
    let fx = Fx::new();
    let mut jobs = Vec::new();
    for index in 0..10 {
        jobs.push(json!({
            "id": format!("pass-{index}"),
            "project": {"kind": "scratch", "name": "pass"},
            "steps": [{"tool": "hfs_edit", "arguments": {"operations": [
                {"kind": "create_track", "client_id": "voice", "name": "Voice"}
            ]}}]
        }));
        jobs.push(json!({
            "id": format!("blocked-{index}"),
            "project": {"kind": "scratch", "name": "blocked"},
            "steps": [{"tool": "hfs_edit", "arguments": {"operations": [
                {"kind": "create_track", "client_id": "voice", "name": "Voice"},
                {"kind": "transform_curve", "track_id": "voice", "param": "formant_shift_cents",
                 "start_sec": 0.0, "end_sec": 0.1, "transform": {"mode": "set", "value": 0.0}}
            ]}}]
        }));
    }
    let manifest = json!({"schema": "hifs-headless-batch/1", "jobs": jobs});
    let path = fx.write("summary.json", &manifest.to_string());

    let out = fx.run(&["batch", &path, "--check", "--summary"]);
    assert_eq!(out.status, 4, "{}", out.stdout);
    let value = out.json();
    assert_eq!(value["code"], "PREFLIGHT_BLOCKED");
    let result = &value["result"];
    assert_eq!(result["summary"]["jobs"], 20);
    assert_eq!(result["summary"]["errors"], 10);
    assert_eq!(
        result["summary"]["job_verdicts"],
        json!({"passed": 10, "blocked": 10, "incomplete": 0})
    );
    assert_eq!(
        result["summary"]["step_verdicts"],
        json!({"passed": 10, "blocked": 10, "incomplete": 0})
    );
    assert_eq!(result["summary"]["checked_steps"], 20);
    assert_eq!(result["summary"]["unverified_by_reason"], json!({}));
    assert!(
        result.get("jobs").is_none(),
        "summary mode drops jobs[]: {value}"
    );
    assert!(result["preflight"].get("unverified_steps").is_none());
    assert_eq!(result["errors"].as_array().unwrap().len(), 10);

    let capped = fx.run(&["batch", &path, "--check", "--max-errors", "1"]);
    assert_eq!(capped.status, 4, "{}", capped.stdout);
    let capped_value = capped.json();
    assert_eq!(
        capped_value["result"]["errors"].as_array().unwrap().len(),
        1
    );
    assert_eq!(capped_value["result"]["errors_truncated"], true);
    assert_eq!(capped_value["result"]["errors_total"], 10);
    assert_eq!(capped_value["result"]["summary"]["errors"], 10);

    let usage = fx.run(&["batch", &path, "--summary"]);
    assert_eq!(usage.status, 2, "{}", usage.stdout);
}

#[test]
fn batch_check_jobs_four_matches_jobs_one() {
    let fx = Fx::new();
    let mut jobs = Vec::new();
    for index in 0..12 {
        jobs.push(json!({
            "id": format!("pass-{index}"),
            "project": {"kind": "scratch", "name": "pass"},
            "steps": [{"tool": "hfs_edit", "arguments": {"operations": [
                {"kind": "create_track", "client_id": "voice", "name": "Voice"}
            ]}}]
        }));
    }
    for index in 0..4 {
        jobs.push(json!({
            "id": format!("blocked-{index}"),
            "project": {"kind": "scratch", "name": "blocked"},
            "steps": [{"tool": "hfs_edit", "arguments": {"operations": [
                {"kind": "create_track", "client_id": "voice", "name": "Voice"},
                {"kind": "transform_curve", "track_id": "voice", "param": "formant_shift_cents",
                 "start_sec": 0.0, "end_sec": 0.1, "transform": {"mode": "set", "value": 0.0}}
            ]}}]
        }));
    }
    let manifest = json!({"schema": "hifs-headless-batch/1", "jobs": jobs});
    let path = fx.write("check-jobs.json", &manifest.to_string());

    let one = fx.run(&["batch", &path, "--check", "--jobs", "1"]);
    let four = fx.run(&["batch", &path, "--check", "--jobs", "4"]);
    assert_eq!(one.status, 4, "{}", one.stdout);
    assert_eq!(four.status, 4, "{}", four.stdout);
    let one_value = one.json();
    let four_value = four.json();
    assert_eq!(four_value["code"], "PREFLIGHT_BLOCKED");
    assert_eq!(
        one_value["result"]["summary"],
        four_value["result"]["summary"]
    );
    assert_eq!(
        one_value["result"]["preflight"],
        four_value["result"]["preflight"]
    );
    assert_eq!(one_value["result"]["errors"].as_array().unwrap().len(), 4);
    assert_eq!(four_value["result"]["errors"].as_array().unwrap().len(), 4);
    let skeleton = |result: &Value| -> Vec<(String, String)> {
        result["jobs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|job| {
                (
                    job["id"].as_str().unwrap().to_string(),
                    job["verdict"].as_str().unwrap().to_string(),
                )
            })
            .collect()
    };
    assert_eq!(
        skeleton(&one_value["result"]),
        skeleton(&four_value["result"])
    );
    let result = &four_value["result"];
    assert_eq!(
        result["summary"]["job_verdicts"],
        json!({"passed": 12, "blocked": 4, "incomplete": 0})
    );
    assert_eq!(result["summary"]["skipped_jobs"], 0);
    let ids: Vec<_> = result["jobs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|job| job["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids[0], "pass-0");
    assert_eq!(ids[12], "blocked-0");
    assert_eq!(ids[15], "blocked-3");
}

#[test]
fn batch_check_fail_fast_marks_skipped_jobs() {
    let fx = Fx::new();
    let manifest = json!({
        "schema": "hifs-headless-batch/1",
        "jobs": [
            {
                "id": "blocked",
                "project": {"kind": "scratch", "name": "blocked"},
                "steps": [{"tool": "hfs_edit", "arguments": {"operations": [
                    {"kind": "create_track", "client_id": "voice", "name": "Voice"},
                    {"kind": "transform_curve", "track_id": "voice", "param": "formant_shift_cents",
                     "start_sec": 0.0, "end_sec": 0.1, "transform": {"mode": "set", "value": 0.0}}
                ]}}]
            },
            {
                "id": "after",
                "project": {"kind": "scratch", "name": "after"},
                "steps": [{"tool": "hfs_edit", "arguments": {"operations": [
                    {"kind": "create_track", "client_id": "voice", "name": "Voice"}
                ]}}]
            }
        ]
    });
    let path = fx.write("check-fail-fast.json", &manifest.to_string());

    let out = fx.run(&["batch", &path, "--check", "--fail-fast"]);
    assert_eq!(out.status, 4, "{}", out.stdout);
    let value = out.json();
    let result = &value["result"];
    assert_eq!(result["summary"]["skipped_jobs"], 1);
    assert_eq!(
        result["summary"]["job_verdicts"],
        json!({"passed": 0, "blocked": 1, "incomplete": 1})
    );
    let jobs = result["jobs"].as_array().unwrap();
    assert_eq!(jobs.len(), 2);
    assert_eq!(jobs[0]["verdict"], "blocked");
    assert_eq!(jobs[1]["skipped"], true);
    assert_eq!(jobs[1]["reason"], "stopped_after_fail_fast");
    assert_eq!(jobs[1]["verdict"], "incomplete");
    assert_eq!(result["preflight"]["verdict"], "blocked");

    let all = fx.run(&["batch", &path, "--check"]);
    assert_eq!(all.status, 4, "{}", all.stdout);
    let all_value = all.json();
    assert_eq!(
        all_value["result"]["summary"]["job_verdicts"],
        json!({"passed": 1, "blocked": 1, "incomplete": 0})
    );
    assert_eq!(all_value["result"]["summary"]["skipped_jobs"], 0);
}

#[test]
fn batch_check_summary_of_a_thousand_jobs_stays_small() {
    let fx = Fx::new();
    let project = new_project(&fx, "bulk", 2.0);
    let jobs: Vec<Value> = (0..1000)
        .map(|index| {
            json!({
                "id": format!("job-{index}"),
                "project": {"kind": "open", "path": project},
                "steps": [
                    {"tool": "hfs_edit", "save_as": "edit", "arguments": {"operations": [
                        {"kind": "create_track", "client_id": "voice", "name": "Voice"}
                    ]}},
                    {"tool": "hfs_export_audio", "arguments": {
                        "track_ids": "{{edit.created_track_ids}}", "start_sec": 0.0, "end_sec": 1.0,
                        "output_path": format!("out-{index}.wav"), "apply_pitch_edit": false
                    }}
                ]
            })
        })
        .collect();
    let manifest = json!({"schema": "hifs-headless-batch/1", "jobs": jobs});
    let path = fx.write("bulk.json", &manifest.to_string());

    let out = fx.run(&["batch", &path, "--check", "--summary"]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    assert_eq!(out.json()["ok"], true);
    assert!(
        out.stdout.len() < 8 * 1024,
        "--check --summary for 1000 jobs is {} bytes",
        out.stdout.len()
    );
    let value = out.json();
    let result = &value["result"];
    assert_eq!(result["summary"]["jobs"], 1000);
    assert_eq!(result["summary"]["checked_steps"], 1000);
    assert_eq!(result["summary"]["planned_steps"], 1000);
    assert_eq!(result["summary"]["assumed_steps"], 0);
    assert_eq!(result["summary"]["job_verdicts"]["passed"], 1000);
    assert_eq!(result["summary"]["step_verdicts"]["passed"], 2000);
    assert!(result.get("jobs").is_none());
    assert!(result["preflight"].get("unverified_steps").is_none());
    assert_eq!(result["preflight"]["verdict"], "passed");
    assert_eq!(result["preflight"]["action"], "execute");
}

/// A one-clip project whose pitch curve needs a processor render pass.
fn pitch_edited_project(fx: &Fx) -> (String, String) {
    let project = project_with_clip(fx);
    let track_id = track_id_by_name(fx, &project, "Voice");
    let operations = json!([
        {"kind": "patch_track", "track_id": track_id, "patch": {"compose_enabled": true}},
        {"kind": "transform_curve", "track_id": track_id, "param": "pitch",
         "start_sec": 0.0, "end_sec": 1.0,
         "transform": {"mode": "flatten_to_note", "target_midi": 60.0}}
    ]);
    let path = fx.write("pitch-edit.json", &operations.to_string());
    let out = fx.run(&["edit", &project, "--operations", &path, "--save"]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    (project, track_id)
}

#[test]
fn batch_check_plans_wait_ready_and_export_without_side_effects() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("tone.wav"), 1.0);
    let manifest = json!({
        "schema": "hifs-headless-batch/1",
        "workspace": fx.s("out"),
        "jobs": [{
            "id": "plan",
            "project": {"kind": "scratch", "name": "plan"},
            "input_audio": fx.s("tone.wav"),
            "steps": [
                {"tool": "hfs_edit", "save_as": "edit", "arguments": {"operations": [
                    {"kind": "create_track", "client_id": "voice", "name": "Voice"},
                    {"kind": "import_clip", "client_id": "clip", "track_id": "voice",
                     "path": "{{input.path}}", "start_sec": 0.0},
                    {"kind": "patch_track", "track_id": "voice", "patch": {"compose_enabled": true}},
                    {"kind": "transform_curve", "track_id": "voice", "param": "pitch",
                     "start_sec": 0.0, "end_sec": 1.0,
                     "transform": {"mode": "flatten_to_note", "target_midi": 60.0}}
                ]}},
                {"tool": "hfs_wait_ready", "arguments": {"targets": ["clip_render"]}},
                {"tool": "hfs_export_audio", "arguments": {
                    "track_ids": "{{edit.created_track_ids}}",
                    "start_sec": 0.0, "end_sec": 1.0,
                    "output_path": "out.wav"
                }}
            ]
        }]
    });
    let path = fx.write("plan.json", &manifest.to_string());
    let before = directory_snapshot(fx.dir.path());
    let out = fx.run(&["batch", &path, "--check"]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let value = out.json();
    assert_eq!(value["ok"], true);
    let result = &value["result"];
    let preflight = &result["preflight"];
    assert_eq!(preflight["verdict"], "passed");
    assert_eq!(preflight["action"], "execute");
    assert_eq!(preflight["checked_steps"], 1);
    assert_eq!(preflight["planned_steps"], 2);
    assert_eq!(preflight["assumed_steps"], 2);
    assert_eq!(preflight["unverified_steps"], json!([]));
    let steps = result["jobs"][0]["steps"].as_array().unwrap();
    assert_eq!(steps[1]["tool"], "hfs_wait_ready");
    assert_eq!(steps[1]["verdict"], "passed");
    assert_eq!(steps[1]["planned"], true);
    assert_eq!(steps[1]["assumed"], true);
    assert_eq!(steps[1]["assumptions"]["targets"], json!(["clip_render"]));
    assert_eq!(steps[2]["tool"], "hfs_export_audio");
    assert_eq!(steps[2]["verdict"], "passed");
    assert_eq!(steps[2]["planned"], true);
    assert_eq!(steps[2]["assumed"], true);
    assert_eq!(steps[2]["assumed_ready_targets"], json!(["clip_render"]));
    let plan = &steps[2]["plan"];
    assert_eq!(plan["format"], "wav");
    assert_eq!(plan["sample_rate"], 44100);
    assert_eq!(plan["frames"], 44100);
    assert!(plan["estimated_bytes"].as_u64().unwrap() > 0);
    assert_eq!(plan["start_sec"], 0.0);
    assert_eq!(plan["end_sec"], 1.0);
    assert_eq!(plan["overwrite"], false);
    assert!(plan["output_path"].as_str().unwrap().ends_with("out.wav"));
    assert_eq!(plan["track_ids"].as_array().unwrap().len(), 1);
    assert!(
        !fx.p("out").exists(),
        "--check must not create the output directory"
    );
    assert_eq!(
        directory_snapshot(fx.dir.path()),
        before,
        "--check must not write"
    );
}

#[test]
fn batch_check_blocks_export_when_render_is_not_ready() {
    let fx = Fx::new();
    let (project, track_id) = pitch_edited_project(&fx);
    let manifest = json!({
        "schema": "hifs-headless-batch/1",
        "workspace": fx.s("out"),
        "jobs": [{
            "id": "not-ready",
            "project": {"kind": "open", "path": project},
            "steps": [{"tool": "hfs_export_audio", "arguments": {
                "track_ids": [track_id], "start_sec": 0.0, "end_sec": 1.0, "output_path": "out.wav"
            }}]
        }]
    });
    let path = fx.write("not-ready.json", &manifest.to_string());
    let out = fx.run(&["batch", &path, "--check"]);
    assert_eq!(out.status, 4, "{}", out.stdout);
    let value = out.json();
    assert_eq!(value["code"], "PREFLIGHT_BLOCKED");
    let result = &value["result"];
    assert_eq!(result["preflight"]["verdict"], "blocked");
    assert_eq!(result["preflight"]["action"], "fix_first");
    assert_eq!(result["preflight"]["planned_steps"], 0);
    assert_eq!(result["errors"][0]["code"], "RENDER_NOT_READY");
    assert_eq!(
        result["errors"][0]["details"]["remedies"][0]["kind"],
        "wait_ready"
    );
    assert_eq!(result["jobs"][0]["steps"][0]["verdict"], "blocked");
    assert!(!fx.p("out").exists());

    let executed = fx.run(&["batch", &path]);
    assert_eq!(executed.status, 6, "{}", executed.stdout);
    assert_eq!(
        executed.json()["result"]["jobs"][0]["code"],
        "RENDER_NOT_READY"
    );
}

#[test]
fn batch_check_accepts_export_without_wait_ready_when_pitch_edit_is_off() {
    let fx = Fx::new();
    let (project, track_id) = pitch_edited_project(&fx);
    let manifest = json!({
        "schema": "hifs-headless-batch/1",
        "workspace": fx.s("out"),
        "jobs": [{
            "id": "pitch-off",
            "project": {"kind": "open", "path": project},
            "steps": [{"tool": "hfs_export_audio", "arguments": {
                "track_ids": [track_id], "start_sec": 0.0, "end_sec": 1.0,
                "output_path": "out.wav", "apply_pitch_edit": false
            }}]
        }]
    });
    let path = fx.write("pitch-off.json", &manifest.to_string());
    let out = fx.run(&["batch", &path, "--check"]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let value = out.json();
    assert_eq!(value["ok"], true);
    let result = &value["result"];
    assert_eq!(result["preflight"]["verdict"], "passed");
    assert_eq!(result["preflight"]["action"], "execute");
    assert_eq!(result["preflight"]["planned_steps"], 1);
    assert_eq!(result["preflight"]["assumed_steps"], 0);
    let step = &result["jobs"][0]["steps"][0];
    assert_eq!(step["verdict"], "passed");
    assert_eq!(step["planned"], true);
    assert_eq!(step["assumed"], false);
    assert_eq!(step["plan"]["apply_pitch_edit"], false);
    assert!(!fx.p("out").exists());
}

#[test]
fn batch_check_blocks_export_with_the_same_code_as_execution() {
    let fx = Fx::new();
    let project = project_with_clip(&fx);
    let track_id = track_id_by_name(&fx, &project, "Voice");
    let existing = fx.p("out/exists.wav");
    std::fs::create_dir_all(existing.parent().unwrap()).unwrap();
    std::fs::write(&existing, b"already here").unwrap();

    let cases = [
        ("overwrite", "exists.wav", 0.0, 1.0, "MCP_OVERWRITE_DENIED"),
        ("window", "fresh.wav", 1.0, 1.0, "INVALID_ARGUMENT"),
    ];
    for (name, output, start, end, expected) in cases {
        let manifest = json!({
            "schema": "hifs-headless-batch/1",
            "workspace": fx.s("out"),
            "jobs": [{
                "id": name,
                "project": {"kind": "open", "path": project},
                "steps": [{"tool": "hfs_export_audio", "arguments": {
                    "track_ids": [track_id], "start_sec": start, "end_sec": end, "output_path": output
                }}]
            }]
        });
        let path = fx.write(&format!("{name}.json"), &manifest.to_string());
        let checked = fx.run(&["batch", &path, "--check"]);
        assert_eq!(checked.status, 4, "{name}: {}", checked.stdout);
        let value = checked.json();
        assert_eq!(value["code"], "PREFLIGHT_BLOCKED", "{name}");
        assert_eq!(value["result"]["errors"][0]["code"], expected, "{name}");
        assert_eq!(value["result"]["preflight"]["verdict"], "blocked", "{name}");
        assert_eq!(
            value["result"]["preflight"]["action"], "fix_first",
            "{name}"
        );
        assert_eq!(
            value["result"]["jobs"][0]["steps"][0]["verdict"], "blocked",
            "{name}"
        );

        let executed = fx.run(&["batch", &path]);
        assert_eq!(executed.status, 6, "{name}: {}", executed.stdout);
        assert_eq!(
            executed.json()["result"]["jobs"][0]["code"],
            expected,
            "{name}"
        );
    }
}

#[test]
fn batch_check_binds_a_previous_edit_revision_to_later_steps() {
    let fx = Fx::new();
    let manifest = json!({
        "schema": "hifs-headless-batch/1",
        "jobs": [{
            "id": "sequence",
            "project": {"kind": "scratch", "name": "preflight"},
            "steps": [
                {"tool": "hfs_edit", "save_as": "first", "arguments": {"operations": [
                    {"kind": "create_track", "client_id": "voice", "name": "Voice"}
                ]}},
                {"tool": "hfs_edit", "arguments": {
                    "expected_revision": "{{first.revision}}",
                    "operations": [{"kind": "create_track", "client_id": "harmony", "name": "Harmony"}]
                }}
            ]
        }]
    });
    let path = fx.write("sequence.json", &manifest.to_string());
    let out = fx.run(&["batch", &path, "--check"]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let value = out.json();
    assert_eq!(value["result"]["preflight"]["verdict"], "passed");
    assert_eq!(value["result"]["preflight"]["checked_steps"], 2);
    assert_eq!(value["result"]["jobs"][0]["steps"][1]["verdict"], "passed");

    let executed = fx.run(&["batch", &path]);
    assert_eq!(executed.status, 0, "{}", executed.stdout);
    assert_eq!(executed.json()["result"]["ok"], true);
}

#[test]
fn capabilities_command_exposes_parameter_remedies_like_the_mcp_tool() {
    let fx = Fx::new();
    let project = project_with_clip(&fx);
    let track_id = track_id_by_name(&fx, &project, "Voice");
    let direct = fx.run(&["capabilities", &project, "--track", &track_id]);
    assert_eq!(direct.status, 0, "{}", direct.stdout);
    let direct_value = direct.json();
    assert_success_envelope(&direct_value, "capabilities");
    let tracks = direct_value["result"]["tracks"].as_array().unwrap();
    assert_eq!(tracks.len(), 1);
    let parameters = tracks[0]["parameters"].as_array().unwrap();
    let param = parameters
        .iter()
        .find(|param| param["id"] == "formant_shift_cents")
        .expect("formant_shift_cents parameter");
    assert_eq!(param["writable"], false);
    assert_eq!(param["disabled_reason"], "compose_disabled");
    assert_eq!(param["remedies"][0]["kind"], "insert_operations_before");
    assert_eq!(param["remedies"][0]["operations"][0]["kind"], "patch_track");

    let request = fx.write(
        "capabilities.json",
        &json!({"track_id": track_id}).to_string(),
    );
    let via_tool = fx.run(&[
        "tool",
        "call",
        "hfs_get_edit_capabilities",
        "--project",
        &project,
        "--request",
        &request,
    ]);
    assert_eq!(via_tool.status, 0, "{}", via_tool.stdout);
    let via_tool_value = via_tool.json();
    assert_eq!(
        via_tool_value["result"]["tracks"][0]["parameters"],
        direct_value["result"]["tracks"][0]["parameters"]
    );
    assert_eq!(
        via_tool_value["result"]["tracks"][0]["effective_algorithm"],
        direct_value["result"]["tracks"][0]["effective_algorithm"]
    );

    let summary = fx.run(&["capabilities", &project, "--summary"]);
    assert_eq!(summary.status, 0, "{}", summary.stdout);
    assert_eq!(summary.json()["result"]["summary"], true);
    assert!(summary.json()["result"]["tracks"][0]
        .get("parameters")
        .is_none());
}

#[test]
fn describe_operation_namespace_hint_points_at_the_tool_schema() {
    let fx = Fx::new();
    let out = fx.run(&["describe", "--operation", "hfs_edit"]);
    assert_eq!(out.status, 2, "{}", out.stdout);
    let value = out.json();
    assert_eq!(value["code"], "INVALID_ARGUMENT");
    assert_eq!(value["details"]["reason"], "operation_name_is_tool");
    assert_eq!(
        value["details"]["tool_schema_command"],
        "hifs tool schema hfs_edit"
    );
    let hint = value["hint"].as_str().unwrap();
    assert!(hint.contains("hifs tool schema hfs_edit"), "{hint}");

    let detail = fx.run(&["describe", "--operation", "transform_curve"]);
    assert_eq!(detail.status, 0, "{}", detail.stdout);
    let detail_json = detail.json();
    assert!(detail_json["result"]["schema"]["$defs"]["CurveTransform"].is_object());
    let inspect = detail_json["result"]["inspect"].as_array().unwrap().clone();
    assert!(inspect
        .iter()
        .any(|hint| hint["cli"] == "hifs capabilities <PROJECT>"));
    assert!(inspect.iter().any(|hint| hint["tool"] == "hfs_edit"));

    let top = fx.run(&["describe"]).json();
    assert_eq!(
        top["result"]["agent_contract"]["contract_version"],
        "hifs-agent-contract/1"
    );
    assert!(top["result"]["command_details"]
        .as_array()
        .unwrap()
        .iter()
        .any(|row| row["name"] == "capabilities"));
}

#[test]
fn guide_agent_is_embedded_and_first_in_the_topic_list() {
    let fx = Fx::new();
    let help = fx.run(&["--help"]);
    assert_eq!(help.status, 0);
    assert!(help.stdout.contains("hifs guide agent"), "{}", help.stdout);

    let guide = fx.run(&["guide", "agent"]);
    assert_eq!(guide.status, 0, "{}", guide.stdout);
    assert!(guide.stdout.contains("三个事实源"));
    assert!(guide.stdout.contains("insert_operations_before"));
    assert!(guide.stdout.contains("semantic_preflight"));
    assert!(guide.stdout.contains("hifs wait-ready"));
    assert!(!guide.stdout.contains("flatten_to_note"));
    assert!(!guide.stdout.contains("target_midi"));

    let topics = fx.run(&["guide"]);
    assert_eq!(topics.status, 0);
    assert_eq!(topics.stdout.lines().next(), Some("agent"));
    assert!(topics.stdout.lines().any(|topic| topic == "cli"));
}

#[test]
fn wait_ready_triggers_pitch_analysis_and_reports_ready() {
    let fx = Fx::new();
    let project = new_project(&fx, "wait", 2.0);
    write_sine_wav(&fx.p("tone.wav"), 1.0);
    let ops = json!([
        {"kind": "create_track", "client_id": "voice", "name": "Voice"},
        {"kind": "import_clip", "client_id": "clip", "track_id": "voice", "path": fx.s("tone.wav"), "start_sec": 0.0},
        {"kind": "patch_track", "track_id": "voice", "patch": {"compose_enabled": true}}
    ]);
    let ops_path = fx.write("wait-ops.json", &ops.to_string());
    let out = fx.run(&["edit", &project, "--operations", &ops_path, "--save"]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let track_id = out.json()["result"]["created_track_ids"][0]
        .as_str()
        .unwrap()
        .to_string();

    let pending = fx.run(&[
        "query",
        &project,
        "--kind",
        "curve",
        "--track-id",
        &track_id,
        "--param",
        "pitch",
    ]);
    assert_eq!(pending.status, 0, "{}", pending.stdout);
    let pending_value = pending.json();
    assert_eq!(pending_value["result"]["data"]["analysis_pending"], true);
    assert_eq!(
        pending_value["result"]["data"]["empty_reason"],
        "pitch_analysis_pending"
    );
    assert!(
        pending_value["result"]["hint"]
            .as_str()
            .unwrap()
            .contains("hifs wait-ready"),
        "{}",
        pending_value["result"]["hint"]
    );

    let waited = fx.run(&[
        "wait-ready",
        &project,
        "--target",
        "pitch-analysis",
        "--track-id",
        &track_id,
        "--timeout-ms",
        "30000",
    ]);
    assert_eq!(waited.status, 0, "{}", waited.stdout);
    let waited_value = waited.json();
    assert_eq!(waited_value["command"], "wait-ready");
    assert_eq!(waited_value["result"]["ok"], true);
    assert_eq!(waited_value["result"]["ready"], true);
    assert_eq!(waited_value["result"]["timed_out"], false);
    assert_eq!(
        waited_value["result"]["status"]["pitch_analysis"]["ready"],
        true
    );
    assert_eq!(
        waited_value["result"]["status"]["pitch_analysis"]["pending_root_tracks"],
        json!([])
    );

    let bad = fx.run(&["wait-ready", &project, "--target", "nope"]);
    assert_eq!(bad.status, 2);
}

#[test]
fn pitch_transform_dry_run_reports_compose_disabled_before_analysis() {
    let fx = Fx::new();
    let project = project_with_clip(&fx);
    let track_id = track_id_by_name(&fx, &project, "Voice");
    let ops = json!([{
        "kind": "transform_curve",
        "track_id": track_id,
        "param": "pitch",
        "start_sec": 0.0,
        "end_sec": 0.1,
        "transform": {"mode": "flatten_to_note", "target_midi": 60.0}
    }]);
    let path = fx.write("pitch.json", &ops.to_string());
    let out = fx.run(&["edit", &project, "--operations", &path, "--dry-run"]);
    assert_eq!(out.status, 4, "{}", out.stdout);
    let value = out.json();
    assert_eq!(value["code"], "PARAM_DISABLED", "{}", value);
    assert_eq!(value["details"]["reason"], "compose_disabled");
    assert_eq!(
        value["details"]["remedies"][0]["operations"][0]["kind"],
        "patch_track"
    );
}

#[test]
fn bare_hifs_is_a_usage_error_with_a_failure_envelope() {
    let fx = Fx::new();
    let out = fx.run(&[]);
    assert_eq!(out.status, 2, "{}", out.stdout);
    let value = out.json();
    assert_failure_envelope(&value, "cli");
    assert_eq!(value["code"], "INVALID_ARGUMENT");
    assert_eq!(value["details"]["reason"], "missing_subcommand");
    assert!(value["hint"].as_str().unwrap().contains("hifs --help"));
    assert!(!out.stderr.is_empty());
    let help = fx.run(&["--help"]);
    assert_eq!(help.status, 0);
}

#[test]
fn missing_subcommand_envelope_is_stable_with_global_flags_and_localized() {
    let fx = Fx::new();
    for args in [
        vec!["--pretty"],
        vec!["--lang", "en-US"],
        vec!["--log-level", "off"],
    ] {
        let out = fx.run(&args);
        assert_eq!(out.status, 2, "{}", out.stdout);
        let value = out.json();
        assert_failure_envelope(&value, "cli");
        assert_eq!(value["code"], "INVALID_ARGUMENT");
        assert_eq!(value["details"]["reason"], "missing_subcommand");
        assert!(!out.stderr.is_empty());
    }

    let zh = fx.run(&["--lang", "zh-CN"]);
    assert_eq!(zh.json()["hint"], "运行 hifs --help 查看可用命令。");
    let en = fx.run(&["--lang", "en-US"]);
    assert_eq!(
        en.json()["hint"],
        "Run hifs --help to list the available commands."
    );
}

#[test]
fn describe_brief_is_compact_and_keeps_the_contract_keys() {
    let fx = Fx::new();
    let out = fx.run(&["describe", "--check", "--brief"]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    assert!(
        out.stdout.len() <= 6000,
        "describe --check --brief must stay under 6000 bytes, got {}",
        out.stdout.len()
    );
    let value = out.json();
    let result = &value["result"];
    assert_eq!(result["brief"], true);
    assert!(result["agent_contract"].is_object());
    assert_eq!(result["limits"]["frame_period_ms"], 5.0);
    assert!(result["check"].is_object());
    for key in [
        "schema",
        "protocol_version",
        "version",
        "surface",
        "guide_topics",
    ] {
        assert!(result.get(key).is_some(), "brief must keep {key}: {value}");
    }
    for key in [
        "tools",
        "operations",
        "query_kinds",
        "curve_transforms",
        "error_code_details",
        "command_details",
        "paths",
        "settings",
        "models",
        "capabilities",
    ] {
        assert!(result.get(key).is_none(), "brief must omit {key}: {value}");
    }
    assert!(result["omitted"]
        .as_array()
        .unwrap()
        .iter()
        .any(|item| item == "tools"));
    let conflict = fx.run(&["describe", "--brief", "--operation", "write_curve"]);
    assert_eq!(conflict.status, 2);
}

#[test]
fn describe_operation_write_curve_documents_frame_semantics() {
    let fx = Fx::new();
    let out = fx.run(&["describe", "--operation", "write_curve"]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let value = out.json();
    let detail = &value["result"];
    assert_eq!(detail["frame_period_ms"], 5.0);
    assert!(detail["field_notes"]["start_frame"]
        .as_str()
        .unwrap()
        .contains("5 ms"));
    assert!(detail["field_notes"]["values"]
        .as_str()
        .unwrap()
        .contains("200000"));
    let properties = &detail["schema"]["properties"];
    assert!(properties["start_frame"]["description"]
        .as_str()
        .unwrap()
        .contains("5 ms"));
    assert!(properties["values"]["description"]
        .as_str()
        .unwrap()
        .contains("200000"));

    let transform = fx
        .run(&["describe", "--operation", "transform_curve"])
        .json();
    assert!(transform["result"]["field_notes"]["include_unvoiced"].is_string());
    assert_eq!(
        transform["result"]["schema"]["properties"]["include_unvoiced"]["default"],
        false
    );
    assert_eq!(transform["result"]["frame_period_ms"], 5.0);
}

#[test]
fn silent_pitch_transform_offers_an_executable_fix_argument_remedy() {
    let fx = Fx::new();
    let project = new_project(&fx, "silent", 1.0);
    write_silent_wav(&fx.p("silence.wav"), 0.5);
    let operations = json!([
        {"kind": "create_track", "client_id": "voice", "name": "Voice"},
        {"kind": "import_clip", "client_id": "clip", "track_id": "voice", "path": fx.s("silence.wav"), "start_sec": 0.0},
        {"kind": "patch_track", "track_id": "voice", "patch": {"compose_enabled": true}},
        {"kind": "transform_curve", "track_id": "voice", "param": "pitch", "start_sec": 0.0, "end_sec": 0.5,
         "transform": {"mode": "flatten_to_note", "target_midi": 60.0}}
    ]);
    let path = fx.write("silent-pitch.json", &operations.to_string());
    let blocked = fx.run(&["edit", &project, "--operations", &path, "--dry-run"]);
    assert_eq!(blocked.status, 4, "{}", blocked.stdout);
    let value = blocked.json();
    assert_eq!(value["code"], "PITCH_UNAVAILABLE", "{}", value);
    let details = &value["details"];
    assert_eq!(details["reason"], "no_voiced_source_pitch");
    assert_eq!(details["operation_index"], 3);
    assert_eq!(
        details["argument_path"],
        "arguments.operations[3].include_unvoiced"
    );
    assert_eq!(details["suggested_value"], true);
    let remedy = &details["remedies"][0];
    assert_eq!(remedy["kind"], "fix_argument");
    assert_eq!(remedy["id"], "pitch.no-voiced-source.include-unvoiced");
    assert_eq!(remedy["requires_user_confirmation"], false);
    assert_eq!(
        remedy["argument_path"],
        "arguments.operations[3].include_unvoiced"
    );
    assert_eq!(remedy["suggested_value"], true);
    assert_eq!(details["remedies"][1]["kind"], "ask_user");

    let mut fixed = operations.clone();
    fixed[3]["include_unvoiced"] = json!(true);
    let fixed_path = fx.write("silent-pitch-fixed.json", &fixed.to_string());
    let passed = fx.run(&["edit", &project, "--operations", &fixed_path, "--dry-run"]);
    assert_eq!(passed.status, 0, "{}", passed.stdout);
    let passed_value = passed.json();
    assert_eq!(passed_value["result"]["preflight"]["verdict"], "passed");
    assert_eq!(passed_value["result"]["preflight"]["action"], "execute");
    assert_eq!(
        passed_value["result"]["operation_receipts"][0]["kind"],
        "curve_transform"
    );
    assert_eq!(
        passed_value["result"]["operation_receipts"][0]["skipped_unvoiced_frames"],
        0
    );
    assert_eq!(
        passed_value["result"]["operation_receipts"][0]["written_frames"],
        passed_value["result"]["operation_receipts"][0]["frame_count"]
    );
}

#[test]
fn write_curve_dry_run_and_execute_receipts_match() {
    let fx = Fx::new();
    let project = project_with_clip(&fx);
    let track_id = track_id_by_name(&fx, &project, "Voice");
    let operations = json!([{
        "kind": "write_curve",
        "track_id": track_id,
        "param": "volume",
        "start_frame": 10,
        "values": [0.1, 0.2, 0.3]
    }]);
    let path = fx.write("write-curve.json", &operations.to_string());
    let dry = fx.run(&["edit", &project, "--operations", &path, "--dry-run"]);
    assert_eq!(dry.status, 0, "{}", dry.stdout);
    let dry_value = dry.json();
    let dry_receipt = &dry_value["result"]["operation_receipts"][0];
    assert_eq!(dry_receipt["kind"], "curve_write");
    assert_eq!(dry_receipt["frame_count"], 3);
    assert_eq!(dry_receipt["end_frame"], 13);
    assert_eq!(dry_receipt["range_sec"], json!([0.05, 0.065]));
    assert_eq!(dry_receipt["frame_period_ms"], 5.0);
    assert_eq!(dry_receipt["written_frames"], 3);

    let executed = fx.run(&["edit", &project, "--operations", &path, "--save"]);
    assert_eq!(executed.status, 0, "{}", executed.stdout);
    let executed_value = executed.json();
    assert_eq!(
        executed_value["result"]["operation_receipts"],
        dry_value["result"]["operation_receipts"]
    );
}

#[test]
fn batch_report_carries_operation_receipts() {
    let fx = Fx::new();
    let manifest = json!({
        "schema": "hifs-headless-batch/1",
        "jobs": [{
            "id": "curve",
            "steps": [{"tool": "hfs_edit", "arguments": {"operations": [
                {"kind": "create_track", "client_id": "voice", "name": "Voice"},
                {"kind": "write_curve", "track_id": "voice", "param": "volume", "start_frame": 0, "values": [0.1, 0.2]}
            ]}}]
        }]
    });
    let path = fx.write("receipts.json", &manifest.to_string());
    let report_path = fx.s("receipts-report.json");
    let out = fx.run(&["batch", &path, "--report", &report_path]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let report: Value =
        serde_json::from_str(&std::fs::read_to_string(&report_path).unwrap()).unwrap();
    let receipt = &report["jobs"][0]["steps"][0]["operation_receipts"][0];
    assert_eq!(receipt["kind"], "curve_write");
    assert_eq!(receipt["frame_count"], 2);
    assert_eq!(receipt["end_frame"], 2);
}

#[test]
fn batch_check_errors_and_unverified_steps_carry_job_id() {
    let fx = Fx::new();
    let manifest = json!({
        "schema": "hifs-headless-batch/1",
        "jobs": [
            {
                "id": "blocked-one",
                "steps": [{"tool": "hfs_edit", "arguments": {"operations": [
                    {"kind": "create_track", "client_id": "voice", "name": "Voice"},
                    {"kind": "transform_curve", "track_id": "voice", "param": "formant_shift_cents",
                     "start_sec": 0.0, "end_sec": 0.1, "transform": {"mode": "set", "value": 0.0}}
                ]}}]
            },
            {
                "id": "render-one",
                "steps": [{"tool": "hfs_render_preview", "arguments": {"start_sec": 0.0, "end_sec": 1.0}}]
            }
        ]
    });
    let path = fx.write("job-id.json", &manifest.to_string());
    let out = fx.run(&["batch", &path, "--check"]);
    assert_eq!(out.status, 4, "{}", out.stdout);
    let value = out.json();
    let result = &value["result"];
    let error = result["errors"]
        .as_array()
        .unwrap()
        .iter()
        .find(|error| error["code"] == "PARAM_DISABLED")
        .expect("PARAM_DISABLED error");
    assert_eq!(error["job"], 0);
    assert_eq!(error["job_id"], "blocked-one");
    let unverified = result["preflight"]["unverified_steps"].as_array().unwrap();
    assert!(!unverified.is_empty());
    assert!(
        unverified.iter().all(|step| step.get("job_id").is_some()),
        "{unverified:?}"
    );
    assert!(unverified.iter().any(|step| step["job_id"] == "render-one"));
}

#[test]
fn batch_skip_blocked_skips_only_blocked_jobs_and_keeps_the_rest() {
    let fx = Fx::new();
    let blocked_operations = json!([
        {"kind": "create_track", "client_id": "voice", "name": "Voice"},
        {"kind": "transform_curve", "track_id": "voice", "param": "formant_shift_cents",
         "start_sec": 0.0, "end_sec": 0.1, "transform": {"mode": "set", "value": 0.0}}
    ]);
    let normal_operations =
        json!([{"kind": "create_track", "client_id": "voice", "name": "Voice"}]);
    let manifest = json!({
        "schema": "hifs-headless-batch/1",
        "jobs": [
            {"id": "blocked-a", "steps": [{"tool": "hfs_edit", "arguments": {"operations": blocked_operations}}]},
            {"id": "normal", "steps": [{"tool": "hfs_edit", "arguments": {"operations": normal_operations}}]},
            {"id": "blocked-b", "steps": [{"tool": "hfs_edit", "arguments": {"operations": blocked_operations}}]}
        ]
    });
    let path = fx.write("skip-blocked.json", &manifest.to_string());
    let out = fx.run(&["batch", &path, "--skip-blocked"]);
    assert_eq!(out.status, 6, "{}", out.stdout);
    let value = out.json();
    assert_eq!(value["ok"], false);
    assert_eq!(value["code"], "BATCH_PARTIAL");
    assert!(value["message"]
        .as_str()
        .unwrap()
        .contains("batch completed"));
    let report = &value["result"];
    assert_eq!(report["status"], "partial");
    assert_eq!(report["summary"]["jobs"], 3);
    assert_eq!(report["summary"]["skipped"], 2);
    assert_eq!(report["summary"]["succeeded"], 1);
    assert_eq!(report["summary"]["failed"], 0);
    let skipped: Vec<&Value> = report["jobs"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|job| job["skipped"] == true)
        .collect();
    assert_eq!(skipped.len(), 2);
    for job in &skipped {
        assert_eq!(job["code"], "BATCH_SKIPPED");
        assert_eq!(job["details"]["reason"], "blocked_by_preflight");
        assert_eq!(job["details"]["verdict"], "blocked");
        assert_eq!(job["details"]["errors"][0]["job_id"], job["id"]);
    }

    let none = json!({
        "schema": "hifs-headless-batch/1",
        "jobs": [{"id": "normal", "steps": [{"tool": "hfs_edit", "arguments": {"operations": normal_operations}}]}]
    });
    let none_path = fx.write("skip-blocked-none.json", &none.to_string());
    let clean = fx.run(&["batch", &none_path, "--skip-blocked"]);
    assert_eq!(clean.status, 0, "{}", clean.stdout);

    let conflict = fx.run(&["batch", &path, "--skip-blocked", "--fail-fast"]);
    assert_eq!(conflict.status, 2, "{}", conflict.stdout);
    let conflict_check = fx.run(&["batch", &path, "--skip-blocked", "--check"]);
    assert_eq!(conflict_check.status, 2, "{}", conflict_check.stdout);
}

#[test]
fn low_log_level_hides_model_startup_diagnostics() {
    let fx = Fx::new();
    let project = new_project(&fx, "quiet", 2.0);
    write_sine_wav(&fx.p("tone.wav"), 1.0);
    let operations = json!([
        {"kind": "create_track", "client_id": "voice", "name": "Voice"},
        {"kind": "import_clip", "client_id": "clip", "track_id": "voice", "path": fx.s("tone.wav"), "start_sec": 0.0},
        {"kind": "patch_track", "track_id": "voice", "patch": {"compose_enabled": true}}
    ]);
    let path = fx.write("quiet-ops.json", &operations.to_string());
    let edit = fx.run(&["edit", &project, "--operations", &path, "--save"]);
    assert_eq!(edit.status, 0, "{}", edit.stdout);
    let track_id = edit.json()["result"]["created_track_ids"][0]
        .as_str()
        .unwrap()
        .to_string();
    let waited = fx.run(&[
        "wait-ready",
        &project,
        "--target",
        "pitch-analysis",
        "--track-id",
        &track_id,
        "--timeout-ms",
        "30000",
        "--log-level",
        "low",
    ]);
    assert_eq!(waited.status, 0, "{}", waited.stdout);
    assert!(
        !waited.stderr.contains("\"level\":\"warn\""),
        "low log level must not print ORT/FCPE startup warnings: {}",
        waited.stderr
    );
    assert!(
        !waited.stderr.contains("\"level\":\"error\""),
        "low log level must not print errors on success: {}",
        waited.stderr
    );
}

// ---------------------------------------------------------------- R2-02 paths

#[test]
fn project_save_as_and_open_paths_stay_clean_on_windows() {
    let fx = Fx::new();
    let project = new_project(&fx, "saveas", 2.0);
    let target = fx.s("交付 定稿/测试 工程.hshp");
    let save_request = fx.write(
        "save-as.json",
        &json!({"action": {"kind": "save_as", "path": target, "overwrite": true}}).to_string(),
    );
    let saved = fx.run(&[
        "tool",
        "call",
        "hfs_project",
        "--project",
        &project,
        "--request",
        &save_request,
    ]);
    assert_eq!(saved.status, 0, "{}", saved.stdout);
    let saved_value = saved.json();
    let saved_path = saved_value["result"]["path"].as_str().unwrap().to_string();
    assert!(
        !saved_path.contains(r"\\?\"),
        "save_as leaked a Windows verbatim prefix: {saved_path}"
    );
    assert!(
        Path::new(&saved_path).is_file(),
        "save_as did not write {saved_path}"
    );

    let open_request = fx.write(
        "open.json",
        &json!({"action": {"kind": "open", "path": target, "discard_unsaved": true}}).to_string(),
    );
    let opened = fx.run(&["tool", "call", "hfs_project", "--request", &open_request]);
    assert_eq!(opened.status, 0, "{}", opened.stdout);
    let opened_value = opened.json();
    let opened_path = opened_value["result"]["path"].as_str().unwrap().to_string();
    assert!(
        !opened_path.contains(r"\\?\"),
        "open leaked a Windows verbatim prefix: {opened_path}"
    );
}

// ---------------------------------------------------------------- R4 workspace-relative CLI paths

#[test]
fn cli_relative_output_paths_resolve_against_the_workspace() {
    let fx = Fx::new();
    let project = project_with_clip(&fx);
    let work = fx.s("work");
    std::fs::create_dir_all(&work).unwrap();

    let out = fx.run(&[
        "--workspace",
        &work,
        "render",
        &project,
        "--tracks",
        "all",
        "--output",
        "out.wav",
        "--manifest",
        "out.json",
    ]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let value = out.json();
    assert_eq!(value["ok"], true);
    assert!(fx.p("work/out.wav").is_file());
    assert!(fx.p("work/out.json").is_file());
    let output_path = value["result"]["output_path"].as_str().unwrap();
    assert!(output_path.ends_with("out.wav"), "{output_path}");
    assert!(Path::new(output_path).is_absolute(), "{output_path}");
    let manifest_path = value["result"]["manifest_path"].as_str().unwrap();
    assert!(manifest_path.ends_with("out.json"), "{manifest_path}");
    assert!(Path::new(manifest_path).is_absolute(), "{manifest_path}");
}

#[test]
fn cli_relative_output_without_workspace_uses_the_current_directory() {
    let fx = Fx::new();
    let project = project_with_clip(&fx);
    let out = fx.run(&[
        "render",
        &project,
        "--tracks",
        "all",
        "--output",
        "cwd-out.wav",
    ]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    assert!(fx.p("cwd-out.wav").is_file());
}

#[test]
fn cli_relative_output_rejects_parent_dir_components() {
    let fx = Fx::new();
    let project = project_with_clip(&fx);
    let out = fx.run(&[
        "render",
        &project,
        "--tracks",
        "all",
        "--output",
        "../escape.wav",
    ]);
    assert_eq!(out.status, 4, "{}", out.stdout);
    assert_eq!(out.json()["code"], "MCP_PATH_NOT_ALLOWED");
    assert_eq!(out.json()["details"]["reason"], "parent_dir");
}

#[test]
fn cli_request_json_output_paths_still_require_absolute_paths() {
    let fx = Fx::new();
    let project = project_with_clip(&fx);
    let track_id = track_id_by_name(&fx, &project, "Voice");
    let work = fx.s("work");
    std::fs::create_dir_all(&work).unwrap();
    let request = fx.write(
        "relative-request.json",
        &json!({
            "output_path": "out.wav",
            "start_sec": 0.0,
            "end_sec": 1.0,
            "track_ids": [track_id]
        })
        .to_string(),
    );
    let out = fx.run(&[
        "--workspace",
        &work,
        "render",
        &project,
        "--request",
        &request,
    ]);
    assert_eq!(out.status, 2, "{}", out.stdout);
    let value = out.json();
    assert_eq!(value["code"], "INVALID_ARGUMENT", "{value}");
    assert!(
        value["message"].as_str().unwrap().contains("absolute"),
        "{value}"
    );
    assert!(!fx.p("work/out.wav").exists());
}

#[test]
fn flow_relative_paths_resolve_against_the_workspace() {
    let fx = Fx::new();
    let work = fx.s("work");
    std::fs::create_dir_all(&work).unwrap();
    write_sine_wav(&fx.p("work/in.wav"), 1.0);
    let flow_path = fx.write("empty.hifs", "output peak_guard_dbfs=-1\n");
    let out = fx.run(&[
        "--workspace",
        &work,
        "flow",
        "run",
        &flow_path,
        "--input",
        "in.wav",
        "--output",
        "out.wav",
    ]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    assert!(fx.p("work/out.wav").is_file());
    assert!(out.json()["result"]["jobs"][0]["input"]["path"]
        .as_str()
        .unwrap()
        .ends_with("in.wav"));
}

#[test]
fn edit_save_as_and_batch_report_relative_paths_resolve_against_the_workspace() {
    let fx = Fx::new();
    let project = project_with_clip(&fx);
    let work = fx.s("work");
    std::fs::create_dir_all(&work).unwrap();
    let ops = fx.write(
        "relative-ops.json",
        &json!([{"kind": "create_track", "client_id": "x", "name": "X"}]).to_string(),
    );
    let out = fx.run(&[
        "--workspace",
        &work,
        "edit",
        &project,
        "--operations",
        &ops,
        "--save-as",
        "saved.hshp",
    ]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    assert!(fx.p("work/saved.hshp").is_file());

    let manifest = json!({
        "schema": "hifs-headless-batch/1",
        "jobs": [{"id": "a", "project": {"kind": "open", "path": project},
            "steps": [{"tool": "hfs_get_context", "arguments": {}}]}]
    });
    let manifest_path = fx.write("report-batch.json", &manifest.to_string());
    let out = fx.run(&[
        "--workspace",
        &work,
        "batch",
        &manifest_path,
        "--report",
        "report.json",
    ]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    assert!(fx.p("work/report.json").is_file());
}

// ---------------------------------------------------------------- R2-03 names

#[test]
fn project_display_name_survives_edit_save_as_and_save() {
    let fx = Fx::new();
    let path = fx.s("final.hshp");
    let created = fx.run(&[
        "project",
        "new",
        &path,
        "--name",
        "Voice 交付定稿",
        "--bpm",
        "120",
        "--project-sec",
        "2",
    ]);
    assert_eq!(created.status, 0, "{}", created.stdout);

    let ops = json!([{"kind": "create_track", "client_id": "t", "name": "T"}]);
    let ops_path = fx.write("name-ops.json", &ops.to_string());
    let other = fx.s("other.hshp");
    let edited = fx.run(&[
        "edit",
        &path,
        "--operations",
        &ops_path,
        "--save-as",
        &other,
    ]);
    assert_eq!(edited.status, 0, "{}", edited.stdout);
    let probed = fx.run(&["probe", &other]).json();
    assert_eq!(probed["result"]["name"], "Voice 交付定稿", "{probed}");

    let saved = fx.run(&["edit", &other, "--operations", &ops_path, "--save"]);
    assert_eq!(saved.status, 0, "{}", saved.stdout);
    let probed_again = fx.run(&["probe", &other]).json();
    assert_eq!(
        probed_again["result"]["name"], "Voice 交付定稿",
        "{probed_again}"
    );
}

// ---------------------------------------------------------------- R2-04 handoff

#[test]
fn project_copy_media_is_relative_and_survives_moving_the_handoff_directory() {
    let fx = Fx::new();
    let project = project_with_clip(&fx);
    let tracks = fx.run(&["query", &project, "--kind", "tracks"]).json();
    let track_id = tracks["result"]["data"].as_array().unwrap()[0]["id"]
        .as_str()
        .unwrap()
        .to_string();

    let handoff = fx.p("handoff");
    let copy = handoff.join("copy.hshp");
    let media_dir = handoff.join("media");
    let request = json!({
        "output_path": fx.s("out.wav"),
        "start_sec": 0.0,
        "end_sec": 1.0,
        "track_ids": [track_id],
        "apply_pitch_edit": false,
        "project_copy_path": copy.to_string_lossy(),
        "collect_media_dir": media_dir.to_string_lossy(),
    });
    let request_path = fx.write("handoff-export.json", &request.to_string());
    let out = fx.run(&[
        "tool",
        "call",
        "hfs_export_audio",
        "--project",
        &project,
        "--request",
        &request_path,
    ]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let value = out.json();
    for item in value["result"]["collected_media"].as_array().unwrap() {
        let copied = item["copied_path"].as_str().unwrap_or_default();
        assert!(
            !copied.contains(r"\\?\"),
            "collected_media leaked a verbatim prefix: {copied}"
        );
    }

    let copy_text = copy.to_string_lossy().to_string();
    let clips = fx.run(&["query", &copy_text, "--kind", "clips"]).json();
    let data = clips["result"]["data"].as_array().unwrap();
    assert!(!data.is_empty());
    for clip in data {
        for take in clip["takes"].as_array().unwrap() {
            let rel = take["source_path_relative"].as_str().unwrap_or_default();
            assert!(
                rel.starts_with("media/"),
                "take must carry a relative media path: {take}"
            );
            let source = take["source_path"].as_str().unwrap_or_default();
            assert!(
                !source.contains(r"\\?\"),
                "take source_path leaked a verbatim prefix: {source}"
            );
        }
    }

    let moved = fx.p("handoff-moved");
    std::fs::rename(&handoff, &moved).unwrap();
    let moved_copy = moved.join("copy.hshp").to_string_lossy().to_string();
    let validate = fx.run(&["validate", &moved_copy, "--check-media", "--check-hashes"]);
    assert_eq!(validate.status, 0, "{}", validate.stdout);
}

// ---------------------------------------------------------------- R2-05 load receipt

#[test]
fn load_boundary_receipt_reports_dense_pitch_edit_cleanup() {
    let fx = Fx::new();
    let path = fx.s("legacy-v2.json");
    let timeline = hifishifter_kernel::state::TimelineState {
        params_by_root_track: (0..14)
            .map(|index| {
                (
                    format!("root-{index}"),
                    hifishifter_kernel::state::TrackParamsState {
                        pitch_orig: vec![1.0; 8],
                        pitch_edit: vec![1.0; 8],
                        ..Default::default()
                    },
                )
            })
            .collect(),
        ..Default::default()
    };
    let mut pf = hifishifter_kernel::project::ProjectFile::new(
        "legacy".to_string(),
        timeline,
        "C".to_string(),
        4,
        4,
        "1/4".to_string(),
    );
    pf.version = 2;
    let bytes = hifishifter_kernel::project::serialize_project_file_for_path(&pf, Path::new(&path))
        .unwrap();
    std::fs::write(&path, bytes).unwrap();

    let ops = fx.write(
        "noop-ops.json",
        r#"[{"kind":"create_track","client_id":"t","name":"T"}]"#,
    );
    let out_path = fx.s("upgraded.hshp");
    let edited = fx.run(&["edit", &path, "--operations", &ops, "--save-as", &out_path]);
    assert_eq!(edited.status, 0, "{}", edited.stdout);
    let value = edited.json();
    let receipts = value["result"]["normalization_receipts"]
        .as_array()
        .expect("normalization_receipts array");
    let receipt = receipts
        .iter()
        .find(|receipt| receipt["kind"] == "load_boundary_migration")
        .expect("load_boundary_migration receipt");
    assert_eq!(receipt["reason"], "load_boundary_cleanup");
    assert_eq!(receipt["cleared_legacy_dense_pitch_edit_curves"], 14);

    let reopened = fx.run(&["probe", &out_path]).json();
    assert_eq!(reopened["result"]["version"], 8, "{}", reopened);
}

// ---------------------------------------------------------------- R2-06 history position

#[test]
fn hfs_history_accepts_position_and_reports_typed_errors() {
    let fx = Fx::new();
    let project = project_with_clip(&fx);
    let history = fx.run(&["query", &project, "--kind", "history"]).json();
    let revision = history["result"]["revision"].as_str().unwrap().to_string();

    let request = fx.write(
        "history-position.json",
        &json!({"expected_revision": revision, "position": 999}).to_string(),
    );
    let out = fx.run(&[
        "tool",
        "call",
        "hfs_history",
        "--project",
        &project,
        "--request",
        &request,
    ]);
    let value = out.json();
    assert_eq!(value["code"], "HISTORY_POSITION_INVALID", "{value}");
    assert_eq!(value["details"]["target_position"], 999);
    assert_eq!(value["details"]["current_position"], 0);

    let both = fx.write(
        "history-both.json",
        &json!({"expected_revision": revision, "action": "undo", "position": 0}).to_string(),
    );
    let both = fx.run(&[
        "tool",
        "call",
        "hfs_history",
        "--project",
        &project,
        "--request",
        &both,
    ]);
    assert_eq!(both.json()["code"], "INVALID_ARGUMENT", "{}", both.stdout);
}

// ---------------------------------------------------------------- R2-07 candidate takes

#[test]
fn candidate_takes_keep_their_own_source_windows() {
    let fx = Fx::new();
    let project = new_project(&fx, "candidates", 4.0);
    let durations = [1.352_f32, 1.263, 0.719, 1.1425];
    let mut candidates = Vec::new();
    for (index, duration) in durations.iter().enumerate() {
        let name = format!("cand{index}.wav");
        let path = fx.p(&name);
        write_sine_wav(&path, *duration);
        candidates.push(json!({
            "path": path.to_string_lossy(),
            "name": format!("Take{}", index + 1),
        }));
    }
    let ops = json!([
        {"kind": "create_track", "client_id": "voice", "name": "Voice"},
        {
            "kind": "import_candidate_takes",
            "client_id": "cand",
            "track_id": "voice",
            "start_sec": 0.0,
            "candidates": candidates,
        }
    ]);
    let ops_path = fx.write("candidate-ops.json", &ops.to_string());
    let edited = fx.run(&["edit", &project, "--operations", &ops_path, "--save"]);
    assert_eq!(edited.status, 0, "{}", edited.stdout);

    // Re-open: load-boundary normalization must not expand short take windows.
    let clips = fx.run(&["query", &project, "--kind", "clips"]).json();
    let data = clips["result"]["data"].as_array().unwrap();
    assert_eq!(data.len(), 1);
    let clip = &data[0];
    let takes = clip["takes"].as_array().unwrap();
    assert_eq!(takes.len(), 4);
    for (index, take) in takes.iter().enumerate() {
        let end = take["source_end_sec"].as_f64().unwrap();
        assert!(
            (end - durations[index] as f64).abs() < 1e-3,
            "take {index} source_end {end} != {}",
            durations[index]
        );
    }
    let validate = fx.run(&["validate", &project, "--check-media", "--check-hashes"]);
    assert_eq!(validate.status, 0, "{}", validate.stdout);

    let clip_id = clip["id"].as_str().unwrap().to_string();
    for take in takes {
        let take_id = take["id"].as_str().unwrap().to_string();
        let set_ops = fx.write(
            "set-active.json",
            &json!([{"kind": "set_active_take", "clip_id": clip_id, "take_id": take_id}])
                .to_string(),
        );
        let out = fx.run(&["edit", &project, "--operations", &set_ops, "--save"]);
        assert_eq!(out.status, 0, "{}", out.stdout);
        let v = fx.run(&["validate", &project, "--check-media", "--check-hashes"]);
        assert_eq!(v.status, 0, "{}", v.stdout);
    }

    let explode_ops = fx.write(
        "explode.json",
        &json!([{"kind": "explode_takes", "clip_id": clip_id}]).to_string(),
    );
    let exploded = fx.run(&["edit", &project, "--operations", &explode_ops, "--save"]);
    assert_eq!(exploded.status, 0, "{}", exploded.stdout);
    let after = fx.run(&["query", &project, "--kind", "clips"]).json();
    let clips_after = after["result"]["data"].as_array().unwrap();
    assert_eq!(clips_after.len(), 4);
    let mut lengths: Vec<f64> = clips_after
        .iter()
        .map(|clip| clip["length_sec"].as_f64().unwrap())
        .collect();
    lengths.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut expected: Vec<f64> = durations.iter().map(|d| *d as f64).collect();
    expected.sort_by(|a, b| a.partial_cmp(b).unwrap());
    for (got, want) in lengths.iter().zip(expected.iter()) {
        assert!((got - want).abs() < 1e-3, "{got} != {want}");
    }
    let validate = fx.run(&["validate", &project, "--check-media", "--check-hashes"]);
    assert_eq!(validate.status, 0, "{}", validate.stdout);
}

// ---------------------------------------------------------------- R2-09 overwrite for copies and media

#[test]
fn export_overwrite_contract_covers_project_copy_and_collected_media() {
    let fx = Fx::new();
    let project = project_with_clip(&fx);
    let track_id = track_id_by_name(&fx, &project, "Voice");
    let handoff = fx.p("handoff");
    let copy = handoff.join("copy.hshp");
    let media_dir = handoff.join("media");

    let request = json!({
        "output_path": fx.s("out-1.wav"),
        "start_sec": 0.0,
        "end_sec": 1.0,
        "track_ids": [track_id],
        "apply_pitch_edit": false,
        "project_copy_path": copy.to_string_lossy(),
        "collect_media_dir": media_dir.to_string_lossy(),
    });
    let request_path = fx.write("handoff-1.json", &request.to_string());
    let out = fx.run(&[
        "tool",
        "call",
        "hfs_export_audio",
        "--project",
        &project,
        "--request",
        &request_path,
    ]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let first = out.json();
    let copied_path = first["result"]["collected_media"][0]["copied_path"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(copied_path.ends_with("tone.wav"), "{copied_path}");
    assert!(copy.is_file());
    let first_copy = std::fs::read(&copy).unwrap();

    // A changed project name makes the next project copy differ.
    let ops = fx.write(
        "rename-track.json",
        &json!([{"kind": "patch_track", "track_id": track_id, "patch": {"name": "Voice B"}}])
            .to_string(),
    );
    let edited = fx.run(&["edit", &project, "--operations", &ops, "--save"]);
    assert_eq!(edited.status, 0, "{}", edited.stdout);

    // overwrite:false refuses the existing project copy before any audio render.
    let blocked = json!({
        "output_path": fx.s("blocked.wav"),
        "start_sec": 0.0,
        "end_sec": 1.0,
        "track_ids": [track_id],
        "apply_pitch_edit": false,
        "project_copy_path": copy.to_string_lossy(),
    });
    let blocked_path = fx.write("handoff-blocked.json", &blocked.to_string());
    let out = fx.run(&[
        "tool",
        "call",
        "hfs_export_audio",
        "--project",
        &project,
        "--request",
        &blocked_path,
    ]);
    assert_eq!(out.status, 4, "{}", out.stdout);
    let value = out.json();
    assert_eq!(value["code"], "MCP_OVERWRITE_DENIED", "{value}");
    assert_eq!(value["details"]["reason"], "target_exists");
    assert!(!fx.p("blocked.wav").exists());

    // overwrite:true replaces the project copy and the collected media in place.
    let retry = json!({
        "output_path": fx.s("out-2.wav"),
        "start_sec": 0.0,
        "end_sec": 1.0,
        "track_ids": [track_id],
        "apply_pitch_edit": false,
        "overwrite": true,
        "project_copy_path": copy.to_string_lossy(),
        "collect_media_dir": media_dir.to_string_lossy(),
    });
    let retry_path = fx.write("handoff-retry.json", &retry.to_string());
    let out = fx.run(&[
        "tool",
        "call",
        "hfs_export_audio",
        "--project",
        &project,
        "--request",
        &retry_path,
    ]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let second = out.json();
    assert_eq!(
        second["result"]["collected_media"][0]["copied_path"],
        copied_path
    );
    let second_copy = std::fs::read(&copy).unwrap();
    assert_ne!(
        first_copy, second_copy,
        "overwrite must replace the project copy"
    );
    assert!(fx.p("out-2.wav").is_file());

    // collect_media_dir keeps the _1 suffix rule without overwrite, and reports
    // the path it actually used.
    let collect_only = json!({
        "output_path": fx.s("out-3.wav"),
        "start_sec": 0.0,
        "end_sec": 1.0,
        "track_ids": [track_id],
        "apply_pitch_edit": false,
        "collect_media_dir": media_dir.to_string_lossy(),
    });
    let collect_only_path = fx.write("collect-only.json", &collect_only.to_string());
    let out = fx.run(&[
        "tool",
        "call",
        "hfs_export_audio",
        "--project",
        &project,
        "--request",
        &collect_only_path,
    ]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let value = out.json();
    let suffixed = value["result"]["collected_media"][0]["copied_path"]
        .as_str()
        .unwrap();
    assert!(suffixed.ends_with("tone_1.wav"), "{suffixed}");
    assert!(Path::new(suffixed).is_file());

    // With overwrite:true the same-name media file is replaced instead.
    let collect_overwrite = json!({
        "output_path": fx.s("out-4.wav"),
        "start_sec": 0.0,
        "end_sec": 1.0,
        "track_ids": [track_id],
        "apply_pitch_edit": false,
        "overwrite": true,
        "collect_media_dir": media_dir.to_string_lossy(),
    });
    let collect_overwrite_path = fx.write("collect-overwrite.json", &collect_overwrite.to_string());
    let out = fx.run(&[
        "tool",
        "call",
        "hfs_export_audio",
        "--project",
        &project,
        "--request",
        &collect_overwrite_path,
    ]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let value = out.json();
    let replaced = value["result"]["collected_media"][0]["copied_path"]
        .as_str()
        .unwrap();
    assert!(replaced.ends_with("tone.wav"), "{replaced}");
    assert_eq!(replaced, copied_path);
}

// ---------------------------------------------------------------- R2-08 track_selection without track_ids

#[test]
fn track_selection_all_and_audible_do_not_require_track_ids() {
    let fx = Fx::new();
    let project = new_project(&fx, "selection", 4.0);
    write_sine_wav(&fx.p("tone.wav"), 1.0);
    let ops = json!([
        {"kind": "create_track", "client_id": "a", "name": "A"},
        {"kind": "create_track", "client_id": "b", "name": "B"},
        {"kind": "create_track", "client_id": "c", "name": "C"},
        {"kind": "import_clip", "client_id": "clip-a", "track_id": "a", "path": fx.s("tone.wav"), "start_sec": 0.0},
        {"kind": "import_clip", "client_id": "clip-b", "track_id": "b", "path": fx.s("tone.wav"), "start_sec": 0.0},
        {"kind": "import_clip", "client_id": "clip-c", "track_id": "c", "path": fx.s("tone.wav"), "start_sec": 0.0},
        {"kind": "patch_track", "track_id": "b", "patch": {"muted": true}}
    ]);
    let ops_path = fx.write("selection-ops.json", &ops.to_string());
    let edited = fx.run(&["edit", &project, "--operations", &ops_path, "--save"]);
    assert_eq!(edited.status, 0, "{}", edited.stdout);

    let track_a = track_id_by_name(&fx, &project, "A");
    let track_b = track_id_by_name(&fx, &project, "B");
    let track_c = track_id_by_name(&fx, &project, "C");

    let schema = fx.run(&["tool", "schema", "hfs_export_audio"]).json();
    let required = schema["result"]["input_schema"]["required"]
        .as_array()
        .expect("required array");
    assert!(
        !required.iter().any(|value| value == "track_ids"),
        "track_ids must no longer be required: {schema}"
    );

    let audible = fx.write(
        "audible.json",
        &json!({
            "output_path": fx.s("audible.wav"),
            "start_sec": 0.0,
            "end_sec": 1.0,
            "apply_pitch_edit": false,
            "track_selection": {"scope": "audible"}
        })
        .to_string(),
    );
    let out = fx.run(&[
        "tool",
        "call",
        "hfs_export_audio",
        "--project",
        &project,
        "--request",
        &audible,
    ]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let value = out.json();
    let participating: Vec<String> = value["result"]["participating_tracks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item.as_str().unwrap().to_string())
        .collect();
    let mut expected = vec![track_a.clone(), track_c.clone()];
    expected.sort();
    assert_eq!(participating, expected, "{value}");
    assert!(
        value["result"]["excluded_tracks"]
            .as_array()
            .unwrap()
            .iter()
            .any(|item| item["id"] == track_b && item["reason"] == "muted"),
        "{value}"
    );

    // The same audible selection through explicit ids must agree.
    let audible_ids = fx.write(
        "audible-ids.json",
        &json!({
            "output_path": fx.s("audible-ids.wav"),
            "start_sec": 0.0,
            "end_sec": 1.0,
            "apply_pitch_edit": false,
            "track_ids": [track_a, track_c],
            "track_selection": {"scope": "audible"}
        })
        .to_string(),
    );
    let out = fx.run(&[
        "tool",
        "call",
        "hfs_export_audio",
        "--project",
        &project,
        "--request",
        &audible_ids,
    ]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    assert_eq!(
        out.json()["result"]["participating_tracks"],
        json!(participating)
    );

    let all = fx.write(
        "all.json",
        &json!({
            "output_path": fx.s("all.wav"),
            "start_sec": 0.0,
            "end_sec": 1.0,
            "apply_pitch_edit": false,
            "track_selection": {"scope": "all"}
        })
        .to_string(),
    );
    let out = fx.run(&[
        "tool",
        "call",
        "hfs_export_audio",
        "--project",
        &project,
        "--request",
        &all,
    ]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let all_participating: Vec<String> = out.json()["result"]["participating_tracks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item.as_str().unwrap().to_string())
        .collect();
    assert_eq!(all_participating.len(), 3, "{all_participating:?}");
    assert!(
        all_participating.contains(&track_b),
        "{all_participating:?}"
    );

    // Explicit ids without a selection policy still work as before.
    let legacy = fx.write(
        "legacy-ids.json",
        &json!({
            "output_path": fx.s("legacy.wav"),
            "start_sec": 0.0,
            "end_sec": 1.0,
            "apply_pitch_edit": false,
            "track_ids": [track_a]
        })
        .to_string(),
    );
    let out = fx.run(&[
        "tool",
        "call",
        "hfs_export_audio",
        "--project",
        &project,
        "--request",
        &legacy,
    ]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    assert_eq!(
        out.json()["result"]["participating_tracks"],
        json!([track_a])
    );

    // scope=ids (and the omitted selection) still require a non-empty track_ids.
    for (name, request) in [
        (
            "empty-ids.json",
            json!({
                "output_path": fx.s("empty-ids.wav"),
                "start_sec": 0.0,
                "end_sec": 1.0,
                "apply_pitch_edit": false,
                "track_ids": [],
                "track_selection": {"scope": "ids"}
            }),
        ),
        (
            "no-ids.json",
            json!({
                "output_path": fx.s("no-ids.wav"),
                "start_sec": 0.0,
                "end_sec": 1.0,
                "apply_pitch_edit": false
            }),
        ),
    ] {
        let path = fx.write(name, &request.to_string());
        let out = fx.run(&[
            "tool",
            "call",
            "hfs_export_audio",
            "--project",
            &project,
            "--request",
            &path,
        ]);
        assert_eq!(out.status, 2, "{}", out.stdout);
        let value = out.json();
        assert_eq!(value["code"], "INVALID_ARGUMENT", "{value}");
        let message = value["message"].as_str().unwrap_or_default();
        assert!(message.contains("track_ids"), "{message}");
    }
}

#[test]
fn validate_without_active_project_is_not_an_internal_error() {
    let fx = Fx::new();
    let out = fx.run(&["tool", "call", "hfs_validate"]);
    assert_eq!(out.status, 2, "{}", out.stdout);
    let value = out.json();
    assert_eq!(value["ok"], json!(false));
    assert_eq!(value["code"], "INVALID_ARGUMENT", "{value}");
    assert_eq!(
        value["details"]["reason"],
        json!("no_active_project"),
        "{value}"
    );
    assert!(
        value["details"]["next_action"].as_str().is_some(),
        "{value}"
    );

    let request = fx.write("validate.json", &json!({ "for_render": true }).to_string());
    let out = fx.run(&["tool", "call", "hfs_validate", "--request", &request]);
    assert_eq!(out.status, 2, "{}", out.stdout);
    let value = out.json();
    assert_eq!(value["code"], "INVALID_ARGUMENT", "{value}");
    assert_eq!(
        value["details"]["reason"],
        json!("no_active_project"),
        "{value}"
    );

    // An explicitly opened project still validates normally.
    let project = new_project(&fx, "validate", 2.0);
    let out = fx.run(&["tool", "call", "hfs_validate", "--project", &project]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    assert_eq!(out.json()["result"]["ok"], json!(true));
}

#[test]
fn directml_auto_path_does_not_emit_ort_error_lines() {
    let fx = Fx::new();
    let project = new_project(&fx, "dml-auto", 2.0);
    write_sine_wav(&fx.p("tone.wav"), 1.0);
    let ops = json!([
        {"kind": "create_track", "client_id": "voice", "name": "Voice"},
        {"kind": "import_clip", "client_id": "clip", "track_id": "voice", "path": fx.s("tone.wav"), "start_sec": 0.0},
        {"kind": "patch_track", "track_id": "voice", "patch": {"compose_enabled": true}}
    ]);
    let ops_path = fx.write("dml-ops.json", &ops.to_string());
    let edit = fx.run(&["edit", &project, "--operations", &ops_path, "--save"]);
    assert_eq!(edit.status, 0, "{}", edit.stdout);
    let track_id = edit.json()["result"]["created_track_ids"][0]
        .as_str()
        .unwrap()
        .to_string();

    let waited = fx.run(&[
        "--log-level",
        "high",
        "wait-ready",
        &project,
        "--target",
        "pitch-analysis",
        "--track-id",
        &track_id,
        "--timeout-ms",
        "30000",
    ]);
    assert_eq!(waited.status, 0, "{}", waited.stdout);
    assert!(
        !waited.stderr.contains("[E:onnxruntime]"),
        "{}",
        waited.stderr
    );
    assert!(
        !waited
            .stderr
            .contains("fallback to CPU EP has been explicitly disabled"),
        "{}",
        waited.stderr
    );

    let transform = fx.write(
        "dml-transform.json",
        &json!([{
            "kind": "transform_curve",
            "track_id": track_id,
            "param": "pitch",
            "start_sec": 0.0,
            "end_sec": 1.0,
            "transform": {"mode": "flatten_to_note", "target_midi": 60.0}
        }])
        .to_string(),
    );
    let edited = fx.run(&["edit", &project, "--operations", &transform, "--save"]);
    assert_eq!(edited.status, 0, "{}", edited.stdout);

    let rendered = fx.run(&[
        "--log-level",
        "high",
        "render",
        &project,
        "--tracks",
        "all",
        "--output",
        &fx.s("dml-auto.wav"),
    ]);
    assert_eq!(rendered.status, 0, "{}", rendered.stdout);
    assert!(
        !rendered.stderr.contains("[E:onnxruntime]"),
        "{}",
        rendered.stderr
    );
    assert!(
        !rendered
            .stderr
            .contains("fallback to CPU EP has been explicitly disabled"),
        "{}",
        rendered.stderr
    );
    assert!(
        !rendered.stderr.contains("\"level\":\"error\""),
        "{}",
        rendered.stderr
    );
    if cfg!(target_os = "windows") {
        assert!(
            rendered.stderr.contains("strict probe skipped"),
            "high log must keep the EP decision diagnostic: {}",
            rendered.stderr
        );
    }
}

#[test]
fn create_track_compose_enabled_allows_parameter_edits_without_patch() {
    let fx = Fx::new();
    let project = new_project(&fx, "compose", 2.0);
    write_sine_wav(&fx.p("tone.wav"), 1.0);
    let ops = json!([
        {"kind": "create_track", "client_id": "voice", "name": "Voice", "compose_enabled": true},
        {"kind": "import_clip", "client_id": "clip", "track_id": "voice", "path": fx.s("tone.wav"), "start_sec": 0.0},
        {"kind": "transform_curve", "track_id": "voice", "param": "pitch", "start_sec": 0.0, "end_sec": 1.0,
         "transform": {"mode": "flatten_to_note", "target_midi": 60.0}}
    ]);
    let path = fx.write("compose-ops.json", &ops.to_string());
    let out = fx.run(&["edit", &project, "--operations", &path, "--dry-run"]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    assert_eq!(
        out.json()["result"]["preflight"]["verdict"],
        "passed",
        "{}",
        out.stdout
    );

    let applied = fx.run(&["edit", &project, "--operations", &path, "--save"]);
    assert_eq!(applied.status, 0, "{}", applied.stdout);
    let tracks = fx.run(&["query", &project, "--kind", "tracks"]).json();
    let track = tracks["result"]["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|track| track["name"] == "Voice")
        .unwrap();
    assert_eq!(track["compose_enabled"], true, "{track}");
}

// ---------------------------------------------------------------- hifs batch vars

#[test]
fn batch_vars_resolve_in_check_and_execution() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("in.wav"), 1.0);
    let manifest = json!({
        "schema": "hifs-headless-batch/1",
        "jobs": [{
            "id": "a",
            "input_audio": fx.s("in.wav"),
            "project": {"kind": "scratch", "name": "vars"},
            "vars": [{"name": "half", "expr": "input.duration_sec / 2"}],
            "steps": [{"tool": "hfs_edit", "arguments": {"operations": [
                {"kind": "create_track", "client_id": "voice", "name": "Voice"},
                {"kind": "set_project_length", "seconds": "{{vars.half}}"}
            ]}}]
        }]
    });
    let path = fx.write("vars.json", &manifest.to_string());
    let check = fx.run(&["batch", &path, "--check"]);
    assert_eq!(check.status, 0, "{}", check.stdout);
    let value = check.json();
    assert_eq!(value["result"]["preflight"]["verdict"], "passed");
    assert_eq!(
        value["result"]["jobs"][0]["resolved_vars"]["half"],
        json!(0.5)
    );

    let run = fx.run(&["batch", &path]);
    assert_eq!(run.status, 0, "{}", run.stdout);
    assert_eq!(run.json()["result"]["summary"]["succeeded"], json!(1));
}

#[test]
fn batch_vars_check_reports_stable_reasons() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("in.wav"), 1.0);
    let cases = [
        ("1 +", "batch_var_syntax"),
        ("vars.missing + 1", "batch_var_unknown"),
        ("1 + true", "batch_var_type"),
        ("1 / 0", "batch_var_eval"),
    ];
    for (expr, reason) in cases {
        let manifest = json!({
            "schema": "hifs-headless-batch/1",
            "jobs": [{
                "id": "a",
                "input_audio": fx.s("in.wav"),
                "project": {"kind": "scratch", "name": "vars"},
                "vars": [{"name": "v", "expr": expr}],
                "steps": [{"tool": "hfs_edit", "arguments": {"operations": [
                    {"kind": "create_track", "client_id": "voice", "name": "Voice"}
                ]}}]
            }]
        });
        let path = fx.write("vars.json", &manifest.to_string());
        let out = fx.run(&["batch", &path, "--check"]);
        assert_eq!(out.status, 4, "{expr}: {}", out.stdout);
        let value = out.json();
        assert_eq!(value["code"], "PREFLIGHT_BLOCKED", "{expr}: {value}");
        let error = &value["result"]["errors"][0];
        assert_eq!(error["details"]["reason"], reason, "{expr}: {value}");
        assert_eq!(error["details"]["job_index"], json!(0), "{expr}: {value}");
        assert_eq!(
            error["details"]["field"], "/jobs/0/vars/0/expr",
            "{expr}: {value}"
        );
        assert_eq!(error["job"], json!(0), "{expr}: {value}");
        assert_eq!(
            value["result"]["jobs"][0]["resolved_vars"],
            json!({}),
            "{expr}: {value}"
        );
    }
}

#[test]
fn export_peak_guard_receipt_and_validation() {
    let fx = Fx::new();
    let project = project_with_clip(&fx);
    let track_id = track_id_by_name(&fx, &project, "Voice");

    let request = json!({
        "output_path": fx.s("guarded.wav"),
        "start_sec": 0.0,
        "end_sec": 1.0,
        "track_ids": [track_id],
        "apply_pitch_edit": false,
        "peak_guard_dbfs": -20.0
    });
    let request_path = fx.write("guarded.json", &request.to_string());
    let out = fx.run(&[
        "tool",
        "call",
        "hfs_export_audio",
        "--project",
        &project,
        "--request",
        &request_path,
    ]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let value = out.json();
    let guard = &value["result"]["peak_guard"];
    assert_eq!(guard["target_dbfs"], json!(-20.0));
    assert!(guard["applied_gain_db"].as_f64().unwrap() < 0.0, "{guard}");
    assert!(
        guard["peak_after_dbfs"].as_f64().unwrap() <= -20.0 + 1e-3,
        "{guard}"
    );
    assert_eq!(guard["clipped_after"], json!(0));
    assert!(value["result"]["peak_dbfs"].as_f64().unwrap() <= -20.0 + 1e-3);

    let plain = json!({
        "output_path": fx.s("plain.wav"),
        "start_sec": 0.0,
        "end_sec": 1.0,
        "track_ids": [track_id],
        "apply_pitch_edit": false
    });
    let plain_path = fx.write("plain.json", &plain.to_string());
    let out = fx.run(&[
        "tool",
        "call",
        "hfs_export_audio",
        "--project",
        &project,
        "--request",
        &plain_path,
    ]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    assert!(out.json()["result"].get("peak_guard").is_none());

    let bad = json!({
        "output_path": fx.s("bad.wav"),
        "start_sec": 0.0,
        "end_sec": 1.0,
        "track_ids": [track_id],
        "peak_guard_dbfs": -61.0
    });
    let bad_path = fx.write("bad-guard.json", &bad.to_string());
    let out = fx.run(&[
        "tool",
        "call",
        "hfs_export_audio",
        "--project",
        &project,
        "--request",
        &bad_path,
    ]);
    assert_eq!(out.status, 2, "{}", out.stdout);
    let value = out.json();
    assert_eq!(value["code"], "INVALID_ARGUMENT");
    assert_eq!(value["details"]["reason"], "peak_guard_out_of_range");
    assert!(!fx.p("bad.wav").exists());
}
#[test]
fn legacy_batch_schema_names_the_expected_schema() {
    let fx = Fx::new();
    let legacy = ["hfs", "-headless-batch/1"].concat();
    let manifest = json!({"schema": legacy, "jobs": []});
    let path = fx.write("legacy-batch.json", &manifest.to_string());
    let out = fx.run(&["batch", &path]);
    assert_eq!(out.status, 2, "{}", out.stdout);
    let value = out.json();
    assert_eq!(value["code"], "INVALID_ARGUMENT");
    assert_eq!(value["details"]["reason"], "schema_mismatch");
    assert_eq!(value["details"]["expected"], "hifs-headless-batch/1");
}
// ---------------------------------------------------------------- hifs flow

#[test]
fn flow_list_is_ordered_and_reports_typed_params_without_side_effects() {
    let fx = Fx::new();
    let before = directory_snapshot(fx.dir.path());
    let out = fx.run(&["flow", "list"]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let value = out.json();
    assert_success_envelope(&value, "flow list");
    let flows = value["result"]["flows"].as_array().unwrap();
    let ids: Vec<&str> = flows
        .iter()
        .map(|flow| flow["id"].as_str().unwrap())
        .collect();
    assert_eq!(
        ids,
        vec![
            "flatten-to-note",
            "vibrato",
            "flatten-to-note-vibrato",
            "pitch-shift",
            "parallel-harmony",
        ]
    );
    let first = &flows[0];
    assert_eq!(first["title"], "拉平到音高");
    assert!(first["summary"].as_str().unwrap().contains("C4"));
    assert_eq!(first["requires"], json!(["pitch_analysis"]));
    let param = &first["params"][0];
    assert_eq!(param["name"], "target_midi");
    assert_eq!(param["type"], "number");
    assert_eq!(param["default"], json!(60));
    assert_eq!(param["min"], json!(0));
    assert_eq!(param["max"], json!(127));
    assert!(param["description"].as_str().unwrap().contains("MIDI"));
    assert_eq!(
        directory_snapshot(fx.dir.path()),
        before,
        "flow list must not write"
    );
}

#[test]
fn flow_show_reports_effective_params_definition_and_step_catalog() {
    let fx = Fx::new();
    let out = fx.run(&["flow", "show", "flatten-to-note", "--set", "target_midi=62"]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let value = out.json();
    assert_success_envelope(&value, "flow show");
    let result = &value["result"];
    assert_eq!(result["flow"]["id"], "flatten-to-note");
    assert_eq!(result["params"]["target_midi"], json!(62));
    assert_eq!(result["definition"]["schema"], "hifs-flow/1");
    assert_eq!(result["definition"]["params"][0]["default"], json!(62));
    assert_eq!(result["definition"]["steps"][0]["type"], "call");
    assert_eq!(result["definition"]["steps"][0]["name"], "flatten-to-note");
    assert_eq!(
        result["definition"]["steps"][0]["arguments"]["target_midi"],
        "$target_midi"
    );
    let catalog = result["step_catalog"].as_array().unwrap();
    let flatten = catalog
        .iter()
        .find(|step| step["name"] == "flatten-to-note")
        .unwrap();
    assert!(flatten["params"]
        .as_array()
        .unwrap()
        .iter()
        .any(|param| param["name"] == "target_midi"));
    assert!(catalog.iter().any(|step| step["name"] == "raw"));

    let json_out = fx
        .run(&[
            "flow",
            "show",
            "flatten-to-note",
            "--set",
            "target_midi=62",
            "--definition",
        ])
        .json();
    assert_eq!(json_out["result"]["schema"], "hifs-flow/1");
    assert_eq!(json_out["result"]["params"][0]["default"], json!(62));

    let compiled = fx
        .run(&[
            "flow",
            "show",
            "flatten-to-note",
            "--set",
            "target_midi=62",
            "--compiled",
        ])
        .json();
    assert_eq!(compiled["result"]["schema"], "hifs-headless-batch/1");
    let job = &compiled["result"]["jobs"][0];
    assert_eq!(job["id"], "preview");
    assert_eq!(job["vars"][0]["name"], "target_midi");
    assert_eq!(job["vars"][0]["value"], json!(62));
    let operations = job["steps"][0]["arguments"]["operations"]
        .as_array()
        .unwrap();
    assert_eq!(operations[0]["kind"], "create_track");
    assert!(operations
        .iter()
        .any(|operation| operation["kind"] == "transform_curve"
            && operation["transform"]["mode"] == "flatten_to_note"));
}

#[test]
fn flow_new_writes_an_editable_flow_and_respects_overwrite() {
    let fx = Fx::new();
    let out = fx.run(&[
        "flow",
        "new",
        "my-flow.hifs",
        "--from",
        "flatten-to-note",
        "--set",
        "target_midi=62",
    ]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let value = out.json();
    assert_success_envelope(&value, "flow new");
    assert_eq!(value["result"]["flow_id"], "flatten-to-note");
    assert_eq!(value["result"]["overwritten"], false);
    assert!(value["result"]["path"]
        .as_str()
        .unwrap()
        .ends_with("my-flow.hifs"));
    let text = std::fs::read_to_string(fx.p("my-flow.hifs")).unwrap();
    assert!(text.contains("param target_midi number = 62 [0..127]"));
    assert!(text.contains("step flatten-to-note target_midi=$target_midi"));
    assert!(text.contains("output peak_guard_dbfs=-1.0"));

    let again = fx.run(&["flow", "new", "my-flow.hifs", "--from", "flatten-to-note"]);
    assert_eq!(again.status, 4, "{}", again.stdout);
    let value = again.json();
    assert_failure_envelope(&value, "flow new");
    assert_eq!(value["code"], "MCP_OVERWRITE_DENIED");
    assert_eq!(value["details"]["reason"], "target_exists");

    let overwrite = fx.run(&[
        "--overwrite",
        "flow",
        "new",
        "my-flow.hifs",
        "--set",
        "target_midi=62",
    ]);
    assert_eq!(overwrite.status, 0, "{}", overwrite.stdout);
    assert_eq!(overwrite.json()["result"]["overwritten"], true);

    let default_name = fx.run(&["flow", "new", "--from", "vibrato", "--set", "depth=0.3"]);
    assert_eq!(default_name.status, 0, "{}", default_name.stdout);
    assert!(fx.p("vibrato.hifs").is_file());

    write_sine_wav(&fx.p("in.wav"), 1.0);
    let check = fx.run(&[
        "flow",
        "run",
        "my-flow.hifs",
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
        "--check",
    ]);
    assert_eq!(check.status, 0, "{}", check.stdout);
    let value = check.json();
    assert_eq!(
        value["result"]["jobs"][0]["resolved_vars"]["target_midi"],
        json!(62)
    );
    assert!(!fx.p("out.wav").exists());
}

#[test]
fn flow_run_inline_steps_compile_without_json() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("in.wav"), 1.0);
    let before = directory_snapshot(fx.dir.path());
    let out = fx.run(&[
        "flow",
        "run",
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
        "--step",
        "flatten-to-note target_midi=62",
        "--step",
        "vibrato rate_hz=5.5 depth=0.3",
        "--check",
    ]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let value = out.json();
    assert_success_envelope(&value, "flow run");
    assert_eq!(value["result"]["preflight"]["verdict"], "passed");
    assert_eq!(value["result"]["preflight"]["action"], "execute");
    assert_eq!(value["result"]["jobs"].as_array().unwrap().len(), 1);
    assert_eq!(value["result"]["jobs"][0]["id"], "in.wav");
    assert_eq!(value["result"]["jobs"][0]["steps"][0]["tool"], "hfs_edit");
    assert_eq!(value["result"]["jobs"][0]["steps"][0]["checked"], true);
    assert_eq!(value["result"]["manifest"], "<--step>");
    assert!(!fx.p("out.wav").exists());
    assert_eq!(directory_snapshot(fx.dir.path()), before);

    let summary = fx.run(&[
        "flow",
        "run",
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
        "--step",
        "flatten-to-note target_midi=62",
        "--check",
        "--summary",
    ]);
    assert_eq!(summary.status, 0, "{}", summary.stdout);
    let summary = summary.json();
    assert!(summary["result"].get("jobs").is_none());
    assert_eq!(summary["result"]["summary"]["jobs"], json!(1));
}

#[test]
fn flow_run_executes_and_reports_a_verifiable_report() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("in.wav"), 1.0);
    let report = fx.s("flow.report.json");
    let out = fx.run(&[
        "flow",
        "run",
        "flatten-to-note",
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
        "--set",
        "target_midi=62",
        "--report",
        &report,
    ]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let value = out.json();
    assert_success_envelope(&value, "flow run");
    let result = &value["result"];
    assert_eq!(result["schema"], "hifs-headless-report/1");
    assert_eq!(result["summary"]["succeeded"], json!(1));
    assert_eq!(result["summary"]["failed"], json!(0));
    assert_eq!(result["jobs"][0]["id"], "in.wav");
    assert_eq!(result["jobs"][0]["input"]["duration_sec"], json!(1.0));
    assert_eq!(result["jobs"][0]["resolved_vars"]["target_midi"], json!(62));
    assert_eq!(result["jobs"][0]["outputs"][0]["frames"], json!(44100));
    assert_eq!(
        result["jobs"][0]["outputs"][0]["peak_guard"]["target_dbfs"],
        json!(-1.0)
    );
    assert!(fx.p("out.wav").is_file());

    let on_disk: Value = serde_json::from_str(&std::fs::read_to_string(&report).unwrap()).unwrap();
    assert_eq!(on_disk, *result);
    let verify = fx.run(&["verify", &report]);
    assert_eq!(verify.status, 0, "{}", verify.stdout);
    assert_eq!(verify.json()["result"]["checked"], json!(1));
}

#[test]
fn flow_check_is_read_only_and_reports_resolved_vars() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("in.wav"), 1.0);
    let before = directory_snapshot(fx.dir.path());
    let out = fx.run(&[
        "flow",
        "run",
        "vibrato",
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
        "--set",
        "depth=0.3",
        "--check",
    ]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let value = out.json();
    let result = &value["result"];
    assert_eq!(result["preflight"]["verdict"], "passed");
    assert_eq!(result["preflight"]["action"], "execute");
    let resolved = &result["jobs"][0]["resolved_vars"];
    assert_eq!(resolved["depth"], json!(0.3));
    assert_eq!(resolved["rate_hz"], json!(5.5));
    assert!(resolved["vib_end"].as_f64().unwrap() > 0.7);
    assert!(!fx.p("out.wav").exists());
    assert_eq!(
        directory_snapshot(fx.dir.path()),
        before,
        "--check must not write"
    );
}

#[test]
fn flow_param_errors_are_stable_and_actionable() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("in.wav"), 1.0);
    let input = fx.s("in.wav");
    let output = fx.s("out.wav");
    let cases: Vec<(Vec<&str>, &str)> = vec![
        (vec!["--set", "nope=1"], "flow_param_unknown"),
        (vec!["--set", "target_midi"], "flow_param_malformed"),
        (vec!["--set", "target_midi=abc"], "flow_param_type"),
        (vec!["--set", "target_midi=128"], "flow_param_range"),
        (
            vec!["--set", "target_midi=60", "--set", "target_midi=61"],
            "flow_param_duplicate",
        ),
    ];
    for (extra, reason) in cases {
        let mut args = vec![
            "flow",
            "run",
            "flatten-to-note",
            "--input",
            input.as_str(),
            "--output",
            output.as_str(),
            "--check",
        ];
        args.extend(extra);
        let out = fx.run(&args);
        assert_eq!(out.status, 2, "{reason}: {}", out.stdout);
        let value = out.json();
        assert_failure_envelope(&value, "flow run");
        assert_eq!(value["code"], "INVALID_ARGUMENT", "{reason}: {value}");
        assert_eq!(value["details"]["reason"], reason, "{reason}: {value}");
        if reason == "flow_param_unknown" {
            assert!(value["details"]["available"]
                .as_array()
                .unwrap()
                .iter()
                .any(|item| item == "target_midi"));
        }
        assert!(!fx.p("out.wav").exists(), "{reason} must not create output");
    }

    let unknown = fx.run(&[
        "flow",
        "run",
        "no-such-flow",
        "--input",
        &input,
        "--output",
        &output,
        "--check",
    ]);
    assert_eq!(unknown.status, 2, "{}", unknown.stdout);
    let value = unknown.json();
    assert_eq!(value["code"], "INVALID_ARGUMENT");
    assert_eq!(value["details"]["reason"], "flow_unknown");
    assert!(value["details"]["available"]
        .as_array()
        .unwrap()
        .iter()
        .any(|item| item == "flatten-to-note"));
}

#[test]
fn flow_syntax_errors_report_file_line_and_column() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("in.wav"), 1.0);
    let input = fx.s("in.wav");
    let output = fx.s("out.wav");

    let unknown_step_path = fx.write(
        "unknown-step.hifs",
        "param target_midi number = 60 [0..127]\nstep pull-to-note target_midi=$target_midi\n",
    );
    let out = fx.run(&[
        "flow",
        "run",
        &unknown_step_path,
        "--input",
        &input,
        "--output",
        &output,
        "--check",
    ]);
    assert_eq!(out.status, 2, "{}", out.stdout);
    let value = out.json();
    assert_eq!(value["code"], "INVALID_ARGUMENT");
    assert_eq!(value["details"]["reason"], "flow_unknown_step");
    assert_eq!(value["details"]["file"], unknown_step_path);
    assert_eq!(value["details"]["line"], json!(2));
    assert!(value["details"]["column"].as_u64().unwrap() >= 1);
    assert!(value["details"]["available"]
        .as_array()
        .unwrap()
        .iter()
        .any(|item| item == "flatten-to-note"));

    let bad_directive = fx.write("bad-directive.hifs", "step flatten-to-note\nwat is this\n");
    let out = fx.run(&[
        "flow",
        "run",
        &bad_directive,
        "--input",
        &input,
        "--output",
        &output,
        "--check",
    ]);
    assert_eq!(out.status, 2, "{}", out.stdout);
    let value = out.json();
    assert_eq!(value["details"]["reason"], "flow_syntax");
    assert_eq!(value["details"]["file"], bad_directive);
    assert_eq!(value["details"]["line"], json!(2));

    let out = fx.run(&[
        "flow",
        "run",
        "--step",
        "vibrato depth=abc",
        "--input",
        &input,
        "--output",
        &output,
        "--check",
    ]);
    assert_eq!(out.status, 2, "{}", out.stdout);
    let value = out.json();
    assert_eq!(value["details"]["reason"], "flow_step_argument");
    assert_eq!(value["details"]["file"], "<--step>");
    assert_eq!(value["details"]["line"], json!(1));
    assert!(value["details"]["available"]
        .as_array()
        .unwrap()
        .iter()
        .any(|item| item == "depth"));
    assert!(!fx.p("out.wav").exists());
}

#[test]
fn flow_run_input_expansion_and_name_pattern_are_deterministic() {
    let fx = Fx::new();
    std::fs::create_dir_all(fx.p("in/sub")).unwrap();
    write_sine_wav(&fx.p("in/a.wav"), 0.5);
    write_sine_wav(&fx.p("in/sub/b.wav"), 0.5);
    let before = directory_snapshot(fx.dir.path());
    let out = fx.run(&[
        "flow",
        "run",
        "flatten-to-note",
        "--input-dir",
        &fx.s("in"),
        "--output-dir",
        &fx.s("out"),
        "--recursive",
        "--name",
        "{stem}_{target_midi}.{ext}",
        "--set",
        "target_midi=62",
        "--check",
        "--jobs",
        "3",
    ]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let value = out.json();
    let jobs = value["result"]["jobs"].as_array().unwrap();
    let ids: Vec<&str> = jobs.iter().map(|job| job["id"].as_str().unwrap()).collect();
    assert_eq!(ids, vec!["a.wav", "sub/b.wav"]);
    for (job, expected) in jobs.iter().zip(["a_62.wav", "b_62.wav"]) {
        let export = job["steps"]
            .as_array()
            .unwrap()
            .iter()
            .find(|step| step["tool"] == "hfs_export_audio")
            .unwrap();
        assert_eq!(
            std::path::Path::new(export["plan"]["output_path"].as_str().unwrap())
                .file_name()
                .unwrap(),
            expected
        );
    }
    assert!(
        !fx.p("out").exists(),
        "flow run --check must not create the output directory"
    );
    assert_eq!(directory_snapshot(fx.dir.path()), before);

    let serial = fx
        .run(&[
            "flow",
            "run",
            "flatten-to-note",
            "--input-dir",
            &fx.s("in"),
            "--output-dir",
            &fx.s("out2"),
            "--recursive",
            "--name",
            "{stem}_{target_midi}.{ext}",
            "--set",
            "target_midi=62",
            "--check",
        ])
        .json();
    let serial_ids: Vec<&str> = serial["result"]["jobs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|job| job["id"].as_str().unwrap())
        .collect();
    assert_eq!(serial_ids, ids, "--jobs must not change job order");

    let repeated = fx
        .run(&[
            "flow",
            "run",
            "--step",
            "flatten-to-note",
            "--input",
            &fx.s("in/sub/b.wav"),
            "--input",
            &fx.s("in/a.wav"),
            "--output-dir",
            &fx.s("out3"),
            "--check",
        ])
        .json();
    let repeated_ids: Vec<&str> = repeated["result"]["jobs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|job| job["id"].as_str().unwrap())
        .collect();
    assert_eq!(repeated_ids, vec!["b.wav", "a.wav"]);

    let default_names = fx
        .run(&[
            "flow",
            "run",
            "flatten-to-note",
            "--input-dir",
            &fx.s("in"),
            "--output-dir",
            &fx.s("out4"),
            "--recursive",
            "--check",
        ])
        .json();
    let default_jobs = default_names["result"]["jobs"].as_array().unwrap();
    let first_export = default_jobs[0]["steps"]
        .as_array()
        .unwrap()
        .iter()
        .find(|step| step["tool"] == "hfs_export_audio")
        .unwrap();
    assert!(first_export["plan"]["output_path"]
        .as_str()
        .unwrap()
        .ends_with("out4\\a.wav"));
}

#[test]
fn flow_run_output_name_collisions_escapes_and_overwrites_are_rejected() {
    let fx = Fx::new();
    std::fs::create_dir_all(fx.p("in/x")).unwrap();
    std::fs::create_dir_all(fx.p("in/y")).unwrap();
    write_sine_wav(&fx.p("in/x/same.wav"), 0.5);
    write_sine_wav(&fx.p("in/y/same.wav"), 0.5);

    let collision = fx.run(&[
        "flow",
        "run",
        "flatten-to-note",
        "--input-dir",
        &fx.s("in"),
        "--output-dir",
        &fx.s("out"),
        "--recursive",
        "--name",
        "{stem}.{ext}",
        "--check",
    ]);
    assert_eq!(collision.status, 2, "{}", collision.stdout);
    assert_eq!(
        collision.json()["details"]["reason"],
        "flow_output_collision"
    );

    let escape = fx.run(&[
        "flow",
        "run",
        "flatten-to-note",
        "--input-dir",
        &fx.s("in"),
        "--output-dir",
        &fx.s("out"),
        "--recursive",
        "--name",
        "../escape.{ext}",
        "--check",
    ]);
    assert_eq!(escape.status, 2, "{}", escape.stdout);
    assert_eq!(escape.json()["details"]["reason"], "flow_output_escape");

    let token = fx.run(&[
        "flow",
        "run",
        "flatten-to-note",
        "--input",
        &fx.s("in/x/same.wav"),
        "--output-dir",
        &fx.s("out"),
        "--name",
        "{nope}.{ext}",
        "--check",
    ]);
    assert_eq!(token.status, 2, "{}", token.stdout);
    assert_eq!(token.json()["details"]["reason"], "flow_name_token_unknown");
    assert!(token.json()["details"]["available"].is_array());

    let name_without_dir = fx.run(&[
        "flow",
        "run",
        "flatten-to-note",
        "--input",
        &fx.s("in/x/same.wav"),
        "--output",
        &fx.s("out.wav"),
        "--name",
        "renamed.{ext}",
        "--check",
    ]);
    assert_eq!(name_without_dir.status, 2, "{}", name_without_dir.stdout);
    assert_eq!(
        name_without_dir.json()["details"]["reason"],
        "flow_name_requires_output_dir"
    );

    write_sine_wav(&fx.p("in/other.wav"), 0.5);
    let two_inputs_one_output = fx.run(&[
        "flow",
        "run",
        "flatten-to-note",
        "--input",
        &fx.s("in/x/same.wav"),
        "--input",
        &fx.s("in/other.wav"),
        "--output",
        &fx.s("out.wav"),
        "--check",
    ]);
    assert_eq!(
        two_inputs_one_output.status, 2,
        "{}",
        two_inputs_one_output.stdout
    );
    assert_eq!(
        two_inputs_one_output.json()["details"]["reason"],
        "flow_output_dir_required"
    );

    std::fs::create_dir_all(fx.p("out")).unwrap();
    std::fs::write(fx.p("out/same.wav"), b"occupied").unwrap();
    let existing = fx.run(&[
        "flow",
        "run",
        "flatten-to-note",
        "--input",
        &fx.s("in/x/same.wav"),
        "--output-dir",
        &fx.s("out"),
        "--name",
        "{stem}.{ext}",
        "--check",
    ]);
    assert_eq!(existing.status, 4, "{}", existing.stdout);
    assert_eq!(existing.json()["code"], "MCP_OVERWRITE_DENIED");
    assert_eq!(existing.json()["details"]["reason"], "target_exists");

    let overwrite = fx.run(&[
        "flow",
        "run",
        "flatten-to-note",
        "--input",
        &fx.s("in/x/same.wav"),
        "--output-dir",
        &fx.s("out"),
        "--name",
        "{stem}.{ext}",
        "--overwrite",
        "--check",
    ]);
    assert_eq!(overwrite.status, 0, "{}", overwrite.stdout);
    assert_eq!(overwrite.json()["result"]["preflight"]["verdict"], "passed");
}

#[test]
fn flow_run_quiet_silences_success_but_not_failure() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("in.wav"), 1.0);
    let ok = fx.run(&[
        "flow",
        "run",
        "flatten-to-note",
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
        "--set",
        "target_midi=62",
        "--check",
        "--quiet",
    ]);
    assert_eq!(ok.status, 0, "{}", ok.stderr);
    assert!(
        ok.stdout.is_empty(),
        "--quiet success must print nothing: {}",
        ok.stdout
    );

    let fail = fx.run(&[
        "flow",
        "run",
        "flatten-to-note",
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
        "--set",
        "target_midi=999",
        "--quiet",
    ]);
    assert_eq!(fail.status, 2, "{}", fail.stderr);
    assert!(
        fail.stdout.is_empty(),
        "--quiet failure keeps stdout empty: {}",
        fail.stdout
    );
    let envelope: Value = serde_json::from_str(fail.stderr.trim()).unwrap_or_else(|error| {
        panic!(
            "--quiet failure must write the envelope to stderr ({error}): {:?}",
            fail.stderr
        )
    });
    assert_eq!(envelope["ok"], false);
    assert_eq!(envelope["code"], "INVALID_ARGUMENT");
    assert_eq!(envelope["details"]["reason"], "flow_param_range");
}

#[test]
fn flow_commands_are_model_free_and_describe_advertises_them() {
    let fx = Fx::new();
    let missing_models = fx.s("no-such-models");
    for args in [
        vec!["--models-dir", &missing_models, "flow", "list"],
        vec!["--models-dir", &missing_models, "flow", "show", "vibrato"],
    ] {
        let out = fx.run(&args);
        assert_eq!(out.status, 0, "{}: {}", args.join(" "), out.stdout);
    }
    let value = fx.run(&["describe"]).json();
    let result = &value["result"];
    let capabilities = result["capabilities"].as_array().unwrap();
    for capability in [
        "flow-run",
        "flow-library",
        "json-output",
        "safe-vars",
        "peak-guard",
    ] {
        assert!(
            capabilities.iter().any(|item| item == capability),
            "missing capability {capability}: {value}"
        );
    }
    assert!(!capabilities.iter().any(|item| item == "process-templates"));
    assert_eq!(
        result["flows"],
        json!([
            "flatten-to-note",
            "vibrato",
            "flatten-to-note-vibrato",
            "pitch-shift",
            "parallel-harmony"
        ])
    );
    assert!(result.get("recipe_templates").is_none());
    let commands = result["command_details"].as_array().unwrap();
    for name in ["flow list", "flow show", "flow new", "flow run"] {
        assert!(
            commands.iter().any(|row| row["name"] == name),
            "missing command {name}: {value}"
        );
    }
    let flow_run = commands
        .iter()
        .find(|row| row["name"] == "flow run")
        .unwrap();
    assert!(flow_run["usage"].as_str().unwrap().contains("--step"));
    let brief = fx.run(&["describe", "--brief"]).json();
    assert!(brief["result"]["flows"].is_array());
    assert!(brief["result"].get("recipe_templates").is_none());
    let topics = result["guide_topics"].as_array().unwrap();
    assert!(topics.iter().any(|topic| topic == "scripting"));
}

#[test]
fn flow_old_entrypoints_are_gone() {
    let fx = Fx::new();
    for args in [
        vec!["process", "--help"],
        vec!["recipe", "--help"],
        vec!["batch", "--from-dir", "in"],
    ] {
        let out = fx.run(&args);
        assert_eq!(out.status, 2, "{:?}: {}", args, out.stdout);
        assert!(
            out.stdout.contains("INVALID_ARGUMENT"),
            "{:?}: {}",
            args,
            out.stdout
        );
    }
}

#[test]
fn flow_list_defaults_to_human_text_and_json_is_opt_in() {
    let fx = Fx::new();
    let text = fx.run_text(&["flow", "list"]);
    assert_eq!(text.status, 0, "{}", text.stderr);
    assert!(
        !text.stdout.trim_start().starts_with('{'),
        "default output must not be a JSON envelope: {}",
        text.stdout
    );
    assert!(text.stdout.contains("flatten-to-note"));
    assert!(text.stdout.contains("拉平到音高"));
    assert!(text.stdout.contains("target_midi"));

    let json = fx.run(&["flow", "list"]);
    assert_eq!(json.status, 0);
    let value = json.json();
    assert_success_envelope(&value, "flow list");
    assert_eq!(value["result"]["flows"].as_array().unwrap().len(), 5);

    // A global flag is accepted before the subcommand as well as after it.
    let before = fx.run_text(&["--json", "flow", "list"]);
    assert_eq!(before.status, 0, "{}", before.stderr);
    assert_success_envelope(&before.json(), "flow list");
}

#[test]
fn flow_show_defaults_to_human_text_and_definition_flag_is_explicit() {
    let fx = Fx::new();
    let text = fx.run_text(&["flow", "show", "flatten-to-note", "--set", "target_midi=62"]);
    assert_eq!(text.status, 0, "{}", text.stderr);
    assert!(text.stdout.contains("flatten-to-note"));
    assert!(
        text.stdout.contains("target_midi: number = 62"),
        "{}",
        text.stdout
    );
    assert!(text.stdout.contains("steps:"), "{}", text.stdout);
    assert!(!text.stdout.trim_start().starts_with('{'));

    let definition = fx
        .run(&["flow", "show", "flatten-to-note", "--definition"])
        .json();
    assert_eq!(definition["result"]["schema"], "hifs-flow/1");
    assert_eq!(definition["result"]["params"][0]["default"], json!(60));
}

#[test]
fn flow_run_default_text_reports_jobs_and_summary() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("in.wav"), 1.0);
    let out = fx.run_text(&[
        "flow",
        "run",
        "flatten-to-note",
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
        "--set",
        "target_midi=62",
    ]);
    assert_eq!(out.status, 0, "{}", out.stderr);
    assert!(!out.stdout.trim_start().starts_with('{'), "{}", out.stdout);
    assert!(out.stdout.contains("ok  in.wav -> "), "{}", out.stdout);
    assert!(out.stdout.contains("out.wav"), "{}", out.stdout);
    assert!(
        out.stdout
            .contains("summary: jobs=1 succeeded=1 failed=0 skipped=0"),
        "{}",
        out.stdout
    );

    let json = fx.run(&[
        "flow",
        "run",
        "flatten-to-note",
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out2.wav"),
        "--set",
        "target_midi=62",
    ]);
    assert_eq!(json.status, 0, "{}", json.stdout);
    assert_success_envelope(&json.json(), "flow run");
}

#[test]
fn flow_output_end_sec_must_resolve_to_a_number() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("in.wav"), 1.0);
    let flow = fx.write(
        "bad-end.hifs",
        "param note string = hello\nstep flatten-to-note target_midi=60\noutput end_sec=$note\n",
    );
    let check = fx.run(&[
        "flow",
        "run",
        &flow,
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
        "--check",
    ]);
    assert_eq!(check.status, 4, "{}", check.stdout);
    let value = check.json();
    let error = value["result"]["errors"]
        .as_array()
        .unwrap()
        .iter()
        .find(|error| error["details"]["reason"] == "invalid_tool_arguments")
        .unwrap_or_else(|| panic!("missing invalid_tool_arguments: {value}"));
    assert!(
        error["details"]["hint"]
            .as_str()
            .unwrap_or("")
            .contains("end_sec must resolve to a number"),
        "{error}"
    );
}

#[test]
fn flow_run_check_and_run_agree_on_end_sec() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("in.wav"), 1.0);
    let flow = fx.write(
        "double-stretch.hifs",
        "var out_sec = input.duration_sec * 2\nstep time-stretch factor=2\noutput end_sec=$out_sec\n",
    );
    let check = fx.run(&[
        "flow",
        "run",
        &flow,
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
        "--check",
    ]);
    assert_eq!(check.status, 0, "{}", check.stdout);
    let checked = check.json();
    let plan_end = checked["result"]["jobs"][0]["steps"][2]["plan"]["end_sec"]
        .as_f64()
        .unwrap();

    let run = fx.run(&[
        "flow",
        "run",
        &flow,
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
    ]);
    assert_eq!(run.status, 0, "{}", run.stdout);
    let probe = fx.run(&["probe", &fx.s("out.wav")]).json();
    let duration = probe["result"]["duration_sec"].as_f64().unwrap();
    assert!(
        (duration - plan_end).abs() <= 1.0 / 44_100.0 + 1e-9,
        "check plan end_sec {plan_end} vs probe duration {duration}"
    );
}

#[test]
fn flow_curve_window_past_analyzed_audio_is_actionable() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("in.wav"), 1.0);
    let flow = fx.write(
        "curve-before-stretch.hifs",
        "var out_sec = input.duration_sec * 2\nstep vibrato rate_hz=5.5 depth=0.25 end_sec=$out_sec\nraw {\"kind\":\"patch_clip\",\"clip_id\":\"main_clip\",\"patch\":{\"playback_rate\":0.5,\"length_sec\":\"{{vars.out_sec}}\"}}\nraw {\"kind\":\"set_project_length\",\"seconds\":\"{{vars.out_sec}}\"}\n",
    );
    let check = fx.run(&[
        "flow",
        "run",
        &flow,
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
        "--check",
    ]);
    assert_eq!(check.status, 4, "{}", check.stdout);
    let value = check.json();
    let error = value["result"]["errors"]
        .as_array()
        .unwrap()
        .iter()
        .find(|error| error["details"]["reason"] == "curve_value_out_of_range")
        .unwrap_or_else(|| panic!("missing curve_value_out_of_range: {value}"));
    assert_eq!(error["details"]["field"], "curve value");
    let range = error["details"]["range_sec"].as_array().unwrap();
    assert_eq!(range[0].as_f64().unwrap(), 0.0);
    assert_eq!(range[1].as_f64().unwrap(), 2.0);
    assert!(error["details"]["project_length_sec"].as_f64().unwrap() >= 1.0);
    assert_eq!(error["details"]["step"], json!(0));
    assert!(!error["details"]["remedies"].as_array().unwrap().is_empty());
}

#[test]
fn flow_show_exposes_effective_output_window() {
    let fx = Fx::new();
    let flow = fx.write(
        "window.hifs",
        "var out_sec = input.duration_sec * 2\nstep flatten-to-note target_midi=60\noutput end_sec=$out_sec\n",
    );
    let shown = fx.run(&["flow", "show", &flow]).json();
    assert_success_envelope(&shown, "flow show");
    assert_eq!(shown["result"]["output_window"]["start_sec"], json!(0.0));
    assert_eq!(
        shown["result"]["output_window"]["end_sec"],
        "{{vars.out_sec}}"
    );
    assert_eq!(
        shown["result"]["output_window"]["end_sec_source"],
        "output.end_sec"
    );

    let text = fx.run_text(&["flow", "show", &flow]);
    assert_eq!(text.status, 0, "{}", text.stderr);
    assert!(
        text.stdout
            .contains("export window: start_sec=0 end_sec={{vars.out_sec}} (from output.end_sec)"),
        "{}",
        text.stdout
    );

    let default = fx.run(&["flow", "show", "flatten-to-note"]).json();
    assert_eq!(
        default["result"]["output_window"]["end_sec"],
        "{{input.duration_sec}}"
    );
    assert_eq!(
        default["result"]["output_window"]["end_sec_source"],
        "input.duration_sec"
    );

    let compiled = fx.run(&["flow", "show", &flow, "--compiled"]).json();
    assert_eq!(compiled["result"]["schema"], "hifs-headless-batch/1");
    assert_eq!(
        compiled["result"]["jobs"][0]["steps"][2]["export_end_sec_source"],
        "output.end_sec"
    );
}

#[test]
fn flow_time_stretch_step_doubles_the_audio() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("in.wav"), 1.0);
    let flow = fx.write("stretch.hifs", "step time-stretch factor=2\n");
    let check = fx.run(&[
        "flow",
        "run",
        &flow,
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
        "--check",
    ]);
    assert_eq!(check.status, 0, "{}", check.stdout);
    let value = check.json();
    assert_eq!(
        value["result"]["preflight"]["verdict"], "passed",
        "{}",
        value
    );
    let job = &value["result"]["jobs"][0];
    assert_eq!(
        job["export_coverage"]["end_sec_source"],
        "set_project_length"
    );
    assert!(
        (job["export_coverage"]["end_sec"].as_f64().unwrap() - 2.0).abs() < 1e-6,
        "{job}"
    );
    assert!((job["resolved_vars"]["__ts_0_len"].as_f64().unwrap() - 2.0).abs() < 1e-6);
    assert!((job["resolved_vars"]["__ts_0_rate"].as_f64().unwrap() - 0.5).abs() < 1e-9);

    let run = fx.run(&[
        "flow",
        "run",
        &flow,
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
    ]);
    assert_eq!(run.status, 0, "{}", run.stdout);
    let probe = fx.run(&["probe", &fx.s("out.wav")]).json();
    let duration = probe["result"]["duration_sec"].as_f64().unwrap();
    assert!((duration - 2.0).abs() < 0.01, "probe: {probe}");
}

#[test]
fn flow_trim_step_trims_the_audio_and_the_project_length() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("in.wav"), 2.0);
    let flow = fx.write(
        "trim.hifs",
        "step trim source_start_sec=0.5 source_end_sec=1.5\n",
    );
    let check = fx.run(&[
        "flow",
        "run",
        &flow,
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
        "--check",
    ]);
    assert_eq!(check.status, 0, "{}", check.stdout);
    let value = check.json();
    assert_eq!(
        value["result"]["preflight"]["verdict"], "passed",
        "{}",
        value
    );
    let job = &value["result"]["jobs"][0];
    assert_eq!(
        job["export_coverage"]["end_sec_source"],
        "set_project_length"
    );
    assert!(
        (job["export_coverage"]["end_sec"].as_f64().unwrap() - 1.0).abs() < 1e-6,
        "{job}"
    );
    assert!((job["resolved_vars"]["__trim_0_len"].as_f64().unwrap() - 1.0).abs() < 1e-6);

    let run = fx.run(&[
        "flow",
        "run",
        &flow,
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
    ]);
    assert_eq!(run.status, 0, "{}", run.stdout);
    let probe = fx.run(&["probe", &fx.s("out.wav")]).json();
    let duration = probe["result"]["duration_sec"].as_f64().unwrap();
    assert!((duration - 1.0).abs() < 0.01, "probe: {probe}");

    let compiled = fx.run(&["flow", "show", &flow, "--compiled"]).json();
    let operations = compiled["result"]["jobs"][0]["steps"][0]["arguments"]["operations"]
        .as_array()
        .unwrap();
    let patch = operations
        .iter()
        .find(|operation| operation["kind"] == "patch_clip")
        .unwrap();
    assert_eq!(patch["patch"]["source_start_sec"], json!(0.5));
    assert_eq!(patch["patch"]["length_sec"], "{{vars.__trim_0_len}}");
}

#[test]
fn flow_trim_step_accepts_variables() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("in.wav"), 1.0);
    let flow = fx.write(
        "trim-vars.hifs",
        "var trim_start = input.duration_sec * 0.25\nvar trim_end = input.duration_sec * 0.75\nstep trim source_start_sec=$trim_start source_end_sec=$trim_end\n",
    );
    let check = fx.run(&[
        "flow",
        "run",
        &flow,
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
        "--check",
    ]);
    assert_eq!(check.status, 0, "{}", check.stdout);
    let value = check.json();
    assert_eq!(
        value["result"]["preflight"]["verdict"], "passed",
        "{}",
        value
    );
    assert!(
        (value["result"]["jobs"][0]["resolved_vars"]["__trim_0_len"]
            .as_f64()
            .unwrap()
            - 0.5)
            .abs()
            < 1e-6
    );

    let run = fx.run(&[
        "flow",
        "run",
        &flow,
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
    ]);
    assert_eq!(run.status, 0, "{}", run.stdout);
    let probe = fx.run(&["probe", &fx.s("out.wav")]).json();
    let duration = probe["result"]["duration_sec"].as_f64().unwrap();
    assert!((duration - 0.5).abs() < 0.01, "probe: {probe}");
}

#[test]
fn flow_trim_and_time_stretch_compose_in_both_orders() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("two.wav"), 2.0);
    let trim_then_stretch = fx.write(
        "trim-stretch.hifs",
        "step trim source_start_sec=0 source_end_sec=1\nstep time-stretch factor=2\n",
    );
    let run = fx.run(&[
        "flow",
        "run",
        &trim_then_stretch,
        "--input",
        &fx.s("two.wav"),
        "--output",
        &fx.s("out1.wav"),
    ]);
    assert_eq!(run.status, 0, "{}", run.stdout);
    assert!(
        (run.json()["result"]["jobs"][0]["resolved_vars"]["__ts_1_len"]
            .as_f64()
            .unwrap()
            - 2.0)
            .abs()
            < 1e-6
    );
    let probe = fx.run(&["probe", &fx.s("out1.wav")]).json();
    let duration = probe["result"]["duration_sec"].as_f64().unwrap();
    assert!((duration - 2.0).abs() < 0.01, "probe: {probe}");

    write_sine_wav(&fx.p("one.wav"), 1.0);
    let stretch_then_trim = fx.write(
        "stretch-trim.hifs",
        "step time-stretch factor=2\nstep trim source_start_sec=0 source_end_sec=0.5\n",
    );
    let run = fx.run(&[
        "flow",
        "run",
        &stretch_then_trim,
        "--input",
        &fx.s("one.wav"),
        "--output",
        &fx.s("out2.wav"),
    ]);
    assert_eq!(run.status, 0, "{}", run.stdout);
    assert!(
        (run.json()["result"]["jobs"][0]["resolved_vars"]["__trim_1_len"]
            .as_f64()
            .unwrap()
            - 1.0)
            .abs()
            < 1e-6
    );
    let probe = fx.run(&["probe", &fx.s("out2.wav")]).json();
    let duration = probe["result"]["duration_sec"].as_f64().unwrap();
    assert!((duration - 1.0).abs() < 0.01, "probe: {probe}");
}

#[test]
fn flow_fade_step_sets_the_fade_fields() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("in.wav"), 1.0);
    let flow = fx.write("fade.hifs", "step fade in_sec=0.1 out_sec=0.2 in_shape=3\n");
    let compiled = fx.run(&["flow", "show", &flow, "--compiled"]).json();
    let operations = compiled["result"]["jobs"][0]["steps"][0]["arguments"]["operations"]
        .as_array()
        .unwrap();
    let patch = operations
        .iter()
        .find(|operation| operation["kind"] == "patch_clip")
        .unwrap();
    assert_eq!(patch["patch"]["fade_in_sec"], json!(0.1));
    assert_eq!(patch["patch"]["fade_out_sec"], json!(0.2));
    assert_eq!(patch["patch"]["fade_in_shape"], json!(3));
    assert!(patch["patch"].get("fade_out_shape").is_none());

    let check = fx.run(&[
        "flow",
        "run",
        &flow,
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
        "--check",
    ]);
    assert_eq!(check.status, 0, "{}", check.stdout);
    assert_eq!(check.json()["result"]["preflight"]["verdict"], "passed");
}

#[test]
fn flow_gain_step_scales_the_audio() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("in.wav"), 1.0);
    let flow = fx.write("gain.hifs", "step gain db=-6\n");
    let check = fx.run(&[
        "flow",
        "run",
        &flow,
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
        "--check",
    ]);
    assert_eq!(check.status, 0, "{}", check.stdout);
    let value = check.json();
    assert_eq!(
        value["result"]["preflight"]["verdict"], "passed",
        "{}",
        value
    );
    let gain = value["result"]["jobs"][0]["resolved_vars"]["__gain_0_value"]
        .as_f64()
        .unwrap();
    assert!((gain - 0.501187).abs() < 1e-4, "gain {gain}");

    let run = fx.run(&[
        "flow",
        "run",
        &flow,
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
    ]);
    assert_eq!(run.status, 0, "{}", run.stdout);
    let peak = run.json()["result"]["jobs"][0]["outputs"][0]["peak"]
        .as_f64()
        .unwrap();
    assert!((peak - 0.1).abs() < 0.02, "peak {peak}");
}

#[test]
fn flow_step_default_end_sec_follows_time_stretch() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("in.wav"), 1.0);
    let flow = fx.write(
        "stretch-default-end.hifs",
        "step time-stretch factor=2\nstep flatten-to-note target_midi=60\n",
    );
    let compiled = fx.run(&["flow", "show", &flow, "--compiled"]).json();
    let operations = compiled["result"]["jobs"][0]["steps"][0]["arguments"]["operations"]
        .as_array()
        .unwrap();
    let transform = operations
        .iter()
        .find(|operation| operation["kind"] == "transform_curve")
        .unwrap();
    assert_eq!(transform["end_sec"], "{{vars.__ts_0_len}}");

    let check = fx.run(&[
        "flow",
        "run",
        &flow,
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
        "--check",
    ]);
    assert_eq!(check.status, 0, "{}", check.stdout);
    assert_eq!(check.json()["result"]["preflight"]["verdict"], "passed");
}

#[test]
fn flow_show_step_catalog_lists_the_new_audio_steps() {
    let fx = Fx::new();
    let shown = fx.run(&["flow", "show", "flatten-to-note"]).json();
    let catalog = shown["result"]["step_catalog"].as_array().unwrap();
    for name in [
        "trim",
        "fade",
        "gain",
        "reverse",
        "loop",
        "mute",
        "solo",
        "track-volume",
        "remove-silence",
        "normalize",
        "tempo",
        "new-track",
        "import-audio",
    ] {
        assert!(
            catalog.iter().any(|step| step["name"] == name),
            "missing {name}: {catalog:?}"
        );
    }
    let trim = catalog.iter().find(|step| step["name"] == "trim").unwrap();
    let params: Vec<&str> = trim["params"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|param| param["name"].as_str())
        .collect();
    assert_eq!(
        params,
        vec!["source_start_sec", "source_end_sec", "clip_id"]
    );
}

#[test]
fn flow_loop_and_reverse_steps_set_clip_switches() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("in.wav"), 1.0);
    let flow = fx.write(
        "switches.hifs",
        "step loop\nstep time-stretch factor=2\nstep reverse\n",
    );
    let compiled = fx.run(&["flow", "show", &flow, "--compiled"]).json();
    let operations = compiled["result"]["jobs"][0]["steps"][0]["arguments"]["operations"]
        .as_array()
        .unwrap();
    assert!(operations
        .iter()
        .any(|operation| operation["kind"] == "patch_clip"
            && operation["patch"]["loop_enabled"] == true));
    assert!(operations.iter().any(
        |operation| operation["kind"] == "patch_clip" && operation["patch"]["reversed"] == true
    ));

    let check = fx.run(&[
        "flow",
        "run",
        &flow,
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
        "--check",
    ]);
    assert_eq!(check.status, 0, "{}", check.stdout);
    assert_eq!(check.json()["result"]["preflight"]["verdict"], "passed");

    let run = fx.run(&[
        "flow",
        "run",
        &flow,
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
    ]);
    assert_eq!(run.status, 0, "{}", run.stdout);
    let probe = fx.run(&["probe", &fx.s("out.wav")]).json();
    let duration = probe["result"]["duration_sec"].as_f64().unwrap();
    assert!((duration - 2.0).abs() < 0.01, "probe: {probe}");
}

#[test]
fn flow_mute_solo_and_track_volume_steps_patch_the_track() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("in.wav"), 1.0);
    let flow = fx.write(
        "track.hifs",
        "step track-volume db=-6\nstep mute\nstep solo\nstep mute on=false\nstep solo on=false\n",
    );
    let compiled = fx.run(&["flow", "show", &flow, "--compiled"]).json();
    let operations = compiled["result"]["jobs"][0]["steps"][0]["arguments"]["operations"]
        .as_array()
        .unwrap();
    assert!(
        operations
            .iter()
            .any(|operation| operation["kind"] == "patch_track"
                && operation["patch"]["muted"] == true)
    );
    assert!(operations
        .iter()
        .any(|operation| operation["kind"] == "patch_track" && operation["patch"]["solo"] == true));
    assert!(operations
        .iter()
        .any(|operation| operation["kind"] == "patch_track"
            && operation["patch"]["volume"] == "{{vars.__track_volume_0_value}}"));
    let check = fx.run(&[
        "flow",
        "run",
        &flow,
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
        "--check",
    ]);
    assert_eq!(check.status, 0, "{}", check.stdout);
    assert_eq!(check.json()["result"]["preflight"]["verdict"], "passed");

    let run = fx.run(&[
        "flow",
        "run",
        &flow,
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
    ]);
    assert_eq!(run.status, 0, "{}", run.stdout);
    let report = run.json();
    let peak = report["result"]["jobs"][0]["outputs"][0]["peak"]
        .as_f64()
        .unwrap();
    assert!((peak - 0.1).abs() < 0.02, "peak {peak}");
}

#[test]
fn flow_remove_silence_step_removes_the_middle_silence() {
    let fx = Fx::new();
    write_tone_with_silent_middle(&fx.p("in.wav"));
    let flow = fx.write(
        "silence.hifs",
        "step remove-silence threshold_db=-40 min_silence_ms=200\noutput end_sec=1.0\n",
    );
    let check = fx.run(&[
        "flow",
        "run",
        &flow,
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
        "--check",
    ]);
    assert_eq!(check.status, 0, "{}", check.stdout);
    assert_eq!(check.json()["result"]["preflight"]["verdict"], "passed");

    let run = fx.run(&[
        "flow",
        "run",
        &flow,
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
    ]);
    assert_eq!(run.status, 0, "{}", run.stdout);
    let report = run.json();
    let receipt = report["result"]["jobs"][0]["steps"][0]["operation_receipts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|receipt| receipt["kind"] == "remove_clip_silence")
        .unwrap();
    assert_eq!(receipt["kind"], "remove_clip_silence");
    assert_eq!(receipt["committed"], true);
    let probe = fx.run(&["probe", &fx.s("out.wav")]).json();
    let duration = probe["result"]["duration_sec"].as_f64().unwrap();
    assert!((duration - 1.0).abs() < 0.02, "probe: {probe}");
}

#[test]
fn flow_normalize_step_normalizes_the_imported_audio() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("in.wav"), 1.0);
    let flow = fx.write(
        "normalize.hifs",
        "step normalize mode=peak target_dbfs=-6\n",
    );
    let compiled = fx.run(&["flow", "show", &flow, "--compiled"]).json();
    let operations = compiled["result"]["jobs"][0]["steps"][0]["arguments"]["operations"]
        .as_array()
        .unwrap();
    let import = operations
        .iter()
        .find(|operation| operation["kind"] == "import_clip")
        .unwrap();
    assert_eq!(import["normalize"]["mode"], "peak");
    assert_eq!(import["normalize"]["target_dbfs"], -6);
    assert_eq!(import["normalize"]["allow_attenuation"], true);

    let run = fx.run(&[
        "flow",
        "run",
        &flow,
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
    ]);
    assert_eq!(run.status, 0, "{}", run.stdout);
    let peak = run.json()["result"]["jobs"][0]["outputs"][0]["peak"]
        .as_f64()
        .unwrap();
    assert!((peak - 0.501).abs() < 0.03, "peak {peak}");
}

#[test]
fn flow_tempo_steps_accumulate_points_in_one_map() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("in.wav"), 1.0);
    let flow = fx.write(
        "tempo.hifs",
        "step tempo bpm=120\nstep tempo bpm=140 at_sec=1 numerator=3 denominator=4\n",
    );
    let compiled = fx.run(&["flow", "show", &flow, "--compiled"]).json();
    let operations = compiled["result"]["jobs"][0]["steps"][0]["arguments"]["operations"]
        .as_array()
        .unwrap();
    let maps: Vec<&Value> = operations
        .iter()
        .filter(|operation| operation["kind"] == "set_tempo")
        .collect();
    assert_eq!(maps.len(), 2);
    assert_eq!(maps[0]["points"].as_array().unwrap().len(), 1);
    let points = maps[1]["points"].as_array().unwrap();
    assert_eq!(points.len(), 2);
    assert_eq!(points[0]["bpm"], 120);
    assert_eq!(points[1]["position_sec"], 1);
    assert_eq!(points[1]["bpm"], 140);
    assert_eq!(points[1]["numerator"], 3);
    assert_eq!(points[1]["denominator"], 4);

    let check = fx.run(&[
        "flow",
        "run",
        &flow,
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
        "--check",
    ]);
    assert_eq!(check.status, 0, "{}", check.stdout);
    assert_eq!(check.json()["result"]["preflight"]["verdict"], "passed");
}

#[test]
fn flow_new_track_and_import_audio_steps_add_a_second_track() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("main.wav"), 1.0);
    write_sine_wav(&fx.p("harmony.wav"), 1.0);
    let harmony_path = fx.s("harmony.wav");
    let path = serde_json::to_string(&harmony_path).unwrap();
    let flow = fx.write(
        "multi.hifs",
        &format!(
            "step new-track id=harmony name=Harmony volume=0.5\nstep import-audio path={path} track_id=harmony clip_id=harmony_clip\n"
        ),
    );
    let compiled = fx.run(&["flow", "show", &flow, "--compiled"]).json();
    let operations = compiled["result"]["jobs"][0]["steps"][0]["arguments"]["operations"]
        .as_array()
        .unwrap();
    assert!(operations.iter().any(|operation| {
        operation["kind"] == "create_track"
            && operation["client_id"] == "harmony"
            && operation["name"] == "Harmony"
            && operation["volume"] == 0.5
    }));
    assert!(operations.iter().any(|operation| {
        operation["kind"] == "import_clip"
            && operation["client_id"] == "harmony_clip"
            && operation["track_id"] == "harmony"
            && operation["path"].as_str() == Some(harmony_path.as_str())
    }));

    let check = fx.run(&[
        "flow",
        "run",
        &flow,
        "--input",
        &fx.s("main.wav"),
        "--output",
        &fx.s("out.wav"),
        "--check",
    ]);
    assert_eq!(check.status, 0, "{}", check.stdout);
    assert_eq!(check.json()["result"]["preflight"]["verdict"], "passed");

    let run = fx.run(&[
        "flow",
        "run",
        &flow,
        "--input",
        &fx.s("main.wav"),
        "--output",
        &fx.s("out.wav"),
    ]);
    assert_eq!(run.status, 0, "{}", run.stdout);
    let probe = fx.run(&["probe", &fx.s("out.wav")]).json();
    let duration = probe["result"]["duration_sec"].as_f64().unwrap();
    assert!((duration - 1.0).abs() < 0.02, "probe: {probe}");
}

#[test]
fn flow_output_end_sec_var_makes_two_times_audio() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("in.wav"), 1.0);
    let flow = fx.write(
        "double.hifs",
        "var out_sec = input.duration_sec * 2\noutput end_sec=$out_sec peak_guard_dbfs=-1\n",
    );
    let check = fx.run(&[
        "flow",
        "run",
        &flow,
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
        "--check",
    ]);
    assert_eq!(check.status, 0, "{}", check.stdout);
    let value = check.json();
    assert_eq!(
        value["result"]["preflight"]["verdict"], "passed",
        "{}",
        value
    );
    let job = &value["result"]["jobs"][0];
    let plan = &job["steps"][2]["plan"];
    assert!(
        (plan["end_sec"].as_f64().unwrap() - 2.0).abs() < 1e-6,
        "{plan}"
    );
    assert_eq!(job["export_coverage"]["end_sec_source"], "output.end_sec");
    assert_eq!(job["export_coverage"]["covers_content"], true);
    assert_eq!(job["export_coverage"]["end_sec"], plan["end_sec"]);
    assert!(!fx.p("out.wav").exists());

    let run = fx.run(&[
        "flow",
        "run",
        &flow,
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
    ]);
    assert_eq!(run.status, 0, "{}", run.stdout);
    let run_value = run.json();
    assert_eq!(
        run_value["result"]["jobs"][0]["export_coverage"]["end_sec_source"],
        "output.end_sec"
    );
    assert_eq!(
        run_value["result"]["jobs"][0]["export_coverage"]["covers_content"],
        true
    );
    let probe = fx.run(&["probe", &fx.s("out.wav")]).json();
    let duration = probe["result"]["duration_sec"].as_f64().unwrap();
    assert!((duration - 2.0).abs() < 0.01, "probe: {probe}");
}

#[test]
fn flow_default_export_follows_set_project_length() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("in.wav"), 1.0);
    let flow = fx.write(
        "grow.hifs",
        "var out_sec = input.duration_sec * 2\nraw {\"kind\":\"set_project_length\",\"seconds\":\"{{vars.out_sec}}\"}\n",
    );
    let check = fx.run(&[
        "flow",
        "run",
        &flow,
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
        "--check",
    ]);
    assert_eq!(check.status, 0, "{}", check.stdout);
    let value = check.json();
    assert_eq!(
        value["result"]["preflight"]["verdict"], "passed",
        "{}",
        value
    );
    let job = &value["result"]["jobs"][0];
    let plan = &job["steps"][2]["plan"];
    assert!(
        (plan["end_sec"].as_f64().unwrap() - 2.0).abs() < 1e-6,
        "{plan}"
    );
    assert_eq!(
        job["export_coverage"]["end_sec_source"],
        "set_project_length"
    );
    assert_eq!(job["export_coverage"]["covers_content"], true);
}

#[test]
fn flow_export_truncated_is_blocked() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("in.wav"), 1.0);
    let flow = fx.write(
        "stretch-without-length.hifs",
        "raw {\"kind\":\"patch_clip\",\"clip_id\":\"main_clip\",\"patch\":{\"playback_rate\":0.5,\"length_sec\":2.0}}\n",
    );
    let check = fx.run(&[
        "flow",
        "run",
        &flow,
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
        "--check",
    ]);
    assert_eq!(check.status, 4, "{}", check.stdout);
    let value = check.json();
    assert_eq!(value["code"], "PREFLIGHT_BLOCKED", "{}", value);
    assert_eq!(value["result"]["preflight"]["verdict"], "blocked");
    let error = value["result"]["errors"]
        .as_array()
        .unwrap()
        .iter()
        .find(|error| error["details"]["reason"] == "flow_export_truncated")
        .unwrap_or_else(|| panic!("missing flow_export_truncated: {value}"));
    assert_eq!(error["details"]["end_sec_source"], "input.duration_sec");
    assert!((error["details"]["end_sec"].as_f64().unwrap() - 1.0).abs() < 1e-6);
    assert!((error["details"]["content_end_sec"].as_f64().unwrap() - 2.0).abs() < 1e-6);
    assert!(!error["details"]["remedies"].as_array().unwrap().is_empty());
    assert_eq!(
        value["result"]["jobs"][0]["export_coverage"]["covers_content"],
        false
    );
    assert!(!fx.p("out.wav").exists());
}

#[test]
fn flow_explicit_output_end_sec_truncation_is_only_a_warning() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("in.wav"), 1.0);
    let flow = fx.write(
        "stretch-window.hifs",
        "raw {\"kind\":\"patch_clip\",\"clip_id\":\"main_clip\",\"patch\":{\"playback_rate\":0.5,\"length_sec\":2.0}}\noutput end_sec=1.5\n",
    );
    let check = fx.run(&[
        "flow",
        "run",
        &flow,
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
        "--check",
    ]);
    assert_eq!(check.status, 0, "{}", check.stdout);
    let value = check.json();
    let coverage = &value["result"]["jobs"][0]["export_coverage"];
    assert_eq!(coverage["covers_content"], false);
    assert_eq!(coverage["end_sec_source"], "output.end_sec");
    assert_eq!(
        coverage["warnings"],
        json!(["flow_export_truncated_explicit"])
    );
}

#[test]
fn flow_run_multi_input_gets_each_own_duration() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("a.wav"), 1.0);
    write_sine_wav(&fx.p("b.wav"), 2.0);
    let flow = fx.write(
        "double.hifs",
        "var out_sec = input.duration_sec * 2\nraw {\"kind\":\"patch_clip\",\"clip_id\":\"main_clip\",\"patch\":{\"playback_rate\":0.5,\"length_sec\":\"{{vars.out_sec}}\"}}\nraw {\"kind\":\"set_project_length\",\"seconds\":\"{{vars.out_sec}}\"}\noutput end_sec=$out_sec\n",
    );
    let run = fx.run(&[
        "flow",
        "run",
        &flow,
        "--input",
        &fx.s("a.wav"),
        "--input",
        &fx.s("b.wav"),
        "--output-dir",
        &fx.s("outdir"),
    ]);
    assert_eq!(run.status, 0, "{}", run.stdout);
    let a = fx.run(&["probe", &fx.s("outdir/a.wav")]).json();
    let b = fx.run(&["probe", &fx.s("outdir/b.wav")]).json();
    let da = a["result"]["duration_sec"].as_f64().unwrap();
    let db = b["result"]["duration_sec"].as_f64().unwrap();
    assert!((da - 2.0).abs() < 0.01, "a: {a}");
    assert!((db - 4.0).abs() < 0.01, "b: {b}");
}

#[test]
fn text_mode_failures_go_to_stderr_with_a_greppable_code() {
    let fx = Fx::new();
    write_sine_wav(&fx.p("in.wav"), 1.0);
    let out = fx.run_text(&[
        "flow",
        "run",
        "flatten-to-note",
        "--input",
        &fx.s("in.wav"),
        "--output",
        &fx.s("out.wav"),
        "--set",
        "target_midi=999",
    ]);
    assert_eq!(out.status, 2, "{}", out.stderr);
    assert!(
        out.stdout.is_empty(),
        "text-mode failure must not write stdout: {}",
        out.stdout
    );
    assert!(
        out.stderr.contains("hifs: error[INVALID_ARGUMENT]"),
        "{}",
        out.stderr
    );
    assert!(out.stderr.contains("flow_param_range"), "{}", out.stderr);
    assert!(out.stderr.contains("hint:"), "{}", out.stderr);
}

#[test]
fn pretty_implies_json_and_describe_defaults_to_an_overview() {
    let fx = Fx::new();
    let pretty = fx.run_text(&["--pretty", "flow", "list"]);
    assert_eq!(pretty.status, 0, "{}", pretty.stderr);
    let value: Value = serde_json::from_str(&pretty.stdout).unwrap();
    assert_success_envelope(&value, "flow list");

    let overview = fx.run_text(&["describe"]);
    assert_eq!(overview.status, 0, "{}", overview.stderr);
    assert!(overview.stdout.contains("tools:"), "{}", overview.stdout);
    assert!(
        overview.stdout.contains("use hifs describe --json"),
        "{}",
        overview.stdout
    );
    assert!(!overview.stdout.trim_start().starts_with('{'));
}

#[test]
fn plan_reference_pitch_tool_call_returns_an_auditable_plan() {
    let fx = Fx::new();
    let project = new_project(&fx, "reference-pitch", 1.0);
    let ops = json!([
        {"kind": "create_track", "client_id": "target", "name": "Target", "compose_enabled": true},
        {"kind": "create_track", "client_id": "reference", "name": "Reference", "compose_enabled": true},
        {"kind": "write_curve", "track_id": "target", "param": "pitch", "start_frame": 0, "values": vec![60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0]},
        {"kind": "write_curve", "track_id": "reference", "param": "pitch", "start_frame": 0, "values": vec![62.0, 62.0, 62.0, 62.0, 62.0, 62.0, 62.0, 62.0, 62.0, 62.0]}
    ]);
    let ops_path = fx.write("reference-pitch-ops.json", &ops.to_string());
    let edited = fx.run(&["edit", &project, "--operations", &ops_path, "--save"]);
    assert_eq!(edited.status, 0, "{}", edited.stdout);
    let track_ids = edited.json()["result"]["created_track_ids"]
        .as_array()
        .unwrap()
        .clone();
    let request = json!({
        "target_track_id": track_ids[0],
        "reference_track_id": track_ids[1],
        "start_sec": 0.0,
        "end_sec": 0.05,
        "mode": "contour",
        "tolerance_cents": 1.0
    });
    let request_path = fx.write("reference-pitch-request.json", &request.to_string());
    let out = fx.run(&[
        "tool",
        "call",
        "hfs_plan_reference_pitch",
        "--project",
        &project,
        "--request",
        &request_path,
    ]);
    assert_eq!(out.status, 0, "{}", out.stdout);
    let value = out.json();
    assert_eq!(value["result"]["ok"], true);
    assert_eq!(value["result"]["schema"], "hifs-reference-pitch-plan/1");
    assert_eq!(value["result"]["mode"], "contour");
    assert_eq!(value["result"]["stats"]["comparable_voiced_frames"], 10);
    assert_eq!(value["result"]["stats"]["changed_frames"], 10);
    assert_eq!(value["result"]["operations"][0]["kind"], "write_curve");
    assert_eq!(value["result"]["operations"][0]["values"][0], 62.0);
    assert!(value["result"]["audition"]["candidate_group"]["plan_id"]
        .as_str()
        .unwrap()
        .starts_with("plan-refpitch-"));
}
