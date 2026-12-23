//! Directory-mode `hifs batch --from-dir`: run one built-in recipe template
//! over every supported audio file in a directory.
//!
//! The module only builds an ordinary `hifs-headless-batch/1` manifest. Every
//! job is compiled through `process::compile_job` and then executed by the same
//! `check_batch` / `run_batch` path as any other batch, so all jobs share one
//! process, one model session pool and one report shape.

use crate::batch::{BatchError, BatchInput, BatchJob, BatchManifest, BATCH_SCHEMA};
use crate::process::compile_job;
use crate::recipe_templates::{render_template, TemplateError};
use serde_json::json;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct DirectoryBatchRequest {
    pub from_dir: PathBuf,
    pub output_dir: PathBuf,
    pub template_id: String,
    pub sets: Vec<String>,
    pub recursive: bool,
    /// `wav`, `mp3` or `flac`; the caller validates the CLI enum.
    pub format: String,
    pub overwrite: bool,
}

#[derive(Debug, Clone)]
pub struct DirectoryBatch {
    pub input: BatchInput,
    pub job_ids: Vec<String>,
    pub outputs: Vec<PathBuf>,
}

fn invalid(reason: &str, message: impl Into<String>, mut details: serde_json::Value) -> BatchError {
    if let Some(object) = details.as_object_mut() {
        object.insert("reason".to_string(), json!(reason));
    }
    BatchError::invalid(message, details)
}

fn from_template_error(error: TemplateError) -> BatchError {
    BatchError {
        code: error.code.to_string(),
        message: error.message,
        details: error.details,
    }
}

fn relative_posix(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .components()
        .map(|component| component.as_os_str().to_string_lossy().to_string())
        .collect::<Vec<_>>()
        .join("/")
}

fn collect_audio_files(root: &Path, recursive: bool) -> Result<Vec<(String, PathBuf)>, BatchError> {
    fn visit(
        root: &Path,
        dir: &Path,
        recursive: bool,
        out: &mut Vec<(String, PathBuf)>,
    ) -> Result<(), BatchError> {
        let entries = std::fs::read_dir(dir).map_err(|error| {
            invalid(
                "batch_from_dir_unreadable",
                format!("cannot read directory '{}': {error}", dir.display()),
                json!({ "from_dir": root.to_string_lossy(), "path": dir.to_string_lossy() }),
            )
        })?;
        for entry in entries {
            let entry = entry.map_err(|error| {
                invalid(
                    "batch_from_dir_unreadable",
                    format!(
                        "cannot read directory entry in '{}': {error}",
                        dir.display()
                    ),
                    json!({ "from_dir": root.to_string_lossy(), "path": dir.to_string_lossy() }),
                )
            })?;
            let path = entry.path();
            let file_type = entry.file_type().map_err(|error| {
                invalid(
                    "batch_from_dir_unreadable",
                    format!("cannot inspect '{}': {error}", path.display()),
                    json!({ "from_dir": root.to_string_lossy(), "path": path.to_string_lossy() }),
                )
            })?;
            if file_type.is_dir() {
                if recursive {
                    visit(root, &path, recursive, out)?;
                }
                continue;
            }
            if file_type.is_file() && hifishifter_kernel::media::is_audio_extension(&path) {
                out.push((relative_posix(root, &path), path));
            }
        }
        Ok(())
    }

    let mut files = Vec::new();
    visit(root, root, recursive, &mut files)?;
    files.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(files)
}

fn output_relative(input_rel: &Path, format: &str, recursive: bool) -> PathBuf {
    let mut parent = if recursive {
        input_rel
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_default()
    } else {
        PathBuf::new()
    };
    let stem = input_rel
        .file_stem()
        .map(|stem| stem.to_string_lossy().to_string())
        .unwrap_or_else(|| "output".to_string());
    parent.push(format!("{stem}.{format}"));
    parent
}

fn collision_key(path: &Path) -> String {
    let text = path.to_string_lossy().to_string();
    if cfg!(windows) {
        text.to_lowercase()
    } else {
        text
    }
}

fn same_file(input: &Path, output: &Path) -> bool {
    if let (Ok(a), Ok(b)) = (std::fs::canonicalize(input), std::fs::canonicalize(output)) {
        return a == b;
    }
    let Some(file_name) = output.file_name() else {
        return false;
    };
    let parent = output.parent().unwrap_or_else(|| Path::new("."));
    let candidate = std::fs::canonicalize(parent)
        .ok()
        .map(|p| p.join(file_name));
    candidate.is_some_and(|candidate| {
        std::fs::canonicalize(input)
            .ok()
            .is_some_and(|input| input == candidate)
    })
}

/// Build the complete in-memory batch manifest for a directory template run.
pub fn build_directory_batch(
    request: &DirectoryBatchRequest,
    workspace: &Path,
) -> Result<DirectoryBatch, BatchError> {
    if !request.from_dir.exists() {
        return Err(invalid(
            "batch_from_dir_missing",
            format!(
                "input directory does not exist: {}",
                request.from_dir.display()
            ),
            json!({ "from_dir": request.from_dir.to_string_lossy() }),
        ));
    }
    if !request.from_dir.is_dir() {
        return Err(invalid(
            "batch_from_dir_not_directory",
            format!(
                "--from-dir must be a directory: {}",
                request.from_dir.display()
            ),
            json!({ "from_dir": request.from_dir.to_string_lossy() }),
        ));
    }
    if request.output_dir.exists() && !request.output_dir.is_dir() {
        return Err(invalid(
            "batch_output_not_directory",
            format!(
                "--output-dir must be a directory: {}",
                request.output_dir.display()
            ),
            json!({ "output_dir": request.output_dir.to_string_lossy() }),
        ));
    }
    if !matches!(request.format.as_str(), "wav" | "mp3" | "flac") {
        return Err(invalid(
            "batch_output_format_invalid",
            format!("unsupported batch output format '{}'", request.format),
            json!({ "format": request.format, "allowed": ["wav", "mp3", "flac"] }),
        ));
    }

    // Resolve and validate the template before touching any input file. The
    // rendered recipe is the same `hifs-process/1` object `hifs process` uses.
    let rendered =
        render_template(&request.template_id, &request.sets).map_err(from_template_error)?;

    let files = collect_audio_files(&request.from_dir, request.recursive)?;
    if files.is_empty() {
        return Err(invalid(
            "batch_input_empty",
            format!(
                "no supported audio files found in {} (recursive={})",
                request.from_dir.display(),
                request.recursive
            ),
            json!({
                "from_dir": request.from_dir.to_string_lossy(),
                "recursive": request.recursive,
                "hint": "Add audio files, or pass --recursive to include subdirectories.",
            }),
        ));
    }

    let mut planned: Vec<(String, PathBuf, PathBuf)> = Vec::with_capacity(files.len());
    let mut seen_outputs: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut existing_outputs: Vec<String> = Vec::new();
    for (job_id, input) in files {
        let relative = Path::new(&job_id);
        let output_rel = output_relative(relative, &request.format, request.recursive);
        let output = request.output_dir.join(&output_rel);
        if same_file(&input, &output) {
            return Err(invalid(
                "output_equals_input",
                format!(
                    "batch output would overwrite its input: {}",
                    output.display()
                ),
                json!({ "path": output.to_string_lossy(), "input": input.to_string_lossy() }),
            ));
        }
        if !seen_outputs.insert(collision_key(&output)) {
            return Err(invalid(
                "batch_output_collision",
                format!(
                    "multiple inputs map to the same output path: {}",
                    output.display()
                ),
                json!({ "path": output.to_string_lossy(), "format": request.format }),
            ));
        }
        if output.exists() {
            existing_outputs.push(output.to_string_lossy().to_string());
        }
        planned.push((job_id, input, output));
    }
    if !request.overwrite && !existing_outputs.is_empty() {
        let first = existing_outputs.first().cloned().unwrap_or_default();
        return Err(BatchError {
            code: "MCP_OVERWRITE_DENIED".to_string(),
            message: format!(
                "output already exists; enable --overwrite or choose a new output directory: {first}"
            ),
            details: json!({
                "reason": "target_exists",
                "path": first,
                "outputs": existing_outputs,
                "overwrite": false,
                "stage": "prepare",
            }),
        });
    }

    let mut jobs: Vec<BatchJob> = Vec::with_capacity(planned.len());
    let mut job_ids = Vec::with_capacity(planned.len());
    let mut outputs = Vec::with_capacity(planned.len());
    for (job_id, input, output) in planned {
        let Some(info) = hifishifter_kernel::audio_utils::try_read_audio_header_only(&input) else {
            return Err(BatchError {
                code: "MEDIA_MISSING".to_string(),
                message: format!("audio file not found or unreadable: {}", input.display()),
                details: json!({
                    "reason": "media_missing",
                    "path": input.to_string_lossy(),
                    "job_id": job_id,
                    "stage": "prepare",
                }),
            });
        };
        let mut job = compile_job(&rendered.recipe, &job_id, &input, &output, &info);
        if request.overwrite {
            if let Some(step) = job.steps.last_mut() {
                if let Some(arguments) = step.arguments.as_object_mut() {
                    arguments.insert("overwrite".to_string(), json!(true));
                }
            }
        }
        jobs.push(job);
        job_ids.push(job_id);
        outputs.push(output);
    }

    let manifest = BatchManifest {
        schema: BATCH_SCHEMA.to_string(),
        workspace: Some(workspace.to_string_lossy().to_string()),
        defaults: None,
        jobs,
    };
    let text = serde_json::to_string(&manifest).map_err(|error| BatchError {
        code: "INTERNAL_ERROR".to_string(),
        message: format!("cannot serialize directory batch manifest: {error}"),
        details: json!({}),
    })?;
    Ok(DirectoryBatch {
        input: BatchInput {
            text,
            display: format!("--from-dir {}", request.from_dir.display()),
            dir: workspace.to_path_buf(),
        },
        job_ids,
        outputs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn write_wav(path: &Path) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 44100,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(path, spec).unwrap();
        for _ in 0..4410 {
            writer.write_sample(0i16).unwrap();
        }
        writer.finalize().unwrap();
    }

    #[test]
    fn recursive_build_uses_relative_posix_job_ids_and_preserves_directories() {
        let temp = tempfile::tempdir().unwrap();
        let from = temp.path().join("in");
        let out = temp.path().join("out");
        write_wav(&from.join("a.wav"));
        write_wav(&from.join("sub/b.wav"));
        let request = DirectoryBatchRequest {
            from_dir: from,
            output_dir: out,
            template_id: "flatten-to-note".to_string(),
            sets: vec![],
            recursive: true,
            format: "wav".to_string(),
            overwrite: false,
        };
        let built = build_directory_batch(&request, temp.path()).unwrap();
        let manifest: Value = serde_json::from_str(&built.input.text).unwrap();
        let ids: Vec<&str> = manifest["jobs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|job| job["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, vec!["a.wav", "sub/b.wav"]);
        assert!(built.outputs[1].ends_with("out/sub/b.wav"));
    }

    #[test]
    fn empty_directory_is_an_invalid_argument() {
        let temp = tempfile::tempdir().unwrap();
        let from = temp.path().join("empty");
        std::fs::create_dir_all(&from).unwrap();
        let request = DirectoryBatchRequest {
            from_dir: from,
            output_dir: temp.path().join("out"),
            template_id: "flatten-to-note".to_string(),
            sets: vec![],
            recursive: false,
            format: "wav".to_string(),
            overwrite: false,
        };
        let error = build_directory_batch(&request, temp.path()).unwrap_err();
        assert_eq!(error.details["reason"], "batch_input_empty");
    }
}
