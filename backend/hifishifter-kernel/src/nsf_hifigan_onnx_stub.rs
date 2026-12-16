//! 未编译ONNX时保持HiFiGAN接口，不伪造可用模型、推理或缓存身份。
//!
//! 【为什么签名必须与真实现逐字一致】`lib.rs` 在关闭 `onnx` feature 时用本文件
//! `#[path]` 顶替同名模块；调用方（`renderer/hifigan.rs`）的闭包类型标注只有一个。
//! 真实现改签名时这里必须跟着改，否则无 ONNX 构建先红（35e9f1fc 的教训）。

use std::sync::Arc;

pub fn probe_load() {
    // ONNX feature disabled.
}

pub fn is_available() -> bool {
    false
}

// Stub for ONNX diagnostic info
#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OnnxDiagnosticInfo {
    pub compiled: bool,
    pub available: bool,
    pub error: Option<String>,
    pub ep_choice: String,
    pub active_ep: String,
    pub onnx_version: Option<String>,
    pub providers: Option<Vec<String>>,
    /// Always None in stub (ONNX not compiled). Real type: GpuDiagnostic.
    pub gpu_diagnostic: Option<serde_json::Value>,
}

pub fn diagnose_onnx_availability() -> OnnxDiagnosticInfo {
    OnnxDiagnosticInfo {
        compiled: false,
        available: false,
        error: Some("ONNX feature not compiled".to_string()),
        ep_choice: "disabled".to_string(),
        active_ep: "none".to_string(),
        onnx_version: None,
        providers: None,
        gpu_diagnostic: None,
    }
}

pub fn compiled() -> bool {
    false
}

pub fn model_load_error() -> Option<String> {
    Some("ONNX feature not compiled".to_string())
}

pub fn ep_choice() -> String {
    "disabled".to_string()
}

/// 与 onnx 变体同名；无 onnx 构建下无调用方，保留以维持接口一致。
pub fn active_ep() -> String {
    "none".to_string()
}

/// 与 onnx 变体同名；无 onnx 构建下没有会话，因此返回空串（UI 不显示设备）。
pub fn active_backend_name() -> &'static str {
    ""
}

pub fn update_ort_ep(_choice: &str, _device_id: Option<i32>) {}

pub fn drop_shared_session() {}

pub fn ensure_background_prewarm() {}

#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BenchmarkResults {
    pub cpu_median_ms: f64,
    pub cpu_rt_factor: f64,
    pub gpu_median_ms: Option<f64>,
    pub gpu_rt_factor: Option<f64>,
    pub dml_median_ms: Option<f64>,
    pub dml_rt_factor: Option<f64>,
    pub dml_error: Option<String>,
    pub benchmark_samples: usize,
    pub gpu_available: bool,
    pub dml_available: bool,
    pub gpu_device_id: i32,
    pub available_providers: Vec<String>,
    pub ort_build_info: String,
    pub gpu_devices: Vec<serde_json::Value>,
}

pub fn run_benchmark() -> Result<BenchmarkResults, String> {
    Err("ONNX feature not compiled".to_string())
}

/// Benchmark smoke run used by the mobile diagnostics summary; mirrors the
/// ONNX build's interface so the app compiles with `--no-default-features`.
pub fn run_benchmark_smoke(_frames: usize, _runs: usize) -> Result<u128, String> {
    Err("ONNX feature not compiled".to_string())
}

// ─── 分块推理 stub（与 nsf_hifigan_onnx.rs 接口保持一致）──────────────────────
// 注：df4e17b4 已从真实现删除无调用方的 `infer_pitch_edit_chunked`
// （被 infer_pitch_edit_chunked_optimized / _mel_stretch 取代），stub 同步移除，
// 两个特性变体的公共面保持一致。
// 注：渲染进度上报已移入与特性无关的 `renderer::progress`（WORLD 等处理器
// 共用同一通道），此处不再需要 stub。

pub fn env_chunk_sec() -> f64 {
    10.0
}

pub fn env_overlap_sec() -> f64 {
    0.1
}

/// Mel-stretch variant used when caller performs time-stretch in mel-domain
/// before invoking the vocoder. Stubbed to match real interface when ONNX
/// feature is disabled so `cargo check` / builds that compile without the
/// `onnx` feature still succeed.
pub fn infer_pitch_edit_chunked_mel_stretch(
    mono: &[f32],
    _sample_rate: u32,
    _playback_rate: f64,
    _start_sec: f64,
    _midi_at_time: impl Fn(f64) -> f64 + Clone,
    _formant_shift_fn: impl Fn(f64) -> f32 + Clone,
    _chunk_sec: f64,
    _overlap_sec: f64,
) -> Result<Vec<f32>, String> {
    // ONNX feature disabled: bypass. We ignore playback_rate and formant
    // adjustments in the stub and return input PCM unchanged.
    Ok(mono.to_vec())
}

pub fn infer_pitch_edit_chunked_optimized(
    mono_pcm: &[f32],
    _sample_rate: u32,
    _start_sec: f64,
    _midi_at_time: impl Fn(f64) -> f64 + Clone,
    _formant_shift_at_time: impl Fn(f64) -> f32 + Clone,
    _chunk_cache_get: &dyn Fn(usize, usize, f64, f64) -> Option<Arc<Vec<f32>>>,
    _chunk_cache_put: &dyn Fn(usize, usize, f64, f64, Arc<Vec<f32>>),
) -> Result<Vec<f32>, String> {
    Ok(mono_pcm.to_vec())
}
/// 未编译ONNX时不提供模型缓存身份。
pub fn cache_identity() -> Result<String, String> {
    Err("onnx feature disabled".into())
}
/// 未编译 ONNX 时没有模型文件可摘要；与真实现同名以维持接口一致。
pub fn model_digest_cached() -> Option<&'static str> {
    None
}
/// 未编译模型时无神经推理。
pub fn inference_runs() -> u64 {
    0
}
