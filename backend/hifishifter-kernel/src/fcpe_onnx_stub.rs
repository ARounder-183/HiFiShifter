// FCPE ONNX pitch detector stub (used when `onnx` feature is disabled).

/// 与 onnx 变体保持同一模型域常数，供分析窗口数学离线使用。
pub const FCPE_F0_MIN_HZ: f64 = 32.7;
pub const FCPE_F0_MAX_HZ: f64 = 1975.5;

pub fn is_available() -> bool {
    false
}

pub fn infer_f0_hz_f32(
    _mono: &[f32],
    _sample_rate: u32,
    _frame_period_ms: f64,
    _f0_floor: f64,
    _f0_ceil: f64,
) -> Result<Vec<f64>, String> {
    Err("ONNX feature not compiled".to_string())
}

pub fn drop_shared_session() {}

/// Stub pool scope: the stub never builds sessions, so this is a no-op.
pub struct FcpeSessionPoolScope;

pub fn scope_session_pool(_limit: usize) -> FcpeSessionPoolScope {
    FcpeSessionPoolScope
}

pub fn update_ort_ep(_choice: &str, _device_id: Option<i32>) {}

pub fn ensure_background_prewarm() {}
