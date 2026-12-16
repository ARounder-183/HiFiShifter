//! No-ONNX interface for the HNSEP working-memory estimate.
//!
//! The app uses this helper in a diagnostic log even when the ONNX feature is
//! disabled. There is no model working set to reserve in that build, but the
//! call site still expects the same Result-shaped contract.

pub fn estimated_working_bytes(_frames: usize, _sample_rate: u32) -> Result<u64, String> {
    Err("onnx feature disabled".to_string())
}
