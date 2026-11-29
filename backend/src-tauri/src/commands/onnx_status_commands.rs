// 本文件由 commands.rs 门面按域迁出：命令包装保持逐字不变，
// 具体实现仍在 commands/onnx_status.rs。
use super::*;

#[tauri::command(rename_all = "camelCase")]
pub fn get_onnx_status() -> onnx_status::OnnxStatusPayload {
    common::guarded("get_onnx_status", onnx_status::get_onnx_status)
}

#[tauri::command(rename_all = "camelCase")]
pub fn get_onnx_diagnostic() -> crate::nsf_hifigan_onnx::OnnxDiagnosticInfo {
    common::guarded("get_onnx_diagnostic", || {
        onnx_status::get_onnx_diagnostic_info()
    })
}

/// vslib 是否可用 —— 供前端算法列表按能力过滤（不可用时隐藏 vslib）。
#[tauri::command(rename_all = "camelCase")]
pub fn get_vslib_status() -> vslib_status::VslibStatusPayload {
    common::guarded("get_vslib_status", vslib_status::get_vslib_status)
}

#[tauri::command(rename_all = "camelCase")]
pub async fn run_vocoder_benchmark() -> Result<crate::nsf_hifigan_onnx::BenchmarkResults, String> {
    // Offload the CPU/GPU-intensive benchmark to a blocking thread so the
    // async runtime stays responsive and the UI doesn't freeze.
    tauri::async_runtime::spawn_blocking(onnx_status::run_vocoder_benchmark)
        .await
        .map_err(|e| format!("benchmark task panicked: {e}"))?
}

/// Enumerate all GPUs via NVML (Windows) or return empty list (other platforms).
///
/// 【panic 守卫】NVML 走 `libloading` 裸 FFI（加载 nvml.dll 并 unsafe 调用）；
/// 同步命令在 IPC 线程内联执行，驱动层异常 = abort 整个 App。拦成空枚举。
#[tauri::command(rename_all = "camelCase")]
pub fn get_gpu_devices() -> crate::gpu_info::GpuEnumerationResult {
    common::guard_command(
        "get_gpu_devices",
        crate::gpu_info::GpuEnumerationResult {
            devices: vec![],
            note: Some("GPU enumeration panicked".to_string()),
        },
        onnx_status::get_gpu_devices,
    )
}

/// Enumerate DirectML-compatible GPU adapters via DXGI (Windows only).
///
/// 【panic 守卫】同 `get_gpu_devices`：DXGI 枚举同样是无 catch_unwind 的裸 FFI。
#[tauri::command(rename_all = "camelCase")]
pub fn get_dml_adapters() -> crate::dml_adapters::DmlAdapterList {
    common::guard_command(
        "get_dml_adapters",
        crate::dml_adapters::DmlAdapterList {
            adapters: vec![],
            note: Some("DML adapter enumeration panicked".to_string()),
        },
        onnx_status::get_dml_adapters,
    )
}
