// 本文件由 commands.rs 门面按域迁出：命令包装保持逐字不变，
// 具体实现仍在 commands/processor_caps.rs。
use super::*;

#[tauri::command(rename_all = "camelCase")]
pub fn get_processor_params(algo: String) -> Vec<processor_caps::ParamDescriptorDto> {
    common::guarded("get_processor_params", || {
        processor_caps::get_processor_params(algo)
    })
}
