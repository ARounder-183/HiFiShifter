//! 时间线数据模型。
//!
//! 从 app 的 `state.rs` 拆出来的纯模型部分 —— 不含 `AppState`
//! （那是持有 Tauri 句柄与设备层句柄的运行时容器，留在 app 层）。

pub mod model;

// `impl TimelineState` 按域拆分出的 `impl` 块（Rust 允许同一类型跨文件 impl）。
// 类型真值与自由函数仍在 `model.rs`；各文件只承载对应域的方法实现。
mod clips;
mod midi;
mod params;
mod payload;
mod source_files;
mod takes;
mod tempo;
mod tracks;

pub use midi::{
    AttachPitchSourceOutcome, AttachPitchSourceRequest, BakePitchSourceOutcome,
    BakePitchSourceRequest, BakeTarget, MidiPitchSourceRequest, MidiTakeInit, MidiTakeSnapshot,
    PitchSourceUpdate,
};
pub use model::*;
pub use tempo::render_scale_signature_for_frame_window_of;
pub use tracks::{compute_track_output_gains, TrackOutputGain};

#[cfg(test)]
mod gain_layer_tests;
#[cfg(test)]
mod gain_split_tests;
#[cfg(test)]
mod model_tests;
#[cfg(test)]
mod plugin_musical_projection_tests;
#[cfg(test)]
mod timeline_fingerprint_tests;
