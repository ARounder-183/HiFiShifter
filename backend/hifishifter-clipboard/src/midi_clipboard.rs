//! 系统剪贴板里的 "Standard MIDI File"（REAPER 复制 MIDI item 时写入的格式）。
//!
//! 【为什么在共享剪贴板 crate 里】它和本 crate 的其它格式是同一件事：打开系统剪贴板、
//! 按平台私有格式名取一段字节、失败时给出可判定的错误。App 与 ARA 插件都要读它
//! （插件里"粘贴 MIDI"必须和独立 App 行为一致），格式名与平台分支因此只能有一份。
//!
//! 平台格式名：
//! - Windows：注册格式 `Standard MIDI File`；
//! - macOS：NSPasteboard 类型 `Standard MIDI File`；
//! - Linux：REAPER 用 `application/swell-Standard MIDI File`，旧版短名作回退。

/// Windows 注册格式名；macOS 的 pasteboard 类型名与之相同。
pub const STANDARD_MIDI_FILE_FORMAT: &str = "Standard MIDI File";

/// 读取系统剪贴板中的 "Standard MIDI File" 字节。
///
/// 返回 `Err("midi_clipboard_empty")` 表示剪贴板里没有这个格式（不是失败）；
/// 调用方通常把它呈现为"剪贴板里没有 MIDI"。
#[cfg(target_os = "windows")]
pub fn read_standard_midi_file() -> Result<Vec<u8>, String> {
    use clipboard_win::{raw, register_format};

    let format = register_format(STANDARD_MIDI_FILE_FORMAT)
        .ok_or_else(|| "midi_clipboard_format_not_found".to_string())?;

    crate::system_clipboard::clipboard_session(|_clip| {
        let size = raw::size(format.get()).ok_or_else(|| "midi_clipboard_empty".to_string())?;
        // 大小由剪贴板持有者声明：超限按"剪贴板里没有 MIDI"处理，避免为一块
        // 恶意/失控的巨型全局内存分配缓冲（见 system_clipboard::MAX_CLIPBOARD_BYTES
        // 的说明 —— 分配失败在 Windows 上即 abort，插件形态下就是 DAW 崩溃）。
        if size.get() > crate::system_clipboard::MAX_CLIPBOARD_BYTES {
            log::warn!(
                "[clipboard] refusing a {}-byte Standard MIDI File (limit {})",
                size.get(),
                crate::system_clipboard::MAX_CLIPBOARD_BYTES
            );
            return Err("midi_clipboard_empty".to_string());
        }

        let mut buf = vec![0u8; size.get()];
        let bytes_read = raw::get(format.get(), &mut buf)
            .map_err(|e| format!("midi_clipboard_read_failed: {}", e))?;

        buf.truncate(bytes_read);
        Ok(buf)
    })
}

/// macOS：通过 NSPasteboard 读取自定义类型 "Standard MIDI File"。
#[cfg(target_os = "macos")]
pub fn read_standard_midi_file() -> Result<Vec<u8>, String> {
    use objc2_app_kit::NSPasteboard;
    use objc2_foundation::NSString;

    // 【为什么持 CLIPBOARD_LOCK】本进程里 NSPasteboard 的写路径
    // （system_clipboard 的 `write_contents`：先 clearContents 再 setData）不是
    // 原子的，不持锁的读可能落在"清空之后、写入之前"，把一次正常的写误报成
    // `midi_clipboard_empty`。与同 crate 其它剪贴板入口持**同一把**锁才能串行化；
    // Windows 分支经由 `clipboard_session` 拿到的就是它。
    let _guard = crate::system_clipboard::CLIPBOARD_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    let pasteboard = NSPasteboard::generalPasteboard();
    let pb_type = NSString::from_str(STANDARD_MIDI_FILE_FORMAT);

    let data = pasteboard
        .dataForType(&pb_type)
        .ok_or_else(|| "midi_clipboard_empty".to_string())?;

    let len = data.length();
    if len == 0 {
        return Err("midi_clipboard_empty".to_string());
    }
    use objc2::msg_send;
    use std::ffi::c_void;
    let raw_ptr: *const c_void = unsafe { msg_send![&*data, bytes] };
    let ptr = raw_ptr as *const u8;
    // Objective-C 消息可能返回 nil（如数据被外部释放），
    // 对 null 指针调用 from_raw_parts 是未定义行为，必须先判空。
    if ptr.is_null() {
        return Err("clipboard_data_unavailable".to_string());
    }
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
    Ok(bytes.to_vec())
}

/// Linux：通过 wl-paste (Wayland) 或 xclip (X11) 读取 Standard MIDI File。
/// 优先读取 REAPER Linux 使用的 `application/swell-Standard MIDI File`，
/// 同时保留旧版短目标 `Standard MIDI File` 作为回退。
#[cfg(target_os = "linux")]
pub fn read_standard_midi_file() -> Result<Vec<u8>, String> {
    use std::process::Command;

    let is_wayland = crate::linux_clipboard::is_wayland_session();
    let targets = [
        crate::linux_clipboard::STANDARD_MIDI_FILE_LINUX_FORMAT,
        crate::linux_clipboard::STANDARD_MIDI_FILE_LEGACY_FORMAT,
    ];

    for target in targets {
        let output = if is_wayland {
            Command::new("wl-paste").args(["--type", target]).output()
        } else {
            Command::new("xclip")
                .args(["-selection", "clipboard", "-target", target, "-o"])
                .output()
        };

        match output {
            Err(error) => {
                let tool = if is_wayland { "wl-paste" } else { "xclip" };
                return Err(format!(
                    "midi_clipboard_read_failed: failed to run {}: {}",
                    tool, error
                ));
            }
            Ok(output) if output.status.success() && !output.stdout.is_empty() => {
                return Ok(output.stdout);
            }
            Ok(_) => continue,
        }
    }

    Err("midi_clipboard_empty".to_string())
}

/// 不支持的平台回退。
#[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
pub fn read_standard_midi_file() -> Result<Vec<u8>, String> {
    Err("clipboard_unsupported_platform".to_string())
}

// ---------------------------------------------------------------------------
// 写入
// ---------------------------------------------------------------------------

/// 把一段 Standard MIDI File 写进系统剪贴板，替换整份逻辑剪贴板。
///
/// 【为什么是"替换"而不是"追加"】系统剪贴板是一次性所有权模型：Ctrl+C 的语义
/// 就是"剪贴板现在只有我这一份"。REAPER / FL Studio / Studio One 复制 MIDI 时
/// 也是清空后只放这一个格式，粘贴方才能确定拿到的是"刚复制的那段"。
///
/// 【为什么不附带文本摘要】本应用的其它复制会附带一段可读文本（给文本编辑器
/// 用），但 MIDI 是二进制：往纯文本框里粘一段 "MIDI" 只会让用户以为粘贴坏了。
/// 这里只发布 MIDI 格式。
#[cfg(target_os = "windows")]
pub fn write_standard_midi_file(bytes: &[u8]) -> Result<(), String> {
    use clipboard_win::{raw, register_format};

    let format = register_format(STANDARD_MIDI_FILE_FORMAT)
        .ok_or_else(|| "midi_clipboard_format_not_found".to_string())?;

    // 整个 open → empty → set 走同一把进程锁与退避重试：外部程序（剪贴板管理器、
    // RDP、别的 DAW）短暂独占剪贴板时，用户看到的应该是"复制成功"，而不是
    // "剪贴板被占用"。与 system_clipboard::write_contents 同一套纪律。
    crate::system_clipboard::clipboard_session(|_clip| {
        raw::empty().map_err(|e| format!("clipboard_empty_failed: {}", e))?;
        raw::set_without_clear(format.get(), bytes)
            .map_err(|e| format!("midi_clipboard_write_failed: {}", e))
    })?;
    crate::system_clipboard::invalidate_clipboard_cache();
    Ok(())
}

/// macOS：通过 NSPasteboard 写自定义类型 "Standard MIDI File"。
#[cfg(target_os = "macos")]
pub fn write_standard_midi_file(bytes: &[u8]) -> Result<(), String> {
    use objc2_app_kit::NSPasteboard;
    use objc2_foundation::{NSData, NSString};

    // 与读路径持**同一把**锁：clearContents + setData 不是原子的，不串行化时
    // 并发的读取会落在"已清空、未写入"的窗口里。
    let _guard = crate::system_clipboard::CLIPBOARD_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    let pasteboard = NSPasteboard::generalPasteboard();
    let _ = pasteboard.clearContents();
    let data = NSData::with_bytes(bytes);
    let pb_type = NSString::from_str(STANDARD_MIDI_FILE_FORMAT);
    if !pasteboard.setData_forType(Some(&data), &pb_type) {
        return Err("midi_clipboard_write_failed".to_string());
    }
    crate::system_clipboard::invalidate_clipboard_cache();
    Ok(())
}

/// Linux：同时发布 SWELL 的 MIME 名与旧版短名。
///
/// 只写一个目标是不够的：REAPER 的 Linux 构建按 application/swell-... 取，
/// 而部分工具按短名取。一次 write_multi 把两个目标放进同一次所有权会话，
/// 谁先问都能拿到同一份字节。
#[cfg(target_os = "linux")]
pub fn write_standard_midi_file(bytes: &[u8]) -> Result<(), String> {
    crate::linux_clipboard::write_multi(&[
        (
            crate::linux_clipboard::STANDARD_MIDI_FILE_LINUX_FORMAT,
            bytes,
        ),
        (
            crate::linux_clipboard::STANDARD_MIDI_FILE_LEGACY_FORMAT,
            bytes,
        ),
    ])
}

/// 不支持的平台回退。
#[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
pub fn write_standard_midi_file(_bytes: &[u8]) -> Result<(), String> {
    Err("clipboard_unsupported_platform".to_string())
}
