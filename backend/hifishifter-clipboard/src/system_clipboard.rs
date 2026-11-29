//! 平台原生剪贴板，app与插件共享格式和系统竞争重试。
//! Native system clipboard transport for HiFiShifter object data.
//!
//! WebView clipboard APIs are permission-gated and unreliable on some
//! platforms, so all structured copy/paste data is written through this
//! module.
//!
//! Plain-text writes go through `write_text` on the same lock and retry path:
//! WebView clipboard APIs need transient user activation that has already expired
//! by the time a Help-menu action reaches the clipboard. See the Windows branch.
//!
//! The binary payload is stored in a platform-native private clipboard
//! format.  The normal `text/plain` slot is deliberately *not* used for the
//! binary payload: instead it receives a short human-readable summary such
//! as "HiFiShifter: 3 clips copied".  Pasting into a regular text box
//! therefore never produces base64 garbage.
//!
//! For backwards compatibility, readers still understand the old
//! `HIFISHIFTER_CLIPBOARD_V1:<base64>` text envelope.
//!
//! ## Concurrency and contention
//!
//! The Windows clipboard is a process-global, exclusive resource:
//! `OpenClipboard` fails (ERROR_ACCESS_DENIED) while *any* other window —
//! in this process or another — holds it open.  Clipboard managers, RDP /
//! Citrix sessions, screen readers, and apps doing delayed rendering
//! (Office, Explorer, WebView2) routinely hold it for tens to hundreds of
//! milliseconds, which is exactly the kind of transient contention that used
//! to make Clip copy/cut fail at random.
//!
//! Two defenses are implemented here:
//! - `CLIPBOARD_LOCK` serializes every clipboard session inside this
//!   process (a second `OpenClipboard` from our own process would fail).
//! - `open_clipboard_with_retry` retries `OpenClipboard` with *real* sleeps
//!   (`clipboard-win`'s `new_attempts` only yields with `Sleep(0)`, which is
//!   effectively no wait at all), so momentary external holders almost never
//!   surface to the user.
//!
//! Additionally `has_timeline_clipboard` is answered from a sequence-number
//! keyed cache (`clipboard_seq_num` / `CLIPBOARD_CACHE`) so the frontend's
//! periodic availability poll stops opening the OS clipboard at all unless
//! its content actually changed.

// 【为什么 base64 也要跟着 cfg】它唯一的使用者是 `decode_text_envelope`（文本信封
// 解码）。移动端走文件末尾的 "Unsupported platform" 桩，信封协议在那里没有使用者，
// 留着这条 import 就会在 Android / iOS 构建上多出一条 unused import 警告。
#[cfg(not(any(target_os = "android", target_os = "ios")))]
use base64::Engine;
use std::sync::Mutex;

pub const OBJECT_FORMAT: &str = "application/x-hifishifter-object";
#[cfg(not(target_os = "linux"))]
pub const REAPER_MEDIA_FORMAT: &str = "REAPERMedia";
#[cfg(not(any(target_os = "android", target_os = "ios")))]
const TEXT_PREFIX: &str = "HIFISHIFTER_CLIPBOARD_V1:";

/// Upper bound for a plain-text clipboard payload (1 MiB).
///
/// 【为什么在共享层校验】App 与插件都要拒绝空文本与异常大的载荷；各写一份
/// 判断迟早分叉，前端拿到的 `error` 码也会随宿主变。校验不接触 OS 剪贴板，
/// 因此可以在单元测试里直接断言。
pub const MAX_CLIPBOARD_TEXT_BYTES: usize = 1024 * 1024;

/// Validate a plain-text clipboard payload; `Err` is a stable machine-readable code.
pub fn validate_clipboard_text(text: &str) -> Result<(), &'static str> {
    if text.is_empty() {
        return Err("empty clipboard text");
    }
    if text.len() > MAX_CLIPBOARD_TEXT_BYTES {
        return Err("clipboard text too large");
    }
    Ok(())
}

/// Serializes every clipboard access in this process.  The Windows clipboard
/// can only be opened by one thread at a time — even within the same process
/// a second `OpenClipboard` fails with ERROR_ACCESS_DENIED.  The guard is
/// held only around the raw Win32 session, never during encode/decode.
/// `pub(crate)` so `midi_clipboard`'s macOS reader takes the SAME lock (a
/// separate lock would not serialize against this module's write path).
// 【为什么移动端没有这把锁】它序列化的是"独占打开系统剪贴板"这件事，而三个桌面
// 平台是唯一有该实现的平台；移动端的写路径直接返回 `clipboard_unsupported_platform`
// （见文件末尾），没有需要序列化的东西。
#[cfg(not(any(target_os = "android", target_os = "ios")))]
pub(crate) static CLIPBOARD_LOCK: Mutex<()> = Mutex::new(());

/// `clipboard-win::Clipboard::new_attempts` retries with `Sleep(0)` — it
/// yields the scheduler but waits virtually no time, so genuine contention
/// (a clipboard manager / RDP / WebView2 / another app's delayed rendering)
/// fails all attempts instantly.  We retry with growing real sleeps instead.
#[cfg(target_os = "windows")]
const OPEN_RETRIES: u32 = 12;
#[cfg(target_os = "windows")]
const OPEN_RETRY_BASE_MS: u64 = 25;
#[cfg(target_os = "windows")]
const OPEN_RETRY_MAX_MS: u64 = 150;
/// Whole write sessions (open → empty → set) are retried as one atomic unit:
/// a failure mid-session leaves the clipboard already emptied, so only a full
/// re-run can guarantee a complete write.
#[cfg(target_os = "windows")]
const WRITE_SESSION_ATTEMPTS: u32 = 3;

// 只有读路径会解信封（Windows / macOS / Linux 各自的 `read_bytes`）。
#[cfg(not(any(target_os = "android", target_os = "ios")))]
fn decode_text_envelope(text: &str) -> Option<Vec<u8>> {
    let body = text.strip_prefix(TEXT_PREFIX)?;
    base64::engine::general_purpose::STANDARD.decode(body).ok()
}

// ---------------------------------------------------------------------------
// Shared open/backoff helpers (Windows)
// ---------------------------------------------------------------------------

#[cfg(target_os = "windows")]
fn sleep_backoff(attempt: u32) {
    let ms = (OPEN_RETRY_BASE_MS << attempt.min(5)).min(OPEN_RETRY_MAX_MS);
    std::thread::sleep(std::time::Duration::from_millis(ms));
}

/// Open the clipboard with real backoff so transient external contention
/// (clipboard managers, RDP, other apps' delayed rendering, WebView2)
/// almost never fails a copy.  Worst case ≈ 800ms before reporting failure.
#[cfg(target_os = "windows")]
fn open_clipboard_with_retry() -> Result<clipboard_win::Clipboard, String> {
    use clipboard_win::Clipboard;
    let mut last_error: Option<String> = None;
    for attempt in 0..OPEN_RETRIES {
        match Clipboard::new() {
            Ok(clip) => return Ok(clip),
            Err(error) => last_error = Some(format!("{}", error)),
        }
        if attempt + 1 < OPEN_RETRIES {
            sleep_backoff(attempt);
        }
    }
    Err(format!(
        "clipboard_open_failed: {}",
        last_error.unwrap_or_default()
    ))
}

/// Run a raw Win32 clipboard session under the process-wide lock.
/// `f` receives the open `Clipboard` handle (kept alive for the whole
/// session so `clipboard_win` raw fns see an open clipboard).
#[cfg(target_os = "windows")]
pub fn clipboard_session<T>(
    f: impl FnOnce(&clipboard_win::Clipboard) -> Result<T, String>,
) -> Result<T, String> {
    let _guard = CLIPBOARD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let clip = open_clipboard_with_retry()?;
    f(&clip)
}

// ---------------------------------------------------------------------------
// Clipboard bitmap (for the notebook image paste fallback)
// ---------------------------------------------------------------------------

/// 系统剪贴板里的一张位图，`bytes` 是原始 DIB（含 `BITMAPINFOHEADER`）。
///
/// 刻意不在这里编码成 PNG：后端没有图像编码依赖，而前端有浏览器的解码器
/// （`createImageBitmap`）与画布（缩放 + 转 WebP）。把"套 BMP 文件头"这件
/// 小事放在前端，后端只负责把原始字节读出来。
#[derive(Clone, Debug)]
pub struct ClipboardBitmap {
    pub width: u32,
    pub height: u32,
    pub bits_per_pixel: u16,
    pub bytes: Vec<u8>,
}

#[cfg(not(target_os = "windows"))]
pub fn read_bitmap_dib() -> Result<Option<ClipboardBitmap>, String> {
    // 非 Windows 平台暂不实现：macOS/Linux 的截图工具通常同时往剪贴板放
    // 图片文件（TIFF/PNG），WebView 的 paste 事件已能拿到 `File`，无需兜底。
    Ok(None)
}

// ---------------------------------------------------------------------------
// Sequence-number keyed cache (for the has_* availability polls)
// ---------------------------------------------------------------------------

/// OS clipboard sequence number — cheap, never opens the clipboard.
/// (Windows: GetClipboardSequenceNumber; macOS: NSPasteboard changeCount;
/// Linux: no equivalent, returns None.)
pub fn clipboard_seq_num() -> Option<u64> {
    #[cfg(target_os = "windows")]
    {
        Some(u64::from(
            clipboard_win::seq_num().map(|n| n.get()).unwrap_or(0),
        ))
    }
    #[cfg(target_os = "macos")]
    {
        use objc2_app_kit::NSPasteboard;
        let pasteboard = NSPasteboard::generalPasteboard();
        Some(pasteboard.changeCount() as u64)
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        None
    }
}

/// Last known clipboard state recorded by this process, keyed to the OS
/// clipboard sequence number.  Lets `has_timeline_clipboard` answer without
/// opening the OS clipboard when nothing changed since the last evaluation.
#[derive(Clone, Debug)]
pub struct ClipboardCacheEntry {
    pub seq: u64,
    pub hifi_kind: Option<String>,
    pub hifi_clip_count: u64,
    pub hifi_track_count: u64,
    pub hifi_source_project: Option<String>,
    pub reaper_available: bool,
}

static CLIPBOARD_CACHE: Mutex<Option<ClipboardCacheEntry>> = Mutex::new(None);

pub fn write_clipboard_cache(entry: ClipboardCacheEntry) {
    if let Ok(mut cache) = CLIPBOARD_CACHE.lock() {
        *cache = Some(entry);
    }
}

/// Drop any cached clipboard state (e.g. after an untracked write).
pub fn invalidate_clipboard_cache() {
    if let Ok(mut cache) = CLIPBOARD_CACHE.lock() {
        *cache = None;
    }
}

/// Returns the cached entry when the OS clipboard has not changed since it
/// was recorded; returns None otherwise (caller must perform a real read).
pub fn read_clipboard_cache_if_current() -> Option<ClipboardCacheEntry> {
    let seq = clipboard_seq_num()?;
    let cache = CLIPBOARD_CACHE.lock().ok()?;
    let entry = cache.as_ref()?;
    if entry.seq == seq {
        Some(entry.clone())
    } else {
        None
    }
}

/// Whether the REAPERMedia format is present on the clipboard right now.
/// Used when refreshing the availability cache after a real read, so the
/// cached `reaper_available` flag stays accurate for foreign copies too.
pub fn has_reaper_format() -> bool {
    #[cfg(target_os = "windows")]
    {
        use clipboard_win::{raw, register_format};
        let format = match register_format(REAPER_MEDIA_FORMAT) {
            Some(format) => format,
            None => return false,
        };
        clipboard_session(|_clip| Ok(raw::is_format_avail(format.get()))).unwrap_or(false)
    }
    #[cfg(target_os = "macos")]
    {
        use objc2_app_kit::NSPasteboard;
        use objc2_foundation::NSString;
        let _guard = CLIPBOARD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let pasteboard = NSPasteboard::generalPasteboard();
        let pb_type = NSString::from_str(REAPER_MEDIA_FORMAT);
        pasteboard.dataForType(&pb_type).is_some()
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        false
    }
}

// ---------------------------------------------------------------------------
// Windows
// ---------------------------------------------------------------------------

#[cfg(target_os = "windows")]
fn write_contents(
    bytes: &[u8],
    text_summary: &str,
    reaper_bytes: Option<&[u8]>,
) -> Result<(), String> {
    use clipboard_win::{raw, register_format};

    let _guard = CLIPBOARD_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // Format registration is cheap and does not require an open clipboard.
    let object_format =
        register_format(OBJECT_FORMAT).ok_or_else(|| "clipboard_format_not_found".to_string())?;
    let reaper_format = reaper_bytes.and_then(|_| register_format(REAPER_MEDIA_FORMAT));

    let mut last_error: Option<String> = None;

    // The whole open → empty → set session is retried as one unit: a failed
    // mid-session set leaves the clipboard already emptied, so only a full
    // re-run can guarantee a complete write.
    for attempt in 0..WRITE_SESSION_ATTEMPTS {
        let _clipboard = match open_clipboard_with_retry() {
            Ok(clip) => clip,
            Err(error) => {
                last_error = Some(error);
                sleep_backoff(attempt);
                continue;
            }
        };

        if let Err(error) = raw::empty() {
            last_error = Some(format!("clipboard_empty_failed: {}", error));
            drop(_clipboard);
            sleep_backoff(attempt);
            continue;
        }

        if let Err(error) = raw::set_without_clear(object_format.get(), bytes) {
            last_error = Some(format!("clipboard_write_custom_failed: {}", error));
            drop(_clipboard);
            sleep_backoff(attempt);
            continue;
        }

        // REAPERMedia and the text/plain summary are best-effort: the
        // HiFiShifter data is already committed, so a failure in an
        // auxiliary format must never fail the user's copy.
        if let (Some(format), Some(reaper_bytes)) = (reaper_format.as_ref(), reaper_bytes) {
            if let Err(error) = raw::set_without_clear(format.get(), reaper_bytes) {
                log::error!("[hifishifter] reaper clipboard write failed: {error}");
            }
        }
        if let Err(error) = raw::set_string_with(text_summary, clipboard_win::options::NoClear) {
            log::error!("[hifishifter] clipboard text write failed: {error}");
        }

        return Ok(());
    }

    Err(last_error.unwrap_or_else(|| "clipboard_open_failed".to_string()))
}

#[cfg(target_os = "windows")]
pub fn write_bytes(bytes: &[u8], text_summary: &str) -> Result<(), String> {
    write_contents(bytes, text_summary, None)?;
    invalidate_clipboard_cache();
    Ok(())
}

/// 把**纯文本**写入系统剪贴板（`CF_UNICODETEXT`），替换整份逻辑剪贴板。
///
/// 【为什么必须有原生纯文本通道】「复制路径」以及
/// 「关于」里的复制链接，过去只能走 WebView 的 `navigator.clipboard`：那需要
/// transient user activation 与剪贴板权限，而调用点排在动态 import + 若干 IPC
/// 之后，手势早已过期；WebView2 的自定义协议还常直接不给权限。于是复制**必然**
/// 失败，界面却把原因猜成"剪贴板被占用，请重试"（重试永远不会好）。
///
/// 原生通道不需要用户手势；沿用 `CLIPBOARD_LOCK` + `open_clipboard_with_retry`
/// 的真实退避，外部程序短暂独占剪贴板时最多约 800ms 后自动成功。整段
/// open → empty → set 作为一个原子会话重试，避免中途失败后留下空剪贴板。
#[cfg(target_os = "windows")]
pub fn write_text(text: &str) -> Result<(), String> {
    use clipboard_win::raw;

    let _guard = CLIPBOARD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut last_error: Option<String> = None;
    for attempt in 0..WRITE_SESSION_ATTEMPTS {
        let _clipboard = match open_clipboard_with_retry() {
            Ok(clip) => clip,
            Err(error) => {
                last_error = Some(error);
                sleep_backoff(attempt);
                continue;
            }
        };
        // set_string 自带 EmptyClipboard（DoClear），私有对象格式随之清除，
        // 因此成功后必须让可用性缓存失效。
        match raw::set_string(text) {
            Ok(()) => {
                invalidate_clipboard_cache();
                return Ok(());
            }
            Err(error) => {
                last_error = Some(format!("clipboard_write_text_failed: {error}"));
                drop(_clipboard);
                sleep_backoff(attempt);
            }
        }
    }
    Err(last_error.unwrap_or_else(|| "clipboard_open_failed".to_string()))
}

/// 只读、**无重试、不持进程锁**的剪贴板探测：现在有没有 HiFiShifter 数据。
///
/// 【为什么必须是独立路径，而不是复用 `read_bytes`】`read_bytes` 是为"用户真的要
/// 粘贴"设计的：独占打开 + 12 次退避重试（最坏约 800 ms）+ 全程持 `CLIPBOARD_LOCK`。
/// 而可用性探测（前端定时询问"粘贴按钮要不要亮"）只需要一个是/否。用 `read_bytes`
/// 做探测会让**探测本身变成争用源**：它与 WebView2、与宿主反复抢独占剪贴板，
/// 每次抢不到还要等满 800 ms —— 实测这在一个工程里制造了 16,738 条
/// `clipboard_open_failed` 日志，并把剪贴板让给了对手方。
///
/// 本函数只做一次 `open()`（无 owner，不接管剪贴板），失败立即放弃；不重试、
/// 不持锁。**任何失败都返回 `None`** —— 对"有没有数据"这个问题，读不到就是没有，
/// 不是错误。
#[cfg(target_os = "windows")]
pub fn peek_bytes() -> Option<Vec<u8>> {
    use clipboard_win::raw;
    if raw::open().is_err() {
        return None;
    }
    let found = (|| {
        if let Some(format) = clipboard_win::register_format(OBJECT_FORMAT) {
            if raw::is_format_avail(format.get()) {
                if let Some(size) = raw::size(format.get()) {
                    // 大小由剪贴板持有者声明：超限按"没有该格式"处理，避免为一块
                    // 恶意/失控的巨型全局内存分配缓冲（见 MAX_CLIPBOARD_BYTES）。
                    if size.get() <= MAX_CLIPBOARD_BYTES {
                        let mut buf = vec![0u8; size.get()];
                        if let Ok(read) = raw::get(format.get(), &mut buf) {
                            buf.truncate(read);
                            if !buf.is_empty() {
                                return Some(buf);
                            }
                        }
                    } else {
                        log::warn!(
                            "[clipboard] ignoring a {}-byte object format blob (limit {})",
                            size.get(),
                            MAX_CLIPBOARD_BYTES
                        );
                    }
                }
            }
        }
        // 旧版写入器只用文本信封（`HIFISHIFTER_CLIPBOARD_V1:`）。CF_UNICODETEXT
        // 是预定义格式（id 13），按 id 直读即可，不必注册。
        const CF_UNICODETEXT: u32 = 13;
        if raw::is_format_avail(CF_UNICODETEXT) {
            if let Some(size) = raw::size(CF_UNICODETEXT) {
                if size.get() <= MAX_CLIPBOARD_BYTES {
                    let mut buf = vec![0u8; size.get()];
                    if let Ok(read) = raw::get(CF_UNICODETEXT, &mut buf) {
                        buf.truncate(read);
                        // UTF-16LE，去掉 NUL 终止符。
                        let units: Vec<u16> = buf
                            .chunks_exact(2)
                            .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
                            .take_while(|unit| *unit != 0)
                            .collect();
                        let text = String::from_utf16_lossy(&units);
                        return decode_text_envelope(text.trim());
                    }
                } else {
                    log::warn!(
                        "[clipboard] ignoring a {}-byte CF_UNICODETEXT blob (limit {})",
                        size.get(),
                        MAX_CLIPBOARD_BYTES
                    );
                }
            }
        }
        None
    })();
    let _ = raw::close();
    found
}

/// 非 Windows 平台没有"独占打开"这一争用模型，退回普通读取即可。
#[cfg(not(target_os = "windows"))]
pub fn peek_bytes() -> Option<Vec<u8>> {
    read_bytes().ok().flatten()
}

#[cfg(target_os = "windows")]
pub fn write_bytes_with_reaper(
    bytes: &[u8],
    text_summary: &str,
    reaper_bytes: Option<&[u8]>,
) -> Result<(), String> {
    write_contents(bytes, text_summary, reaper_bytes)?;
    invalidate_clipboard_cache();
    Ok(())
}

#[cfg(target_os = "windows")]
pub fn read_bytes() -> Result<Option<Vec<u8>>, String> {
    use clipboard_win::{raw, register_format};

    let _guard = CLIPBOARD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _clipboard = open_clipboard_with_retry()?;

    if let Some(format) = register_format(OBJECT_FORMAT) {
        if raw::is_format_avail(format.get()) {
            let size = raw::size(format.get()).ok_or_else(|| "clipboard_empty".to_string())?;
            // 大小由剪贴板持有者声明：超限按"没有该格式"处理（落到文本信封
            // 回退路径），避免为一块恶意/失控的巨型全局内存分配缓冲
            // （见 MAX_CLIPBOARD_BYTES）。
            if size.get() > MAX_CLIPBOARD_BYTES {
                log::warn!(
                    "[clipboard] ignoring a {}-byte object format blob (limit {})",
                    size.get(),
                    MAX_CLIPBOARD_BYTES
                );
            } else {
                let mut buf = vec![0u8; size.get()];
                let bytes_read = raw::get(format.get(), &mut buf)
                    .map_err(|e| format!("clipboard_read_failed: {}", e))?;
                buf.truncate(bytes_read);
                if !buf.is_empty() {
                    return Ok(Some(buf));
                }
            }
        }
    }

    use clipboard_win::Getter;
    let mut text = String::new();
    match clipboard_win::formats::Unicode.read_clipboard(&mut text) {
        Ok(_) => Ok(decode_text_envelope(text.trim())),
        Err(_) => Ok(None),
    }
}

/// 单次按格式读剪贴板的字节上限（256 MiB ≈ 8K×8K×32bpp，正常截图远小于此）。
///
/// 【为什么要有】`raw::size` 报告的大小由**剪贴板持有者**决定，任何以同一用户
/// 身份运行的进程（剪贴板管理器、RDP 会话、别的应用）都能往剪贴板里放一块任意
/// 大的全局内存。此前各读取处直接 `vec![0u8; size]`：一块 4 GiB 的数据就足以把
/// 宿主进程拖进分配失败（Windows 上即 abort，插件形态下就是 DAW 崩溃）。读之前
/// 先看大小，超限按"没有该格式"处理 —— 粘贴本来就有其它来源（File / 纯文本）。
/// 本 crate 的自家数据（对象格式、MIDI 文件）与用户截图都远小于此限。
#[cfg(target_os = "windows")]
pub(crate) const MAX_CLIPBOARD_BYTES: usize = 256 * 1024 * 1024;

/// 读系统剪贴板里的位图（Windows `CF_DIB`）。
///
/// 返回的是**原始 DIB**（`BITMAPINFOHEADER` + 调色板/掩码 + 像素），不是
/// 可直接显示的图片文件。调用方（前端）在外面套一个 14 字节的 BMP 文件头即可
/// 交给浏览器的图片解码器 —— 这样后端不需要引入图像编码库。
///
/// 为什么需要它：从资源管理器复制图片文件时，WebView 的 `paste` 事件里就有
/// `File` 对象；但截图工具（Win+Shift+S）只往剪贴板放位图，此时事件里可能
/// 什么都没有，必须由本进程直接读 `CF_DIB`。
#[cfg(target_os = "windows")]
pub fn read_bitmap_dib() -> Result<Option<ClipboardBitmap>, String> {
    use clipboard_win::raw;

    // `CF_DIB` 是预定义格式（id = 8），可直接按 id 访问。
    const CF_DIB: u32 = 8;

    let _guard = CLIPBOARD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _clipboard = open_clipboard_with_retry()?;

    if !raw::is_format_avail(CF_DIB) {
        return Ok(None);
    }
    let size = raw::size(CF_DIB).ok_or_else(|| "clipboard_empty".to_string())?;
    if size.get() > MAX_CLIPBOARD_BYTES {
        log::warn!(
            "[clipboard] refusing a {}-byte CF_DIB (limit {})",
            size.get(),
            MAX_CLIPBOARD_BYTES
        );
        return Ok(None);
    }
    let mut buf = vec![0u8; size.get()];
    let bytes_read =
        raw::get(CF_DIB, &mut buf).map_err(|e| format!("clipboard_bitmap_read_failed: {}", e))?;
    buf.truncate(bytes_read);

    // BITMAPINFOHEADER 至少 40 字节；不足说明不是位图，按"没有"处理。
    if buf.len() < 40 {
        return Ok(None);
    }
    let width = i32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
    let height = i32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
    let bits_per_pixel = u16::from_le_bytes([buf[14], buf[15]]);

    Ok(Some(ClipboardBitmap {
        // 高度为负表示自上而下的位图，宽度理论上恒正；取绝对值容错。
        width: width.unsigned_abs(),
        height: height.unsigned_abs(),
        bits_per_pixel,
        bytes: buf,
    }))
}

// ---------------------------------------------------------------------------
// macOS
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
fn write_contents(
    bytes: &[u8],
    text_summary: &str,
    reaper_bytes: Option<&[u8]>,
) -> Result<(), String> {
    use objc2_app_kit::NSPasteboard;
    use objc2_foundation::{NSData, NSString};

    let _guard = CLIPBOARD_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let pasteboard = NSPasteboard::generalPasteboard();
    let _ = pasteboard.clearContents();

    let text_ns = NSString::from_str(text_summary);
    let text_type = NSString::from_str("public.utf8-plain-text");
    if !pasteboard.setString_forType(&text_ns, &text_type) {
        return Err("clipboard_write_text_failed".to_string());
    }

    let data = NSData::with_bytes(bytes);
    let format_ns = NSString::from_str(OBJECT_FORMAT);
    let _ = pasteboard.setData_forType(Some(&data), &format_ns);

    // REAPERMedia is best-effort on macOS as well.
    if let Some(reaper_bytes) = reaper_bytes {
        let reaper_data = NSData::with_bytes(reaper_bytes);
        let reaper_format_ns = NSString::from_str(REAPER_MEDIA_FORMAT);
        if !pasteboard.setData_forType(Some(&reaper_data), &reaper_format_ns) {
            log::error!("[hifishifter] reaper clipboard write failed");
        }
    }

    Ok(())
}

#[cfg(target_os = "macos")]
pub fn write_bytes(bytes: &[u8], text_summary: &str) -> Result<(), String> {
    write_contents(bytes, text_summary, None)?;
    invalidate_clipboard_cache();
    Ok(())
}

#[cfg(target_os = "macos")]
pub fn write_text(text: &str) -> Result<(), String> {
    use objc2_app_kit::NSPasteboard;
    use objc2_foundation::NSString;

    let _guard = CLIPBOARD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let pasteboard = NSPasteboard::generalPasteboard();
    let _ = pasteboard.clearContents();
    let text_ns = NSString::from_str(text);
    let text_type = NSString::from_str("public.utf8-plain-text");
    if !pasteboard.setString_forType(&text_ns, &text_type) {
        return Err("clipboard_write_text_failed".to_string());
    }
    invalidate_clipboard_cache();
    Ok(())
}

#[cfg(target_os = "macos")]
pub fn write_bytes_with_reaper(
    bytes: &[u8],
    text_summary: &str,
    reaper_bytes: Option<&[u8]>,
) -> Result<(), String> {
    write_contents(bytes, text_summary, reaper_bytes)?;
    invalidate_clipboard_cache();
    Ok(())
}

#[cfg(target_os = "macos")]
pub fn read_bytes() -> Result<Option<Vec<u8>>, String> {
    use objc2_app_kit::NSPasteboard;
    use objc2_foundation::NSString;

    let _guard = CLIPBOARD_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let pasteboard = NSPasteboard::generalPasteboard();

    let format_ns = NSString::from_str(OBJECT_FORMAT);
    if let Some(data) = pasteboard.dataForType(&format_ns) {
        let bytes = data.to_vec();
        if !bytes.is_empty() {
            return Ok(Some(bytes));
        }
    }

    let text_type = NSString::from_str("public.utf8-plain-text");
    if let Some(text) = pasteboard.stringForType(&text_type) {
        return Ok(decode_text_envelope(text.to_string().trim()));
    }
    Ok(None)
}

// ---------------------------------------------------------------------------
// Linux
// ---------------------------------------------------------------------------

// Linux 的 Wayland/X11 判定统一使用 `linux_clipboard::is_wayland_session`：
// 这里此前复制过一份，纯文本写入与对象读取各判一次，迟早分叉。
#[cfg(target_os = "linux")]
pub fn write_bytes(bytes: &[u8], text_summary: &str) -> Result<(), String> {
    let formats: Vec<(&str, &[u8])> = vec![
        (OBJECT_FORMAT, bytes),
        ("UTF8_STRING", text_summary.as_bytes()),
        ("text/plain", text_summary.as_bytes()),
    ];
    let result = crate::linux_clipboard::write_multi(&formats);
    if result.is_ok() {
        invalidate_clipboard_cache();
    }
    result
}

/// Linux：与 `write_bytes` 相同的 X11/Wayland 所有权会话，只发布纯文本 target。
///
/// 【为什么 Wayland 只发一个 target】`write_wayland_multi` 把 `text/plain` 与
/// `UTF8_STRING` 都映射成 `MimeType::Text`；两个同名 MIME 源会让 `copy_multi`
/// 直接失败。X11 没有这个限制，两个 target 都发，兼容老应用的 `UTF8_STRING` 请求。
#[cfg(target_os = "linux")]
pub fn write_text(text: &str) -> Result<(), String> {
    let formats: Vec<(&str, &[u8])> = if crate::linux_clipboard::is_wayland_session() {
        vec![("text/plain", text.as_bytes())]
    } else {
        vec![
            ("UTF8_STRING", text.as_bytes()),
            ("text/plain", text.as_bytes()),
        ]
    };
    let result = crate::linux_clipboard::write_multi(&formats);
    if result.is_ok() {
        invalidate_clipboard_cache();
    }
    result
}

/// Linux now co-writes REAPERMedia in the same clipboard ownership session.
/// Both the SWELL MIME name used by REAPER on Linux and the legacy short
/// target are advertised so old and new readers can paste the data.
#[cfg(target_os = "linux")]
pub fn write_bytes_with_reaper(
    bytes: &[u8],
    text_summary: &str,
    reaper_bytes: Option<&[u8]>,
) -> Result<(), String> {
    let mut formats: Vec<(&str, &[u8])> = vec![(OBJECT_FORMAT, bytes)];
    if let Some(reaper_bytes) = reaper_bytes {
        formats.push((
            crate::linux_clipboard::REAPER_MEDIA_LINUX_FORMAT,
            reaper_bytes,
        ));
        formats.push((
            crate::linux_clipboard::REAPER_MEDIA_LEGACY_FORMAT,
            reaper_bytes,
        ));
    }
    formats.push(("UTF8_STRING", text_summary.as_bytes()));
    formats.push(("text/plain", text_summary.as_bytes()));
    let result = crate::linux_clipboard::write_multi(&formats);
    if result.is_ok() {
        invalidate_clipboard_cache();
    }
    result
}

#[cfg(target_os = "linux")]
pub fn read_bytes() -> Result<Option<Vec<u8>>, String> {
    use std::process::Command;

    let _guard = CLIPBOARD_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let is_wayland = crate::linux_clipboard::is_wayland_session();

    let custom = if is_wayland {
        Command::new("wl-paste")
            .args(["--type", OBJECT_FORMAT])
            .output()
    } else {
        Command::new("xclip")
            .args(["-selection", "clipboard", "-target", OBJECT_FORMAT, "-o"])
            .output()
    };

    if let Ok(output) = custom {
        if output.status.success() && !output.stdout.is_empty() {
            return Ok(Some(output.stdout));
        }
    }

    let text = if is_wayland {
        Command::new("wl-paste").args(["--no-newline"]).output()
    } else {
        Command::new("xclip")
            .args(["-selection", "clipboard", "-o"])
            .output()
    };

    match text {
        Ok(output) if output.status.success() => Ok(decode_text_envelope(
            String::from_utf8_lossy(&output.stdout).trim(),
        )),
        _ => Ok(None),
    }
}

// ---------------------------------------------------------------------------
// Unsupported platform
// ---------------------------------------------------------------------------

#[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
pub fn write_bytes(_bytes: &[u8], _text_summary: &str) -> Result<(), String> {
    Err("clipboard_unsupported_platform".to_string())
}

#[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
pub fn write_text(_text: &str) -> Result<(), String> {
    Err("clipboard_unsupported_platform".to_string())
}

#[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
pub fn write_bytes_with_reaper(
    _bytes: &[u8],
    _text_summary: &str,
    _reaper_bytes: Option<&[u8]>,
) -> Result<(), String> {
    Err("clipboard_unsupported_platform".to_string())
}

#[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
pub fn read_bytes() -> Result<Option<Vec<u8>>, String> {
    Err("clipboard_unsupported_platform".to_string())
}

#[cfg(test)]
mod text_validation_tests {
    use super::*;

    #[test]
    fn an_empty_payload_is_rejected_before_touching_the_clipboard() {
        assert_eq!(validate_clipboard_text(""), Err("empty clipboard text"));
    }

    #[test]
    fn the_size_cap_is_shared_by_both_hosts() {
        let too_large = "x".repeat(MAX_CLIPBOARD_TEXT_BYTES + 1);
        assert_eq!(
            validate_clipboard_text(&too_large),
            Err("clipboard text too large")
        );
        assert!(validate_clipboard_text("HiFiShifter 0.2.0\ncommit: abc").is_ok());
    }
}
