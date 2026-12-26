//! 登记共享库或 bundle 内的模型；插件启动不复制模型库。
use std::path::PathBuf;
/// 模型只登记一次，不初始化推理设备，不改变用户文件或系统路径。
pub(crate) fn initialize_models() {
    // 【为什么是 2 而不是 4】这个上限约束的是**每条 ONNX 会话**的 intra-op 线程；
    // 插件进程里同时还有宿主线程、准备池、音频线程。单条会话给 2 条已经能跑满
    // DirectML 的 CPU 回退段，4 条只会和宿主抢核，并把进程线程数推高。可用
    // `HIFISHIFTER_ORT_THREADS` 在排障时临时调大（见 `host_threads`）。
    hifishifter_kernel::vocoder_ort_session::set_host_thread_budget(
        std::env::var("HIFISHIFTER_ORT_THREADS")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .map_or(2, |value| value.clamp(1, 8)),
    );
    use std::sync::atomic::{AtomicBool, Ordering};
    static REGISTERED: AtomicBool = AtomicBool::new(false);
    static REGISTERING: std::sync::Mutex<()> = std::sync::Mutex::new(());
    if REGISTERED.load(Ordering::Acquire) {
        return;
    }
    let Ok(_registration) = REGISTERING.try_lock() else {
        return;
    };
    if REGISTERED.load(Ordering::Acquire) {
        return;
    }
    let _startup_span = crate::startup::Span::new("models.register", 0, 0);
    // FCPE自身还会异步预热；其迟到线程与WebView回调一样不能进入已卸载的DLL。
    #[cfg(all(windows, not(test)))]
    if let Err(error) = pin_analysis_code() {
        crate::log_line(&format!("Plugin module pin failed: {error}"));
        return;
    }
    let Ok(directory) = model_directory() else {
        crate::log_line(
            "Plugin model directory unavailable; pitch analysis and vocoder are unavailable",
        );
        return;
    };
    match hifishifter_kernel::model_store::resolve_and_register_without_publish(&directory) {
        // 来源描述由内核统一给（来源 + 目录 + 版本 + 是否刚发布）：App 与插件的
        // 日志行必须长得一样，否则"模型到底从哪儿来的"每次都要分两处读。
        Ok(origin) => {
            REGISTERED.store(true, Ordering::Release);
            crate::log_line(&format!("models: {}", origin.describe()));
        }
        // 模型不可用不该让插件窗口起不来：编辑与界面照常，推理相关的操作各自报错。
        Err(error) => crate::log_line(&format!("models unavailable: {error}")),
    }
}
/// 固定本引擎到REAPER退出；不保留UI/实例worker，不支持运行中热更新。
#[cfg(all(windows, not(test)))]
pub(crate) fn pin_analysis_code() -> Result<(), String> {
    use windows::core::PCWSTR;
    use windows::Win32::Foundation::HMODULE;
    use windows::Win32::System::LibraryLoader::*;
    static PIN: std::sync::OnceLock<Result<(), String>> = std::sync::OnceLock::new();
    PIN.get_or_init(|| {
        let mut module = HMODULE::default();
        unsafe {
            GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                PCWSTR(initialize_models as *const () as *const u16),
                &mut module,
            )
        }
        .map_err(|e| e.to_string())
    })
    .clone()
}
/// 本模块自己的装载路径（Windows `GetModuleFileNameW`，Unix `dladdr`）。
///
/// 【为什么不用 `std::env::current_exe`】插件跑在宿主进程里，那是**宿主**的路径。
/// 【为什么不用 `/proc/self/maps`】只有 Linux 有；dladdr 两个平台都有。
/// 本模块二进制的装载路径（资源根与 WebView profile 反查的输入）。
///
/// 【为什么 pub】模块入口住在格式外壳 crate（`hifishifter-vst3` / `hifishifter-clap`），
/// 资源根登记发生在壳的初始化序列里，壳需要自己"在哪"这一事实。
pub fn module_path() -> Result<PathBuf, String> {
    #[cfg(all(windows, not(test)))]
    {
        use windows::core::PCWSTR;
        use windows::Win32::Foundation::HMODULE;
        use windows::Win32::System::LibraryLoader::*;
        let mut module = HMODULE::default();
        unsafe {
            GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                    | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                PCWSTR(initialize_models as *const () as *const u16),
                &mut module,
            )
        }
        .map_err(|e| e.to_string())?;
        let mut name = vec![0_u16; 32768];
        let count = unsafe { GetModuleFileNameW(Some(module), &mut name) } as usize;
        if count == 0 || count >= name.len() {
            return Err("plugin module path unavailable".into());
        }
        Ok(PathBuf::from(String::from_utf16_lossy(&name[..count])))
    }
    #[cfg(all(unix, not(test)))]
    {
        use std::ffi::CStr;
        let mut info = std::mem::MaybeUninit::<libc::Dl_info>::uninit();
        // SAFETY: dladdr 只写它自己的 out 参数；地址取自本 crate 内的函数，
        // 必然落在本模块的映射区间里。
        let found = unsafe {
            libc::dladdr(
                initialize_models as *const () as *const libc::c_void,
                info.as_mut_ptr(),
            )
        };
        if found == 0 {
            return Err("plugin module path unavailable".into());
        }
        // SAFETY: found != 0 时 dladdr 已把 info 初始化完毕。
        let info = unsafe { info.assume_init() };
        if info.dli_fname.is_null() {
            return Err("plugin module path unavailable".into());
        }
        // SAFETY: dli_fname 指向 dladdr 内部的 NUL 结尾字符串。
        Ok(PathBuf::from(
            unsafe { CStr::from_ptr(info.dli_fname) }
                .to_string_lossy()
                .into_owned(),
        ))
    }
    #[cfg(test)]
    {
        Ok(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../target/debug/hifishifter_plugin.dll"),
        )
    }
}

/// 模型清单目录（`<资源根>/models`）。
///
/// 【为什么不再自己拼 `Contents/Resources`】资源根只有一个实现：
/// `hifishifter_plugin_core::resource_root`。它按**模块形态**解析 —— VST3 是
/// `Contents/Resources`，CLAP 是同级 `<stem>-resources` —— 而这里曾经写死 VST3 的
/// 布局，于是 CLAP 实例永远找不到 `models.json`（日志里只有一行"模型不可用"，
/// 音高分析与声码器静默降级）。布局的答案只该有一个。
fn model_directory() -> Result<PathBuf, String> {
    #[cfg(test)]
    {
        Ok(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../src-tauri/resources/models"))
    }
    #[cfg(not(test))]
    {
        hifishifter_plugin_core::resource_root::models_dir()
    }
}

/// 前端产物目录（`<资源根>/frontend`）。
///
/// 【`HIFISHIFTER_PLUGIN_EDITOR_ASSETS` 覆盖】开发时前端产物在 `frontend/dist`，
/// 与 bundle 的相对位置无关。这个变量**只接受绝对路径**：相对路径会随宿主的 CWD
/// 变化，而那正是"开发环境能开、用户机白屏"的经典成因。覆盖逻辑在
/// `resource_root::editor_override` 里，两种格式同一份。
pub(crate) fn frontend_directory() -> Result<PathBuf, String> {
    #[cfg(test)]
    {
        if let Some(path) = std::env::var_os("HIFISHIFTER_PLUGIN_EDITOR_ASSETS") {
            let path = PathBuf::from(path);
            if !path.is_absolute() {
                return Err("editor asset override must be absolute".into());
            }
            let path = path.canonicalize().map_err(|e| e.to_string())?;
            if !path.join("plugin.html").is_file() {
                return Err("editor plugin.html missing".into());
            }
            return Ok(path);
        }
        let folder = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../Resources/frontend");
        if !folder.join("plugin.html").is_file() {
            return Err(format!(
                "plugin frontend assets missing: {}",
                folder.display()
            ));
        }
        Ok(folder)
    }
    #[cfg(not(test))]
    {
        hifishifter_plugin_core::resource_root::frontend_dir()
    }
}

/// 入口处报告一次前端目录解析结果。
///
/// 【为什么值得一条日志】模块加载时除了模型，只有前端目录的根同样来自同一个资源
/// 解析器；探针/安装门禁要在「没有打开窗口」的情况下证明这里选的是完整资源根，
/// 而不是等宿主开了编辑器才知道。只记第一次，重复的 `initialize_resources` 不刷屏。
pub(crate) fn log_frontend_directory_once() {
    use std::sync::atomic::{AtomicBool, Ordering};
    static LOGGED: AtomicBool = AtomicBool::new(false);
    if LOGGED.swap(true, Ordering::AcqRel) {
        return;
    }
    match frontend_directory() {
        Ok(path) => crate::log_line(&format!("frontend: {}", path.display())),
        Err(error) => crate::log_line(&format!("frontend unavailable: {error}")),
    }
}
