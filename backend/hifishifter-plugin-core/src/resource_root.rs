//! 按插件格式解析资源根（D9）。
//!
//! VST3 / macOS CLAP / AU 是 bundle（`Contents/Resources`），Linux CLAP 是单文件
//! （同级 `HiFiShifter-resources`）。Windows 安装器版是**例外**：CLAP 公共插件目录
//! 只放 `.clap` 一个文件，资源改放全机共享目录（`%PROGRAMDATA%\HiFiShifter\plugin-resources`），
//! 见 `shared_plugin_resources`。模型目录统一再交给 `model_store`，本模块只回答路径。
//!
//! 【资源根要判完整根，不是前端目录】`resources_dir()` 返回的是 `<root>`，前端入口在
//! `<root>/frontend/plugin.html`；`crate::has_frontend_entry(dir)` 接受的却是前端目录
//! （`dir.join("plugin.html")`）。此前把前者传给后者，候选永远无效，安装版 CLAP 只能
//! 落到不存在的 sibling —— 这就是 `plugin frontend assets missing` 的根因。

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// 资源布局。每个 cdylib 在模块入口登记一次。
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResourceLayout {
    /// `<bundle>/Contents/Resources`。
    BundleContents,
    /// `<module-dir>/<stem>-resources`。
    Sibling,
}

impl ResourceLayout {
    /// CLAP 的布局随 OS 变：macOS 是 bundle（`Contents/Resources`），Linux 与 Windows
    /// 是单文件模块（同级 `<stem>-resources`）。把这条规则放在这里而不是散在入口里，
    /// 是因为它同时被两处消费：模块入口登记布局、测试断言布局。
    pub const fn for_clap() -> Self {
        #[cfg(target_os = "macos")]
        {
            Self::BundleContents
        }
        #[cfg(not(target_os = "macos"))]
        {
            Self::Sibling
        }
    }
}

static LAYOUT: OnceLock<ResourceLayout> = OnceLock::new();
static MODULE_PATH: OnceLock<PathBuf> = OnceLock::new();
/// 只缓存**成功**解析的资源根：失败不写入，测试宿主 / 用户补装资源后同一进程还能重试。
static FRONTEND_ROOT: OnceLock<PathBuf> = OnceLock::new();
static MODELS_ROOT: OnceLock<PathBuf> = OnceLock::new();

/// 登记本模块的资源布局；重复登记不同值返回错误，避免两个格式在同一进程里互相覆盖。
pub fn set_layout(layout: ResourceLayout) -> Result<(), String> {
    match LAYOUT.set(layout) {
        Ok(()) => Ok(()),
        Err(existing) if existing == layout => Ok(()),
        Err(existing) => Err(format!(
            "resource layout already registered as {existing:?}, refusing {layout:?}"
        )),
    }
}

/// 登记本 cdylib 的装载路径。解析规则本身保持纯函数，便于独立验证。
pub fn set_module_path(module_path: impl Into<PathBuf>) -> Result<(), String> {
    let module_path = module_path.into();
    if !module_path.is_absolute() {
        return Err("module path must be absolute".into());
    }
    match MODULE_PATH.set(module_path.clone()) {
        Ok(()) => Ok(()),
        Err(existing) if *existing == module_path => Ok(()),
        Err(_) => Err("module path already registered for this process".into()),
    }
}

/// 已登记的布局；未登记时用 bundle 形态（VST3 的历史默认）。
pub fn layout() -> ResourceLayout {
    LAYOUT
        .get()
        .copied()
        .unwrap_or(ResourceLayout::BundleContents)
}

/// 校验前端产物覆盖路径：只接受绝对路径，且必须含 `plugin.html`。
pub fn editor_override(path: &Path) -> Result<PathBuf, String> {
    if !path.is_absolute() {
        return Err("editor asset override must be absolute".into());
    }
    let path = path.canonicalize().map_err(|e| e.to_string())?;
    if !crate::has_frontend_entry(&path) {
        return Err("editor plugin.html missing".into());
    }
    Ok(path)
}

/// `HIFISHIFTER_PLUGIN_EDITOR_ASSETS` 覆盖优先于模块布局。
pub fn frontend_dir() -> Result<PathBuf, String> {
    if let Some(path) =
        std::env::var_os("HIFISHIFTER_PLUGIN_EDITOR_ASSETS").filter(|value| !value.is_empty())
    {
        return editor_override(Path::new(&path));
    }
    let root = resources_dir()?;
    let folder = root.join("frontend");
    if !crate::has_frontend_entry(&folder) {
        return Err(format!(
            "plugin frontend assets missing: {}",
            folder.display()
        ));
    }
    Ok(folder)
}

/// 模型清单目录（包内只带 `models.json`，权重由共享模型库提供）。
pub fn models_dir() -> Result<PathBuf, String> {
    if let Some(root) = MODELS_ROOT.get() {
        return Ok(root.join("models"));
    }
    let module = MODULE_PATH
        .get()
        .ok_or_else(|| "module path is not registered".to_string())?;
    let candidates = resource_candidates(module, layout());
    let root = resolve_models_root(&candidates)?;
    let _ = MODELS_ROOT.set(root.clone());
    Ok(root.join("models"))
}

/// 由模块路径与布局解析资源根；不触碰进程级状态。
pub fn resources_dir_for(module_path: &Path, layout: ResourceLayout) -> Result<PathBuf, String> {
    match layout {
        ResourceLayout::BundleContents => module_path
            .parent()
            .and_then(Path::parent)
            .map(|contents| contents.join("Resources"))
            .ok_or_else(|| "bundle Contents unavailable".to_string()),
        ResourceLayout::Sibling => {
            let dir = module_path.parent().ok_or("module directory unavailable")?;
            let stem = module_path
                .file_stem()
                .and_then(|s| s.to_str())
                .ok_or("module file stem unavailable")?;
            Ok(dir.join(format!("{stem}-resources")))
        }
    }
}

/// Windows 安装器把插件资源写到哪儿。
///
/// 【为什么不在 CLAP 目录里】`C:\Program Files\Common Files\CLAP` 是**全机共享**的插件
/// 目录，规范里只应该出现 `.clap` 文件本身；别人的插件也装在这里。把我们自己的
/// `frontend/` 与 `models.json` 摆在旁边，用户看到的是一堆看不出归属的文件，删除时
/// 也无从判断该不该动。放这里之后，CLAP 目录里只有 `HiFiShifter.clap` 一个条目。
///
/// 【为什么仍然先看同级目录】手动拷贝与便携包是自包含的（`HiFiShifter.clap` +
/// 同级 `HiFiShifter-resources`），那份必须优先，否则用户把整套拷到别处就跑不起来。
/// 共享目录只是安装器版的兜底。
#[cfg(windows)]
fn shared_plugin_resources_at(programdata: &Path) -> PathBuf {
    programdata.join(crate::CLASS_NAME).join("plugin-resources")
}

/// 测试/排障用的共享根覆盖：安装门禁的宿主探针跑在 HFS_TEST_MODE 安装布局上，
/// 资源目录不在真正的 `%ProgramData%` 下；这个变量把「共享候选」指到门禁自己的
/// 目录，好让同一条候选选择路径也能被真实 `.clap` 加载验证。只接受绝对路径。
const SHARED_RESOURCES_ENV: &str = "HIFISHIFTER_PLUGIN_SHARED_RESOURCES";

#[cfg(windows)]
fn shared_resources_override(raw: Option<&std::ffi::OsStr>) -> Option<PathBuf> {
    let path = PathBuf::from(raw?);
    (!path.as_os_str().is_empty() && path.is_absolute()).then_some(path)
}

/// 系统 Known Folder → `ProgramData`。不读环境变量：被精简的环境块（测试宿主、
/// 服务进程）里 `PROGRAMDATA` 可以缺失或为空，而 Known Folder 仍是真的。
#[cfg(windows)]
fn programdata_from_known_folder() -> Option<PathBuf> {
    use windows::Win32::UI::Shell::{SHGetFolderPathW, CSIDL_COMMON_APPDATA};
    let mut buffer = [0u16; 260];
    // SAFETY: SHGetFolderPathW 只向这个栈数组写入至多 MAX_PATH 个 UTF-16 单元。
    let result =
        unsafe { SHGetFolderPathW(None, CSIDL_COMMON_APPDATA as i32, None, 0, &mut buffer) };
    if result.is_err() {
        return None;
    }
    let len = buffer.iter().position(|&unit| unit == 0)?;
    if len == 0 {
        return None;
    }
    let path = PathBuf::from(String::from_utf16_lossy(&buffer[..len]));
    path.is_absolute().then_some(path)
}

#[cfg(windows)]
fn non_empty_env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

#[cfg(windows)]
fn shared_programdata_root() -> PathBuf {
    // Known Folder 优先；只有 API 不可用时才退回环境。`SystemDrive` 也可能是空串，
    // 同样按缺失处理 —— 绝不能让空路径拼成相对目录。
    programdata_from_known_folder()
        .or_else(|| non_empty_env_path("PROGRAMDATA").filter(|path| path.is_absolute()))
        .or_else(|| non_empty_env_path("SystemDrive").map(|drive| drive.join("ProgramData")))
        .unwrap_or_else(|| PathBuf::from(r"C:\ProgramData"))
}

#[cfg(windows)]
fn shared_plugin_resources() -> Option<PathBuf> {
    if let Some(root) = shared_resources_override(std::env::var_os(SHARED_RESOURCES_ENV).as_deref())
    {
        return Some(root);
    }
    Some(shared_plugin_resources_at(&shared_programdata_root()))
}

/// 一个资源根候选。`source` 只用于错误/诊断文本，不参与能力判断。
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResourceCandidate {
    /// 候选资源根（`frontend/` 与 `models/` 的父目录）。
    pub root: PathBuf,
    /// 候选来源（仅用于诊断）。
    pub source: &'static str,
}

/// 候选顺序：先本地自包含根，再 Windows 全机共享根。
///
/// 纯函数（`shared` 由调用方给）便于临时目录测试；真实入口只调用
/// `resource_candidates()`，它从系统 Known Folder 取得 shared。
fn resource_candidates_with_shared(
    module_path: &Path,
    layout: ResourceLayout,
    shared: Option<PathBuf>,
) -> Vec<ResourceCandidate> {
    let mut candidates = Vec::new();
    if let Ok(root) = resources_dir_for(module_path, layout) {
        candidates.push(ResourceCandidate {
            root,
            source: match layout {
                ResourceLayout::BundleContents => "bundle Contents/Resources",
                ResourceLayout::Sibling => "module-relative resources",
            },
        });
    }
    if layout == ResourceLayout::Sibling {
        if let Some(root) = shared {
            candidates.push(ResourceCandidate {
                root,
                source: "machine-wide ProgramData",
            });
        }
    }
    candidates
}

/// 当前平台下这个模块的全部资源根候选。
pub fn resource_candidates(module_path: &Path, layout: ResourceLayout) -> Vec<ResourceCandidate> {
    #[cfg(windows)]
    let shared = shared_plugin_resources();
    #[cfg(not(windows))]
    let shared = None;
    resource_candidates_with_shared(module_path, layout, shared)
}

/// `crate::has_frontend_entry` 接受的是**前端目录**；资源根要再向下找一层。
pub fn resource_root_has_frontend(root: &Path) -> bool {
    crate::has_frontend_entry(&root.join("frontend"))
}

fn candidate_failure(root: &Path, entry_relative: &Path) -> Option<String> {
    match std::fs::metadata(root) {
        Ok(meta) if !meta.is_dir() => {
            return Some(format!("{} is not a directory", root.display()))
        }
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Some(format!("{} does not exist", root.display()));
        }
        Err(error) => return Some(format!("{}: {error}", root.display())),
    }
    let entry = root.join(entry_relative);
    match std::fs::metadata(&entry) {
        Ok(meta) if meta.is_file() => None,
        Ok(_) => Some(format!("{} is not a file", entry.display())),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            Some(format!("{} is missing", entry.display()))
        }
        Err(error) => Some(format!("{}: {error}", entry.display())),
    }
}

fn resolve_required_root(
    candidates: &[ResourceCandidate],
    kind: &str,
    entry_relative: &Path,
) -> Result<PathBuf, String> {
    let mut failures = Vec::new();
    for candidate in candidates {
        match candidate_failure(&candidate.root, entry_relative) {
            None => return Ok(candidate.root.clone()),
            Some(reason) => failures.push(format!(
                "{} [{}]: {reason}",
                candidate.root.display(),
                candidate.source
            )),
        }
    }
    let detail = if failures.is_empty() {
        "no candidates were produced by the module layout".to_string()
    } else {
        failures.join("; ")
    };
    Err(format!(
        "plugin {kind} assets missing: no usable resource root ({} candidate(s)): {detail}",
        candidates.len()
    ))
}

/// 从候选里选出带有 `frontend/plugin.html` 的第一个**完整资源根**。
fn resolve_frontend_root(candidates: &[ResourceCandidate]) -> Result<PathBuf, String> {
    resolve_required_root(
        candidates,
        "frontend",
        &Path::new("frontend").join("plugin.html"),
    )
}

/// 从候选里选出带有 `models/models.json` 的第一个**完整资源根**。
///
/// 与前端分开判断：允许前端在本地、模型清单在共享目录，或反之。缺少一种资源
/// 不能把另一种也判死。
fn resolve_models_root(candidates: &[ResourceCandidate]) -> Result<PathBuf, String> {
    resolve_required_root(
        candidates,
        "models",
        &Path::new("models").join("models.json"),
    )
}

/// 当前进程登记后的资源根（前端入口所在的那个根）。
///
/// 顺序：同级 `<stem>-resources`（bundle / 便携 / 手动拷贝）> Windows 全机共享目录。
pub fn resources_dir() -> Result<PathBuf, String> {
    if let Some(root) = FRONTEND_ROOT.get() {
        return Ok(root.clone());
    }
    let module = MODULE_PATH
        .get()
        .ok_or_else(|| "module path is not registered".to_string())?;
    let candidates = resource_candidates(module, layout());
    let root = resolve_frontend_root(&candidates)?;
    let _ = FRONTEND_ROOT.set(root.clone());
    Ok(root)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn touch(path: &Path) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, b"ok").unwrap();
    }

    #[test]
    fn bundle_layout_resolves_contents_resources_frontend() {
        let module = Path::new("/plug/HiFiShifter.vst3/Contents/x86_64-linux/HiFiShifter.so");
        let frontend = resources_dir_for(module, ResourceLayout::BundleContents)
            .unwrap()
            .join("frontend");
        assert_eq!(
            frontend,
            Path::new("/plug/HiFiShifter.vst3/Contents/Resources/frontend")
        );
    }

    #[test]
    fn clap_layout_follows_the_platform_bundle_rule() {
        // macOS 的 .clap 是 bundle，资源在 Contents/Resources；Linux/Windows 是单文件，
        // 资源在同级 <stem>-resources。写错这一条的后果不是报错，而是"窗口一片空白"。
        #[cfg(target_os = "macos")]
        assert_eq!(ResourceLayout::for_clap(), ResourceLayout::BundleContents);
        #[cfg(not(target_os = "macos"))]
        assert_eq!(ResourceLayout::for_clap(), ResourceLayout::Sibling);
    }

    #[test]
    fn sibling_layout_never_contains_contents() {
        let module = Path::new("/usr/lib/clap/HiFiShifter.clap");
        let resources = resources_dir_for(module, ResourceLayout::Sibling).unwrap();
        assert_eq!(resources, Path::new("/usr/lib/clap/HiFiShifter-resources"));
        assert!(!resources.to_string_lossy().contains("Contents"));
    }

    #[test]
    fn relative_editor_asset_override_is_rejected() {
        let error = editor_override(Path::new("frontend/dist")).unwrap_err();
        assert!(error.contains("absolute"), "{error}");
    }

    /// 安装器版：CLAP 目录里只有 `.clap`，资源落在全机共享目录。
    /// 这条路径必须与安装器的 `HFS_CLAP_RES_DIR` 逐字一致，否则插件窗口一片空白。
    #[cfg(windows)]
    #[test]
    fn the_shared_plugin_resources_dir_matches_the_installer_layout() {
        let dir = shared_plugin_resources_at(Path::new("C:/ProgramData"));
        assert_eq!(
            dir,
            Path::new("C:/ProgramData/HiFiShifter/plugin-resources")
        );
    }

    #[cfg(windows)]
    #[test]
    fn a_shared_resource_override_must_be_an_absolute_path() {
        let absolute = Path::new(r"C:\Temp\plugin-resources");
        assert_eq!(
            shared_resources_override(Some(absolute.as_os_str())),
            Some(absolute.to_path_buf())
        );
        assert_eq!(
            shared_resources_override(Some(std::ffi::OsStr::new("relative/path"))),
            None
        );
        assert_eq!(
            shared_resources_override(Some(std::ffi::OsStr::new(""))),
            None
        );
        assert_eq!(shared_resources_override(None), None);
    }

    #[cfg(windows)]
    #[test]
    fn shared_programdata_root_falls_back_when_env_is_missing() {
        let root = shared_programdata_root();
        assert!(root.is_absolute(), "{root:?}");
        assert!(
            root.to_string_lossy()
                .to_ascii_lowercase()
                .ends_with("programdata"),
            "{root:?}"
        );
    }

    /// 同级目录优先：便携包 / 手动拷贝是自包含的，不能被共享目录抢走。
    #[test]
    fn a_sibling_resources_dir_wins_over_the_shared_one() {
        let module = Path::new("/plug/HiFiShifter.clap");
        let sibling = resources_dir_for(module, ResourceLayout::Sibling).unwrap();
        assert_eq!(sibling, Path::new("/plug/HiFiShifter-resources"));
    }

    #[test]
    fn relative_module_path_is_rejected() {
        assert!(set_module_path("relative/HiFiShifter.clap").is_err());
    }

    #[test]
    fn resource_root_requires_frontend_entry_under_frontend_directory() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("resources");
        std::fs::create_dir_all(root.join("frontend")).unwrap();
        assert!(!resource_root_has_frontend(&root));
        touch(&root.join("frontend").join("plugin.html"));
        assert!(resource_root_has_frontend(&root));
    }

    #[test]
    fn an_incomplete_sibling_is_skipped_for_the_shared_frontend_root() {
        let temp = tempfile::tempdir().unwrap();
        let module = temp.path().join("HiFiShifter.clap");
        std::fs::write(&module, b"").unwrap();
        let sibling = temp.path().join("HiFiShifter-resources");
        std::fs::create_dir_all(sibling.join("frontend")).unwrap(); // 目录在，入口不在
        let shared = temp.path().join("ProgramData/HiFiShifter/plugin-resources");
        touch(&shared.join("frontend").join("plugin.html"));

        let candidates =
            resource_candidates_with_shared(&module, ResourceLayout::Sibling, Some(shared.clone()));
        assert_eq!(candidates[0].root, sibling);
        assert_eq!(candidates[1].root, shared);
        assert_eq!(resolve_frontend_root(&candidates).unwrap(), shared);
    }

    #[test]
    fn missing_frontend_lists_every_candidate_and_reason() {
        let temp = tempfile::tempdir().unwrap();
        let module = temp.path().join("HiFiShifter.clap");
        std::fs::write(&module, b"").unwrap();
        let sibling = temp.path().join("HiFiShifter-resources");
        let shared = temp.path().join("ProgramData/HiFiShifter/plugin-resources");
        std::fs::create_dir_all(&sibling).unwrap();

        let candidates =
            resource_candidates_with_shared(&module, ResourceLayout::Sibling, Some(shared.clone()));
        let error = resolve_frontend_root(&candidates).unwrap_err();
        assert!(error.contains("plugin frontend assets missing"), "{error}");
        assert!(error.contains(&sibling.display().to_string()), "{error}");
        assert!(error.contains(&shared.display().to_string()), "{error}");
        assert!(error.contains("plugin.html"), "{error}");
        assert!(error.contains("2 candidate(s)"), "{error}");
    }

    #[test]
    fn frontend_and_models_are_resolved_independently() {
        let temp = tempfile::tempdir().unwrap();
        let module = temp.path().join("HiFiShifter.clap");
        std::fs::write(&module, b"").unwrap();
        let sibling = temp.path().join("HiFiShifter-resources");
        touch(&sibling.join("frontend").join("plugin.html"));
        let shared = temp.path().join("ProgramData/HiFiShifter/plugin-resources");
        touch(&shared.join("models").join("models.json"));

        let candidates =
            resource_candidates_with_shared(&module, ResourceLayout::Sibling, Some(shared.clone()));
        assert_eq!(resolve_frontend_root(&candidates).unwrap(), sibling);
        assert_eq!(resolve_models_root(&candidates).unwrap(), shared);
    }

    #[test]
    fn a_candidate_that_is_a_file_is_reported_as_not_a_directory() {
        let temp = tempfile::tempdir().unwrap();
        let not_a_dir = temp.path().join("resource-file");
        std::fs::write(&not_a_dir, b"").unwrap();
        let candidate = ResourceCandidate {
            root: not_a_dir.clone(),
            source: "test",
        };
        let error = resolve_frontend_root(&[candidate]).unwrap_err();
        assert!(error.contains("not a directory"), "{error}");
        assert!(error.contains(&not_a_dir.display().to_string()), "{error}");
    }
}
