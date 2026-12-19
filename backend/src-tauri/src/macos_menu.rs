//! macOS 原生菜单：只保留 App 与最小 Edit 标准角色。
//!
//! 项目完整菜单由窗口内的 React MenuBar 提供；这里不复制任何项目命令。
//! 关闭 Tauri 默认菜单后，Cmd+Q / Hide / About 与文本框复制粘贴仍需要
//! 这些标准角色。
//!
//! 【为什么 App 菜单里有一个「卸载 HiFiShifter...」】这是系统级菜单能放的最小卸载
//! 入口：下载已经被删掉之后，用户仍然找得到 /Applications/Uninstall HiFiShifter.app。
//! 真正删除东西的仍然是那个 app（以及其中的 uninstall.sh），这里只负责把它交给
//! Launch Services。

use tauri::menu::{Menu, MenuBuilder, MenuItem, SubmenuBuilder};
use tauri::{AppHandle, Runtime};

/// 原生菜单允许出现的顶层角色（测试用清单）。
pub(crate) const NATIVE_TOP_LEVEL_ROLES: &[&str] = &["app", "edit"];

/// App 菜单里打开 Uninstall HiFiShifter.app 的项。
pub(crate) const UNINSTALL_MENU_ID: &str = "uninstall";

pub(crate) fn build<R: Runtime>(app: &AppHandle<R>) -> tauri::Result<Menu<R>> {
    let uninstall = MenuItem::with_id(
        app,
        UNINSTALL_MENU_ID,
        "Uninstall HiFiShifter...",
        true,
        None::<&str>,
    )?;
    let app_menu = SubmenuBuilder::new(app, "HiFiShifter")
        .about(None)
        .item(&uninstall)
        .separator()
        .services()
        .separator()
        .hide()
        .hide_others()
        .separator()
        .quit()
        .build()?;
    let edit_menu = SubmenuBuilder::new(app, "Edit")
        .undo()
        .redo()
        .separator()
        .cut()
        .copy()
        .paste()
        .select_all()
        .build()?;
    MenuBuilder::new(app)
        .item(&app_menu)
        .item(&edit_menu)
        .build()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_menu_contains_only_app_and_edit_roles() {
        assert_eq!(NATIVE_TOP_LEVEL_ROLES, &["app", "edit"]);
        for forbidden in ["file", "view", "window", "help", "track", "options"] {
            assert!(!NATIVE_TOP_LEVEL_ROLES.contains(&forbidden));
        }
    }
}
