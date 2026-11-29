// 本文件由 commands.rs 门面按域迁出：命令包装保持逐字不变，
// 具体实现仍在 commands/surface.rs。
/// 当前形态的能力剖面。
///
/// 【为什么是一条命令而不是若干个谓词】前端在**挂载期**就需要它（决定外壳、令牌、
/// 停靠剖面），逐条查询会变成 N 次 IPC，而且必然有人在第 N 次返回之前就读到了
/// "还没有值"。一次给全，前端只需要等一次。
///
/// 【为什么没有 panic 守卫】它只读编译期常量、两张静态表与一次同步的原生查询
/// （安全区内边距），没有可失败的分支，也没有可 panic 的锁 —— 加一层守卫只会掩盖
/// "剖面算不出来"这种不可能事件。
///
/// 【为什么现在需要 `app`】`viewport.insets` 必须来自真实的 `WindowInsets`
/// （见 `platform::native` 的说明）；那是运行期事实，编译期常量给不出来。
#[tauri::command(rename_all = "camelCase")]
pub async fn get_surface_profile(app: tauri::AppHandle) -> crate::platform::SurfaceProfile {
    // 【为什么必须 async + 阻塞池】剖面里的安全区内边距要问原生桥，而
    // `run_mobile_plugin` 会阻塞调用线程、把工作排到主线程 —— 同步命令**就在**
    // 主线程上执行，等于自己等自己。见 `platform::native` 的线程约束。
    tauri::async_runtime::spawn_blocking(move || crate::platform::profile(&app))
        .await
        .unwrap_or_else(|error| {
            log::error!("get_surface_profile join failed: {error}");
            crate::platform::profile_fallback()
        })
}

/// 当前窗口的安全区内边距（CSS px）。
///
/// 【为什么与 `get_surface_profile` 分开】剖面在启动期取一次就定型（形态不会变），
/// 而内边距会随**旋转 / 分屏 / 折叠屏展开**改变。让前端在 `resize` 时只重取这四
/// 个数，比重新取一整份剖面便宜得多，也不会让"形态"这种本应稳定的东西跟着抖动。
#[tauri::command(rename_all = "camelCase")]
pub async fn get_surface_insets(app: tauri::AppHandle) -> crate::platform::native::Insets {
    tauri::async_runtime::spawn_blocking(move || crate::platform::native::insets(&app))
        .await
        .unwrap_or_default()
}

/// 按应用主题切换状态栏/导航栏图标的明暗。
///
/// 【为什么由前端驱动】"现在是深色还是浅色"是应用自己的主题（用户可在设置里选），
/// 与系统夜间模式无关；原生侧无从得知，只有渲染主题的 WebView 知道。
#[tauri::command(rename_all = "camelCase")]
pub async fn set_system_bars(app: tauri::AppHandle, dark: bool) {
    // 同 `get_surface_profile`：原生桥不能在主线程上调用。
    let _ = tauri::async_runtime::spawn_blocking(move || {
        crate::platform::native::set_system_bars(&app, dark);
    })
    .await;
}
