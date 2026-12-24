#[path = "../build-support/product_version.rs"]
mod product_version;

// 【构建脚本的输出约定】`cargo:warning=` 只留给「确实出了问题、需要人看见」的降级
// 路径；正常进度用普通 `println!`（cargo 默认不展示，`cargo build -vv` 时才出现）。
// 见 hifishifter-kernel/build.rs 的同一段说明。

/// **目标**操作系统的编译期事实。
///
/// 【为什么不能写 `cfg!(target_os = ...)`】build script 是给**宿主**编译的，所以
/// 脚本里的 `cfg!(target_os)` 回答的是"我在哪台机器上构建"，不是"我在为谁构建"。
/// 交叉编译时这两者不同：在 Windows 上构建 Android 包时 `cfg!(target_os="windows")`
/// 为真，于是 `stage_ort_linux_so` 会跳过、`copy_directml_dll` 会执行、MSVC 的
/// `/DELAYLOAD` 会被塞进 Android 的链接行 —— 每一条都以"与本项目无关的链接错误"
/// 的形式暴露出来。唯一正确的来源是 cargo 注入的 `CARGO_CFG_TARGET_OS`。
fn target_os() -> String {
    std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default()
}

/// **目标**环境的编译期事实（`msvc` / `gnu` / `musl` / 空）。
fn target_env() -> String {
    std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default()
}

/// 让可执行文件在运行时能找到随包分发的共享库。
///
/// 【为什么必须写在这里】`hifishifter-kernel` 的 build script 确实打印了
/// `-Wl,-rpath,$ORIGIN`，但 kernel 只是 rlib：cargo 对非 cdylib/bin 目标的
/// `cargo:rustc-link-arg` 是**丢弃**的（`hifishifter-plugin/build.rs` 里对同一
/// 现象的注释写得更细）。真正产出 `HiFiShifter` 二进制的是本 crate，所以只能写在
/// 这里。缺了这一段，`readelf -d` 里一个 RPATH 都没有，`ldd` 报
/// `libSoundTouchDLL.so`、`libwebgpu_dawn.so` "not found"，linuxdeploy 也会在
/// 「Deploying dependencies for existing files」那一步失败。
///
/// 两条路径对应两种布局：
///   * 开发态 `target/release/` —— 二进制与两个 `.so` 同级，`$ORIGIN` 即可；
///   * AppImage —— 二进制在 `usr/bin/`，Tauri 把资源放在 `usr/lib/HiFiShifter/`。
///
/// macOS 同理：`build_soundtouch()` 搬进内核时，它携带的那段 apple rpath 只剩
/// 内核自己的测试二进制能收到（同上，link-arg 不跨 crate 传播）。app 于是只剩
/// tauri bundler 补的 `../Frameworks` 一条，dyld 找不到 `Resources/macos` 下的
/// ORT dylib（`libwebgpu_dawn.dylib`），打包自检因此抓住。需要四条路径：
///   * `../Frameworks` —— SoundTouch（bundle.macOS.frameworks；tauri-build 已自动加，勿重复）；
///   * `../Resources` —— SoundTouch 回退（bundle.macOS.files）；
///   * `../Resources/macos` —— ORT dylib（stage_ort_macos_dylibs 的暂存区）；
///   * `@executable_path` —— 纯 cargo 运行（target/<triple>/release）。
fn link_runtime_search_paths() {
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "android" {
        /*
         * 16 KB 页对齐。
         *
         * 【为什么必须有】Android 15 起，设备可以配置成 16 KB 页大小；Play 对
         * targetSdk >= 35 的应用**要求**原生库支持 16 KB 页（2025-11 起硬性）。
         * NDK r27 的 aarch64 链接器默认仍是 4 KB（`llvm-readelf -l` 里 LOAD 段
         * `Align 0x1000`），于是库在 16 KB 页的设备上根本加载不起来
         * （`dlopen failed`），而构建期毫无提示。NDK r28 才把默认值改成 16 KB。
         *
         * 【为什么写在这里而不是 .cargo/config.toml 的 rustflags】本仓的
         * `.cargo/config.toml` 已经记过这条教训：per-target rustflags 会被烤进
         * **每一个依赖 crate** 的指纹，改一次就全量重编。`cargo:rustc-link-arg`
         * 只作用于本 crate 自己产出的目标（`libbackend_lib.so` 正是它），
         * 且只在 android 目标上打印 —— 桌面链接行一个字节都不变。
         */
        println!("cargo:rustc-link-arg=-Wl,-z,max-page-size=16384");
    }
    if matches!(target_os.as_str(), "linux" | "freebsd" | "android") {
        println!("cargo:rustc-link-arg=-Wl,--enable-new-dtags");
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/../lib/HiFiShifter");
    } else if target_os == "macos" {
        // @executable_path/../Frameworks is emitted by tauri-build (bundle.macOS.frameworks).
        println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path/../Resources");
        println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path/../Resources/macos");
        println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path");
    }
}

/// 把 ONNX Runtime 的 `.so` 暂存到 `resources/linux/`，由 `tauri.linux.conf.json`
/// 打进 AppImage 的 `usr/lib/HiFiShifter/`。
///
/// ort-sys（`copy-dylibs`）把下载包里的 `.so` 以符号链接放到 `target/<profile>/`。
/// 可执行文件把它当作 `DT_NEEDED`（Linux 的 GPU 走 WebGPU/Dawn），而 AppImage 的
/// `usr/bin/` 里没有它，linuxdeploy 于是报
/// `Could not find dependency: libwebgpu_dawn.so`。macOS 的
/// `stage_ort_macos_dylibs()` 解决的是同一个问题，这里是对应的 Linux 版本。
fn stage_ort_linux_so() {
    use std::path::Path;

    if target_os() != "linux" {
        return;
    }

    let out_dir = std::env::var("OUT_DIR").unwrap_or_default();
    if out_dir.is_empty() {
        return;
    }

    // OUT_DIR = .../target/<triple>/<profile>/build/<pkg>-<hash>/out
    // 4 levels up = target/<triple>/<profile>/ (same dir ort-sys copies into).
    let target_dir = Path::new(&out_dir)
        .ancestors()
        .nth(3)
        .expect("[ort] unexpected OUT_DIR depth");
    let staging_dir = Path::new("resources/linux");
    // This directory is a build output. Without an explicit rerun guard, Cargo's
    // default filesystem tracking sees newly staged .so files as inputs and
    // starts another build, creating a watch loop in `cargo tauri dev`.
    println!("cargo:rerun-if-changed=build.rs");

    if let Err(e) = std::fs::create_dir_all(staging_dir) {
        println!(
            "cargo:warning=[ort] could not create {}: {}",
            staging_dir.display(),
            e
        );
        return;
    }

    let entries = match std::fs::read_dir(target_dir) {
        Ok(entries) => entries,
        Err(e) => {
            println!(
                "cargo:warning=[ort] could not read {}: {}",
                target_dir.display(),
                e
            );
            return;
        }
    };

    let mut staged = 0usize;
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let name = match path.file_name().and_then(|n| n.to_str()) {
            Some(name) => name.to_string(),
            None => continue,
        };
        // SoundTouch 与插件 cdylib 各有自己的打包路径，不能混进来。
        if !name.ends_with(".so")
            || name.starts_with("libSoundTouchDLL")
            || name.starts_with("libhifishifter")
        {
            continue;
        }

        // ort-sys 放的是符号链接，`read` 会跟进去，正好拿到真实内容。
        let src_bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(e) => {
                println!(
                    "cargo:warning=[ort] could not read {}: {}",
                    path.display(),
                    e
                );
                continue;
            }
        };
        let dst = staging_dir.join(&name);
        if std::fs::read(&dst).ok().as_deref() == Some(src_bytes.as_slice()) {
            println!(
                "[ort] {} unchanged, skipping write",
                dst.display()
            );
            continue;
        }

        let temp_dst = staging_dir.join(format!("{}.tmp", name));
        if let Err(e) = std::fs::write(&temp_dst, &src_bytes) {
            println!(
                "cargo:warning=[ort] could not stage {} to {}: {}",
                path.display(),
                temp_dst.display(),
                e
            );
            continue;
        }
        if let Err(e) = std::fs::rename(&temp_dst, &dst) {
            println!(
                "cargo:warning=[ort] could not replace {} with {}: {}",
                temp_dst.display(),
                dst.display(),
                e
            );
            let _ = std::fs::remove_file(&temp_dst);
            continue;
        }
        println!(
            "[ort] staged {} to {}",
            path.display(),
            dst.display()
        );
        staged += 1;
    }

    if staged == 0 {
        println!(
            "[ort] no ORT shared libraries staged from {} (expected on Linux)",
            target_dir.display()
        );
    }
}

fn main() {
    // 产品版本的单一来源（`src-tauri/tauri.conf.json`）注入为 `HFS_PRODUCT_VERSION`，
    // 供 `build_info::version()` 与插件的「关于」对话框共用同一个值。
    product_version::emit(
        &std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")),
        env!("CARGO_PKG_VERSION"),
    );
    build_frontend();
    link_runtime_search_paths();
    stage_ort_linux_so();

    // Allow skipping expensive native builds in CI checks via env var
    // Set HIFISHIFTER_SKIP_NATIVE_BUILD=1 to skip WORLD/Signalsmith/VSLIB builds
    //
    // 【为什么必须有 rerun-if-env-changed】cargo 默认只在源码变化时重跑 build script。
    // 少了这一行，"先在 `HIFISHIFTER_SKIP_NATIVE_BUILD=1` 下跑过一次类型检查、再正常
    // 构建"这条最常见的本地流程会复用那份只写了空占位文件的产物，随后在资源校验
    // 或运行期才发现 DLL 是 0 字节 —— 而根因只是 build script 没重跑。
    println!("cargo:rerun-if-env-changed=HIFISHIFTER_SKIP_NATIVE_BUILD");
    println!("cargo:rerun-if-env-changed=HIFISHIFTER_SKIP_FRONTEND_BUILD");
    let skip_native = std::env::var("HIFISHIFTER_SKIP_NATIVE_BUILD").unwrap_or_default();
    if skip_native != "1" {
        // `build_world_static()` 已搬到 `backend/hifishifter-kernel/build.rs`：
        // WORLD 的 Rust 封装在内核里，它需要那些 C++ 符号。留在 app 的 build.rs 里，
        // 内核的测试二进制与插件都会报 LNK2019。
        // `build_vslib()` 已搬到 `backend/hifishifter-kernel/build.rs`：
        // `vslib.rs` 现在在内核里，`#[link(name = "vslib_x64")]` 是链接期依赖，
        // 留在 app 的 build.rs 里会让插件单独链接内核时报 LNK1181。
        // `build_signalsmith_stretch()` 与 `build_soundtouch()` 已搬到
        // `backend/hifishifter-kernel/build.rs`：它们产出的原生库是**内核**的依赖
        // （`sstretch` / `soundtouch` 两个模块），而插件是另一个构建目标 ——
        // 留在这里会让插件单独链接内核时报链接错误。
        // 内核是 app 的依赖，所以 app 的最终链接仍会带上这些库。
    } else {
        println!("[build.rs] Skipping native library builds (HIFISHIFTER_SKIP_NATIVE_BUILD=1)");
        // Create placeholder files so tauri_build resource validation passes
        for placeholder in &[
            "third_party/soundtouch-static/soundtouch/SoundTouchDLL.dll",
            "third_party/soundtouch-static/soundtouch/libSoundTouchDLL.so",
            "third_party/soundtouch-static/soundtouch/libSoundTouchDLL.dylib",
        ] {
            let p = std::path::Path::new(placeholder);
            if let Some(parent) = p.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let _ = std::fs::write(p, b"");
        }
    }

    // Create placeholder for vslib_x64.dll on non-x86_64 Windows targets
    // so tauri_build resource validation passes.
    create_vslib_placeholder();

    // Copy DirectML.dll from the ORT build output to the resources directory
    // so Tauri can bundle it into the NSIS installer. DirectML.dll is loaded
    // dynamically by ONNX Runtime (not linked at compile time), so Tauri's
    // dependency scanner does not detect it. Explicit resource listing in
    // tauri.windows.conf.json handles the bundling.
    copy_directml_dll();

    // Stage the ONNX Runtime dylibs (WebGPU/Dawn, CoreML providers, ...) into
    // resources/macos so tauri.macos.conf.json can bundle them into
    // Contents/Resources/macos. Without this, the app links
    // @rpath/libwebgpu_dawn.dylib but the .app does not contain it, and dyld
    // fails at launch.
    stage_ort_macos_dylibs();

    // Generate a CoreML-compatible NSF-HiFiGAN model variant (macOS ARM64
    // only): the stock model derives Pad pads at runtime, which the CoreML EP
    // cannot compile.  The generated file is gitignored and produced on
    // demand during the build.
    generate_coreml_model_variant();

    // Bake git build info (commit / dirty flag / GitHub repo URL) into the
    // binary for the About dialog, log banners and diagnostics export.
    emit_git_info();

    // Clean git checkouts and parallel subagent worktrees only track
    // `resources/models/models.json` (~200 MB weights are fetched on demand via
    // `scripts/setup/fetch-models.py`). In debug/test builds (never release or
    // dist packaging!), override `bundle.resources` to an empty list via
    // `TAURI_CONFIG` when model files are absent so `cargo check` / `cargo test`
    // can run without writing fake 0-byte model files onto disk.
    allow_missing_models_in_dev_build();

    // tauri_build validates resources listed in tauri.conf.json and its
    // platform-specific merges (tauri.windows.conf.json, tauri.linux.conf.json),
    // and copies bundle.macOS.frameworks for darwin targets. All referenced
    // files must exist before this call.
    //
    // [Why the env var is consumed here] tauri-cli sets the deprecated
    // STATIC_VCRUNTIME=true on every `tauri build` (it is absent for a bare
    // `cargo build`). tauri-build still honours it but prints a deprecation warning
    // on every build; the supported replacement is WindowsAttributes::static_vc_runtime.
    // Take the value over and pass it explicitly: behaviour is unchanged (static CRT),
    // the build log is clean, and without the variable nothing changes — the config
    // field build.windows.staticVCRuntime stays authoritative.
    let mut tauri_attributes = tauri_build::Attributes::new();
    if let Some(static_vc_runtime) = std::env::var_os("STATIC_VCRUNTIME") {
        std::env::remove_var("STATIC_VCRUNTIME");
        tauri_attributes = tauri_attributes.windows_attributes(
            tauri_build::WindowsAttributes::new().static_vc_runtime(static_vc_runtime != "false"),
        );
    }
    if let Err(error) = tauri_build::try_build(tauri_attributes) {
        panic!("tauri-build failed: {error:#}");
    }

    // ── Windows: comctl32!TaskDialogIndirect v6 manifest vs. delay-load ─────
    // The dependency tree (winit/tauri dialog) statically imports
    // comctl32.dll!TaskDialogIndirect, which exists only in the v6
    // side-by-side assembly. Without a v6 manifest the loader binds to the
    // v5 copy in System32 and process init fails immediately with
    // STATUS_ENTRYPOINT_NOT_FOUND (0xC0000139).
    //
    // The main binary gets a Common-Controls v6 manifest from tauri_build
    // (resource.lib); cargo has no link-arg channel for the lib unit-test
    // harness, so the harness cannot embed a manifest.
    //
    // Root fix: delay-load comctl32 wholesale (/DELAYLOAD) for every target
    // of this crate via `cargo:rustc-link-arg` (build-script link args only
    // apply to this package's own targets and do not touch the ~400
    // dependency crates — unlike `[target.*] rustflags`, which rewrites
    // every crate's fingerprint and forces a full rebuild). The harness
    // never binds comctl32 at startup and unit tests never open dialogs (so
    // the load never triggers); the main binary keeps its v6 manifest and
    // binds v6 on first real dialog use. `cargo test` and `cargo build`
    // work directly on Windows with no manifest injection of any kind.
    // 【为什么是运行期判断而不是 `#[cfg]`】`/DELAYLOAD` 是**链接参数**，作用于目标
    // 平台。在 Windows 上交叉编译 Android 时，`cfg!(target_os = "windows")`（宿主）
    // 为真，这串 MSVC 旗标就会被塞进 Android 的链接行 —— 表现为一串与 comctl32
    // 毫无关系的链接错误。目标平台必须读 `CARGO_CFG_TARGET_OS`。
    if target_os() == "windows" && target_env() == "msvc" {
        // Delay-load comctl32 for all targets of this package (bin, lib
        // unit-test harness, integration tests). Static TaskDialogIndirect
        // imports are only resolvable against the v6 assembly; delaying the
        // whole module keeps harness executables loadable without a
        // manifest. delayimp.lib provides the __delayLoadHelper2 stub.
        println!("cargo:rustc-link-arg=/DELAYLOAD:comctl32.dll");
        println!("cargo:rustc-link-arg=/DEFAULTLIB:delayimp.lib");
        // Targets without a comctl32 import report LNK4199 "ignored"; silence it.
        println!("cargo:rustc-link-arg=/IGNORE:4199");
        // The manifest below is still embedded for integration tests
        // (tests/): kept defensively, so any future integration test that
        // really opens a system dialog binds the v6 assembly.
        let manifest_out = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap_or_default())
            .join("hifishifter_tests.manifest");
        let manifest_xml = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">
  <dependency>
    <dependentAssembly>
      <assemblyIdentity
        type="win32"
        name="Microsoft.Windows.Common-Controls"
        version="6.0.0.0"
        processorArchitecture="*"
        publicKeyToken="6595b64144ccf1df"
        language="*"
      />
    </dependentAssembly>
  </dependency>
</assembly>
"#;
        let _ = std::fs::write(&manifest_out, manifest_xml);
        // Only `-tests` may be used here (integration test targets only).
        // A generic `rustc-link-arg` would also reach the main binary — it
        // already embeds a manifest from tauri_build's resource.lib and a
        // second /MANIFEST:EMBED would hit CVT1100 duplicate resource.
        println!("cargo:rustc-link-arg-tests=/MANIFEST:EMBED");
        println!(
            "cargo:rustc-link-arg-tests=/MANIFESTINPUT:{}",
            manifest_out.display()
        );
        println!("cargo:rustc-link-arg-tests=/MANIFESTUAC:NO");
    }
}

/// 在编译时自动构建前端静态资源。
///
/// 当 `frontend/dist` 目录不存在时，自动执行 `npm run build` 生成前端产物，
/// 确保 Tauri 能找到 `frontendDist`。
/// 若 dist 已存在则跳过（开发者可手动删除 dist 目录强制重建）。
fn build_frontend() {
    use std::path::Path;
    use std::process::Command;

    // build.rs 的工作目录是 src-tauri/，前端目录在上两级
    let frontend_dir = Path::new("../../frontend");
    let dist_dir = frontend_dir.join("dist");

    if !frontend_dir.exists() {
        println!("[Frontend] frontend 目录不存在，跳过前端构建");
        return;
    }

    // NOTE: deliberately NO cargo:rerun-if-changed for frontend paths.
    // The frontend is only (re)built when `dist` is missing (see below), so
    // declaring e.g. ../../frontend/src would only re-run this build script —
    // and with it the whole WORLD/Signalsmith/SoundTouch native rebuilds —
    // on every frontend edit without ever rebuilding the frontend. That is
    // pure build-time tax; keep the script out of the frontend watch set.

    // Allow CI to skip frontend build if artifact is provided.
    // Set HIFISHIFTER_SKIP_FRONTEND_BUILD=1 to skip building frontend here.
    let skip_frontend = std::env::var("HIFISHIFTER_SKIP_FRONTEND_BUILD").unwrap_or_default();
    if skip_frontend == "1" {
        println!(
            "[Frontend] HIFISHIFTER_SKIP_FRONTEND_BUILD=1 -> skipping frontend build"
        );
        return;
    }

    // dist 已存在则跳过，避免每次编译都重新构建前端
    if dist_dir.exists() {
        println!("[Frontend] dist 已存在，跳过构建（删除 frontend/dist 可强制重建）");
        return;
    }

    println!("[Frontend] 正在构建前端，请稍候...");

    // 【这一处刻意用宿主判据】npm 是**在构建机上跑**的，与目标平台无关：
    // 在 Windows 上交叉编译 Android 包，仍然要调用 Windows 的 `npm.cmd`。
    // 与上面几个函数（问目标）方向相反，不要"统一"掉。
    let npm_cmd = if cfg!(target_os = "windows") {
        "npm.cmd"
    } else {
        "npm"
    };

    let status = Command::new(npm_cmd)
        .arg("run")
        .arg("build")
        .current_dir(frontend_dir)
        .status();

    match status {
        Ok(s) if s.success() => {
            println!("[Frontend] 前端构建成功");
        }
        Ok(s) => {
            panic!("[Frontend] 前端构建失败，退出码: {:?}", s.code());
        }
        Err(e) => {
            panic!(
                "[Frontend] 无法执行 npm run build: {}。请确保已安装 Node.js 和 npm。",
                e
            );
        }
    }
}

/// Create a placeholder for vslib_x64.dll on non-x86_64 Windows targets
/// so tauri_build resource validation passes.  On x86_64 with the vslib
/// feature active, the real DLL is linked by build_vslib().
fn create_vslib_placeholder() {
    if target_os() != "windows" {
        return;
    }
    let target = std::env::var("TARGET").unwrap_or_default();
    // Only needed when vslib is not available (ARM64 or vslib feature disabled).
    if target.contains("x86_64") && cfg!(feature = "vslib") {
        return;
    }
    let p = std::path::Path::new("third_party/vslib/vslib_x64.dll");
    if !p.exists() {
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::write(p, b"");
    }
}

/// Copy DirectML.dll from the ORT build output (placed by ort-sys copy-dylibs)
/// to the resources directory so Tauri can validate and bundle it into the
/// NSIS installer. DirectML.dll is loaded dynamically by ONNX Runtime, so
/// Tauri's dependency scanner does not detect it; explicit resource listing
/// in tauri.windows.conf.json compensates for this.
///
/// Only runs on Windows x86_64 (DirectML is Windows-only, and aarch64 uses
/// a different build path).
fn copy_directml_dll() {
    use std::path::Path;

    if target_os() != "windows" {
        return;
    }

    let out_dir = std::env::var("OUT_DIR").unwrap();
    // OUT_DIR = .../target/<triple>/<profile>/build/<crate>-<hash>/out
    // DLL is at   .../target/<triple>/<profile>/DirectML.dll
    let target_dir = Path::new(&out_dir).ancestors().nth(3).unwrap();
    let dll_src = target_dir.join("DirectML.dll");

    if !dll_src.exists() {
        println!(
            "cargo:warning=[ort] DirectML.dll not found at {}",
            dll_src.display()
        );
        return;
    }

    let resource_dir = Path::new("resources");
    let _ = std::fs::create_dir_all(resource_dir);
    let dll_dst = resource_dir.join("DirectML.dll");

    // Only write if bytes differ to avoid infinite dev rebuild loops.
    let src_bytes = std::fs::read(&dll_src).unwrap_or_default();
    let dst_bytes = std::fs::read(&dll_dst).unwrap_or_default();
    if src_bytes != dst_bytes {
        if let Err(e) = std::fs::write(&dll_dst, &src_bytes) {
            println!(
                "cargo:warning=[ort] could not copy DirectML.dll to {}: {}",
                dll_dst.display(),
                e
            );
        } else {
            println!(
                "[ort] copied DirectML.dll ({} bytes) to {}",
                src_bytes.len(),
                dll_dst.display()
            );
        }
    } else {
        println!("[ort] DirectML.dll resource unchanged, skipping write");
    }
}

/// Stage the ONNX Runtime shared libraries into `resources/macos/` so Tauri
/// can bundle them into `Contents/Resources/macos`.
///
/// ort-sys (`copy-dylibs` feature) places every `.dylib` from the downloaded
/// ORT package next to the final binary (target/<triple>/release). The app
/// links against some of them (e.g. `libwebgpu_dawn.dylib` for the WebGPU
/// execution provider) with the install name `@rpath/<name>`, so they must be
/// present inside the .app or dyld fails before main() runs.
fn stage_ort_macos_dylibs() {
    use std::path::Path;

    if target_os() != "macos" {
        return;
    }

    let out_dir = std::env::var("OUT_DIR").unwrap_or_default();
    if out_dir.is_empty() {
        return;
    }

    // OUT_DIR = .../target/<triple>/<profile>/build/<pkg>-<hash>/out
    // 4 levels up = target/<triple>/<profile>/ (same dir ort-sys copies into).
    let target_dir = Path::new(&out_dir)
        .ancestors()
        .nth(3)
        .expect("[ort] unexpected OUT_DIR depth");
    let staging_dir = Path::new("resources/macos");
    // This directory is a build output. Without an explicit rerun guard, Cargo's
    // default filesystem tracking sees newly staged dylibs as inputs and starts
    // another build, creating a watch loop in `cargo tauri dev`.
    println!("cargo:rerun-if-changed=build.rs");

    if let Err(e) = std::fs::create_dir_all(staging_dir) {
        println!(
            "cargo:warning=[ort] could not create {}: {}",
            staging_dir.display(),
            e
        );
        return;
    }

    let mut staged = 0usize;
    let entries = match std::fs::read_dir(target_dir) {
        Ok(entries) => entries,
        Err(e) => {
            println!(
                "cargo:warning=[ort] could not read {}: {}",
                target_dir.display(),
                e
            );
            return;
        }
    };

    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let name = match path.file_name().and_then(|n| n.to_str()) {
            Some(name) => name.to_string(),
            None => continue,
        };
        // SoundTouch is staged and bundled separately.
        if !name.ends_with(".dylib") || name == "libSoundTouchDLL.dylib" {
            continue;
        }

        let dst = staging_dir.join(&name);
        let src_bytes = std::fs::read(&path).unwrap_or_default();
        let dst_bytes = std::fs::read(&dst).unwrap_or_default();
        if src_bytes == dst_bytes {
            println!(
                "[ort] {} unchanged, skipping write",
                dst.display()
            );
            continue;
        }

        let temp_dst = staging_dir.join(format!("{}.tmp", name));
        if let Err(e) = std::fs::write(&temp_dst, &src_bytes) {
            println!(
                "cargo:warning=[ort] could not stage {} to {}: {}",
                path.display(),
                temp_dst.display(),
                e
            );
            continue;
        }
        if let Err(e) = std::fs::rename(&temp_dst, &dst) {
            println!(
                "cargo:warning=[ort] could not replace {} with {}: {}",
                temp_dst.display(),
                dst.display(),
                e
            );
            let _ = std::fs::remove_file(&temp_dst);
            continue;
        }
        println!(
            "[ort] staged {} to {}",
            path.display(),
            dst.display()
        );

        // Make the staged dylib relocatable: set @rpath/<name> as its install
        // name and rewrite absolute dependency paths to @rpath/<basename>.
        normalize_macos_dylib(&dst, staging_dir);
        staged += 1;
    }

    if staged == 0 {
        println!(
            "[ort] no ORT dylibs found in {} (expected on macOS ARM64)",
            target_dir.display()
        );
    } else {
        println!(
            "[ort] staged {} ORT dylib(s) into {}",
            staged,
            staging_dir.display()
        );
    }
}

/// Make a dylib relocatable inside the app bundle: force its install name to
/// `@rpath/<name>` and rewrite absolute LC_LOAD_DYLIB entries to
/// `@rpath/<basename>` — but only for dependencies that are bundled next to it
/// (system libraries under /usr/lib and /System/Library are left untouched).
/// Failures are warnings only; the prebuilt ORT dylibs are unsigned so
/// install_name_tool can always modify them.
fn normalize_macos_dylib(path: &std::path::Path, staging_dir: &std::path::Path) {
    use std::process::Command;

    let name = match path.file_name().and_then(|n| n.to_str()) {
        Some(name) => name,
        None => return,
    };

    let install_name = format!("@rpath/{}", name);
    let id_status = Command::new("install_name_tool")
        .arg("-id")
        .arg(&install_name)
        .arg(path)
        .status();
    if let Ok(status) = id_status {
        if status.success() {
            println!(
                "[ort] set install name {} on {}",
                install_name,
                path.display()
            );
        }
    }

    let output = match Command::new("otool").arg("-L").arg(path).output() {
        Ok(output) => output,
        Err(e) => {
            println!(
                "cargo:warning=[ort] otool failed for {}: {}",
                path.display(),
                e
            );
            return;
        }
    };

    let text = String::from_utf8_lossy(&output.stdout);
    for line in text.lines() {
        let line = line.trim();
        // Only rewrite absolute dependency paths.
        let Some(rest) = line.strip_prefix('/') else {
            continue;
        };
        let dep_path = rest.split_whitespace().next().unwrap_or_default();
        if dep_path.is_empty() {
            continue;
        }
        let dep_name = match std::path::Path::new(dep_path)
            .file_name()
            .and_then(|n| n.to_str())
        {
            Some(dep_name) if dep_name.ends_with(".dylib") => dep_name.to_string(),
            _ => continue,
        };
        // Only rewrite ORT-internal dependencies that we bundle; never touch
        // system libraries.
        if !staging_dir.join(&dep_name).exists() {
            continue;
        }
        let old = format!("/{}", dep_path);
        let new = format!("@rpath/{}", dep_name);
        let change_status = Command::new("install_name_tool")
            .arg("-change")
            .arg(&old)
            .arg(&new)
            .arg(path)
            .status();
        if let Ok(status) = change_status {
            if status.success() {
                println!(
                    "[ort] rewrote dependency {} -> {} in {}",
                    old,
                    new,
                    path.display()
                );
            }
        }
    }
}

/// Minimal protobuf reader/writer (no external crates) used to rewrite the
/// NSF-HiFiGAN ONNX model so the Pad node's runtime-derived `pads` become a
/// constant initializer.  CoreML EP cannot compile the stock model's dynamic
/// pads ("output_features has no value for 'Sub_output_0'").
#[cfg(target_os = "macos")]
mod coreml_pb {
    pub fn write_varint(buf: &mut Vec<u8>, mut v: u64) {
        while v >= 0x80 {
            buf.push((v as u8) | 0x80);
            v >>= 7;
        }
        buf.push(v as u8);
    }
    pub fn write_tag(buf: &mut Vec<u8>, num: u32, wire: u8) {
        write_varint(buf, ((num as u64) << 3) | wire as u64);
    }
    pub fn write_bytes_field(buf: &mut Vec<u8>, num: u32, payload: &[u8]) {
        write_tag(buf, num, 2);
        write_varint(buf, payload.len() as u64);
        buf.extend_from_slice(payload);
    }
    pub fn write_varint_field(buf: &mut Vec<u8>, num: u32, v: u64) {
        write_tag(buf, num, 0);
        write_varint(buf, v);
    }

    pub struct Field {
        pub num: u32,
        pub wire: u8,
        pub payload: Vec<u8>,
    }

    pub fn parse(data: &[u8]) -> Result<Vec<Field>, String> {
        let mut fields = Vec::new();
        let mut pos = 0usize;
        while pos < data.len() {
            let tag = read_varint(data, &mut pos)?;
            let num = (tag >> 3) as u32;
            let wire = (tag & 7) as u8;
            match wire {
                0 => {
                    let start = pos;
                    read_varint(data, &mut pos)?;
                    fields.push(Field {
                        num,
                        wire,
                        payload: data[start..pos].to_vec(),
                    });
                }
                2 => {
                    let len = read_varint(data, &mut pos)? as usize;
                    if pos + len > data.len() {
                        return Err("protobuf length overflow".to_string());
                    }
                    fields.push(Field {
                        num,
                        wire,
                        payload: data[pos..pos + len].to_vec(),
                    });
                    pos += len;
                }
                5 => {
                    if pos + 4 > data.len() {
                        return Err("protobuf fixed32 overflow".to_string());
                    }
                    fields.push(Field {
                        num,
                        wire,
                        payload: data[pos..pos + 4].to_vec(),
                    });
                    pos += 4;
                }
                1 => {
                    if pos + 8 > data.len() {
                        return Err("protobuf fixed64 overflow".to_string());
                    }
                    fields.push(Field {
                        num,
                        wire,
                        payload: data[pos..pos + 8].to_vec(),
                    });
                    pos += 8;
                }
                w => return Err(format!("unsupported protobuf wire type {w}")),
            }
        }
        Ok(fields)
    }

    pub fn encode(fields: &[Field]) -> Vec<u8> {
        let mut buf = Vec::new();
        for f in fields {
            write_tag(&mut buf, f.num, f.wire);
            match f.wire {
                0 => buf.extend_from_slice(&f.payload),
                2 => {
                    write_varint(&mut buf, f.payload.len() as u64);
                    buf.extend_from_slice(&f.payload);
                }
                5 | 1 => buf.extend_from_slice(&f.payload),
                _ => {}
            }
        }
        buf
    }

    fn read_varint(data: &[u8], pos: &mut usize) -> Result<u64, String> {
        let mut shift = 0;
        let mut val = 0u64;
        while *pos < data.len() && shift < 64 {
            let b = data[*pos];
            *pos += 1;
            val |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(val);
            }
            shift += 7;
        }
        Err("truncated protobuf varint".to_string())
    }
}

/// Rewrite CoreML-incompatible parts of the stock model:
/// - Pad: dynamic `pads` inputs become constant initializers.
/// - ConvTranspose: explicit `kernel_shape` attributes are removed so CoreML EP
///   accepts the upsampling layers.
/// Only the node/initializer protobuf fields are touched; all other bytes
/// (including the weight raw_data) are preserved verbatim.
#[cfg(target_os = "macos")]
fn rewrite_coreml_model(src: &std::path::Path, dst: &std::path::Path) -> Result<(), String> {
    use coreml_pb::{encode, parse, Field};

    let patch = load_pads_patch()?;
    let data = std::fs::read(src).map_err(|e| e.to_string())?;
    let model_fields = parse(&data)?;

    let mut out_model: Vec<Field> = Vec::new();
    let mut changed = false;
    for f in &model_fields {
        if f.num == 7 && f.wire == 2 {
            out_model.push(Field {
                num: 7,
                wire: 2,
                payload: rewrite_graph(&f.payload, &patch)?,
            });
            changed = true;
        } else {
            out_model.push(Field {
                num: f.num,
                wire: f.wire,
                payload: f.payload.clone(),
            });
        }
    }
    if !changed {
        return Err("ONNX graph field not found".to_string());
    }
    std::fs::write(dst, encode(&out_model)).map_err(|e| e.to_string())?;
    Ok(())
}

/// Load the Pad-pads patch (name -> constant int64 values).  The stock
/// model derives Pad pads at runtime; CoreML EP cannot compile dynamic pads,
/// so this patch records the (constant) values and build.rs rewrites every
/// affected Pad node to use a constant initializer.
#[cfg(target_os = "macos")]
fn load_pads_patch() -> Result<std::collections::HashMap<String, Vec<i64>>, String> {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let path = manifest.join("resources/models/nsf_hifigan/coreml_pads_patch.txt");
    let text =
        std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut map = std::collections::HashMap::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (name, vals) = line
            .split_once('=')
            .ok_or_else(|| format!("bad pads patch line: {line}"))?;
        let vals = vals
            .split(',')
            .map(|v| {
                v.trim()
                    .parse::<i64>()
                    .map_err(|e| format!("bad pads patch value '{v}': {e}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        map.insert(name.trim().to_string(), vals);
    }
    Ok(map)
}

/// Encode a TensorProto with dims=[len], data_type=INT64, int64_data=vals,
/// name=name.  Values are expected to be non-negative (pads are 0/1).
#[cfg(target_os = "macos")]
fn build_int64_tensor(name: &str, vals: &[i64]) -> Vec<u8> {
    let mut t = Vec::new();
    let mut dims = Vec::new();
    coreml_pb::write_varint(&mut dims, vals.len() as u64);
    coreml_pb::write_bytes_field(&mut t, 1, &dims);
    coreml_pb::write_varint_field(&mut t, 2, 7);
    let mut data = Vec::new();
    for v in vals {
        coreml_pb::write_varint(&mut data, *v as u64);
    }
    coreml_pb::write_bytes_field(&mut t, 7, &data);
    coreml_pb::write_bytes_field(&mut t, 8, name.as_bytes());
    t
}

#[cfg(target_os = "macos")]
fn rewrite_graph(
    graph: &[u8],
    patch: &std::collections::HashMap<String, Vec<i64>>,
) -> Result<Vec<u8>, String> {
    use coreml_pb::{encode, parse, Field};

    let gfields = parse(graph)?;
    let mut nodes: Vec<Field> = Vec::new();
    let mut inits: Vec<Field> = Vec::new();
    let mut others: Vec<Field> = Vec::new();
    let mut next_id = 0usize;
    let mut new_inits: Vec<Vec<u8>> = Vec::new();
    for f in &gfields {
        match (f.num, f.wire) {
            (1, 2) => nodes.push(Field {
                num: 1,
                wire: 2,
                payload: rewrite_node(&f.payload, patch, &mut next_id, &mut new_inits)?,
            }),
            (5, 2) => inits.push(Field {
                num: 5,
                wire: 2,
                payload: f.payload.clone(),
            }),
            _ => others.push(Field {
                num: f.num,
                wire: f.wire,
                payload: f.payload.clone(),
            }),
        }
    }

    let mut out = Vec::new();
    for f in others {
        out.extend(encode(&[f]));
    }
    for f in nodes {
        out.extend(encode(&[f]));
    }
    for f in inits {
        out.extend(encode(&[f]));
    }
    for t in new_inits {
        out.extend(encode(&[Field {
            num: 5,
            wire: 2,
            payload: t,
        }]));
    }
    Ok(out)
}

/// Rewrite CoreML-incompatible nodes:
/// - Pad: replace a dynamic `pads` input listed in the patch with a fresh
///   constant initializer.
/// - ConvTranspose: remove the explicit `kernel_shape` attribute.  CoreML EP
///   only accepts ConvTranspose nodes when `kernel_shape` is not present
///   (inferred from the constant weight), while the stock model exports it
///   explicitly for every upsampling layer.
#[cfg(target_os = "macos")]
fn rewrite_node(
    node: &[u8],
    patch: &std::collections::HashMap<String, Vec<i64>>,
    next_id: &mut usize,
    new_inits: &mut Vec<Vec<u8>>,
) -> Result<Vec<u8>, String> {
    use coreml_pb::{encode, parse, Field};

    let nf = parse(node)?;
    let mut op_type = String::new();
    let mut inputs: Vec<Vec<u8>> = Vec::new();
    for f in &nf {
        if f.num == 4 && f.wire == 2 {
            op_type = String::from_utf8_lossy(&f.payload).into_owned();
        }
        if f.num == 1 && f.wire == 2 {
            inputs.push(f.payload.clone());
        }
    }

    if op_type == "ConvTranspose" {
        let mut out = Vec::new();
        for f in &nf {
            if f.num == 5 && f.wire == 2 {
                let attr = parse(&f.payload)?;
                let mut name = String::new();
                for af in &attr {
                    if af.num == 1 && af.wire == 2 {
                        name = String::from_utf8_lossy(&af.payload).into_owned();
                    }
                }
                if name == "kernel_shape" {
                    continue;
                }
            }
            out.extend(encode(&[Field {
                num: f.num,
                wire: f.wire,
                payload: f.payload.clone(),
            }]));
        }
        return Ok(out);
    }

    if op_type == "Pad" && inputs.len() >= 2 {
        let pads_name = String::from_utf8_lossy(&inputs[1]).into_owned();
        if let Some(vals) = patch.get(&pads_name) {
            let const_name = format!("/coreml_pads_const_{}", *next_id);
            *next_id += 1;
            new_inits.push(build_int64_tensor(&const_name, vals));

            let mut out = Vec::new();
            for f in &nf {
                if f.num == 1 && f.wire == 2 {
                    continue; // rebuilt below
                }
                out.extend(encode(&[Field {
                    num: f.num,
                    wire: f.wire,
                    payload: f.payload.clone(),
                }]));
            }
            for (i, inp) in inputs.iter().enumerate() {
                let name: &[u8] = if i == 1 { const_name.as_bytes() } else { inp };
                coreml_pb::write_bytes_field(&mut out, 1, name);
            }
            return Ok(out);
        }
    }
    Ok(node.to_vec())
}

/// Generate the CoreML-compatible model variant during macOS ARM64 builds.
/// The output file lives in the resources tree (so Tauri bundles it) but is
/// gitignored; it is regenerated whenever the stock model, the pads patch or
/// this build script changes.
#[cfg(target_os = "macos")]
fn generate_coreml_model_variant() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let src = manifest.join("resources/models/nsf_hifigan/pc_nsf_hifigan.onnx");
    let dst = manifest.join("resources/models/nsf_hifigan/pc_nsf_hifigan_coreml.onnx");
    if !src.is_file() {
        println!("[build.rs] pc_nsf_hifigan.onnx not found; skipping CoreML variant");
        return;
    }
    let patch_path = manifest.join("resources/models/nsf_hifigan/coreml_pads_patch.txt");
    let build_script = std::path::Path::new(file!());
    let src_m = std::fs::metadata(&src).and_then(|m| m.modified()).ok();
    let patch_m = std::fs::metadata(&patch_path)
        .and_then(|m| m.modified())
        .ok();
    let build_m = std::fs::metadata(build_script)
        .and_then(|m| m.modified())
        .ok();
    let dst_m = std::fs::metadata(&dst).and_then(|m| m.modified()).ok();
    if dst.is_file()
        && dst_m >= src_m
        && (patch_m.is_none() || dst_m >= patch_m)
        && (build_m.is_none() || dst_m >= build_m)
    {
        return;
    }
    match rewrite_coreml_model(&src, &dst) {
        Ok(()) => println!(
            "[build.rs] generated CoreML model variant: {}",
            dst.display()
        ),
        Err(e) => println!("cargo:warning=[build.rs] failed to generate CoreML model variant: {e}"),
    }
}

#[cfg(not(target_os = "macos"))]
fn generate_coreml_model_variant() {}

fn allow_missing_models_in_dev_build() {
    println!("cargo:rerun-if-env-changed=HIFISHIFTER_ALLOW_MISSING_MODELS");
    let profile = std::env::var("PROFILE").unwrap_or_default();
    let allow = profile == "debug"
        || std::env::var("HIFISHIFTER_ALLOW_MISSING_MODELS").as_deref() == Ok("1");
    if !allow || std::env::var_os("TAURI_CONFIG").is_some() {
        return;
    }
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut required = vec![
        "resources/models/nsf_hifigan/config.json",
        "resources/models/hnsep/hnsep.onnx",
        "resources/models/hnsep/config.yaml",
        "resources/models/fcpe/fcpe.onnx",
        "resources/models/GAME",
    ];
    if cfg!(target_os = "macos") {
        required.push("resources/models/nsf_hifigan/pc_nsf_hifigan_coreml.onnx");
    }
    if required.iter().any(|rel| !manifest.join(rel).exists()) {
        println!(
            "[build.rs] model weights missing in profile={profile}; overriding TAURI_CONFIG bundle.resources=[] for dev/test build (release/dist still require scripts/setup/fetch-models.py)"
        );
        std::env::set_var("TAURI_CONFIG", r#"{"bundle":{"resources":[]}}"#);
    }
}

// ── git 构建信息 ────────────────────────────────────────────────────
//
// 实现搬到 `backend/build-support/git_info.rs`：插件也需要同一份构建身份
// （它的「关于」对话框此前只能报 crate 版本号，没有 commit、没有仓库链接），
// 而 build script 不能依赖 workspace crate，因此共享方式是源码级 include。
// 监视集由调用方给出（见下方 emit 的参数）。
#[path = "../build-support/git_info.rs"]
mod git_info;

fn emit_git_info() {
    // 脏标志监视集：所有会进入本二进制、且内容影响产物的输入树 ——
    // 后端 Rust（src）、打包资源（resources）、前端源码（产出被嵌入的 dist）。
    // 原生库输入由上方各 native builder 自行声明。
    // README / docs 等不影响产物的修改不触发重跑：它们既不会造成构建与
    // commit 的差异，也就不需要（不应该）标脏。
    // 无法直接声明仓库根：rerun-if-changed 指向目录时会递归遍历，仓库根
    // 下的 node_modules 与 target 会让遍历代价爆炸，故用这份精选清单。
    git_info::emit(&[
        "src",
        "resources",
        "../../frontend/src",
        "../../frontend/public",
        "../../frontend/index.html",
        "../../frontend/package.json",
        "../../frontend/vite.config.ts",
        "../../frontend/tsconfig.json",
    ]);
}
