//! 原生 C/C++ 依赖与 `CARGO_MANIFEST_DIR` 的构建路径脱敏。
//!
//! 【为什么放在 build-support】WORLD、Signalsmith、SoundTouch 由
//! `backend/hifishifter-kernel/build.rs` 经 `cc` / CMake 编译，不经过 rustc 的
//! `--remap-path-prefix`；而 `env!("CARGO_MANIFEST_DIR")` 同样是 rustc 路径
//! 重映射的盲区（即使加了 `--remap-path-prefix=... --remap-path-scope=all`，
//! 字符串常量仍会留在产物里）。两侧共用本模块：
//! - Rust：由 `scripts/env/build-sanitize.ps1` 与 CI 的 `RUSTFLAGS` 统一注入
//!   `--remap-path-prefix` / `--remap-path-scope=all`，路径来自当前构建环境；
//! - C/C++：由本模块的 `sanitize_cc` / `sanitize_cmake` 追加同样的选项；
//! - 运行期：`env!("CARGO_MANIFEST_DIR")` 回退仅在 `debug_assertions` 下编译。
//!
//! 仓库里**不写死任何开发机或 CI 的具体用户名、盘符、工作区路径**。
//! 由 build script 以 `#[path = "..."] mod build_sanitize;` 引入，不进 workspace
//! 依赖图，也不引入额外 build-dependencies。

use std::path::{Path, PathBuf};

/// 需要脱敏的路径前缀对 `(FROM, TO)`。
///
/// 不含具体用户名 / 盘符：优先取构建入口注入的 `HFS_BUILD_ROOT` /
/// `HFS_BUILD_HOME`，否则从 `GITHUB_WORKSPACE` / `CARGO_MANIFEST_DIR` /
/// `USERPROFILE` / `HOME` 推导，并在 Windows 下同时给出两种斜杠形态。
pub fn remap_pairs() -> Vec<(String, String)> {
    let mut pairs: Vec<(String, String)> = Vec::new();

    // 构建入口（scripts/env/*.ps1 与 CI）显式注入的机器路径，优先级最高。
    if let Some(root) = std::env::var_os("HFS_BUILD_ROOT").and_then(|v| v.into_string().ok()) {
        if !root.is_empty() {
            push_pair(&mut pairs, &root, "/src");
        }
    }
    if let Some(home) = std::env::var_os("HFS_BUILD_HOME").and_then(|v| v.into_string().ok()) {
        if !home.is_empty() && home != "/" {
            push_pair(&mut pairs, &home, "/home");
        }
    }

    // 兜底：CI 工作区 / 当前 crate 所在源码树 / 当前用户主目录。
    if pairs.is_empty() {
        if let Some(workspace) = std::env::var_os("GITHUB_WORKSPACE")
            .or_else(|| std::env::var_os("CARGO_MANIFEST_DIR"))
        {
            let Ok(workspace) = workspace.into_string() else {
                return Vec::new();
            };
            // CARGO_MANIFEST_DIR 指向 crate 根目录，向上两级才是仓库根。
            let root = if std::env::var_os("GITHUB_WORKSPACE").is_none() {
                Path::new(&workspace)
                    .parent()
                    .and_then(Path::parent)
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| PathBuf::from(&workspace))
            } else {
                PathBuf::from(&workspace)
            };
            push_pair(&mut pairs, &root.to_string_lossy(), "/src");
        }
    }
    if std::env::var_os("HFS_BUILD_HOME").is_none() {
        for key in ["USERPROFILE", "HOME"] {
            if let Some(home) = std::env::var_os(key) {
                if let Ok(home) = home.into_string() {
                    if !home.is_empty() && home != "/" {
                        push_pair(&mut pairs, &home, "/home");
                    }
                }
            }
        }
    }

    pairs
}

/// 追加一个前缀及其反斜杠形态（Windows 下 rustc / GCC 按字面匹配）。
fn push_pair(pairs: &mut Vec<(String, String)>, from: &str, to: &str) {
    pairs.push((from.replace('\\', "/"), to.to_string()));
    pairs.push((from.to_string(), to.to_string()));
}
/// 给 `cc::Build` 加原生编译器的路径脱敏与“不写独立 PDB”选项。
///
/// `cc` 在 Windows 上可能用 MSVC (`cl.exe`)，也可能用 clang-cl；Unix 上是
/// GCC/Clang。MSVC 的 `/Brepro` 让目标文件不嵌绝对路径与时间戳，`/Z7` 不写
/// 独立 PDB；GCC/Clang 的 `-ffile-prefix-map` 同时覆盖 `__FILE__` 与 debuginfo
/// 路径，`-g0` 不生成调试信息（发行构建不需要 `.pdb` / `.dSYM`）。
pub fn sanitize_cc(build: &mut cc::Build) {
    if build.get_compiler().is_like_msvc() {
        build.flag("/Brepro");
        build.flag("/Z7");
    } else {
        for (from, to) in remap_pairs() {
            build.flag_if_supported(format!("-ffile-prefix-map={from}={to}"));
        }
        build.flag_if_supported("-g0");
    }
}

/// 给 CMake configure 命令追加原生编译器的路径脱敏选项。
pub fn cmake_sanitize_flags(is_msvc: bool) -> Vec<String> {
    if is_msvc {
        // MSVC 下把 /Brepro 与 /Z7 交给 CMake：/Brepro 去掉 obj 中的绝对源路径与
        // 时间戳，/Z7 不写独立 .pdb。
        vec!["/Brepro".into(), "/Z7".into()]
    } else {
        let mut flags = Vec::new();
        for (from, to) in remap_pairs() {
            flags.push(format!("-ffile-prefix-map={from}={to}"));
        }
        flags.push("-g0".into());
        flags
    }
}

/// 把 sanitizer flags 追加到 cmake configure 命令（分别写 C / CXX flags）。
pub fn sanitize_cmake(cfg: &mut std::process::Command, is_msvc: bool) {
    let joined = cmake_sanitize_flags(is_msvc).join(" ");
    cfg.arg(format!("-DCMAKE_C_FLAGS={joined}"));
    cfg.arg(format!("-DCMAKE_CXX_FLAGS={joined}"));
}
