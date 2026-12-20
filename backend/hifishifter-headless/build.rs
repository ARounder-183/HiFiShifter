//! Runtime library search paths for the `hfs` binary.
//!
//! [Why a build script is needed here] `hifishifter-kernel` prints the same
//! `-Wl,-rpath` flags from its own build script, but Cargo applies
//! `cargo:rustc-link-arg` only to link targets of the package that prints it.
//! Since the kernel is an rlib, the flags reach its tests but not this binary.
//! Without them `hfs` fails at load time on Linux/macOS searching for
//! libonnxruntime / libwebgpu_dawn dylibs, exactly like the App did before
//! `src-tauri/build.rs` set its paths.
//!
//! These are the layouts the distributions actually use:
//! - Linux deb/rpm:              /usr/bin/hifishifter-hfs -> /usr/lib/HiFiShifter/...
//! - Linux AppImage:             usr/bin/hifishifter-hfs -> usr/lib/HiFiShifter/...
//! - macOS app bundle:           Contents/MacOS/hfs -> Contents/Resources/macos/...
//! - macOS app bundle (SoundTouch Frameworks/Resources fallbacks)
//! - cargo test / cargo run:     target/<profile>/

fn main() {
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if matches!(target_os.as_str(), "linux" | "freebsd") {
        println!("cargo:rustc-link-arg=-Wl,--enable-new-dtags");
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/../lib/HiFiShifter");
    } else if target_os == "macos" {
        println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path/../Frameworks");
        println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path/../Resources");
        println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path/../Resources/macos");
        println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path");
    }
    println!("cargo:rerun-if-changed=build.rs");
}
