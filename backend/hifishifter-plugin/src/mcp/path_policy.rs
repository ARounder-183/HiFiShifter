//! Path authorization, containment and safe publication for plug-in MCP file
//! outputs.
//!
//! These are the same rules as the standalone App's `mcp/path_safety.rs`, but
//! expressed without Tauri/AppState: the only authority is the per-document
//! `TargetPermissions` granted through the plug-in MCP dialog. Checks run on
//! the raw string first (absolute, no traversal, ADS/device names), then on the
//! canonical path against the user-authorized roots (plus the plug-in private
//! output directory).

use hifishifter_mcp_edit::draft::Failure;
use serde_json::json;
use std::fs;
use std::path::{Component, Path, PathBuf};

use super::TargetPermissions;

pub(crate) fn path_string(path: &Path) -> String {
    let text = path.to_string_lossy();
    #[cfg(windows)]
    {
        if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
            return format!(r"\\{rest}");
        }
        if let Some(rest) = text.strip_prefix(r"\\?\") {
            return rest.to_string();
        }
    }
    text.into_owned()
}

fn path_boundary_contains(root: &Path, candidate: &Path) -> bool {
    #[cfg(windows)]
    {
        let root_text = path_string(root);
        let candidate_text = path_string(candidate);
        let root_lower = root_text.to_ascii_lowercase();
        let candidate_lower = candidate_text.to_ascii_lowercase();
        candidate_lower == root_lower
            || candidate_lower
                .strip_prefix(&root_lower)
                .is_some_and(|rest| rest.starts_with('\\') || rest.starts_with('/'))
    }
    #[cfg(not(windows))]
    {
        candidate == root || candidate.starts_with(root)
    }
}

fn is_reparse_point(metadata: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        metadata.file_attributes() & 0x400 != 0
    }
    #[cfg(not(windows))]
    {
        metadata.file_type().is_symlink()
    }
}

pub(crate) fn reject_symlink_metadata(path: &Path) -> Result<(), Failure> {
    if let Ok(metadata) = fs::symlink_metadata(path) {
        if is_reparse_point(&metadata) {
            return Err(Failure::new(
                "MCP_PATH_NOT_ALLOWED",
                format!(
                    "path '{}' is a symlink/reparse point; MCP refuses to follow it",
                    path_string(path)
                ),
            )
            .with_details(
                json!({ "path": path_string(path), "reason": "symlink_or_reparse_point" }),
            ));
        }
    }
    Ok(())
}

#[cfg(windows)]
fn reserved_device_name(component: &str) -> bool {
    let trimmed = component.trim_end_matches(['.', ' ']);
    let stem = trimmed
        .split('.')
        .next()
        .unwrap_or(trimmed)
        .to_ascii_uppercase();
    matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL" | "CLOCK$")
        || matches!(
            stem.strip_prefix("COM").or_else(|| stem.strip_prefix("LPT")),
            Some(rest) if rest.len() == 1 && rest.as_bytes()[0].is_ascii_digit() && rest.as_bytes()[0] != b'0'
        )
}

fn check_raw_path_syntax(raw: &str) -> Result<(), Failure> {
    if raw.trim().is_empty() || raw.contains('\0') {
        return Err(Failure::new(
            "MCP_PATH_NOT_ALLOWED",
            "path must be a non-empty local path without NUL bytes",
        ));
    }
    if raw.chars().any(|ch| ch.is_control()) {
        return Err(Failure::new(
            "MCP_PATH_NOT_ALLOWED",
            "path must not contain control characters",
        ));
    }
    let path = Path::new(raw);
    if !path.is_absolute() {
        return Err(
            Failure::new("MCP_PATH_NOT_ALLOWED", "an absolute local path is required")
                .with_details(json!({ "path": raw, "reason": "relative_path" })),
        );
    }
    if path
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(Failure::new(
            "MCP_PATH_NOT_ALLOWED",
            "path traversal ('..') is not allowed",
        )
        .with_details(json!({ "path": raw, "reason": "parent_dir" })));
    }
    #[cfg(windows)]
    {
        let text = raw.replace('/', "\\");
        if text.starts_with(r"\\?\") {
            return Err(Failure::new(
                "MCP_PATH_NOT_ALLOWED",
                "verbatim/device paths (\\\\?\\) are not accepted from callers",
            )
            .with_details(json!({ "path": raw, "reason": "verbatim_prefix" })));
        }
        if let Some(rest) = text.strip_prefix('\\') {
            if rest.starts_with('\\') || rest.starts_with('.') || rest.starts_with('?') {
                return Err(Failure::new(
                    "MCP_PATH_NOT_ALLOWED",
                    "UNC or device-namespace paths are not allowed",
                )
                .with_details(json!({ "path": raw, "reason": "unc_or_device" })));
            }
        }
        let bytes = text.as_bytes();
        let colon_allowed = text.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':';
        let first_colon = text.find(':');
        let extra_colon = text
            .match_indices(':')
            .find(|(index, _)| !(colon_allowed && *index == 1));
        if extra_colon.is_some() || (first_colon.is_some() && !colon_allowed) {
            return Err(Failure::new(
                "MCP_PATH_NOT_ALLOWED",
                "Windows alternate data streams (':') are not allowed in MCP paths",
            )
            .with_details(json!({ "path": raw, "reason": "ads" })));
        }
        for part in text.split(['\\', '/']).filter(|part| !part.is_empty()) {
            if reserved_device_name(part) {
                return Err(Failure::new(
                    "MCP_PATH_NOT_ALLOWED",
                    format!("Windows reserved device name '{part}' is not allowed"),
                )
                .with_details(json!({ "path": raw, "reason": "reserved_device_name" })));
            }
            if part.ends_with('.') || part.ends_with(' ') {
                return Err(Failure::new(
                    "MCP_PATH_NOT_ALLOWED",
                    "Windows path components may not end with a dot or space",
                )
                .with_details(json!({ "path": raw, "reason": "trailing_dot_or_space" })));
            }
        }
    }
    Ok(())
}

/// Resolve a path to a canonical form without following a caller-supplied
/// symlink/reparse point. Existing ancestors are checked, then canonicalized;
/// the non-existing suffix is appended verbatim.
pub(crate) fn canonical_candidate(raw: &str) -> Result<PathBuf, Failure> {
    check_raw_path_syntax(raw)?;
    let path = Path::new(raw);
    let mut missing = Vec::new();
    let mut cursor = path;
    let existing;
    loop {
        match fs::symlink_metadata(cursor) {
            Ok(metadata) => {
                if is_reparse_point(&metadata) {
                    return Err(Failure::new(
                        "MCP_PATH_NOT_ALLOWED",
                        format!(
                            "path '{}' contains a symlink/reparse point",
                            path_string(cursor)
                        ),
                    )
                    .with_details(json!({
                        "path": raw,
                        "component": path_string(cursor),
                        "reason": "symlink_or_reparse_point"
                    })));
                }
                existing = cursor.to_path_buf();
                break;
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                let Some(name) = cursor.file_name() else {
                    return Err(Failure::new(
                        "MCP_PATH_NOT_ALLOWED",
                        format!("cannot resolve path '{}'", path_string(path)),
                    ));
                };
                missing.push(name.to_os_string());
                match cursor.parent() {
                    Some(parent) if parent != cursor => cursor = parent,
                    _ => {
                        return Err(Failure::new(
                            "MCP_PATH_NOT_ALLOWED",
                            "path has no existing ancestor",
                        ));
                    }
                }
            }
            Err(error) => {
                return Err(Failure::new(
                    "MCP_PATH_NOT_ALLOWED",
                    format!("cannot inspect path '{}': {error}", path_string(cursor)),
                ));
            }
        }
    }
    let mut resolved = fs::canonicalize(&existing).map_err(|error| {
        Failure::new(
            "MCP_PATH_NOT_ALLOWED",
            format!("cannot canonicalize '{}': {error}", path_string(&existing)),
        )
    })?;
    for component in missing.iter().rev() {
        resolved.push(component);
    }
    Ok(resolved)
}

/// Plug-in-private output root. Kept separate from the App's MCP workspace so
/// the two surfaces never share a writable fallback directory.
pub(crate) fn private_root() -> PathBuf {
    hifishifter_kernel::config_location::local_data_subdir("mcp-plugin-workspace")
}

pub(crate) fn ensure_private_root() -> Result<PathBuf, Failure> {
    let root = private_root();
    fs::create_dir_all(&root).map_err(|error| {
        Failure::new(
            "SAVE_FAILED",
            format!(
                "cannot create plug-in MCP private root '{}': {error}",
                path_string(&root)
            ),
        )
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&root, fs::Permissions::from_mode(0o700));
    }
    reject_symlink_metadata(&root)?;
    fs::canonicalize(&root).map_err(|error| {
        Failure::new(
            "SAVE_FAILED",
            format!("cannot resolve plug-in MCP private root: {error}"),
        )
    })
}

/// Every root this document may read/write through MCP: the user-authorized
/// file roots plus the plug-in private output directory.
pub(crate) fn allowed_roots(permissions: &TargetPermissions) -> Result<Vec<PathBuf>, Failure> {
    let mut roots = vec![ensure_private_root()?];
    for raw in &permissions.file_roots {
        // A folder picked in the native dialog is already canonical; canonicalize
        // again (and reject symlink/reparse roots) so later containment compares
        // resolved paths. A root that no longer exists is skipped, never widened.
        if let Ok(root) = canonical_candidate(raw) {
            if root.is_dir() {
                roots.push(root);
            }
        }
    }
    roots.sort();
    roots.dedup();
    Ok(roots)
}

pub(crate) fn is_allowed(
    permissions: &TargetPermissions,
    candidate: &Path,
) -> Result<Option<PathBuf>, Failure> {
    for root in allowed_roots(permissions)? {
        if path_boundary_contains(&root, candidate) {
            return Ok(Some(root));
        }
    }
    Ok(None)
}

fn path_not_allowed(permissions: &TargetPermissions, candidate: &Path, label: &str) -> Failure {
    let roots: Vec<String> = allowed_roots(permissions)
        .unwrap_or_default()
        .iter()
        .map(|root| path_string(root))
        .collect();
    Failure::new(
        "MCP_PATH_NOT_ALLOWED",
        format!(
            "{label} '{}' is outside the user-authorized plug-in MCP file roots",
            path_string(candidate)
        ),
    )
    .with_details(json!({
        "path": path_string(candidate),
        "allowed_roots": roots,
        "next_action": "Ask the user to add this folder in the plug-in Agent MCP dialog (Allowed folders), or choose a path inside an allowed root."
    }))
}

pub(crate) fn ensure_allowed_directory(
    permissions: &TargetPermissions,
    raw: &str,
    label: &str,
) -> Result<PathBuf, Failure> {
    let candidate = canonical_candidate(raw)?;
    if is_allowed(permissions, &candidate)?.is_none() {
        return Err(path_not_allowed(permissions, &candidate, label));
    }
    fs::create_dir_all(&candidate).map_err(|error| {
        Failure::new(
            "IO_ERROR",
            format!(
                "cannot create directory '{}': {error}",
                path_string(&candidate)
            ),
        )
    })?;
    reject_symlink_metadata(&candidate)?;
    if !candidate.is_dir() {
        return Err(Failure::new(
            "INVALID_ARGUMENT",
            format!("{label} must be a directory"),
        ));
    }
    Ok(candidate)
}

/// Validate one file output target. Existing files require both the caller's
/// `overwrite` flag and the user's `allow_overwrite` permission.
pub(crate) fn ensure_allowed_output(
    permissions: &TargetPermissions,
    raw: &str,
    label: &str,
    requested_overwrite: bool,
) -> Result<PathBuf, Failure> {
    let candidate = canonical_candidate(raw)?;
    if is_allowed(permissions, &candidate)?.is_none() {
        return Err(path_not_allowed(permissions, &candidate, label));
    }
    if let Ok(metadata) = fs::symlink_metadata(&candidate) {
        if is_reparse_point(&metadata) {
            return Err(path_not_allowed(permissions, &candidate, label));
        }
        if metadata.is_dir() {
            return Err(Failure::new(
                "INVALID_ARGUMENT",
                format!("{label} must be a file path, not a directory"),
            ));
        }
        if !requested_overwrite {
            return Err(Failure::new(
                "MCP_OVERWRITE_DENIED",
                format!("{label} already exists; enable overwrite or choose a new path"),
            )
            .with_details(json!({
                "path": path_string(&candidate),
                "reason": "target_exists",
                "overwrite": false
            })));
        }
        if !permissions.allow_overwrite {
            return Err(Failure::new(
                "MCP_OVERWRITE_DENIED",
                "overwriting existing files is disabled in the plug-in Agent MCP dialog",
            )
            .with_details(json!({
                "path": path_string(&candidate),
                "reason": "allow_overwrite_permission_disabled"
            })));
        }
    }
    if let Some(parent) = candidate.parent() {
        fs::create_dir_all(parent).map_err(|error| {
            Failure::new(
                "IO_ERROR",
                format!(
                    "cannot create output directory '{}': {error}",
                    path_string(parent)
                ),
            )
        })?;
        reject_symlink_metadata(parent)?;
    }
    Ok(candidate)
}

pub(crate) fn sha256_bytes(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

pub(crate) fn file_length_and_sha(file: &mut fs::File) -> Result<(u64, String), Failure> {
    use sha2::{Digest, Sha256};
    use std::io::{Read, Seek, SeekFrom};
    file.seek(SeekFrom::Start(0))
        .map_err(|error| Failure::new("IO_ERROR", error.to_string()))?;
    let mut buffer = [0u8; 64 * 1024];
    let mut total = 0u64;
    let mut hasher = Sha256::new();
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|error| Failure::new("IO_ERROR", error.to_string()))?;
        if read == 0 {
            break;
        }
        total += read as u64;
        hasher.update(&buffer[..read]);
    }
    Ok((total, format!("{:x}", hasher.finalize())))
}

pub(crate) fn write_bytes_atomic(
    permissions: &TargetPermissions,
    raw: &str,
    label: &str,
    bytes: &[u8],
    overwrite: bool,
) -> Result<(PathBuf, u64, String), Failure> {
    let target = ensure_allowed_output(permissions, raw, label, overwrite)?;
    let parent = target
        .parent()
        .ok_or_else(|| Failure::new("SAVE_FAILED", "output path has no parent"))?;
    let temp = temp_path_in(parent)?;
    if let Err(error) = fs::write(&temp, bytes) {
        let _ = fs::remove_file(&temp);
        return Err(Failure::new("SAVE_FAILED", error.to_string()));
    }
    let sha = sha256_bytes(bytes);
    publish_temp_path(&temp, &target, overwrite)?;
    Ok((target, bytes.len() as u64, sha))
}

/// Reserve a fresh same-directory temporary path (created with create_new).
pub(crate) fn temp_path_in(parent: &Path) -> Result<PathBuf, Failure> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    for _ in 0..32 {
        let name = format!(
            ".hfs-mcp-{}-{}.tmp",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        let path = parent.join(name);
        match fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)
        {
            Ok(_) => return Ok(path),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(Failure::new("SAVE_FAILED", error.to_string()));
            }
        }
    }
    Err(Failure::new(
        "SAVE_FAILED",
        "cannot create a temporary output file",
    ))
}

/// Publish a same-directory temporary file, optionally refusing to clobber.
pub(crate) fn publish_temp_path(
    temp: &Path,
    target: &Path,
    overwrite: bool,
) -> Result<(), Failure> {
    if overwrite {
        fs::rename(temp, target).map_err(|error| {
            let _ = fs::remove_file(temp);
            Failure::new("SAVE_FAILED", error.to_string())
        })?;
        return Ok(());
    }
    if target.exists() {
        let _ = fs::remove_file(temp);
        return Err(Failure::new(
            "MCP_OVERWRITE_DENIED",
            format!(
                "'{}' appeared before publish; refusing to overwrite",
                path_string(target)
            ),
        ));
    }
    fs::hard_link(temp, target).map_err(|error| {
        let _ = fs::remove_file(temp);
        Failure::new("SAVE_FAILED", error.to_string()).with_details(
            json!({ "path": path_string(target), "reason": "publish_no_clobber_failed" }),
        )
    })?;
    let _ = fs::remove_file(temp);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn permissions(roots: &[&Path]) -> TargetPermissions {
        TargetPermissions {
            file_roots: roots
                .iter()
                .map(|path| path.to_string_lossy().into_owned())
                .collect(),
            ..Default::default()
        }
    }

    #[test]
    fn raw_path_syntax_rejects_relative_traversal_ads_and_device_names() {
        for raw in [
            "relative/file.wav",
            "C:/tmp/../escape.wav",
            "",
            "C:/tmp/evil.wav:stream",
            "C:/tmp/CON.wav",
        ] {
            let error = check_raw_path_syntax(raw).unwrap_err();
            assert_eq!(error.code, "MCP_PATH_NOT_ALLOWED", "{raw}: {error:?}");
        }
    }

    #[test]
    fn outputs_must_stay_inside_an_authorized_root() {
        let dir = tempfile::tempdir().unwrap();
        let permissions = permissions(&[dir.path()]);
        let inside = dir.path().join("ok.wav");
        let allowed =
            ensure_allowed_output(&permissions, &inside.to_string_lossy(), "output", false)
                .unwrap();
        assert!(allowed.starts_with(fs::canonicalize(dir.path()).unwrap()));

        let outside = std::env::temp_dir().join("hfs-plugin-mcp-not-allowed.wav");
        let error =
            ensure_allowed_output(&permissions, &outside.to_string_lossy(), "output", false)
                .unwrap_err();
        assert_eq!(error.code, "MCP_PATH_NOT_ALLOWED");
    }

    #[test]
    fn existing_outputs_require_both_overwrite_consent_and_permission() {
        let dir = tempfile::tempdir().unwrap();
        let mut permissions = permissions(&[dir.path()]);
        let target = dir.path().join("taken.wav");
        fs::write(&target, b"old").unwrap();
        let raw = target.to_string_lossy().to_string();

        let no_overwrite = ensure_allowed_output(&permissions, &raw, "output", false).unwrap_err();
        assert_eq!(no_overwrite.code, "MCP_OVERWRITE_DENIED");
        let no_permission = ensure_allowed_output(&permissions, &raw, "output", true).unwrap_err();
        assert_eq!(no_permission.code, "MCP_OVERWRITE_DENIED");
        permissions.allow_overwrite = true;
        assert!(ensure_allowed_output(&permissions, &raw, "output", true).is_ok());
    }

    #[test]
    fn atomic_write_never_clobbers_without_overwrite_and_reports_sha() {
        let dir = tempfile::tempdir().unwrap();
        let mut permissions = permissions(&[dir.path()]);
        permissions.allow_overwrite = true;
        let target = dir.path().join("receipt.mid");
        let raw = target.to_string_lossy().to_string();
        let (_, length, sha) =
            write_bytes_atomic(&permissions, &raw, "output_path", b"abc", false).unwrap();
        assert_eq!(length, 3);
        assert_eq!(
            sha,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let error =
            write_bytes_atomic(&permissions, &raw, "output_path", b"xyz", false).unwrap_err();
        assert_eq!(error.code, "MCP_OVERWRITE_DENIED");
        assert_eq!(fs::read(&target).unwrap(), b"abc");
        write_bytes_atomic(&permissions, &raw, "output_path", b"xyz", true).unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"xyz");
    }
}
