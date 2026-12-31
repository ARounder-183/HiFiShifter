//! Path authorization, containment and safe publication for MCP file outputs.
//!
//! All paths are user-controlled strings. Checks are intentionally performed on
//! the raw input first (absolute path, no traversal/ADS/device names), then on
//! the canonical path against the user-authorized roots. Outputs are written to
//! a same-directory temporary file and only then published.

use super::draft::Failure;
use crate::control::{McpControl, McpPermissions};
use crate::host::EditorHost;
use hifishifter_mcp::McpErrorCode;
use serde_json::json;
use std::{
    fs,
    io::{Read, Seek, SeekFrom, Write},
    path::{Component, Path, PathBuf},
};

/// Canonical, user-facing display form of a path: strips the Windows
/// verbatim (`\\?\`) and verbatim-UNC prefixes. Every JSON output, error
/// detail and audit record must use this instead of `to_string_lossy()`.
pub fn display_path(path: &Path) -> String {
    path_string(path)
}

/// String form of [`display_path`] for paths already held as strings.
pub fn display_path_str(raw: &str) -> String {
    #[cfg(windows)]
    {
        if let Some(rest) = raw.strip_prefix(r"\\?\UNC\") {
            return format!(r"\\{rest}");
        }
        if let Some(rest) = raw.strip_prefix(r"\\?\") {
            return rest.to_string();
        }
    }
    raw.to_string()
}

pub fn path_string(path: &Path) -> String {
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

/// A path that has passed the MCP path authorization checks.
///
/// `io` is the canonical path used for `std::fs` calls — on Windows it carries
/// the `\\?\` verbatim prefix. `display` is the only form allowed in JSON
/// output, error details and audit records: it strips that prefix via
/// [`path_string`]. Keeping both halves in one value is what stops a canonical
/// path from being fed back through the raw-input syntax checks (which must
/// keep rejecting a caller-supplied `\\?\`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedPath {
    io: PathBuf,
    display: String,
}

impl ResolvedPath {
    /// Wrap an already-canonical path (for example a stored project path).
    pub fn from_io(io: PathBuf) -> Self {
        let display = path_string(&io);
        Self { io, display }
    }

    /// The canonical path, for `std::fs` calls only.
    pub fn io(&self) -> &Path {
        &self.io
    }

    /// The user-facing path string (never a Windows verbatim prefix).
    pub fn display(&self) -> &str {
        &self.display
    }

    pub fn into_io(self) -> PathBuf {
        self.io
    }
}

fn path_boundary_contains(root: &Path, candidate: &Path) -> bool {
    #[cfg(windows)]
    {
        let root_text = path_string(root);
        let candidate_text = path_string(candidate);
        // Normalise separators: a manifest's `workspace` is usually written with
        // forward slashes ("D:/work/out") while `fs::canonicalize` returns
        // backslashes ("D:\\work\\out\\file.wav").  Without this the root
        // prefix never matches and every output is MCP_PATH_NOT_ALLOWED.
        let root_lower = root_text.replace('/', "\\").to_ascii_lowercase();
        let candidate_lower = candidate_text.replace('/', "\\").to_ascii_lowercase();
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

fn reject_symlink_metadata(path: &Path) -> Result<(), Failure> {
    if let Ok(metadata) = fs::symlink_metadata(path) {
        if is_reparse_point(&metadata) {
            return Err(Failure::new(
                McpErrorCode::McpPathNotAllowed.as_str(),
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
            McpErrorCode::McpPathNotAllowed.as_str(),
            "path must be a non-empty local path without NUL bytes",
        ));
    }
    if raw.chars().any(|ch| ch.is_control()) {
        return Err(Failure::new(
            McpErrorCode::McpPathNotAllowed.as_str(),
            "path must not contain control characters",
        ));
    }
    let path = Path::new(raw);
    if !path.is_absolute() {
        return Err(Failure::new(
            McpErrorCode::McpPathNotAllowed.as_str(),
            "an absolute local path is required",
        )
        .with_details(json!({ "path": raw, "reason": "relative_path" })));
    }
    if path
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(Failure::new(
            McpErrorCode::McpPathNotAllowed.as_str(),
            "path traversal ('..') is not allowed",
        )
        .with_details(json!({ "path": raw, "reason": "parent_dir" })));
    }
    #[cfg(windows)]
    {
        let text = raw.replace('/', "\\");
        if text.starts_with(r"\\?\") {
            return Err(Failure::new(
                McpErrorCode::McpPathNotAllowed.as_str(),
                "verbatim/device paths (\\\\?\\) are not accepted from callers",
            )
            .with_details(json!({ "path": raw, "reason": "verbatim_prefix" })));
        }
        if let Some(rest) = text.strip_prefix("\\") {
            if rest.starts_with("\\") || rest.starts_with('.') || rest.starts_with('?') {
                return Err(Failure::new(
                    McpErrorCode::McpPathNotAllowed.as_str(),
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
                McpErrorCode::McpPathNotAllowed.as_str(),
                "Windows alternate data streams (':') are not allowed in MCP paths",
            )
            .with_details(json!({ "path": raw, "reason": "ads" })));
        }
        for part in text.split(['\\', '/']).filter(|part| !part.is_empty()) {
            if reserved_device_name(part) {
                return Err(Failure::new(
                    McpErrorCode::McpPathNotAllowed.as_str(),
                    format!("Windows reserved device name '{part}' is not allowed"),
                )
                .with_details(json!({ "path": raw, "reason": "reserved_device_name" })));
            }
            if part.ends_with('.') || part.ends_with(' ') {
                return Err(Failure::new(
                    McpErrorCode::McpPathNotAllowed.as_str(),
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
pub fn canonical_candidate(raw: &str) -> Result<ResolvedPath, Failure> {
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
                        McpErrorCode::McpPathNotAllowed.as_str(),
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
                        McpErrorCode::McpPathNotAllowed.as_str(),
                        format!("cannot resolve path '{}'", path_string(path)),
                    ));
                };
                missing.push(name.to_os_string());
                match cursor.parent() {
                    Some(parent) if parent != cursor => cursor = parent,
                    _ => {
                        return Err(Failure::new(
                            McpErrorCode::McpPathNotAllowed.as_str(),
                            "path has no existing ancestor",
                        ));
                    }
                }
            }
            Err(error) => {
                return Err(Failure::new(
                    McpErrorCode::McpPathNotAllowed.as_str(),
                    format!("cannot inspect path '{}': {error}", path_string(cursor)),
                ));
            }
        }
    }
    let mut resolved = fs::canonicalize(&existing).map_err(|error| {
        Failure::new(
            McpErrorCode::McpPathNotAllowed.as_str(),
            format!("cannot canonicalize '{}': {error}", path_string(&existing)),
        )
    })?;
    for component in missing.iter().rev() {
        resolved.push(component);
    }
    Ok(ResolvedPath::from_io(resolved))
}

pub fn private_root() -> PathBuf {
    hifishifter_kernel::app_paths::local_data_dir()
        .unwrap_or_else(|| std::env::temp_dir().join("HiFiShifter-MCP-private"))
        .join("mcp")
        .join("workspace")
}

pub fn ensure_private_root() -> Result<PathBuf, Failure> {
    let root = private_root();
    fs::create_dir_all(&root).map_err(|error| {
        Failure::new(
            McpErrorCode::SaveFailed.as_str(),
            format!(
                "cannot create MCP private root '{}': {error}",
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
            McpErrorCode::SaveFailed.as_str(),
            format!("cannot resolve MCP private root: {error}"),
        )
    })
}

pub fn allowed_roots(control: &McpControl) -> Result<Vec<PathBuf>, Failure> {
    let mut roots = vec![ensure_private_root()?];
    for path in control.permissions_snapshot().file_roots {
        roots.push(path);
    }
    roots.sort();
    roots.dedup();
    Ok(roots)
}

pub fn is_allowed(control: &McpControl, candidate: &Path) -> Result<Option<PathBuf>, Failure> {
    for root in allowed_roots(control)? {
        if path_boundary_contains(&root, candidate) {
            return Ok(Some(root));
        }
    }
    Ok(None)
}

/// Write roots for a permission snapshot without creating the private root.
/// Used by the read-only export planner, which must not touch the filesystem.
fn allowed_roots_for_permissions(permissions: &McpPermissions) -> Vec<PathBuf> {
    let mut roots = vec![private_root()];
    roots.extend(permissions.file_roots.iter().cloned());
    roots.sort();
    roots.dedup();
    roots
}

fn read_allowed_roots_for_permissions(permissions: &McpPermissions) -> Vec<PathBuf> {
    let mut roots = allowed_roots_for_permissions(permissions);
    roots.extend(permissions.read_only_roots.iter().cloned());
    roots.sort();
    roots.dedup();
    roots
}

fn is_allowed_in_roots(roots: &[PathBuf], candidate: &Path) -> bool {
    roots
        .iter()
        .any(|root| path_boundary_contains(root, candidate))
}

/// Roots that may be read: writable roots plus the read-only roots.
pub fn read_allowed_roots(control: &McpControl) -> Result<Vec<PathBuf>, Failure> {
    let mut roots = allowed_roots(control)?;
    roots.extend(control.permissions_snapshot().read_only_roots);
    roots.sort();
    roots.dedup();
    Ok(roots)
}

/// Like `is_allowed`, but also accepts read-only roots. Use for reads only;
/// writes must go through `is_allowed` so a read-only root can never be written.
pub fn is_allowed_read(control: &McpControl, candidate: &Path) -> Result<Option<PathBuf>, Failure> {
    for root in read_allowed_roots(control)? {
        if path_boundary_contains(&root, candidate) {
            return Ok(Some(root));
        }
    }
    Ok(None)
}

pub fn ensure_allowed_read(
    _state: &dyn EditorHost,
    control: &McpControl,
    raw: &str,
    label: &str,
) -> Result<ResolvedPath, Failure> {
    let candidate = canonical_candidate(raw)?;
    if let Some(root) = is_allowed_read(control, candidate.io())? {
        let _ = root;
        if !candidate.io().exists() {
            return Err(Failure::new(
                McpErrorCode::IoError.as_str(),
                format!("{label} does not exist: '{}'", candidate.display()),
            ));
        }
        if candidate.io().is_dir() {
            return Err(Failure::new(
                McpErrorCode::InvalidArgument.as_str(),
                format!("{label} must be a file: '{}'", candidate.display()),
            ));
        }
        return Ok(candidate);
    }
    Err(path_not_allowed(control, candidate.io(), label))
}

fn path_not_allowed(control: &McpControl, candidate: &Path, label: &str) -> Failure {
    let roots: Vec<String> = read_allowed_roots(control)
        .unwrap_or_default()
        .iter()
        .map(|root| path_string(root))
        .collect();
    Failure::new(
        McpErrorCode::McpPathNotAllowed.as_str(),
        format!(
            "{label} '{}' is outside the user-authorized MCP file roots",
            path_string(candidate)
        ),
    )
    .with_details(json!({
        "path": path_string(candidate),
        "allowed_roots": roots,
        "next_action": "Ask the user to add this folder under Options > Agent MCP > Allowed folders, or choose a path inside an allowed root."
    }))
}

/// Paths that must never be overwritten: the active project and every source
/// media file referenced by the timeline.
pub fn protected_paths_from_timeline(
    timeline: &hifishifter_kernel::state::TimelineState,
    project_path: Option<&Path>,
) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Some(path) = project_path {
        paths.push(path.to_path_buf());
    }
    for clip in &timeline.clips {
        if let Some(path) = clip.source_path.as_deref() {
            paths.push(PathBuf::from(path));
        }
        for take in &clip.takes {
            if let Some(path) = take.source_path.as_deref() {
                paths.push(PathBuf::from(path));
            }
        }
        if let Some(take) = &clip.midi_take {
            if !take.source_path.trim().is_empty() {
                paths.push(PathBuf::from(&take.source_path));
            }
        }
    }
    paths
        .into_iter()
        .filter_map(|path| canonical_candidate(&path_string(&path)).ok())
        .map(ResolvedPath::into_io)
        .collect()
}

pub fn protected_paths(state: &dyn EditorHost) -> Vec<PathBuf> {
    let project_path = state
        .project()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .path
        .clone()
        .map(PathBuf::from);
    let timeline = state
        .timeline()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    protected_paths_from_timeline(&timeline, project_path.as_deref())
}

fn same_path(left: &Path, right: &Path) -> bool {
    let left_text = path_string(left);
    let right_text = path_string(right);
    #[cfg(windows)]
    {
        left_text.eq_ignore_ascii_case(&right_text)
    }
    #[cfg(not(windows))]
    {
        left_text == right_text
    }
}

fn ensure_not_protected_paths(candidate: &Path, protected: &[PathBuf]) -> Result<(), Failure> {
    for path in protected {
        if same_path(path, candidate) {
            return Err(Failure::new(
                McpErrorCode::McpOverwriteDenied.as_str(),
                format!(
                    "MCP refuses to overwrite the active project or a source media file: '{}'",
                    path_string(candidate)
                ),
            )
            .with_details(json!({
                "path": path_string(candidate),
                "reason": "protected_active_project_or_source_media"
            })));
        }
    }
    Ok(())
}

pub fn ensure_not_protected(state: &dyn EditorHost, candidate: &Path) -> Result<(), Failure> {
    ensure_not_protected_paths(candidate, &protected_paths(state))
}

fn path_not_allowed_roots(candidate: &Path, label: &str, roots: &[PathBuf]) -> Failure {
    let roots: Vec<String> = roots.iter().map(|root| path_string(root)).collect();
    Failure::new(
        McpErrorCode::McpPathNotAllowed.as_str(),
        format!(
            "{label} '{}' is outside the user-authorized MCP file roots",
            path_string(candidate)
        ),
    )
    .with_details(json!({
        "path": path_string(candidate),
        "allowed_roots": roots,
        "next_action": "Ask the user to add this folder under Options > Agent MCP > Allowed folders, or choose a path inside an allowed root."
    }))
}

/// The pure, permission-only half of output validation. It never creates a
/// directory or writes a byte; callers that need the side effect call
/// `ensure_allowed_output` after this check.
#[allow(clippy::too_many_arguments)]
fn validate_output_candidate_inner(
    candidate: &ResolvedPath,
    label: &str,
    requested_overwrite: bool,
    allowed: bool,
    allowed_roots: &[PathBuf],
    protected: &[PathBuf],
    allow_overwrite: bool,
    create_parent: bool,
) -> Result<(), Failure> {
    if !allowed {
        return Err(path_not_allowed_roots(candidate.io(), label, allowed_roots));
    }
    ensure_not_protected_paths(candidate.io(), protected)?;
    if let Ok(metadata) = fs::symlink_metadata(candidate.io()) {
        if is_reparse_point(&metadata) {
            return Err(path_not_allowed_roots(candidate.io(), label, allowed_roots));
        }
        if metadata.is_dir() {
            return Err(Failure::new(
                McpErrorCode::InvalidArgument.as_str(),
                format!("{label} must be a file path, not a directory"),
            ));
        }
        if !requested_overwrite {
            return Err(Failure::new(
                McpErrorCode::McpOverwriteDenied.as_str(),
                format!("{label} already exists; enable overwrite or choose a new path"),
            )
            .with_details(json!({
                "path": candidate.display(),
                "reason": "target_exists",
                "overwrite": false
            })));
        }
        if !allow_overwrite {
            return Err(Failure::new(
                McpErrorCode::McpOverwriteDenied.as_str(),
                "overwriting existing files is disabled in Options > Agent MCP",
            )
            .with_details(json!({
                "path": candidate.display(),
                "reason": "allow_overwrite_permission_disabled"
            })));
        }
    }
    if create_parent {
        if let Some(parent) = candidate.io().parent() {
            fs::create_dir_all(parent).map_err(|error| {
                Failure::new(
                    McpErrorCode::IoError.as_str(),
                    format!(
                        "cannot create output directory '{}': {error}",
                        path_string(parent)
                    ),
                )
            })?;
            reject_symlink_metadata(parent)?;
        }
    }
    Ok(())
}

/// Run the authorization, protection, overwrite and directory-creation checks
/// for an already-canonical output candidate.
fn validate_output_candidate(
    state: &dyn EditorHost,
    control: &McpControl,
    candidate: &ResolvedPath,
    label: &str,
    requested_overwrite: bool,
) -> Result<(), Failure> {
    let allowed = is_allowed(control, candidate.io())?.is_some();
    let roots = read_allowed_roots(control)?;
    let protected = protected_paths(state);
    validate_output_candidate_inner(
        candidate,
        label,
        requested_overwrite,
        allowed,
        &roots,
        &protected,
        control.permissions_snapshot().allow_overwrite,
        true,
    )
}

pub fn ensure_allowed_output(
    state: &dyn EditorHost,
    control: &McpControl,
    raw: &str,
    label: &str,
    requested_overwrite: bool,
) -> Result<ResolvedPath, Failure> {
    let candidate = canonical_candidate(raw)?;
    validate_output_candidate(state, control, &candidate, label, requested_overwrite)?;
    Ok(candidate)
}

/// Validate a directory explicitly chosen by the user in the App settings dialog.
///
/// Selecting a folder is the user action that grants access, so this deliberately
/// does not require the path to already sit inside an authorized root. All other
/// checks (absolute path, traversal, symlink/reparse, ADS/device names, directory
/// creation) stay identical to `ensure_allowed_directory`.
pub fn authorize_user_directory(raw: &str) -> Result<ResolvedPath, Failure> {
    let candidate = canonical_candidate(raw)?;
    fs::create_dir_all(candidate.io()).map_err(|error| {
        Failure::new(
            McpErrorCode::IoError.as_str(),
            format!("cannot create directory '{}': {error}", candidate.display()),
        )
    })?;
    reject_symlink_metadata(candidate.io())?;
    if !candidate.io().is_dir() {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "allowed folder must be a directory",
        ));
    }
    Ok(candidate)
}

pub fn ensure_allowed_directory(
    control: &McpControl,
    raw: &str,
    label: &str,
) -> Result<ResolvedPath, Failure> {
    let candidate = canonical_candidate(raw)?;
    if is_allowed(control, candidate.io())?.is_none() {
        return Err(path_not_allowed(control, candidate.io(), label));
    }
    fs::create_dir_all(candidate.io()).map_err(|error| {
        Failure::new(
            McpErrorCode::IoError.as_str(),
            format!("cannot create directory '{}': {error}", candidate.display()),
        )
    })?;
    reject_symlink_metadata(candidate.io())?;
    if !candidate.io().is_dir() {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            format!("{label} must be a directory"),
        ));
    }
    Ok(candidate)
}

/// Pure output authorization check for the read-only export planner.
pub fn check_allowed_output(
    permissions: &McpPermissions,
    protected: &[PathBuf],
    raw: &str,
    label: &str,
    requested_overwrite: bool,
) -> Result<ResolvedPath, Failure> {
    let candidate = canonical_candidate(raw)?;
    let write_roots = allowed_roots_for_permissions(permissions);
    let allowed = is_allowed_in_roots(&write_roots, candidate.io());
    let error_roots = read_allowed_roots_for_permissions(permissions);
    validate_output_candidate_inner(
        &candidate,
        label,
        requested_overwrite,
        allowed,
        &error_roots,
        protected,
        permissions.allow_overwrite,
        false,
    )?;
    Ok(candidate)
}

/// Pure directory authorization check for the read-only export planner.
pub fn check_allowed_directory(
    permissions: &McpPermissions,
    raw: &str,
    label: &str,
) -> Result<ResolvedPath, Failure> {
    let candidate = canonical_candidate(raw)?;
    let write_roots = allowed_roots_for_permissions(permissions);
    if !is_allowed_in_roots(&write_roots, candidate.io()) {
        return Err(path_not_allowed_roots(
            candidate.io(),
            label,
            &read_allowed_roots_for_permissions(permissions),
        ));
    }
    if let Ok(metadata) = fs::symlink_metadata(candidate.io()) {
        if is_reparse_point(&metadata) {
            return Err(path_not_allowed_roots(
                candidate.io(),
                label,
                &read_allowed_roots_for_permissions(permissions),
            ));
        }
        if !metadata.is_dir() {
            return Err(Failure::new(
                McpErrorCode::InvalidArgument.as_str(),
                format!("{label} must be a directory"),
            ));
        }
    }
    Ok(candidate)
}

pub fn sha256_bytes(bytes: &[u8]) -> String {
    hifishifter_mcp::voicebank::sha256_bytes(bytes)
}

pub fn file_length_and_sha(file: &mut fs::File) -> Result<(u64, String), Failure> {
    file.seek(SeekFrom::Start(0))
        .map_err(|error| Failure::new(McpErrorCode::IoError.as_str(), error.to_string()))?;
    let mut hasher = sha2::Sha256::new();
    use sha2::Digest;
    let mut buffer = [0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|error| Failure::new(McpErrorCode::IoError.as_str(), error.to_string()))?;
        if read == 0 {
            break;
        }
        total += read as u64;
        hasher.update(&buffer[..read]);
    }
    Ok((total, format!("{:x}", hasher.finalize())))
}

/// Write bytes atomically to an already-authorized target. The temporary file is
/// in the same directory and the caller's overwrite decision is enforced at
/// publication time (`persist_noclobber` for false).
pub fn write_bytes_atomic(
    state: &dyn EditorHost,
    control: &McpControl,
    raw: &str,
    label: &str,
    bytes: &[u8],
    overwrite: bool,
) -> Result<(ResolvedPath, u64, String), Failure> {
    let target = ensure_allowed_output(state, control, raw, label, overwrite)?;
    write_bytes_atomic_resolved(state, control, &target, label, bytes, overwrite)
}

/// Write to a path that already passed [`ensure_allowed_output`].
///
/// Unlike [`write_bytes_atomic`] this never re-runs `check_raw_path_syntax`
/// on the path: the canonical `io` form on Windows carries the `\\?\` prefix and
/// must not be treated as caller input. Authorization, protection and the
/// overwrite contract are still re-checked before publishing.
pub fn write_bytes_atomic_resolved(
    state: &dyn EditorHost,
    control: &McpControl,
    target: &ResolvedPath,
    label: &str,
    bytes: &[u8],
    overwrite: bool,
) -> Result<(ResolvedPath, u64, String), Failure> {
    validate_output_candidate(state, control, target, label, overwrite)?;
    let parent = target.io().parent().ok_or_else(|| {
        Failure::new(
            McpErrorCode::SaveFailed.as_str(),
            "output path has no parent",
        )
    })?;
    let mut temp = tempfile::NamedTempFile::new_in(parent)
        .map_err(|error| Failure::new(McpErrorCode::SaveFailed.as_str(), error.to_string()))?;
    temp.write_all(bytes)
        .map_err(|error| Failure::new(McpErrorCode::SaveFailed.as_str(), error.to_string()))?;
    temp.as_file()
        .sync_all()
        .map_err(|error| Failure::new(McpErrorCode::SaveFailed.as_str(), error.to_string()))?;
    let sha = sha256_bytes(bytes);
    ensure_not_protected(state, target.io())?;
    if overwrite {
        temp.persist(target.io()).map_err(|error| {
            Failure::new(McpErrorCode::SaveFailed.as_str(), error.error.to_string())
        })?;
    } else {
        temp.persist_noclobber(target.io()).map_err(|error| {
            Failure::new(
                McpErrorCode::McpOverwriteDenied.as_str(),
                error.error.to_string(),
            )
            .with_details(
                json!({ "path": target.display(), "reason": "target_appeared_before_publish" }),
            )
        })?;
    }
    let _ = control;
    Ok((target.clone(), bytes.len() as u64, sha))
}

/// Publish a same-directory temporary file after flushing it. Returns the
/// already-computed length and SHA so callers never race a post-publish reread.
pub fn publish_temp_path(
    state: &dyn EditorHost,
    target: &Path,
    temp: tempfile::TempPath,
    overwrite: bool,
) -> Result<(), Failure> {
    ensure_not_protected(state, target)?;
    if target.exists() && !overwrite {
        return Err(Failure::new(
            McpErrorCode::McpOverwriteDenied.as_str(),
            format!(
                "'{}' appeared before publish; refusing to overwrite",
                path_string(target)
            ),
        ));
    }
    if overwrite {
        temp.persist(target).map_err(|error| {
            Failure::new(McpErrorCode::SaveFailed.as_str(), error.error.to_string())
        })?;
    } else {
        // Hard-link publication is atomic and refuses an existing target on both
        // Unix and NTFS; the temporary path is then removed.
        let temp_path = temp.to_path_buf();
        fs::hard_link(&temp_path, target).map_err(|error| {
            Failure::new(McpErrorCode::SaveFailed.as_str(), error.to_string()).with_details(
                json!({ "path": path_string(target), "reason": "publish_no_clobber_failed" }),
            )
        })?;
        drop(temp);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_only_roots_are_readable_but_not_writable() {
        let dir = tempfile::tempdir().unwrap();
        let writable = dir.path().join("writable");
        let readonly = dir.path().join("readonly");
        std::fs::create_dir_all(&writable).unwrap();
        std::fs::create_dir_all(&readonly).unwrap();
        let control = McpControl::default();
        control.set_permissions(crate::McpPermissions {
            file_roots: vec![writable.clone()],
            read_only_roots: vec![readonly.clone()],
            ..Default::default()
        });
        let readonly_file = readonly.join("a.wav");
        std::fs::write(&readonly_file, b"x").unwrap();
        assert!(is_allowed_read(&control, &readonly_file).unwrap().is_some());
        assert!(is_allowed(&control, &readonly_file).unwrap().is_none());
        let writable_file = writable.join("b.wav");
        std::fs::write(&writable_file, b"x").unwrap();
        assert!(is_allowed(&control, &writable_file).unwrap().is_some());
    }

    #[cfg(windows)]
    #[test]
    fn boundary_accepts_mixed_separators_on_windows() {
        let root = Path::new("D:/work/out");
        let candidate = Path::new("D:\\work\\out\\file.wav");
        assert!(path_boundary_contains(root, candidate));
        assert!(!path_boundary_contains(
            root,
            Path::new("D:\\work\\output\\file.wav")
        ));
    }

    fn authorized_state(root: &Path) -> (crate::document::DocumentRuntime, McpControl) {
        let state = crate::document::DocumentRuntime::default();
        let control = McpControl::default();
        control.set_permissions(crate::McpPermissions {
            allow_overwrite: true,
            file_roots: vec![root.to_path_buf()],
            ..Default::default()
        });
        (state, control)
    }

    /// A path returned by ensure_allowed_output must be writable through the
    /// resolved entry without re-running the raw-input syntax check. On Windows
    /// its canonical form carries the verbatim prefix and the old round-trip
    /// rejected it as verbatim_prefix (R2-02).
    #[test]
    fn resolved_write_entry_accepts_an_already_authorized_path() {
        let dir = tempfile::tempdir().unwrap();
        let (state, control) = authorized_state(dir.path());
        let raw = dir.path().join("out.txt").to_string_lossy().to_string();
        let resolved = ensure_allowed_output(&state, &control, &raw, "output", false).unwrap();
        assert!(!resolved.display().contains("\\\\?\\"));
        let (written, bytes, _) =
            write_bytes_atomic_resolved(&state, &control, &resolved, "output", b"x", true).unwrap();
        assert_eq!(written.io(), resolved.io());
        assert_eq!(bytes, 1);
        assert_eq!(std::fs::read(resolved.io()).unwrap(), b"x");
    }

    #[cfg(windows)]
    #[test]
    fn canonical_paths_are_not_fed_back_through_raw_syntax_checks() {
        let dir = tempfile::tempdir().unwrap();
        let (state, control) = authorized_state(dir.path());
        let raw = dir.path().join("out.txt").to_string_lossy().to_string();
        let resolved = ensure_allowed_output(&state, &control, &raw, "output", false).unwrap();
        // Sanity: the canonical io path really does carry the verbatim prefix.
        assert!(resolved.io().to_string_lossy().starts_with(r"\\?\"));
        // Re-feeding that canonical string as if it were caller input is the bug.
        let failure = write_bytes_atomic(
            &state,
            &control,
            &resolved.io().to_string_lossy(),
            "output",
            b"x",
            true,
        )
        .unwrap_err();
        assert_eq!(failure.code, "MCP_PATH_NOT_ALLOWED");
        assert_eq!(
            failure
                .details
                .as_ref()
                .and_then(|d| d.get("reason"))
                .and_then(|v| v.as_str()),
            Some("verbatim_prefix")
        );
        // The resolved entry is the supported way to write the same target.
        write_bytes_atomic_resolved(&state, &control, &resolved, "output", b"x", true).unwrap();
        assert_eq!(std::fs::read(resolved.io()).unwrap(), b"x");
    }
}
