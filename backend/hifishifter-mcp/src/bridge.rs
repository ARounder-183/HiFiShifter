//! stdio bridge CLI shared by the App compatibility entrypoint and the
//! standalone `hfs-mcp-bridge` binary shipped with the plug-in.
//!
//! The resolver reads protected per-user discovery leases; it never reads a
//! token from the command line or a URL query parameter.

use std::path::Path;
use std::time::Duration;

/// CLI entrypoint for
/// `HiFiShifter --mcp-stdio [--mcp-url=<url>] [--mcp-project=<path_or_name>] [--mcp-token-file=<path>]`
/// and `HiFiShifter --mcp-stdio --mcp-target=<target_id>` for a live plug-in document.
pub fn run_stdio_cli(args: &[String], registry_dir: Option<&Path>) -> Result<(), String> {
    let resolved = resolve_mcp_stdio_endpoint(args, registry_dir)?;
    let exit_grace = exit_grace_override(args)?;
    // Only the "follow the unique plug-in target" selector may re-resolve
    // after a host restart; an explicit --mcp-target stays pinned.
    let reconnect: Option<crate::stdio::ReconnectResolver> = if resolved.follow_plugin_target {
        let args_owned = args.to_vec();
        let dir_owned = registry_dir.map(std::path::Path::to_path_buf);
        Some(std::sync::Arc::new(
            move || -> Result<crate::stdio::ReconnectTarget, String> {
                let next = resolve_mcp_stdio_endpoint(&args_owned, dir_owned.as_deref())?;
                Ok(crate::stdio::ReconnectTarget {
                    endpoint: next.endpoint,
                    auth_token: next.auth_token,
                    target_id: next.target_id,
                })
            },
        ))
    } else {
        None
    };
    let lease_watch = lease_watch_for(&resolved, registry_dir, exit_grace);
    crate::stdio::run_blocking_stdio_bridge_with_watch(
        &resolved.endpoint,
        resolved.auth_token.as_deref(),
        resolved.target_id.as_deref(),
        reconnect,
        lease_watch,
    )
}

/// Watch the discovery lease that the endpoint was resolved from. An explicit
/// `--mcp-url` has no lease of its own; it gets a watchdog only when a live
/// HiFiShifter lease already advertises that exact endpoint, otherwise there
/// would be nothing to observe and the bridge must keep waiting on stdin.
fn lease_watch_for(
    resolved: &crate::discovery::ResolvedEndpoint,
    registry_dir: Option<&Path>,
    exit_grace: Option<Duration>,
) -> Option<crate::stdio::LeaseWatchdog> {
    let registry_dir = registry_dir?;
    let has_lease = resolved.instance_id.is_some()
        || crate::discovery::live_lease_advertises(
            registry_dir,
            &resolved.endpoint,
            resolved.target_id.as_deref(),
        );
    has_lease.then(|| {
        let watch = crate::stdio::LeaseWatchdog::new(registry_dir);
        match exit_grace {
            Some(grace) => watch.with_timing(crate::stdio::LEASE_POLL_INTERVAL, grace),
            None => watch,
        }
    })
}

/// Optional `--mcp-exit-grace=<seconds>` override for the lease watchdog's
/// grace period. `0` exits as soon as the lease disappears.
fn exit_grace_override(args: &[String]) -> Result<Option<Duration>, String> {
    let mut value = None;
    for arg in args {
        let Some(raw) = arg.strip_prefix("--mcp-exit-grace=") else {
            continue;
        };
        if value.is_some() {
            return Err("--mcp-exit-grace may only be given once".into());
        }
        let seconds: u64 = raw.trim().parse().map_err(|_| {
            "--mcp-exit-grace requires a whole number of seconds (0..=86400)".to_owned()
        })?;
        if seconds > 86_400 {
            return Err("--mcp-exit-grace must be between 0 and 86400 seconds".into());
        }
        value = Some(Duration::from_secs(seconds));
    }
    Ok(value)
}

/// Resolve the stdio bridge endpoint from the command-line flags.
///
/// Without `--mcp-target` this only considers standalone App leases (the old
/// behaviour) and never a plug-in host Hub. `--mcp-target` only considers
/// plug-in host documents and never falls back to an App or another target.
pub fn resolve_mcp_stdio_endpoint(
    args: &[String],
    registry_dir: Option<&Path>,
) -> Result<crate::discovery::ResolvedEndpoint, String> {
    let explicit_url = args
        .iter()
        .find_map(|a| a.strip_prefix("--mcp-url="))
        .map(str::trim);
    let project_filter = args
        .iter()
        .find_map(|a| a.strip_prefix("--mcp-project="))
        .map(str::trim);
    let target_id = match args.iter().find_map(|a| a.strip_prefix("--mcp-target=")) {
        Some(value) if value.trim().is_empty() => {
            return Err("--mcp-target requires a non-empty target_id".into())
        }
        Some(value) => Some(value.trim()),
        None => None,
    };
    let token_file = args
        .iter()
        .find_map(|a| a.strip_prefix("--mcp-token-file="))
        .map(str::trim);
    let plugin_selector = args.iter().any(|a| a == "--mcp-plugin");
    if let Some(target_id) = target_id {
        if project_filter.is_some() {
            return Err(
                "--mcp-target cannot be combined with --mcp-project: plug-in targets are documents, not App projects"
                    .into(),
            );
        }
        if explicit_url.is_some() {
            return Err(
                "--mcp-target cannot be combined with --mcp-url: the target lease supplies the endpoint"
                    .into(),
            );
        }
        if token_file.is_some() {
            return Err(
                "--mcp-target cannot be combined with --mcp-token-file: the target lease supplies the token"
                    .into(),
            );
        }
        return if plugin_selector {
            crate::discovery::resolve_instance_for_plugin(registry_dir, Some(target_id))
        } else {
            crate::discovery::resolve_instance_for_target(registry_dir, target_id)
        };
    }
    if plugin_selector {
        if project_filter.is_some() {
            return Err(
                "--mcp-plugin cannot be combined with --mcp-project: plug-in targets are documents, not App projects"
                    .into(),
            );
        }
        if explicit_url.is_some() {
            return Err(
                "--mcp-plugin cannot be combined with --mcp-url: the plug-in host lease supplies the endpoint"
                    .into(),
            );
        }
        if token_file.is_some() {
            return Err(
                "--mcp-plugin cannot be combined with --mcp-token-file: the plug-in host lease supplies the token"
                    .into(),
            );
        }
        return crate::discovery::resolve_instance_for_plugin(registry_dir, None);
    }
    let explicit_token = match token_file {
        Some(path) => Some(
            std::fs::read_to_string(path)
                .map_err(|error| format!("cannot read MCP token file '{path}': {error}"))?
                .trim()
                .to_owned(),
        ),
        None => None,
    };
    crate::discovery::resolve_instance(
        registry_dir,
        explicit_url,
        explicit_token.as_deref(),
        project_filter,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::{self, InstanceDocument, InstanceKind, InstanceRecord};

    fn registry(tag: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("hfs_mcp_stdio_cli_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create registry");
        dir
    }

    fn record(
        instance_id: &str,
        port: u16,
        kind: InstanceKind,
        target_id: Option<&str>,
    ) -> InstanceRecord {
        InstanceRecord {
            instance_id: instance_id.into(),
            pid: std::process::id(),
            endpoint: format!("http://127.0.0.1:{port}/mcp"),
            port,
            project_name: "Song".into(),
            project_path: None,
            updated_at_unix_ms: discovery::now_unix_ms(),
            auth_token: Some(format!("token-{instance_id}")),
            handshake: "hifishifter-mcp-v1".into(),
            lease_ttl_ms: 45_000,
            kind,
            documents: target_id
                .map(|target_id| InstanceDocument {
                    target_id: target_id.into(),
                    name: "HiFiShifter document 7".into(),
                    kind: "ara-document".into(),
                    host_kind: "native".into(),
                    revision: Some("r1".into()),
                    view_attached: true,
                })
                .into_iter()
                .collect(),
            host: (kind == InstanceKind::PluginHost).then(|| "Test Host 1.0".to_owned()),
            app_executable: None,
        }
    }

    fn args(extra: &[&str]) -> Vec<String> {
        std::iter::once("HiFiShifter".to_owned())
            .chain(std::iter::once("--mcp-stdio".to_owned()))
            .chain(extra.iter().map(|value| (*value).to_owned()))
            .collect()
    }

    #[test]
    fn mcp_target_requires_its_own_flags_and_never_falls_back_to_app() {
        let dir = registry("target");
        discovery::write_instance_record(&dir, &record("app-1", 42001, InstanceKind::App, None))
            .unwrap();
        discovery::write_instance_record(
            &dir,
            &record("plugin-1", 42002, InstanceKind::PluginHost, Some("doc:1:7")),
        )
        .unwrap();

        // No target: the legacy App surface only.
        let resolved = resolve_mcp_stdio_endpoint(&args(&[]), Some(&dir)).unwrap();
        assert_eq!(resolved.endpoint, "http://127.0.0.1:42001/mcp");

        // Explicit target: the plug-in host document and its lease token.
        let resolved =
            resolve_mcp_stdio_endpoint(&args(&["--mcp-target=doc:1:7"]), Some(&dir)).unwrap();
        assert_eq!(resolved.endpoint, "http://127.0.0.1:42002/mcp");
        assert_eq!(resolved.auth_token.as_deref(), Some("token-plugin-1"));

        for extra in [
            vec!["--mcp-target=doc:1:7", "--mcp-project=Song"],
            vec!["--mcp-target=doc:1:7", "--mcp-url=http://127.0.0.1:9/mcp"],
            vec!["--mcp-target=doc:1:7", "--mcp-token-file=nope.txt"],
            vec!["--mcp-target="],
        ] {
            let error = resolve_mcp_stdio_endpoint(&args(&extra), Some(&dir)).unwrap_err();
            assert!(error.contains("--mcp-target"), "{error}");
        }

        // A missing target lists what exists but never falls back.
        let error =
            resolve_mcp_stdio_endpoint(&args(&["--mcp-target=doc:1:99"]), Some(&dir)).unwrap_err();
        assert!(error.contains("doc:1:7"), "{error}");
        assert!(error.contains("doc:1:99"), "{error}");
        assert!(error.contains("no fallback"), "{error}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mcp_plugin_selector_follows_the_unique_plugin_target_and_never_the_app() {
        let dir = registry("plugin_selector");
        discovery::write_instance_record(&dir, &record("app-1", 42010, InstanceKind::App, None))
            .unwrap();

        // With no plug-in host the selector must not fall back to the App lease.
        let error = resolve_mcp_stdio_endpoint(&args(&["--mcp-plugin"]), Some(&dir)).unwrap_err();
        assert!(error.contains("plug-in"), "{error}");
        assert!(error.contains("never falls back to the App"), "{error}");

        discovery::write_instance_record(
            &dir,
            &record("plugin-1", 42011, InstanceKind::PluginHost, Some("doc:1:7")),
        )
        .unwrap();
        let resolved = resolve_mcp_stdio_endpoint(&args(&["--mcp-plugin"]), Some(&dir)).unwrap();
        assert_eq!(resolved.endpoint, "http://127.0.0.1:42011/mcp");
        assert_eq!(resolved.auth_token.as_deref(), Some("token-plugin-1"));
        assert_eq!(resolved.target_id.as_deref(), Some("doc:1:7"));
        assert!(resolved.follow_plugin_target);

        // --mcp-plugin + --mcp-target stays an exact, pinned selection.
        let pinned = resolve_mcp_stdio_endpoint(
            &args(&["--mcp-plugin", "--mcp-target=doc:1:7"]),
            Some(&dir),
        )
        .unwrap();
        assert_eq!(pinned.endpoint, "http://127.0.0.1:42011/mcp");
        assert_eq!(pinned.target_id.as_deref(), Some("doc:1:7"));
        assert!(!pinned.follow_plugin_target);

        for extra in [
            vec!["--mcp-plugin", "--mcp-project=Song"],
            vec!["--mcp-plugin", "--mcp-url=http://127.0.0.1:9/mcp"],
            vec!["--mcp-plugin", "--mcp-token-file=nope.txt"],
        ] {
            let error = resolve_mcp_stdio_endpoint(&args(&extra), Some(&dir)).unwrap_err();
            assert!(error.contains("--mcp-plugin"), "{error}");
        }

        // Two targets on the same host -> fail closed with candidates.
        discovery::write_instance_record(
            &dir,
            &record("plugin-1", 42011, InstanceKind::PluginHost, Some("doc:1:7")),
        )
        .unwrap();
        let two = InstanceRecord {
            documents: vec![
                InstanceDocument {
                    target_id: "doc:1:7".into(),
                    name: "A".into(),
                    kind: "ara-document".into(),
                    host_kind: "native".into(),
                    revision: None,
                    view_attached: true,
                },
                InstanceDocument {
                    target_id: "capture:1:9".into(),
                    name: "Capture 9".into(),
                    kind: "capture".into(),
                    host_kind: "capture".into(),
                    revision: None,
                    view_attached: true,
                },
            ],
            ..record("plugin-1", 42011, InstanceKind::PluginHost, Some("doc:1:7"))
        };
        discovery::write_instance_record(&dir, &two).unwrap();
        let error = resolve_mcp_stdio_endpoint(&args(&["--mcp-plugin"]), Some(&dir)).unwrap_err();
        assert!(error.contains("more than one target"), "{error}");
        assert!(error.contains("capture:1:9"), "{error}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mcp_stdio_without_target_only_selects_app_leases() {
        let dir = registry("app_only");
        discovery::write_instance_record(
            &dir,
            &record("plugin-1", 42003, InstanceKind::PluginHost, Some("doc:1:8")),
        )
        .unwrap();
        let error = resolve_mcp_stdio_endpoint(&args(&[]), Some(&dir)).unwrap_err();
        assert!(error.contains("--mcp-target"), "{error}");
        assert!(error.contains("doc:1:8"), "{error}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lease_resolved_endpoints_get_a_watchdog_but_unbacked_explicit_urls_do_not() {
        let dir = registry("watch");
        discovery::write_instance_record(&dir, &record("app-1", 42001, InstanceKind::App, None))
            .unwrap();

        let resolved = resolve_mcp_stdio_endpoint(&args(&[]), Some(&dir)).unwrap();
        assert!(lease_watch_for(&resolved, Some(&dir), None).is_some());
        assert!(lease_watch_for(&resolved, None, None).is_none());

        // An explicit URL only gets the watchdog when a live HiFiShifter lease
        // already advertises that exact endpoint; otherwise there is no lease
        // to observe and the bridge must keep waiting on stdin.
        let backed = resolve_mcp_stdio_endpoint(
            &args(&["--mcp-url=http://127.0.0.1:42001/mcp"]),
            Some(&dir),
        )
        .unwrap();
        assert!(lease_watch_for(&backed, Some(&dir), None).is_some());

        let unbacked = resolve_mcp_stdio_endpoint(
            &args(&["--mcp-url=http://127.0.0.1:42002/mcp"]),
            Some(&dir),
        )
        .unwrap();
        assert!(lease_watch_for(&unbacked, Some(&dir), None).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn exit_grace_flag_accepts_seconds_and_rejects_invalid_values() {
        assert_eq!(exit_grace_override(&args(&[])).unwrap(), None);
        assert_eq!(
            exit_grace_override(&args(&["--mcp-exit-grace=0"])).unwrap(),
            Some(Duration::from_secs(0))
        );
        assert_eq!(
            exit_grace_override(&args(&["--mcp-exit-grace=45"])).unwrap(),
            Some(Duration::from_secs(45))
        );
        for invalid in [
            "--mcp-exit-grace=abc",
            "--mcp-exit-grace=86401",
            "--mcp-exit-grace=",
        ] {
            assert!(exit_grace_override(&args(&[invalid])).is_err(), "{invalid}");
        }
        assert!(exit_grace_override(&args(&["--mcp-exit-grace=1", "--mcp-exit-grace=2"])).is_err());
    }
}
