//! End-to-end process-lifecycle regression: the bundled stdio bridge must
//! actually terminate (including its blocking stdin reader thread) when the
//! HiFiShifter lease it proxies disappears, even though its MCP client keeps
//! the stdin pipe open.

use hifishifter_mcp::discovery::{self, InstanceKind, InstanceRecord};
use std::{
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

fn temp_root(tag: &str) -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let root = std::env::temp_dir().join(format!(
        "hfs_mcp_bridge_lifecycle_{tag}_{}_{nonce}",
        std::process::id()
    ));
    std::fs::create_dir_all(&root).expect("create temp data root");
    root
}

fn registry_dir(root: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        root.join("HiFiShifter").join("mcp").join("instances")
    }
    #[cfg(target_os = "macos")]
    {
        root.join("Library")
            .join("Application Support")
            .join("HiFiShifter")
            .join("mcp")
            .join("instances")
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        root.join("HiFiShifter").join("mcp").join("instances")
    }
}

#[test]
fn bridge_process_exits_after_its_app_lease_disappears_while_stdin_stays_open() {
    let root = temp_root("lease_removed");
    let registry = registry_dir(&root);
    std::fs::create_dir_all(&registry).expect("create registry");
    let endpoint = "http://127.0.0.1:9/mcp";
    let record = InstanceRecord {
        instance_id: "app-lifecycle".into(),
        pid: std::process::id(),
        endpoint: endpoint.into(),
        port: 9,
        project_name: "Lifecycle test".into(),
        project_path: None,
        updated_at_unix_ms: discovery::now_unix_ms(),
        auth_token: None,
        handshake: "hifishifter-mcp-v1".into(),
        lease_ttl_ms: 45_000,
        kind: InstanceKind::App,
        documents: Vec::new(),
        host: None,
        app_executable: None,
    };
    discovery::write_instance_record(&registry, &record).expect("write lease");

    let mut child = Command::new(env!("CARGO_BIN_EXE_hfs-mcp-bridge"))
        .arg("--mcp-stdio")
        .arg("--mcp-exit-grace=1")
        .env("LOCALAPPDATA", &root)
        .env("HOME", &root)
        .env("XDG_DATA_HOME", &root)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn hfs-mcp-bridge");
    let stdin = child.stdin.take().expect("stdin pipe");
    std::thread::sleep(Duration::from_millis(600));
    assert!(
        child.try_wait().expect("poll bridge").is_none(),
        "bridge must be running while the resolved lease is fresh"
    );

    discovery::remove_instance_record(&registry, &record.instance_id);
    let deadline = Instant::now() + Duration::from_secs(8);
    let status = loop {
        if let Some(status) = child.try_wait().expect("poll bridge") {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            panic!("bridge process did not exit after its lease was removed");
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    assert!(status.success(), "bridge exit status: {status:?}");
    drop(stdin);
    let _ = std::fs::remove_dir_all(&root);
}
