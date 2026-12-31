//! Lifecycle tests for the stdio bridge's discovery-lease watchdog.
//!
//! The bridge is spawned by the MCP client, so stdin stays open even after the
//! HiFiShifter server it proxies has gone away. These tests keep the stdin
//! side of a duplex stream alive and prove that the bridge exits once the
//! lease it was resolved from (or its bound plug-in target) disappears.

use hifishifter_mcp::{
    discovery::{self, InstanceDocument, InstanceKind, InstanceRecord},
    stdio::{proxy_stdio_streams_with_watch, LeaseWatchdog},
};
use std::{
    path::{Path, PathBuf},
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::task::JoinHandle;

const ENDPOINT: &str = "http://127.0.0.1:9/mcp";
const POLL: Duration = Duration::from_millis(10);

struct TempRegistry(PathBuf);

impl TempRegistry {
    fn new(tag: &str) -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "hfs_mcp_stdio_lifecycle_{tag}_{}_{nonce}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create temp registry");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempRegistry {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn record(
    instance_id: &str,
    endpoint: &str,
    kind: InstanceKind,
    target_id: Option<&str>,
) -> InstanceRecord {
    InstanceRecord {
        instance_id: instance_id.into(),
        pid: std::process::id(),
        endpoint: endpoint.into(),
        port: 9,
        project_name: "Lifecycle test".into(),
        project_path: None,
        updated_at_unix_ms: discovery::now_unix_ms(),
        auth_token: None,
        handshake: "hifishifter-mcp-v1".into(),
        lease_ttl_ms: 45_000,
        kind,
        documents: target_id
            .map(|target_id| InstanceDocument {
                target_id: target_id.into(),
                name: "Lifecycle document".into(),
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

fn watchdog(dir: &Path, grace: Duration) -> LeaseWatchdog {
    LeaseWatchdog::new(dir).with_timing(POLL, grace)
}

fn spawn_bridge(
    watchdog: LeaseWatchdog,
    target_id: Option<&'static str>,
) -> (JoinHandle<Result<(), String>>, tokio::io::DuplexStream) {
    let (reader, stdin) = tokio::io::duplex(4096);
    let handle = tokio::spawn(async move {
        let mut output = Vec::new();
        proxy_stdio_streams_with_watch(
            ENDPOINT,
            None,
            target_id,
            None,
            Some(watchdog),
            reader,
            &mut output,
        )
        .await
    });
    (handle, stdin)
}

async fn expect_exit(mut handle: JoinHandle<Result<(), String>>) {
    // 显式丢弃 `()` 结果：clippy 的 let_unit_value 在 -D warnings 下会拒绝 let 绑定。
    tokio::time::timeout(Duration::from_secs(3), &mut handle)
        .await
        .expect("bridge must exit once its server lease is gone")
        .expect("bridge task join")
        .expect("bridge result");
}

#[tokio::test]
async fn bridge_exits_after_lease_removal_while_stdin_stays_open() {
    let dir = TempRegistry::new("removed");
    discovery::write_instance_record(
        dir.path(),
        &record("app-1", ENDPOINT, InstanceKind::App, None),
    )
    .unwrap();
    let (mut handle, _stdin) = spawn_bridge(watchdog(dir.path(), Duration::from_millis(150)), None);

    assert!(
        tokio::time::timeout(Duration::from_millis(450), &mut handle)
            .await
            .is_err(),
        "a fresh lease must keep the bridge alive although stdin is still open"
    );

    discovery::remove_instance_record(dir.path(), "app-1");
    expect_exit(handle).await;
}

#[tokio::test]
async fn bridge_exits_when_its_bound_plugin_target_disappears_from_the_lease() {
    let dir = TempRegistry::new("target");
    discovery::write_instance_record(
        dir.path(),
        &record("hub-1", ENDPOINT, InstanceKind::PluginHost, Some("doc:1:7")),
    )
    .unwrap();
    let (mut handle, _stdin) = spawn_bridge(
        watchdog(dir.path(), Duration::from_millis(150)),
        Some("doc:1:7"),
    );

    assert!(
        tokio::time::timeout(Duration::from_millis(450), &mut handle)
            .await
            .is_err(),
        "a lease that still lists the bound target must keep the bridge alive"
    );

    // The Hub and its lease remain alive, but the document target was closed.
    discovery::write_instance_record(
        dir.path(),
        &record("hub-1", ENDPOINT, InstanceKind::PluginHost, None),
    )
    .unwrap();
    expect_exit(handle).await;
}

#[tokio::test]
async fn bridge_waits_its_grace_and_recovers_when_the_lease_returns() {
    let dir = TempRegistry::new("grace");
    discovery::write_instance_record(
        dir.path(),
        &record("app-1", ENDPOINT, InstanceKind::App, None),
    )
    .unwrap();
    let (handle, _stdin) = spawn_bridge(watchdog(dir.path(), Duration::from_secs(1)), None);
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(
        !handle.is_finished(),
        "fresh lease must keep the bridge running"
    );

    discovery::remove_instance_record(dir.path(), "app-1");
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(
        !handle.is_finished(),
        "bridge must wait its grace period before exiting"
    );

    discovery::write_instance_record(
        dir.path(),
        &record("app-1", ENDPOINT, InstanceKind::App, None),
    )
    .unwrap();
    tokio::time::sleep(Duration::from_millis(1_200)).await;
    assert!(
        !handle.is_finished(),
        "a returning lease must reset the exit timer"
    );

    discovery::remove_instance_record(dir.path(), "app-1");
    expect_exit(handle).await;
}

#[tokio::test]
async fn bridge_exits_for_a_stale_lease_or_a_dead_owner_pid() {
    let dead_dir = TempRegistry::new("dead_pid");
    let mut dead = record("app-dead", ENDPOINT, InstanceKind::App, None);
    dead.pid = 0;
    discovery::write_instance_record(dead_dir.path(), &dead).unwrap();
    let (handle, _stdin) =
        spawn_bridge(watchdog(dead_dir.path(), Duration::from_millis(150)), None);
    expect_exit(handle).await;

    let stale_dir = TempRegistry::new("stale");
    let mut stale = record("app-stale", ENDPOINT, InstanceKind::App, None);
    stale.updated_at_unix_ms = discovery::now_unix_ms().saturating_sub(120_000);
    discovery::write_instance_record(stale_dir.path(), &stale).unwrap();
    let (handle, _stdin) =
        spawn_bridge(watchdog(stale_dir.path(), Duration::from_millis(150)), None);
    expect_exit(handle).await;
}

#[tokio::test]
async fn bridge_does_not_mistake_an_unrelated_lease_for_its_server() {
    let dir = TempRegistry::new("unrelated");
    discovery::write_instance_record(
        dir.path(),
        &record(
            "other-app",
            "http://127.0.0.1:8/mcp",
            InstanceKind::App,
            None,
        ),
    )
    .unwrap();
    let (handle, _stdin) = spawn_bridge(watchdog(dir.path(), Duration::from_millis(150)), None);
    expect_exit(handle).await;
}
