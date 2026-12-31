//! End-to-end instance timing and slow preparation spans. No PCM or user paths.
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug)]
#[repr(u8)]
pub enum Stage {
    Component,
    AraBind,
    ViewRequested,
    Attached,
    Navigation,
    Bridge,
    React,
    Metadata,
}

pub(crate) struct StartupTrace {
    id: u64,
    started: Instant,
    stages: AtomicU64,
}
impl Default for StartupTrace {
    fn default() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            started: Instant::now(),
            stages: AtomicU64::new(0),
        }
    }
}
impl StartupTrace {
    pub(crate) fn mark(&self, stage: Stage, document: u64) {
        let bit = 1u64 << stage as u8;
        if self.stages.fetch_or(bit, Ordering::Relaxed) & bit != 0 {
            return;
        }
        // 【为什么是 debug】启动追踪是**排障读数**，不是事件：一次会话里每条实例
        // 各打一遍（现场 431 行），而默认档（Low = Warn）下它们把真正的故障盖住。
        //
        // 【为什么还要按 (阶段, 文档) 去重】REAPER 按 playback region 建实例，参考工程
        // 是 52 个 —— 同一阶段于是有 52 行，而它们回答的问题只有一个：**这一次加载到
        // 这个阶段花了多久**。第一行就是答案；其余 51 行只是把日志撑大。
        //
        // 【为什么不用 `log::debug!` + 自己记账】`emit_limited_key` 的 `format_args!`
        // 是惰性的：被限流吞掉时连字符串都不构造，而宿主线程上每一次分配都要算进
        // 那 70 ms 的实例创建里。
        hifishifter_kernel::log_limiter::emit_limited_key(
            log::Level::Debug,
            &format!("startup.{stage:?}.{document}"),
            format_args!(
                "[startup] pid={} startup={} doc={} stage={stage:?} elapsed_ms={} thread={:?}",
                std::process::id(),
                self.id,
                document,
                self.started.elapsed().as_millis(),
                std::thread::current().id()
            ),
        );
    }
}

pub(crate) struct Span {
    name: &'static str,
    document: u64,
    units: u64,
    start: Instant,
}
impl Span {
    pub(crate) fn new(name: &'static str, document: u64, units: u64) -> Self {
        Self {
            name,
            document,
            units,
            start: Instant::now(),
        }
    }
}
impl Drop for Span {
    fn drop(&mut self) {
        if self.start.elapsed() < Duration::from_millis(16) {
            return;
        }
        hifishifter_kernel::log_limiter::emit_limited_key(
            log::Level::Warn,
            &format!("slow.{}", self.name),
            format_args!(
                "[startup-work] pid={} doc={} phase={} units={} elapsed_ms={} thread={:?}",
                std::process::id(),
                self.document,
                self.name,
                self.units,
                self.start.elapsed().as_millis(),
                std::thread::current().id()
            ),
        );
    }
}
