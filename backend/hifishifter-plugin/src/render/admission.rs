//! 进程级的「重渲染」准入：同时在跑的整段合成有上界。
//!
//! # 为什么需要它
//!
//! 并发度由宿主决定，不由我们决定：REAPER 为每个 playback region 建一个插件实例，
//! 单轨 52 个 item 就是 52 个 renderer，而每个 renderer 都有自己的准备队列。于是
//! 「这一轮有多少个整段合成同时在跑」的答案是**实例数** —— 52 个 30 秒的神经合成
//! 同时开始，CPU 与显存一起被拉满，而单次需求的显式 PCM 额度也被乘上 52。
//!
//! `render::interleaved` 与「只按跨度计费」已经把**单次**需求压到几百 KB，所以准入
//! 是**安全阀**而不是主修：它保证「N 个实例同时醒着」不会变成「N 个整段合成同时跑」。
//!
//! # 为什么是 `try_acquire` + 有界自旋，而不是阻塞信号量
//!
//! 阻塞在**另一个线程的临界区**上是宿主线程的禁忌（`host::reentrancy` 的模块文档）。
//! 准备 worker 不是宿主线程，但把「永远等下去」写进一条会被 52 个实例共享的路径上，
//! 会得到一个**全序死锁**：所有 worker 都在等一个正在等别人的 worker。
//! 现在：先试一次，拿不到就按 2 ms 轮次退让一段时间；超时之后**照常渲染** ——
//! 正确性（这一段到底出不出声）永远高于「并发上界」这条良性指标。

use std::sync::atomic::{AtomicUsize, Ordering};

/// 同时在跑的「重渲染」上界。
///
/// 【为什么默认这么小】一次整段合成是秒级、单核接近满载的工作；4 条并发已经能吃满
/// 一台普通机器的可用核。`HFS_RENDER_CONCURRENCY` 可覆盖（1..=16）。
fn limit() -> usize {
    static LIMIT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        if let Some(value) = std::env::var("HFS_RENDER_CONCURRENCY")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
        {
            return value.clamp(1, 16);
        }
        let cores = std::thread::available_parallelism().map_or(2, |value| value.get());
        (cores / 2).clamp(1, 4)
    })
}

/// 进程级的准入计数器。
#[derive(Default)]
pub(crate) struct RenderAdmission {
    active: AtomicUsize,
}

impl RenderAdmission {
    /// 取一个名额（拿不到就做有界退让，超时后放行）。
    ///
    /// 返回的守卫在离开作用域时归还名额；`admitted == false` 表示这次是**超时放行**
    /// （读数里要能看见，否则「上界真的生效了吗」无从回答）。
    pub(crate) fn acquire(&self) -> AdmissionPermit<'_> {
        let ceiling = limit();
        // 有界自旋：最多等 2 s，之后照常渲染。
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        loop {
            let current = self.active.load(Ordering::Acquire);
            if current < ceiling
                && self
                    .active
                    .compare_exchange(current, current + 1, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            {
                return AdmissionPermit {
                    admission: self,
                    admitted: true,
                };
            }
            if std::time::Instant::now() >= deadline {
                return AdmissionPermit {
                    admission: self,
                    admitted: false,
                };
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }

    /// 当前在跑的重渲染数（诊断读数）。
    pub(crate) fn active(&self) -> usize {
        self.active.load(Ordering::Acquire)
    }

    /// 本进程的上界（诊断读数）。
    pub(crate) fn ceiling(&self) -> usize {
        limit()
    }
}

/// 一个已取到的名额。
pub(crate) struct AdmissionPermit<'a> {
    admission: &'a RenderAdmission,
    /// `false` = 超时放行（没有真的占到名额，因此也不归还）。
    admitted: bool,
}

impl AdmissionPermit<'_> {
    /// 这次是否真的在名额之内。
    pub(crate) fn admitted(&self) -> bool {
        self.admitted
    }
}

impl Drop for AdmissionPermit<'_> {
    fn drop(&mut self) {
        if self.admitted {
            self.admission.active.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// 进程级的唯一准入。
pub(crate) fn global_admission() -> &'static RenderAdmission {
    static ADMISSION: std::sync::OnceLock<RenderAdmission> = std::sync::OnceLock::new();
    ADMISSION.get_or_init(RenderAdmission::default)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **不变量：名额用尽时 `acquire` 仍然会返回（超时放行），绝不永久阻塞。**
    ///
    /// 【为什么钉这条】它是这条机制唯一可能把产品拖死的地方：52 个 worker 共享一个
    /// 计数器，任何一个「永远等下去」都会把整条准备链变成全序死锁。
    #[test]
    fn an_exhausted_admission_still_lets_the_render_through() {
        let admission = RenderAdmission::default();
        let ceiling = admission.ceiling();
        let mut held = Vec::new();
        for _ in 0..ceiling {
            let permit = admission.acquire();
            assert!(permit.admitted(), "上界之内必须拿到名额");
            held.push(permit);
        }
        assert_eq!(admission.active(), ceiling);
        let started = std::time::Instant::now();
        let overflow = admission.acquire();
        assert!(
            !overflow.admitted(),
            "名额用尽时必须走「超时放行」而不是假装占到"
        );
        assert!(
            started.elapsed() >= std::time::Duration::from_millis(500),
            "放行之前必须真的退让过一段时间"
        );
        assert_eq!(admission.active(), ceiling, "超时放行不得记账");
        drop(held);
        assert_eq!(admission.active(), 0, "守卫离开必须归还名额");
        let again = admission.acquire();
        assert!(again.admitted(), "归还之后必须能重新拿到名额");
    }
}
