//! region → 宿主 item 的绑定：**先验证、后求解**，失败有界退避（WP-9 / RC-9）。
//!
//! 【旧行为】每一次几何刷新都为每一条已分配的 region 重跑一遍"枚举整棵轨道树 +
//! 按几何求唯一匹配"。那是一条 O(region × item) 的宿主调用链，而它跑的**绝大多数
//! 轮次里结论都不会变** —— 用户什么都没做，界面只是在按 10 Hz 轮询。
//!
//! 【新行为】绑定一旦成立，之后每一轮只**验证**它：那条 item 还在文档清单里，
//! 并且它的播放区间仍然包含这条 region 的播放区间。验证只读本地事实（清单 + region
//! 表），**一次宿主调用都不发**。只有验证失败才重新求解一次。
//!
//! 【为什么验证必须能被相信】清单是**宿主**给的、由文档级收口刷新的事实；region 表
//! 是 ARA 模型给的。两者都比"这一轮枚举刚好少了一条 item"更可靠。判据与
//! `unique_geometry_for_region` 的"包含"完全同一份 epsilon（`CONTAINMENT_EPS_SEC`）：
//! 绑定与验证对"落不落在里面"给出不同答案，会让"能画出来但拖不动"以另一种形状回来。
//!
//! 【为什么要退避】"用户真的删掉了那条 item"与"清单这一轮还没枚举到它"在验证上
//! 同形。第一轮失败可能只是滞后，第二轮失败基本可以判定结构真的变了 —— 从这时起
//! 按 2 s / 4 s / 8 s 退避，最多 5 次。退避让"删掉 52 个 item"这种时刻不再把宿主
//! 线程压成一条重解链，也让读数里能明确写出"在等宿主"。

use std::time::{Duration, Instant};

/// 一条 region 的播放区间是否仍然落在一条宿主 item 的播放区间里。
///
/// 与 `unique_geometry_for_region` 的"包含"判据同一份 epsilon：绑定与验证对同一个
/// 问题必须给出同一个答案，否则一次成功的绑定会被下一轮验证判成失效，界面表现为
/// "片段一直在等宿主"，而它在宿主里明明好端端地摆着。
pub(super) fn region_still_inside_item(
    region_start: f64,
    region_duration: f64,
    item_start: f64,
    item_duration: f64,
) -> bool {
    const EPS: f64 = hifishifter_kernel::editor::assembly::CONTAINMENT_EPS_SEC;
    // 零长度 / 非有限的 region 没有内容可验证：它本来就绑不上（映射层已拒）。
    if !(region_duration.is_finite() && region_duration > 0.0) {
        return false;
    }
    let region_end = region_start + region_duration;
    let item_end = item_start + item_duration.max(0.0);
    region_start.is_finite()
        && region_end.is_finite()
        && item_start.is_finite()
        && item_end.is_finite()
        && region_start >= item_start - EPS
        && region_end <= item_end + EPS
}

/// 绑定验证/求解的状态机（每个实例一份；分配变了就 `reset`）。
///
/// 【为什么按实例而不是按文档】退避回答的是"我这个实例这一轮要不要再发一次宿主
/// 枚举"。REAPER 一个 region 一个实例，53 个实例共享一个文档级计数器会把它们绑成
/// 一根绳子：任何一个实例的失败让全部实例一起停摆。
#[derive(Debug, Default)]
pub(super) struct BindingRetry {
    /// 连续失败次数（验证失败、求解失败都算"这一轮没绑上"）。
    failures: u32,
    /// 下一次允许重新求解的时刻（`None` = 随时可以）。
    retry_at: Option<Instant>,
    /// 读数：验证通过的轮次。
    pub(super) verified: u64,
    /// 读数：真正重新求解的轮次。
    pub(super) resolved: u64,
    /// 读数：进入"在等宿主"的轮次（只在转入那一刻 +1，不按轮次累加）。
    pub(super) awaiting: u64,
    /// 上一次失败时的那组 region key。
    ///
    /// 【为什么需要它】退避讲的是"这组 region 一直绑不上"。宿主重新分配之后，同一条
    /// 实例可能换了一组完全不同的 region —— 那时把旧的失败次数扣在新的一组上，就是
    /// 把一件已经过去的事当成现在的结论（表现为新 region 一上来就在"等待宿主"）。
    keys: Vec<u64>,
}

impl BindingRetry {
    /// 第一次失败不给退避：清单滞后一轮是常态，立刻重试是对的。
    const FIRST_FAILURE_IS_FREE: u32 = 1;

    /// 退避档位：2 s / 4 s / 8 s（之后一直是 8 s）。
    const BACKOFF: [Duration; 3] = [
        Duration::from_secs(2),
        Duration::from_secs(4),
        Duration::from_secs(8),
    ];

    /// 连续失败到这个次数就停止重解，直到有事实变化（`reset`）。
    ///
    /// 【为什么必须停】"这条 region 在这份工程里根本绑不上"是**结构性**结论
    /// （folder 父轨上的 FX 对 folder 内全部 item、循环延伸的多 region…）。不停的话
    /// 它就是一条永不收敛的 8 s 一次的全工程枚举，而每次枚举都跑在宿主线程上。
    const MAX_ATTEMPTS: u32 = 5;

    /// 一轮开始时对表：分配换了就从头开始。
    pub(super) fn begin_round(&mut self, keys: &[u64]) {
        if self.keys != keys {
            self.keys = keys.to_vec();
            self.reset();
        }
    }

    /// 验证通过：绑定仍然成立，清零退避。
    pub(super) fn note_verified(&mut self) {
        self.verified = self.verified.saturating_add(1);
        self.failures = 0;
        self.retry_at = None;
    }

    /// 重新求解成功：绑定已重建，清零退避。
    pub(super) fn note_resolved(&mut self) {
        self.resolved = self.resolved.saturating_add(1);
        self.failures = 0;
        self.retry_at = None;
    }

    /// 这一轮没绑上（验证失败且求解失败）。
    pub(super) fn note_failed(&mut self, now: Instant) {
        self.failures = self.failures.saturating_add(1);
        if self.failures <= Self::FIRST_FAILURE_IS_FREE {
            return;
        }
        let step = (self.failures - Self::FIRST_FAILURE_IS_FREE - 1) as usize;
        let backoff = Self::BACKOFF[step.min(Self::BACKOFF.len() - 1)];
        self.retry_at = Some(now + backoff);
        if self.failures == Self::FIRST_FAILURE_IS_FREE + 1 {
            // 转入"在等宿主"的那一刻记一次：这是状态变化，不是每轮读数。
            self.awaiting = self.awaiting.saturating_add(1);
        }
    }

    /// 这一轮允不允许真的去求解。
    pub(super) fn may_solve(&self, now: Instant) -> bool {
        self.failures < Self::MAX_ATTEMPTS && self.retry_at.is_none_or(|at| now >= at)
    }

    /// 是不是正处在"在等宿主"（退避中或已放弃）。
    pub(super) fn is_awaiting(&self, now: Instant) -> bool {
        self.failures > Self::FIRST_FAILURE_IS_FREE && !self.may_solve(now)
    }

    /// 有事实变化（分配 / 文档 / 清单代次）⇒ 一切从头开始。
    pub(super) fn reset(&mut self) {
        self.failures = 0;
        self.retry_at = None;
    }

    /// 连续失败次数（读数 / 测试用）。
    pub(super) fn failures(&self) -> u32 {
        self.failures
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn now() -> Instant {
        Instant::now()
    }

    /// **不变量：包含判据与绑定判据同一份 epsilon。**
    #[test]
    fn a_region_inside_an_item_still_verifies() {
        assert!(region_still_inside_item(1.0, 2.0, 0.5, 4.0));
        // 恰好贴边也算（与绑定判据同一份 epsilon）。
        assert!(region_still_inside_item(0.0, 2.0, 0.0, 2.0));
        // item 缩短到装不下它 ⇒ 验证失败。
        assert!(!region_still_inside_item(0.0, 4.0, 0.0, 2.0));
        // item 挪走 ⇒ 验证失败。
        assert!(!region_still_inside_item(0.0, 2.0, 3.0, 2.0));
    }

    /// 零长度 / 非有限的 region 永远验证不过（它本来就绑不上）。
    #[test]
    fn a_degenerate_region_never_verifies() {
        assert!(!region_still_inside_item(0.0, 0.0, 0.0, 2.0));
        assert!(!region_still_inside_item(f64::NAN, 2.0, 0.0, 2.0));
        assert!(!region_still_inside_item(0.0, 2.0, 0.0, f64::NAN));
    }

    /// **不变量：第一次失败不退避，第二次起 2 s / 4 s / 8 s。**
    #[test]
    fn the_second_failure_starts_the_backoff() {
        let mut retry = BindingRetry::default();
        let start = now();
        retry.note_failed(start);
        assert_eq!(retry.failures(), 1);
        assert!(retry.may_solve(start), "第一次失败立刻可以重试");
        assert!(!retry.is_awaiting(start));

        retry.note_failed(start);
        assert_eq!(retry.awaiting, 1, "转入等待记一次");
        assert!(!retry.may_solve(start), "第二次失败进入 2 s 退避");
        assert!(retry.is_awaiting(start));
        assert!(retry.may_solve(start + Duration::from_secs(2)));

        retry.note_failed(start);
        assert!(!retry.may_solve(start + Duration::from_secs(3)));
        assert!(retry.may_solve(start + Duration::from_secs(4)));

        retry.note_failed(start);
        assert!(!retry.may_solve(start + Duration::from_secs(7)));
        assert!(retry.may_solve(start + Duration::from_secs(8)));
        assert_eq!(retry.awaiting, 1, "等待只记一次，不按轮次累加");
    }

    /// **不变量：连续失败到上限就停，直到有事实变化。**
    #[test]
    fn the_attempts_are_capped_until_something_changes() {
        let mut retry = BindingRetry::default();
        let start = now();
        for _ in 0..BindingRetry::MAX_ATTEMPTS {
            retry.note_failed(start);
        }
        assert_eq!(retry.failures(), BindingRetry::MAX_ATTEMPTS);
        assert!(!retry.may_solve(start + Duration::from_secs(600)));
        retry.reset();
        assert!(retry.may_solve(start), "分配变了 ⇒ 重新开始");
        assert_eq!(retry.failures(), 0);
    }

    /// 一次成功把退避整个清零（不是"减一"）。
    #[test]
    fn a_success_clears_the_backoff() {
        let mut retry = BindingRetry::default();
        let start = now();
        retry.note_failed(start);
        retry.note_failed(start);
        assert!(!retry.may_solve(start));
        retry.note_resolved();
        assert!(retry.may_solve(start));
        assert_eq!(retry.resolved, 1);
        retry.note_verified();
        assert_eq!(retry.verified, 1);
        assert!(retry.may_solve(start));
    }
}
