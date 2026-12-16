//! 「诊断正在进行」的进程级标志：**它存在时音频通路必须静音**。
//!
//! # 它解决的是什么
//!
//! 推理设备基准测试与启动预热都会在后台建 ONNX 会话、跑若干轮真实推理。它们与实时
//! 音频线程抢同一批核，而 ORT 的 CPU EP 默认自旋等待 —— 用户听到的就是断续、爆音、
//! 杂音。事后调线程数只能**降低**概率，给不出"一定不出声"的保证。
//!
//! 所以这里换一条判据：诊断期间**直接静音**，让"会不会有杂音"这个问题在结构上不存在。
//!
//! # 为什么静音而不是停止时钟
//!
//! 只填零、照常推进位置。停钟会让播放头冻住，用户以为程序卡死；而"播放头在走、没有
//! 声音"是任何 DAW 用户都见过、也能立刻理解的形态（导出、离线渲染时就是这样）。
//!
//! # 为什么是计数而不是布尔
//!
//! 预热与基准测试可以重叠（用户在预热还没结束时点了"运行基准测试"）。布尔会被后者
//! 覆盖、被先结束的那个提前清掉，于是静音在半途解除 —— 而那时另一个诊断还在跑。
//! 计数 + RAII guard 让"最后一个离开的人关灯"。
//!
//! # 为什么放在 kernel
//!
//! 写方在 kernel（基准测试、预热），读方在 src-tauri 的音频回调
//! （`audio_engine/mix.rs`，输出静音）与 hifishifter-plugin 的实时输出阶段
//! （`render/extension/playback.rs` 的 `capture_stage`，只压实时流、不动离线渲染）。
//! 两边都依赖 kernel，住在这里才不需要反向依赖。

use std::sync::atomic::{AtomicUsize, Ordering};

/// 当前有多少个诊断正在运行。
static ACTIVE: AtomicUsize = AtomicUsize::new(0);

/// 正在运行的诊断标签（最后进入的那个在最上面）。
///
/// 【为什么在计数之外还要标签】"音频被静音了"与"音频被**哪个**预热静音了"
/// 是两件事：主线程挂起转储的第一行必须能回答后者，否则用户只看到"启动时
/// 没声音"，而我们只能猜是三个模型里的哪一个。
static LABELS: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());

/// 是否有诊断正在运行（**实时通路的唯一判据**）。
///
/// 刻意做成无锁读：它会在音频回调里被调用，而那里的每一次取锁都可能变成优先级反转。
pub fn active() -> bool {
    ACTIVE.load(Ordering::Acquire) > 0
}

/// 当前并发诊断数（诊断输出用）。
pub fn depth() -> usize {
    ACTIVE.load(Ordering::Acquire)
}

/// 当前正在运行的诊断标签（最近进入的一个）；没有诊断时返回 None。
pub fn busy_label() -> Option<&'static str> {
    LABELS
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .last()
        .copied()
}

/// 一次诊断的存活期。Drop 时自动递减，因此不会因为提前 return 或 `?` 而漏掉。
pub struct BusyGuard {
    label: &'static str,
}

impl BusyGuard {
    /// 进入诊断状态。返回的 guard 活多久，静音就持续多久。
    pub fn new(label: &'static str) -> Self {
        let depth = ACTIVE.fetch_add(1, Ordering::AcqRel) + 1;
        LABELS
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .push(label);
        log::warn!(
            "[diagnostics] audio muted while '{label}' runs (depth={depth}) — playback continues without sound"
        );
        Self { label }
    }
}

impl Drop for BusyGuard {
    fn drop(&mut self) {
        let depth = ACTIVE.fetch_sub(1, Ordering::AcqRel).saturating_sub(1);
        {
            let mut labels = LABELS.lock().unwrap_or_else(|error| error.into_inner());
            if let Some(index) = labels
                .iter()
                .rposition(|candidate| *candidate == self.label)
            {
                labels.remove(index);
            }
        }
        log::warn!(
            "[diagnostics] '{}' finished (depth={depth}) — audio output restored",
            self.label
        );
    }
}

/// 进入诊断状态（见 [`BusyGuard`]）。
pub fn enter(label: &'static str) -> BusyGuard {
    BusyGuard::new(label)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 两个用例共用**进程级**的 `ACTIVE` 计数，必须串行跑。
    ///
    /// 【为什么必须显式串行】它们各自断言"从我进入到我离开"的深度，而 cargo 默认把
    /// 同一个测试二进制里的用例并发跑 —— 于是 A 会看到 B 的 guard。此前的表现是
    /// "单独跑全绿、整套跑偶发红"，而这种红既不指向产品缺陷、又会让每一次全量回归
    /// 都要人判断一次"是不是又是那个已知的抖动"。
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn serial() -> std::sync::MutexGuard<'static, ()> {
        SERIAL.lock().unwrap_or_else(|error| error.into_inner())
    }

    /// 计数是**可重入**的：两个诊断重叠时，先结束的那个不得解除静音。
    #[test]
    fn overlapping_diagnostics_keep_the_audio_muted_until_the_last_one_ends() {
        let _serial = serial();
        assert!(!active());
        let first = enter("prewarm");
        assert!(active());
        let second = enter("benchmark");
        assert_eq!(depth(), 2);
        drop(first);
        assert!(active(), "第二个诊断还在跑，静音不能解除");
        drop(second);
        assert!(!active());
        assert_eq!(depth(), 0);
    }

    /// guard 被 `?` 或提前 return 丢弃时同样会递减（Drop 保证）。
    #[test]
    fn a_dropped_guard_always_releases() {
        let _serial = serial();
        {
            let _guard = enter("scoped");
            assert!(active());
        }
        assert!(!active());
    }
}
