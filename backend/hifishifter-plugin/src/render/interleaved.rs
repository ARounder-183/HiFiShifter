//! 文档级的「源窗口」缓存：N 个 renderer 并发渲染同一份源的**同一段**时，那段只有一份。
//!
//! # 为什么它必须存在
//!
//! 内核的混音器要的是交错 PCM（`MixdownPcm.samples`），而授权的源是平面视图
//! （`SourcePcm.planes`）。旧实现每次渲染都从平面视图现场复制一份**整份源**：
//! `render/input.rs` 的 `source_bytes` 因此等于「整份源」（不是本次渲染的跨度），
//! 而 REAPER 为一个 playback region 建一个实例 —— 单轨 52 个 item 就是 52 个实例同时各
//! 复制一份 112 MiB，合计 5.7 GiB，而进程的显式 PCM 预算上限是 4 GiB。用户看到的
//! `render PCM budget exceeded: required=117593088 used=4246063160 limit=4294967296`
//! 就是这笔账，而它是**永久失败**：跨度没变，重试多少次都一样。
//!
//! # 为什么现在缓存的是「窗口」而不是「整份」
//!
//! 真正被消费的从来只是源窗口那一段：一条 0.3 s 的 region 需要 `frames*2*4 ≈ 115 KB`，
//! 而旧形状要付 112 MiB —— 约 1000 倍。内核侧已经改成按窗口取源（`MixdownPcm` 带
//! `origin_frame`/`total_frames`），这里负责"同一段窗口在多实例之间只复制一次"。
//!
//! 缓存条目仍然**每份源一条**（不是每个窗口一条）：条目记着自己覆盖哪一段，后来的请求
//! 被它覆盖就直接共享 `Arc`，否则按新窗口重建并替换。于是
//!   * 稳态（同一个工程窗口反复重渲）⇒ 一次构建、其余全是 `Arc::clone`；
//!   * 播放头移动 / 换了渲染窗口 ⇒ 一轮重建一次，旧条目随替换释放，不会按窗口数堆积；
//!   * 循环源要整份媒体 ⇒ 窗口就是整份，行为与窗口化之前逐字相同。
//!
//! # 为什么放在文档里、而不是塞进 `SourcePcm`
//!
//! `SourcePcm` 是 `hifishifter_capture::CapturePcm`，被捕获运行时共用；把渲染侧的派生
//! 视图塞进去会污染另一条通路。文档是「这份工程里有哪些源」的权威，天然是缓存归属。
//!
//! # 记账
//!
//! 每份窗口随条目持有一份 `Reservation`：第一次出现时收一次费，条目被替换 / 文档关闭
//! 时归还。于是「源 × 文档 × 窗口」只计一次，而不是「源 × 实例 × 每一次渲染」。

use super::source::{source_content_stamp, SourcePcm};
use crate::sync::MutexExt;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// 一份源的**窗口**：与 `SourcePcm` 同代，覆盖 `[origin_frame, origin_frame + frames)`。
pub(crate) struct InterleavedSource {
    /// 与 `SourcePcm.version` 同源的内容代次。
    pub version: u64,
    /// 内容代次指纹（与 `SourcePcm` 同一份实现）：兜住"代次没变但内容被就地改写"。
    pub stamp: u64,
    pub sample_rate: u32,
    pub channels: u16,
    /// 媒体总帧数（**不是**本窗口的帧数）。
    ///
    /// 【为什么显式记下来】`mixdown.rs` 的 `total_sec` 与循环源回绕的模数都从它算。
    /// 窗口化之后"缓冲有多长"只回答"这次取了多少"，媒体长度是另一个量 —— 两者混同会让
    /// 0.3 s 的窗口把 332 s 的素材当成 0.3 s。
    pub total_frames: usize,
    /// 本窗口第一个样本对应的源帧号。
    pub origin_frame: usize,
    pub samples: Arc<Vec<f32>>,
    /// 这份副本的预算记账；随条目一起释放。
    _reservation: hifishifter_capture::budget::Reservation,
}

impl InterleavedSource {
    fn frames(&self) -> usize {
        self.samples.len() / usize::from(self.channels.max(1))
    }

    /// 平面视图的一段 → 交错副本（**唯一**的复制点）。
    fn extract(pcm: &SourcePcm, want: Range<usize>) -> Result<Self, String> {
        let channels = pcm.planes.len();
        if channels == 0 {
            return Err("source PCM has no channel planes".into());
        }
        let total_frames = pcm.planes[0].len();
        if pcm.planes.iter().any(|plane| plane.len() != total_frames) {
            return Err("source PCM planes disagree on length".into());
        }
        if want.start >= want.end || want.end > total_frames {
            return Err(format!(
                "source PCM window [{}, {}) is outside the media ({} frames)",
                want.start, want.end, total_frames
            ));
        }
        let frames = want.end - want.start;
        let total = frames
            .checked_mul(channels)
            .ok_or("source PCM size overflow")?;
        let bytes = total.checked_mul(4).ok_or("source PCM size overflow")?;
        let reservation = super::budget::global_budget()
            .reserve(bytes)
            .ok_or_else(|| {
                format!(
                    "source PCM budget exceeded: required={bytes} used={} limit={}",
                    super::budget::global_budget().used(),
                    super::budget::global_budget().limit()
                )
            })?;
        let mut samples = Vec::with_capacity(total);
        for frame in want.clone() {
            for plane in &pcm.planes {
                samples.push(plane[frame]);
            }
        }
        Ok(Self {
            version: pcm.version,
            stamp: source_content_stamp(pcm),
            sample_rate: pcm.sample_rate,
            channels: channels as u16,
            total_frames,
            origin_frame: want.start,
            samples: Arc::new(samples),
            _reservation: reservation,
        })
    }

    /// 这条条目能不能直接满足 `want`：同一代内容 + 覆盖所需区间。
    ///
    /// 【为什么按 version + 指纹 + 几何判，而不是逐样本比】`version` 的契约是「宿主改了
    /// 内容必然通知」，指纹兜住"没通知但被就地改写"；几何是同一代的另一面。逐样本比较
    /// 会让每一次渲染都退化成一次 O(n) 扫描 —— 而命中的意义正是「什么都不用做」。
    ///
    /// 【为什么覆盖也属于"能不能用"】窗口化之后条目可能比请求更短（上一轮只要 0.3 s，
    /// 这一轮要 2 s）。短了就重建；长了就照旧共享 —— 多出来的那部分不读，也不额外收费。
    fn covers(&self, pcm: &SourcePcm, want: &Range<usize>) -> bool {
        self.version == pcm.version
            && self.stamp == source_content_stamp(pcm)
            && self.sample_rate == pcm.sample_rate
            && usize::from(self.channels) == pcm.planes.len()
            && self.total_frames == pcm.planes.first().map_or(0, Vec::len)
            && self.origin_frame <= want.start
            && want.end <= self.origin_frame + self.frames()
    }
}

/// 一份文档的源窗口表。
#[derive(Default)]
pub(crate) struct InterleavedCache {
    views: Mutex<HashMap<String, Arc<InterleavedSource>>>,
    /// Once the owning document is closed no render may repopulate this table.
    /// Closing clears it before the editor actor/render threads are joined; a
    /// render that already passed its cancellation check can otherwise insert a
    /// fresh full-source view after that clear and keep its PCM reservation
    /// alive for as long as the document value is retained.
    closed: AtomicBool,
}

impl InterleavedCache {
    /// 取（必要时构建）一份源覆盖 `want` 的窗口。
    ///
    /// # 为什么构建发生在锁外
    ///
    /// 一次构建是一次窗口级的复制。把它放在锁里，任何并发的第二个 renderer 都要排队等它
    /// —— 而 52 个实例本来就同时醒着。锁外构建 + 锁内「先到者赢」的代价是偶尔多复制一份
    /// （随即被丢弃、Reservation 归还），换来的是**零串行**。这个交换在「并发度 = 实例数」
    /// 的前提下是唯一正确的选择。
    pub(crate) fn view(
        &self,
        id: &str,
        pcm: &Arc<SourcePcm>,
        want: Range<usize>,
    ) -> Result<Arc<InterleavedSource>, String> {
        if self.closed.load(Ordering::Acquire) {
            return Err("document closed".into());
        }
        if let Some(hit) = self.views.lock_or_recover().get(id) {
            if hit.covers(pcm, &want) {
                return Ok(Arc::clone(hit));
            }
        }
        let built = Arc::new(InterleavedSource::extract(pcm, want.clone())?);
        let mut slot = self.views.lock_or_recover();
        if self.closed.load(Ordering::Acquire) {
            return Err("document closed".into());
        }
        if let Some(existing) = slot.get(id) {
            if existing.covers(pcm, &want) {
                // 别人先到：用它那份，自己这份随 `built` 的 drop 释放额度。
                return Ok(Arc::clone(existing));
            }
        }
        slot.insert(id.to_owned(), Arc::clone(&built));
        Ok(built)
    }

    /// Close this cache for good and release every cached window. Called while
    /// closing a document, before its editor actor and render threads are joined.
    pub(crate) fn close(&self) {
        self.closed.store(true, Ordering::Release);
        self.views.lock_or_recover().clear();
    }

    /// 当前缓存的条目数与总字节数（诊断读数）。
    pub(crate) fn readout(&self) -> (usize, usize) {
        let views = self.views.lock_or_recover();
        (
            views.len(),
            views
                .values()
                .map(|view| view.samples.len() * 4)
                .sum::<usize>(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_closed_cache_cannot_be_repopulated_by_a_late_render() {
        let cache = InterleavedCache::default();
        let pcm = Arc::new(SourcePcm {
            sample_rate: 44100,
            planes: vec![vec![0.0; 8]],
            version: 1,
            covered: Vec::new(),
            _reservation: None,
        });
        let held = cache.view("source", &pcm, 0..8).unwrap();
        assert_eq!(cache.readout().0, 1);
        cache.close();
        assert_eq!(cache.readout(), (0, 0));
        drop(held);
        assert!(
            cache.view("source", &pcm, 0..8).is_err(),
            "a document closed mid-render must reject the late window insertion"
        );
    }
}
