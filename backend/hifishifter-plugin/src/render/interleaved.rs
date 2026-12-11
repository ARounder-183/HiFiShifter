//! 文档级的「整份源交错视图」缓存：N 个 renderer 并发渲染同一份源时，源只有**一份**。
//!
//! # 为什么它必须存在
//!
//! 内核的混音器要的是交错 PCM（`MixdownPcm.samples`）。旧实现每次渲染都从平面视图
//! **现场复制**一份整份源：`render/input.rs` 的 `source_bytes` 因此等于「整份源」
//! （不是本次渲染的跨度），而 REAPER 为一个 playback region 建一个实例 —— 单轨 52 个
//! item 就是 52 个实例同时各复制一份 112 MiB，合计 5.7 GiB，而进程的显式 PCM 预算
//! 上限是 4 GiB。用户看到的 `render PCM budget exceeded: required=117593088
//! used=4246063160 limit=4294967296` 就是这笔账，而它是**永久失败**：跨度没变，
//! 重试多少次都一样。
//!
//! 真正的浪费量级：一条 0.3 s 的 region 只需要 `frames*2*4 ≈ 115 KB`，却要付 112 MiB
//! —— 约 1000 倍。而 `mixdown.rs` 里真正被消费的也只是源窗口那一段切片。
//!
//! # 为什么放在文档里、而不是塞进 `SourcePcm`
//!
//! `SourcePcm` 是 `hifishifter_capture::CapturePcm`，被捕获运行时共用；把渲染侧的派生
//! 视图塞进去会污染另一条通路。文档是「这份工程里有哪些源」的权威，天然是缓存归属。
//!
//! # 记账
//!
//! 每份视图随条目持有一份 `Reservation`：源交错副本第一次出现时收一次费，条目被替换 /
//! 文档关闭时归还。于是「源 × 文档」只计一次，而不是「源 × 实例 × 每一次渲染」。

use super::source::SourcePcm;
use crate::sync::MutexExt;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

/// 一份源的交错视图：与 `SourcePcm` 同代，每 (文档, 源, 代次) 只存在一份。
pub(crate) struct InterleavedSource {
    /// 与 `SourcePcm.version` 同源的内容代次。
    pub version: u64,
    pub sample_rate: u32,
    pub channels: u16,
    /// 媒体总帧数（`samples.len() / channels`）。
    ///
    /// 【为什么显式记下来】`mixdown.rs` 的 `total_sec` 由 `len/channels` 推出，
    /// 循环源的回绕用 `rem_euclid(total)`。交错视图的长度恒等于**整份媒体**，
    /// 所以这两个不变式逐字保持 —— 但把它们写成读数之后，「这份视图有多长」不再
    /// 需要每个读者各自算一遍。
    pub total_frames: usize,
    pub samples: Arc<Vec<f32>>,
    /// 这份副本的预算记账；随条目一起释放。
    _reservation: hifishifter_capture::budget::Reservation,
}

impl InterleavedSource {
    /// 平面视图 → 交错副本（**唯一**的复制点）。
    fn build(pcm: &SourcePcm) -> Result<Self, String> {
        let channels = pcm.planes.len();
        if channels == 0 {
            return Err("source PCM has no channel planes".into());
        }
        let frames = pcm.planes[0].len();
        if pcm.planes.iter().any(|plane| plane.len() != frames) {
            return Err("source PCM planes disagree on length".into());
        }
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
        for frame in 0..frames {
            for plane in &pcm.planes {
                samples.push(plane[frame]);
            }
        }
        Ok(Self {
            version: pcm.version,
            sample_rate: pcm.sample_rate,
            channels: channels as u16,
            total_frames: frames,
            samples: Arc::new(samples),
            _reservation: reservation,
        })
    }

    /// 这份视图是不是就是 `pcm` 的这一代。
    ///
    /// 【为什么按 version + 几何判，而不是逐样本比】`version` 的契约是「宿主改了内容
    /// 必然通知」；几何是同一代的另一面（重读同一代内容时它们逐字相同）。逐样本比较
    /// 会让每一次渲染都退化成一次 O(n) 扫描 —— 而命中的意义正是「什么都不用做」。
    fn matches(&self, pcm: &SourcePcm) -> bool {
        self.version == pcm.version
            && self.sample_rate == pcm.sample_rate
            && usize::from(self.channels) == pcm.planes.len()
            && self.total_frames == pcm.planes.first().map_or(0, Vec::len)
    }
}

/// 一份文档的源交错视图表。
#[derive(Default)]
pub(crate) struct InterleavedCache {
    views: Mutex<HashMap<String, Arc<InterleavedSource>>>,
}

impl InterleavedCache {
    /// 取（必要时构建）一份源的交错视图。
    ///
    /// # 为什么构建发生在锁外
    ///
    /// 一次构建是 100 MB 级的复制。把它放在锁里，任何并发的第二个 renderer 都要排队
    /// 等它 —— 而 52 个实例本来就同时醒着。锁外构建 + 锁内「先到者赢」的代价是偶尔
    /// 多复制一份（随即被丢弃、Reservation 归还），换来的是**零串行**。这个交换在
    /// 「并发度 = 实例数」的前提下是唯一正确的选择。
    pub(crate) fn view(
        &self,
        id: &str,
        pcm: &Arc<SourcePcm>,
    ) -> Result<Arc<InterleavedSource>, String> {
        if let Some(hit) = self.views.lock_or_recover().get(id) {
            if hit.matches(pcm) {
                return Ok(Arc::clone(hit));
            }
        }
        let built = Arc::new(InterleavedSource::build(pcm)?);
        let mut slot = self.views.lock_or_recover();
        if let Some(existing) = slot.get(id) {
            if existing.matches(pcm) {
                // 别人先到：用它那份，自己这份随 `built` 的 drop 释放额度。
                return Ok(Arc::clone(existing));
            }
        }
        slot.insert(id.to_owned(), Arc::clone(&built));
        Ok(built)
    }

    /// 只保留 `keep` 里的源（换文档 / 源被回收时调用）。
    pub(crate) fn prune(&self, keep: &HashSet<String>) {
        self.views
            .lock_or_recover()
            .retain(|id, _| keep.contains(id));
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
