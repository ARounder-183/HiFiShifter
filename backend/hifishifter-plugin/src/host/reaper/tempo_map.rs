//! REAPER 原生 tempo map 的读取与写入（`CountTempoTimeSigMarkers` 一族）。
//!
//! 【为什么单独成模块】它与 ARA musical context 的 tempo map 是两条独立来源，但
//! 产出同一个 `HostTempoMap`（内核类型）—— 投影只看那一份结构，不看来源。
//!
//! 官方头文件签名（`reaper_plugin_functions.h`，ReaScript 文档同）：
//! - `int CountTempoTimeSigMarkers(ReaProject* proj)`
//! - `bool GetTempoTimeSigMarker(ReaProject*, int ptidx, double* timepos, int* measurepos,
//!   double* beatpos, double* bpm, int* timesig_num, int* timesig_denom, bool* lineartempo)`
//! - `bool SetTempoTimeSigMarker(ReaProject*, int ptidx, double timepos, int measurepos,
//!   double beatpos, double bpm, int timesig_num, int timesig_denom, bool lineartempo)`
//!   —— 文档明确：按时间定位给 `timepos` 且 `measurepos=-1, beatpos=-1`；`ptidx=-1` 插入新点。
//! - `bool DeleteTempoTimeSigMarker(ReaProject*, int ptidx)`

use super::*;
use hifishifter_kernel::state::{HostTempoMap, TempoPointData};

pub(crate) type CountTempoTimeSigMarkers = unsafe extern "C" fn(*mut c_void) -> i32;
pub(crate) type GetTempoTimeSigMarker = unsafe extern "C" fn(
    *mut c_void,
    i32,
    *mut f64,
    *mut i32,
    *mut f64,
    *mut f64,
    *mut i32,
    *mut i32,
    *mut bool,
) -> bool;
pub(crate) type SetTempoTimeSigMarker =
    unsafe extern "C" fn(*mut c_void, i32, f64, i32, f64, f64, i32, i32, bool) -> bool;
pub(crate) type DeleteTempoTimeSigMarker = unsafe extern "C" fn(*mut c_void, i32) -> bool;

#[derive(Clone, Copy)]
pub(crate) struct TempoMapApi {
    pub count: CountTempoTimeSigMarkers,
    pub get: GetTempoTimeSigMarker,
    pub set: Option<SetTempoTimeSigMarker>,
    pub delete: Option<DeleteTempoTimeSigMarker>,
}

impl TempoMapApi {
    pub(crate) fn has_write(&self) -> bool {
        self.set.is_some() && self.delete.is_some()
    }
}

/// 一条 marker 的原始读数（`lineartempo` 单独留着做采样）。
#[derive(Clone, Copy)]
struct RawMarker {
    time_sec: f64,
    bpm: f64,
    numerator: u32,
    denominator: u32,
    linear: bool,
}

/// 一次 tempo map 替换之前的旧 marker 快照（失败回滚用）。
///
/// 【为什么是 marker 而不是 `HostTempoMap`】回滚必须还原 `lineartempo` 与原始拍号
/// 读数；`HostTempoMap` 已经把线性段采样成阶梯点，拿它回写会永久改掉用户的渐变段。
#[derive(Clone, Default)]
pub(crate) struct ReaperTempoMapSnapshot {
    markers: Vec<RawMarker>,
}

impl NativeHost {
    /// 宿主有没有 tempo map 写口（`SetTempoTimeSigMarker` + `DeleteTempoTimeSigMarker`）。
    pub(crate) fn can_write_tempo_map(&self) -> bool {
        self.tempo_map.as_ref().is_some_and(TempoMapApi::has_write)
    }

    /// 读全部原始 marker；读不出/非法的点跳过（宁可少一个点，也不写坏工程）。
    fn read_raw_tempo_markers(
        &self,
        api: &TempoMapApi,
        project: *mut c_void,
        authorized: &impl Fn() -> bool,
    ) -> Result<Vec<RawMarker>, String> {
        let count = checked(authorized, || unsafe { (api.count)(project) })?;
        let mut raw: Vec<RawMarker> = Vec::new();
        for index in 0..count.max(0) {
            let mut timepos = 0.0_f64;
            let mut measurepos = 0_i32;
            let mut beatpos = 0.0_f64;
            let mut bpm = 0.0_f64;
            let mut numerator = 0_i32;
            let mut denominator = 0_i32;
            let mut linear = false;
            let ok = checked(authorized, || unsafe {
                (api.get)(
                    project,
                    index,
                    &mut timepos,
                    &mut measurepos,
                    &mut beatpos,
                    &mut bpm,
                    &mut numerator,
                    &mut denominator,
                    &mut linear,
                )
            })?;
            if !ok || !timepos.is_finite() {
                continue;
            }
            let numerator = u32::try_from(numerator).unwrap_or(0);
            let denominator = u32::try_from(denominator).unwrap_or(0);
            let has_meter = numerator > 0 && denominator > 0;
            // bpm <= 0 在 REAPER 里表示“继承上一条的速度”；只有拍号有效时保留它。
            // 既没有速度也没有拍号的畸形 marker 才丢弃。
            let has_tempo = bpm.is_finite() && bpm > 0.0;
            if !has_tempo && !has_meter {
                continue;
            }
            raw.push(RawMarker {
                time_sec: timepos,
                bpm: if has_tempo {
                    bpm.clamp(10.0, 960.0)
                } else {
                    0.0
                },
                numerator,
                denominator,
                linear,
            });
        }
        raw.sort_by(|a, b| a.time_sec.total_cmp(&b.time_sec));
        Ok(raw)
    }

    /// 用一组原始 marker **整体替换**工程 tempo map（删光、再按顺序插回）。
    fn replace_raw_tempo_markers(
        &self,
        api: &TempoMapApi,
        project: *mut c_void,
        markers: &[RawMarker],
        authorized: &impl Fn() -> bool,
    ) -> Result<(), String> {
        let (set, delete) = (
            api.set.ok_or("REAPER tempo map write unavailable")?,
            api.delete.ok_or("REAPER tempo map write unavailable")?,
        );
        let count = checked(authorized, || unsafe { (api.count)(project) })?;
        for index in (0..count.max(0)).rev() {
            let ok = checked(authorized, || unsafe { delete(project, index) })?;
            if !ok {
                return Err("REAPER could not delete a tempo marker".into());
            }
        }
        for marker in markers {
            let ok = checked(authorized, || unsafe {
                set(
                    project,
                    -1,
                    marker.time_sec,
                    -1,
                    -1.0,
                    marker.bpm,
                    marker.numerator as i32,
                    marker.denominator as i32,
                    marker.linear,
                )
            })?;
            if !ok {
                return Err("REAPER could not insert a tempo marker".into());
            }
        }
        Ok(())
    }

    /// 读 REAPER 工程的 tempo map。`CountTempoTimeSigMarkers == 0` → `None`。
    ///
    /// 线性速度段（`lineartempo`）按 `build_tempo_map_from_reaper` 的同一条近似：
    /// 在两端之间取 3 个等距采样点（共 4 段）近似成阶梯 —— 与"导入 REAPER 工程"
    /// 的语义保持一致。
    /// 宿主是否暴露了读取 tempo map 的 API（与“读到空 map”/“读取失败”分开）。
    pub(crate) fn has_tempo_map_api(&self) -> bool {
        self.tempo_map.is_some()
    }

    /// 读 REAPER 工程的 tempo map。
    ///
    /// - `Ok(Some(map))` = 读到有效 map；
    /// - `Ok(None)` = API 在但工程没有 marker；
    /// - `Err` = API 缺失或读取失败。调用方据此区分 Unsupported / Empty / Failed，
    ///   不能把失败当成“没有 map”清空上一份好值。
    pub(crate) fn read_reaper_tempo_map(
        &self,
        authorized: &impl Fn() -> bool,
    ) -> Result<Option<HostTempoMap>, String> {
        if std::thread::current().id() != self.thread {
            return self.on_host(|| self.read_reaper_tempo_map(authorized))?;
        }
        let api = self
            .tempo_map
            .as_ref()
            .ok_or("REAPER tempo map API unavailable")?;
        let project = self.project(authorized)?;
        let raw = self.read_raw_tempo_markers(api, project, authorized)?;
        Ok(host_tempo_map_from_markers(&raw))
    }

    /// 用一组 `TempoPointData` **重建** REAPER 工程的 tempo map（删旧、插新）。
    ///
    /// 调用方必须在宿主 undo 块内调用（这是会改工程结构的操作）。
    /// `lineartempo` 一律 false —— 导入点本身是阶梯语义。
    ///
    /// 返回替换前的旧 marker 快照：调用方在**后续步骤失败**时用它调
    /// [`Self::restore_reaper_tempo_map`] 回滚。写入本身中途失败时已在这里回滚。
    pub(crate) fn write_reaper_tempo_map(
        &self,
        points: &[TempoPointData],
        authorized: &impl Fn() -> bool,
    ) -> Result<ReaperTempoMapSnapshot, String> {
        if std::thread::current().id() != self.thread {
            return self.on_host(|| self.write_reaper_tempo_map(points, authorized))?;
        }
        let api = self
            .tempo_map
            .as_ref()
            .ok_or("REAPER tempo map API unavailable")?;
        if !api.has_write() {
            return Err("REAPER tempo map write unavailable".into());
        }
        let project = self.project(authorized)?;
        let snapshot = ReaperTempoMapSnapshot {
            markers: self.read_raw_tempo_markers(api, project, authorized)?,
        };
        let replacement: Vec<RawMarker> = points
            .iter()
            .map(|point| RawMarker {
                time_sec: point.position_sec.max(0.0),
                bpm: point.bpm.clamp(10.0, 960.0),
                numerator: point.numerator.unwrap_or(4).clamp(1, 32),
                denominator: point.denominator.unwrap_or(4),
                linear: false,
            })
            .collect();
        if let Err(error) = self.replace_raw_tempo_markers(api, project, &replacement, authorized) {
            if let Err(restore) =
                self.replace_raw_tempo_markers(api, project, &snapshot.markers, authorized)
            {
                log::warn!("[tempo] REAPER tempo map rollback failed: {restore}");
            }
            return Err(error);
        }
        Ok(snapshot)
    }

    /// 把 [`Self::write_reaper_tempo_map`] 之前读到的旧 marker 写回去（失败回滚）。
    pub(crate) fn restore_reaper_tempo_map(
        &self,
        snapshot: &ReaperTempoMapSnapshot,
        authorized: &impl Fn() -> bool,
    ) -> Result<(), String> {
        if std::thread::current().id() != self.thread {
            return self.on_host(|| self.restore_reaper_tempo_map(snapshot, authorized))?;
        }
        let api = self
            .tempo_map
            .as_ref()
            .ok_or("REAPER tempo map API unavailable")?;
        let project = self.project(authorized)?;
        self.replace_raw_tempo_markers(api, project, &snapshot.markers, authorized)
    }
}

/// 原始 marker → 内核的 `HostTempoMap`（纯函数，可单测）。
///
/// - 没有 marker ⇒ `None`（退回单点 BPM 种子）；
/// - `lineartempo` 的段按 `build_tempo_map_from_reaper` 的同一条近似：两端之间取 3 个
///   等距采样点（共 4 段）近似成阶梯，保留渐变段的拍数趋势；
/// - 拍号只收有明确分子/分母的 marker。
fn host_tempo_map_from_markers(raw: &[RawMarker]) -> Option<HostTempoMap> {
    if raw.is_empty() {
        return None;
    }
    // 统一到插件时间线的 0 起点：REAPER 工程允许非零/负起点，直接把位置 clamp 到 0
    // 会把多条 marker 叠成一条；平移整张表保留它们之间的相对距离。
    let origin = raw
        .iter()
        .map(|marker| marker.time_sec)
        .filter(|time| time.is_finite())
        .fold(f64::INFINITY, f64::min);
    let shift = if origin.is_finite() && origin.abs() > 1e-9 {
        origin
    } else {
        0.0
    };
    let shifted = |time: f64| time - shift;
    let mut effective_bpm: Vec<f64> = Vec::with_capacity(raw.len());
    let mut last_bpm = 0.0_f64;
    for marker in raw {
        if marker.bpm.is_finite() && marker.bpm > 0.0 {
            last_bpm = marker.bpm;
        }
        effective_bpm.push(last_bpm);
    }
    let mut tempo: Vec<(f64, f64)> = Vec::new();
    for (index, marker) in raw.iter().enumerate() {
        let bpm = effective_bpm[index];
        if bpm > 0.0 {
            tempo.push((shifted(marker.time_sec), bpm));
        }
        if marker.linear {
            if let Some(next) = raw.get(index + 1) {
                let next_bpm = effective_bpm[index + 1];
                if next_bpm > 0.0
                    && bpm > 0.0
                    && (next_bpm - bpm).abs() > 0.5
                    && next.time_sec > marker.time_sec + 1e-6
                {
                    for step in 1..4 {
                        let fraction = step as f64 / 4.0;
                        tempo.push((
                            shifted(marker.time_sec + (next.time_sec - marker.time_sec) * fraction),
                            bpm + (next_bpm - bpm) * fraction,
                        ));
                    }
                }
            }
        }
    }
    tempo.sort_by(|a, b| a.0.total_cmp(&b.0));
    tempo.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-6);

    let mut meter: Vec<(f64, u32, u32)> = raw
        .iter()
        .filter(|marker| marker.numerator > 0 && marker.denominator > 0)
        .map(|marker| {
            (
                shifted(marker.time_sec),
                marker.numerator,
                marker.denominator,
            )
        })
        .collect();
    meter.sort_by(|a, b| a.0.total_cmp(&b.0));
    meter.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-6);

    let map = HostTempoMap { tempo, meter };
    if map.is_empty() {
        None
    } else {
        Some(map)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn marker(time_sec: f64, bpm: f64, linear: bool) -> RawMarker {
        RawMarker {
            time_sec,
            bpm,
            numerator: 4,
            denominator: 4,
            linear,
        }
    }

    /// 没有 marker ⇒ None（TempoAuthority 回 plugin，BPM / 拍号可编辑）。
    #[test]
    fn no_markers_means_no_host_map() {
        assert!(host_tempo_map_from_markers(&[]).is_none());
    }

    /// 阶梯 marker：BPM / 拍号按位置原样读出来。
    #[test]
    fn stepped_markers_keep_their_bpm_and_meter() {
        let map = host_tempo_map_from_markers(&[
            RawMarker {
                time_sec: 0.0,
                bpm: 120.0,
                numerator: 4,
                denominator: 4,
                linear: false,
            },
            RawMarker {
                time_sec: 2.0,
                bpm: 90.0,
                numerator: 3,
                denominator: 4,
                linear: false,
            },
        ])
        .unwrap();
        assert_eq!(map.tempo, vec![(0.0, 120.0), (2.0, 90.0)]);
        assert_eq!(map.meter, vec![(0.0, 4, 4), (2.0, 3, 4)]);
        assert_eq!(map.bpm_at(0.5), Some(120.0));
        assert_eq!(map.bpm_at(2.5), Some(90.0));
        assert_eq!(map.meter_at(2.0), Some((3, 4)));
    }

    /// 线性段按 4 段采样近似成阶梯 —— 与 `build_tempo_map_from_reaper` 同语义。
    #[test]
    fn linear_tempo_segments_are_sampled_like_the_reaper_importer() {
        let map =
            host_tempo_map_from_markers(&[marker(0.0, 120.0, true), marker(4.0, 160.0, false)])
                .unwrap();
        let bpm_at = |sec: f64| map.bpm_at(sec).unwrap();
        // 4 段：0 / 1 / 2 / 3 秒的阶梯值，最后一段在 4 秒处到 160。
        assert!((bpm_at(0.0) - 120.0).abs() < 1e-9);
        assert!((bpm_at(1.0) - 130.0).abs() < 1e-9);
        assert!((bpm_at(2.0) - 140.0).abs() < 1e-9);
        assert!((bpm_at(3.0) - 150.0).abs() < 1e-9);
        assert!((bpm_at(4.0) - 160.0).abs() < 1e-9);
    }

    /// bpm 0 的拍号 marker 继承上一条速度，不能因为 bpm 为 0 把拍号一起丢掉。
    #[test]
    fn meter_only_marker_inherits_the_previous_bpm() {
        let map = host_tempo_map_from_markers(&[
            marker(0.0, 120.0, false),
            RawMarker {
                time_sec: 4.0,
                bpm: 0.0,
                numerator: 3,
                denominator: 4,
                linear: false,
            },
        ])
        .unwrap();
        assert_eq!(map.tempo, vec![(0.0, 120.0), (4.0, 120.0)]);
        assert_eq!(map.meter, vec![(0.0, 4, 4), (4.0, 3, 4)]);
    }

    /// 负/非零工程起点整体平移到 0，marker 之间的相对位置不丢。
    #[test]
    fn negative_project_origin_is_shifted_not_clamped() {
        let map =
            host_tempo_map_from_markers(&[marker(-2.0, 120.0, false), marker(2.0, 90.0, false)])
                .unwrap();
        assert_eq!(map.tempo, vec![(0.0, 120.0), (4.0, 90.0)]);
    }

    /// 起止 BPM 相同（或非线性的）段不产生采样点。
    #[test]
    fn flat_or_stepped_segments_are_not_sampled() {
        let flat =
            host_tempo_map_from_markers(&[marker(0.0, 120.0, true), marker(4.0, 120.0, false)])
                .unwrap();
        assert_eq!(flat.tempo, vec![(0.0, 120.0), (4.0, 120.0)]);
        let stepped =
            host_tempo_map_from_markers(&[marker(0.0, 120.0, false), marker(4.0, 160.0, false)])
                .unwrap();
        assert_eq!(stepped.tempo, vec![(0.0, 120.0), (4.0, 160.0)]);
    }
}
