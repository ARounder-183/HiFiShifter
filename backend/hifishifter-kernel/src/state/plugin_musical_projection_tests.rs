//! `plugin_musical_projection`（ARA musical context 投影）的契约测试。

use super::*;
use crate::config::{PluginMusicalContext, PluginScalePoint};

fn point(position_sec: f64, key: &str) -> PluginScalePoint {
    PluginScalePoint {
        position_sec,
        key: Some(key.to_string()),
        name: None,
        notes: None,
    }
}

/// 基准音阶必须真的落到渲染锚点上 —— 这正是"插件里音阶没生效"那条缺陷的判据。
#[test]
fn base_scale_reaches_project_scale_notes() {
    let mut musical = PluginMusicalContext::default();
    musical.base_scale = "Gb".to_string();
    let (notes, map) = plugin_musical_projection(&musical, 120.0, 4, 4);
    assert_eq!(notes, scale_notes_for_key("Gb").unwrap());
    assert!(
        map.is_none(),
        "no scale points means no tempo map (keep the plugin's default state)"
    );
}

/// 自定义音阶开启时压过基准键名；这是插件里唯一能让"自定义音阶"生效的路径。
#[test]
fn custom_scale_wins_when_enabled() {
    let mut musical = PluginMusicalContext::default();
    musical.base_scale = "C".to_string();
    musical.use_custom_scale = true;
    musical.custom_scale = Some(crate::project::CustomScale {
        id: "cs".to_string(),
        name: "Whole tone".to_string(),
        notes: vec![0, 2, 4, 6, 8, 10],
    });
    let (notes, _) = plugin_musical_projection(&musical, 120.0, 4, 4);
    assert_eq!(notes, vec![0, 2, 4, 6, 8, 10]);
}

/// 变化点必须产出一条以 0 位置初始点开头的 Tempo Map，宿主 BPM/拍号如实填在每个点上。
#[test]
fn scale_points_build_a_tempo_map_with_an_explicit_initial_point() {
    let mut musical = PluginMusicalContext::default();
    musical.scale_points = vec![point(4.0, "Gb")];
    let (notes, map) = plugin_musical_projection(&musical, 96.0, 3, 4);
    assert_eq!(notes, scale_notes_for_key("C").unwrap());
    let map = map.expect("scale points must produce a tempo map");
    assert_eq!(map.len(), 2);
    // 0 位置初始点必须显式带拍号（前端 effectiveTimeSignatures 依赖它）。
    assert_eq!(map[0].position_sec, 0.0);
    assert_eq!(map[0].numerator, Some(3));
    assert_eq!(map[0].denominator, Some(4));
    assert_eq!(map[0].bpm, 96.0);
    assert_eq!(
        map[0].scale.as_ref().and_then(|scale| scale.key.as_deref()),
        Some("C"),
        "the initial point carries the project base scale"
    );
    assert_eq!(map[1].position_sec, 4.0);
    assert_eq!(
        map[1].scale.as_ref().and_then(|scale| scale.key.as_deref()),
        Some("Gb")
    );
}

/// 已经带 0 位置变化点时不再补初始点（否则同一位置两个点，破坏严格递增）。
#[test]
fn a_point_at_zero_is_not_duplicated() {
    let mut musical = PluginMusicalContext::default();
    musical.scale_points = vec![point(0.0, "D"), point(8.0, "A")];
    let (_, map) = plugin_musical_projection(&musical, 120.0, 4, 4);
    let map = map.unwrap();
    assert_eq!(map.len(), 2);
    assert_eq!(map[0].position_sec, 0.0);
    assert_eq!(map[1].position_sec, 8.0);
}

/// 无效点被丢弃、未知键名被拒；全部无效时退回"无 Tempo Map"。
#[test]
fn invalid_points_are_dropped() {
    let mut musical = PluginMusicalContext::default();
    musical.scale_points = vec![
        PluginScalePoint {
            position_sec: f64::NAN,
            key: Some("C".to_string()),
            name: None,
            notes: None,
        },
        PluginScalePoint {
            position_sec: 2.0,
            key: Some("H".to_string()),
            name: None,
            notes: None,
        },
        PluginScalePoint {
            position_sec: 3.0,
            key: None,
            name: None,
            notes: Some(vec![]),
        },
    ];
    let (_, map) = plugin_musical_projection(&musical, 120.0, 4, 4);
    assert!(map.is_none(), "no usable point means no tempo map");
}

/// **端到端**：投影出来的 Tempo Map 必须真的让 `scale_segments()` 产生两段 ——
/// 也就是"随时间变化的音阶"确实生效，而不只是数据摆在那里。
#[test]
fn the_projection_actually_drives_scale_segments() {
    let mut musical = PluginMusicalContext::default();
    musical.base_scale = "C".to_string();
    musical.scale_points = vec![point(4.0, "Gb")];
    let (notes, map) = plugin_musical_projection(&musical, 120.0, 4, 4);
    let mut timeline = TimelineState::default();
    timeline.project_scale_notes = notes;
    timeline.tempo_map = map;
    let segments = timeline.scale_segments();
    assert_eq!(segments.len(), 2, "one segment per effective scale");
    assert_eq!(segments[0].0, 0.0);
    assert_eq!(segments[0].1, scale_notes_for_key("C").unwrap());
    assert_eq!(segments[1].0, 4.0);
    assert_eq!(segments[1].1, scale_notes_for_key("Gb").unwrap());
    // 音阶变了，渲染缓存键也必须跟着变（否则改音阶会命中旧缓存）。
    let mut other = timeline.clone();
    other.tempo_map = None;
    assert_ne!(
        timeline.render_scale_signature(),
        other.render_scale_signature()
    );
}

/// id 必须是确定性的：随机 id 会让 `workspace_projection` 每轮都变，
/// `ensure_loaded` 的早退永远不成立（每次回调都整体重载）。
#[test]
fn ids_are_deterministic() {
    let mut musical = PluginMusicalContext::default();
    musical.scale_points = vec![point(4.0, "Gb"), point(9.0, "A")];
    let (_, first) = plugin_musical_projection(&musical, 120.0, 4, 4);
    let (_, second) = plugin_musical_projection(&musical, 120.0, 4, 4);
    assert_eq!(first, second);
}

fn tempo_point(position_sec: f64, bpm: f64) -> TempoPointData {
    TempoPointData {
        id: String::new(),
        position_sec,
        bpm,
        numerator: Some(4),
        denominator: Some(4),
        scale: None,
    }
}

fn empty_scale() -> TempoScaleData {
    TempoScaleData {
        key: None,
        name: None,
        notes: None,
    }
}

/// **宿主 map 优先**：宿主有完整 tempo map 时插件自管 map 不参与（不造第二个真相）。
#[test]
fn a_host_tempo_map_wins_over_the_plugin_owned_map() {
    let host = HostTempoMap {
        tempo: vec![(0.0, 100.0), (2.0, 80.0)],
        meter: vec![(0.0, 3, 4)],
    };
    let plugin = vec![tempo_point(0.0, 150.0), tempo_point(1.0, 155.0)];
    let map =
        compose_plugin_tempo_map(Some(&host), Some(&plugin), &[], &empty_scale(), 120.0, 4, 4)
            .unwrap();
    assert_eq!(map.len(), 2, "host skeleton only: {map:?}");
    assert_eq!(map[0].position_sec, 0.0);
    assert_eq!(map[0].bpm, 100.0);
    assert_eq!(map[0].numerator, Some(3));
    assert_eq!(map[1].position_sec, 2.0);
    assert_eq!(map[1].bpm, 80.0);
    // 拍号向前继承（2 秒处没有新拍号，沿用 3/4）。
    assert_eq!(map[1].numerator, Some(3));
    assert_eq!(map[1].denominator, Some(4));
}

/// 宿主 map 的首点不在 0 时补一个 0 位置点（带生效 BPM / 拍号），且 id 确定。
#[test]
fn a_host_map_without_a_zero_point_gets_one() {
    let host = HostTempoMap {
        tempo: vec![(1.0, 96.0)],
        meter: vec![(1.0, 6, 8)],
    };
    let map =
        compose_plugin_tempo_map(Some(&host), None, &[], &empty_scale(), 120.0, 4, 4).unwrap();
    assert_eq!(map.len(), 2, "{map:?}");
    assert_eq!(map[0].position_sec, 0.0);
    assert_eq!(
        map[0].bpm, 96.0,
        "0 点取最早的宿主读数（bpm_at 回落到首点）"
    );
    assert_eq!(map[0].numerator, Some(6));
    assert_eq!(map[0].denominator, Some(8));
    assert_eq!(map[0].id, "plugin-tempo-0");
    assert_eq!(map[1].id, "plugin-tempo-1");
}

/// 音阶点落在宿主骨架之外时插入新点：BPM / 拍号取该位置的生效值。
#[test]
fn a_scale_point_inserts_into_the_host_skeleton_with_the_effective_tempo() {
    let host = HostTempoMap {
        tempo: vec![(0.0, 100.0), (4.0, 140.0)],
        meter: vec![(0.0, 4, 4), (4.0, 3, 4)],
    };
    let musical = PluginMusicalContext {
        scale_points: vec![point(2.0, "Gb")],
        ..Default::default()
    };
    let map = compose_plugin_tempo_map(
        Some(&host),
        None,
        &musical.scale_points,
        &empty_scale(),
        120.0,
        4,
        4,
    )
    .unwrap();
    assert_eq!(map.len(), 3, "{map:?}");
    let inserted = map
        .iter()
        .find(|p| (p.position_sec - 2.0).abs() < 1e-9)
        .expect("scale point inserted");
    assert_eq!(inserted.bpm, 100.0, "2 秒处生效的宿主 BPM");
    assert_eq!(inserted.numerator, Some(4));
    assert_eq!(inserted.denominator, Some(4));
    assert_eq!(
        inserted
            .scale
            .as_ref()
            .and_then(|scale| scale.key.as_deref()),
        Some("Gb")
    );
    // 所有 id 重新按位置编号（确定性）。
    assert!(map
        .iter()
        .enumerate()
        .all(|(index, p)| p.id == format!("plugin-tempo-{index}")));
}

/// 宿主没有 map 时用插件自管 map；没有 0 点也会补。
#[test]
fn a_plugin_owned_map_is_used_when_the_host_has_none() {
    let plugin = vec![tempo_point(3.0, 88.0)];
    let map =
        compose_plugin_tempo_map(None, Some(&plugin), &[], &empty_scale(), 120.0, 4, 4).unwrap();
    assert_eq!(map.len(), 2, "{map:?}");
    assert_eq!(map[0].position_sec, 0.0);
    assert_eq!(map[0].bpm, 88.0, "0 点沿用首点 BPM");
    assert_eq!(map[0].numerator, Some(4));
    assert_eq!(map[0].denominator, Some(4));
    assert_eq!(map[1].position_sec, 3.0);
    assert_eq!(map[1].bpm, 88.0);
}

/// 什么都没有 ⇒ None（时间线回到全局 BPM）。
#[test]
fn no_host_no_plugin_no_scales_means_no_tempo_map() {
    assert!(compose_plugin_tempo_map(None, None, &[], &empty_scale(), 120.0, 4, 4).is_none());
}
