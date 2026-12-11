//! 插件状态载荷的容器：`HFS5` 头 + deflate。
//!
//! # 为什么需要二进制容器
//!
//! 旧载荷是裸 JSON：一条 5 毫秒帧的曲线数组里每个样本都写成 `-1.0` / `0.0`
//! （4–5 字节/样本），19,300 个样本 × 3 条曲线 = 251 KB。而它们**全是默认值**。
//! 内容本身只由用户编辑量决定，工程长度不该出现在体积里；deflate 之后同样的一份
//! 载荷通常压到 2 KB 以下，把"工程多长"从体积里彻底去掉。
//!
//! # 为什么保留裸 JSON 的读路径
//!
//! v4 及更早的存档是裸 JSON。那不是"需要兼容的用户"，而是**已经写出来的工程文件**：
//! 读不了就是"打开工程，参数全没了"。读旧、写新是单向迁移的唯一正确形状。
//!
//! # 容器布局
//!
//! ```text
//! HFS5 | flags:u8 | uncompressed_len:u32le | payload
//! ```
//!
//! `flags` 只有两个值：`0` = payload 是裸 JSON（小载荷不压），`1` = payload 是
//! deflate。任何其它值都是"这份载荷不是本构建写的"，明确报错而不是猜。

use std::io::{Read, Write};

/// 容器魔数。读的一侧只认它，或"首字节是 `{`" 的旧 JSON。
pub(crate) const STATE_MAGIC: &[u8; 4] = b"HFS5";

/// 单份状态载荷的硬上限（**解压后**）。
///
/// 【为什么必须有】deflate 的压缩比没有上界：一份 100 KB 的输入可以解出 100 MB。
/// 没有上限时，一个损坏（或恶意）的工程文件就能让插件在恢复阶段申请任意内存。
/// 4 MiB 是"10 分钟工程 + 一万个用户音高点"的两倍余量。
pub(crate) const MAX_EDITS_BYTES: usize = 4 * 1024 * 1024;

/// 小于这个长度的载荷直接存裸 JSON：多一个 deflate 头只会更大。
const COMPRESS_THRESHOLD: usize = 1024;

const FLAG_RAW: u8 = 0;
const FLAG_DEFLATE: u8 = 1;

/// 把一份可序列化的状态编码成容器字节。
pub(crate) fn encode<T: serde::Serialize>(value: &T) -> Result<Vec<u8>, String> {
    let json = serde_json::to_vec(value).map_err(|error| error.to_string())?;
    if json.len() > MAX_EDITS_BYTES {
        return Err(format!(
            "plugin state is {} bytes, over the {} byte budget",
            json.len(),
            MAX_EDITS_BYTES
        ));
    }
    let uncompressed_len = u32::try_from(json.len())
        .map_err(|_| "plugin state does not fit the container header".to_owned())?;
    let mut out = Vec::with_capacity(json.len() / 4 + 9);
    out.extend_from_slice(STATE_MAGIC);
    if json.len() < COMPRESS_THRESHOLD {
        out.push(FLAG_RAW);
        out.extend_from_slice(&uncompressed_len.to_le_bytes());
        out.extend_from_slice(&json);
        return Ok(out);
    }
    let mut encoder =
        flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
    encoder
        .write_all(&json)
        .map_err(|error| error.to_string())?;
    let compressed = encoder.finish().map_err(|error| error.to_string())?;
    out.push(FLAG_DEFLATE);
    out.extend_from_slice(&uncompressed_len.to_le_bytes());
    out.extend_from_slice(&compressed);
    Ok(out)
}

/// 把容器字节还原成 JSON 文档。
///
/// 两种输入：本构建写的 `HFS5` 容器，以及 v4 及更早的裸 JSON。其它一律报错 ——
/// "看不懂"必须是一句可行动的话，不能静默当成空状态（那会把用户的编辑清空）。
pub(crate) fn decode(bytes: &[u8]) -> Result<serde_json::Value, String> {
    if let Some(rest) = bytes.strip_prefix(STATE_MAGIC.as_slice()) {
        return decode_container(rest);
    }
    let trimmed = bytes
        .iter()
        .position(|byte| !byte.is_ascii_whitespace())
        .map(|start| &bytes[start..])
        .unwrap_or_default();
    if trimmed.first() == Some(&b'{') {
        // v4 及更早：裸 JSON。
        return serde_json::from_slice(trimmed).map_err(|error| error.to_string());
    }
    Err("unrecognised plugin state container".into())
}

fn decode_container(rest: &[u8]) -> Result<serde_json::Value, String> {
    if rest.len() < 5 {
        return Err("plugin state container is truncated".into());
    }
    let flags = rest[0];
    let expected = u32::from_le_bytes(rest[1..5].try_into().unwrap_or([0; 4])) as usize;
    let payload = &rest[5..];
    if expected > MAX_EDITS_BYTES {
        return Err(format!(
            "plugin state claims {expected} bytes, over the {MAX_EDITS_BYTES} byte budget"
        ));
    }
    let json = match flags {
        FLAG_RAW => payload.to_vec(),
        FLAG_DEFLATE => {
            let mut out = Vec::with_capacity(expected);
            // 【为什么要 `take(expected + 1)`】解压上限必须在**读**的时候生效，
            // 而不是解完再检查：否则炸弹已经占满内存了。
            flate2::read::DeflateDecoder::new(payload)
                .take(expected as u64 + 1)
                .read_to_end(&mut out)
                .map_err(|error| error.to_string())?;
            out
        }
        other => return Err(format!("unknown plugin state container flag {other}")),
    };
    if json.len() != expected {
        return Err(format!(
            "plugin state length mismatch: header says {expected}, payload is {}",
            json.len()
        ));
    }
    serde_json::from_slice(&json).map_err(|error| error.to_string())
}

/// 测试用：把**任意**宿主可见的状态字节块解析成 `EditState` 的 JSON 文档。
///
/// 组件 state 可能是 `HFSSTATE` 容器（有 Capture 清单时），也可能就是裸的
/// `EditState` 字节（没有 Capture 数据时，见 `encode_state` 的注释）。两层都要剥。
///
/// 【为什么不是 `#[cfg(test)]`】调用方是 `editor::session::tests`，而那个模块按
/// `test-support` 特性编译 —— 外壳（`hifishifter-vst3`）的测试构建会打开这个特性，
/// 此时插件 crate 自己并不是 `cfg(test)`。两边的判据必须同一口径，否则
/// "特性开着、cfg 没开"的构建里这个函数凭空消失（E0425）。
#[cfg(any(test, feature = "test-support"))]
pub(crate) fn decode_component_state_json(bytes: &[u8]) -> serde_json::Value {
    let state = crate::component_state::ComponentState::decode(bytes)
        .expect("component state should decode");
    decode(&state.edits).expect("edit state should decode")
}

#[cfg(test)]
mod tests {
    use super::{decode, encode, MAX_EDITS_BYTES, STATE_MAGIC};

    fn small() -> serde_json::Value {
        serde_json::json!({"version": 5, "edits": {"revision": 1}})
    }

    /// 小载荷不压缩，但仍然是容器：读的一侧只有一条路径。
    #[test]
    fn a_small_payload_round_trips_without_compression() {
        let value = small();
        let bytes = encode(&value).unwrap();
        assert!(bytes.starts_with(STATE_MAGIC));
        assert_eq!(bytes[4], 0, "小载荷用裸 JSON 标志");
        assert_eq!(decode(&bytes).unwrap(), value);
    }

    /// 大载荷压缩，且往返逐值相等。
    #[test]
    fn a_large_payload_round_trips_through_deflate() {
        // 1 万个样本、全是同一个默认值 —— 正是真实工程的形状。
        let values = vec![-1.0f32; 10_000];
        let value = serde_json::json!({ "curves": { "dyn": values } });
        let bytes = encode(&value).unwrap();
        assert_eq!(bytes[4], 1, "大载荷用 deflate 标志");
        assert!(
            bytes.len() < 4096,
            "重复默认值必须压得很小，实际 {} 字节",
            bytes.len()
        );
        assert_eq!(decode(&bytes).unwrap(), value);
    }

    /// **v4 的裸 JSON 必须可读。**
    #[test]
    fn a_legacy_json_payload_is_readable() {
        let legacy = br#"  {"version":4,"edits":{"revision":7}}"#;
        let value = decode(legacy).unwrap();
        assert_eq!(value["version"], 4);
        assert_eq!(value["edits"]["revision"], 7);
    }

    /// 垃圾输入明确报错，不返回空状态。
    #[test]
    fn garbage_is_rejected_with_an_actionable_message() {
        assert!(decode(b"").is_err());
        assert!(decode(b"\x00\x01\x02").is_err());
        assert!(decode(b"HFS5").is_err(), "截断的头");
        assert!(decode(b"HFS5\x09\x00\x00\x00\x00").is_err(), "未知 flag");
    }

    /// 头部声明的长度与实际不符 ⇒ 报错（不是"尽力解析"）。
    #[test]
    fn a_length_mismatch_is_rejected() {
        let mut bytes = encode(&small()).unwrap();
        bytes[5] = bytes[5].wrapping_add(1);
        assert!(decode(&bytes).is_err());
    }

    /// deflate 炸弹在读的时候就被挡住。
    #[test]
    fn a_bomb_is_stopped_by_the_header_budget() {
        let mut header = Vec::from(*STATE_MAGIC);
        header.push(1);
        header.extend_from_slice(&(MAX_EDITS_BYTES as u32 + 1).to_le_bytes());
        assert!(decode(&header).is_err());
    }
}
