//! `MidiEditOp` 的 JSON 契约：**前端实际发送的字面量**必须被后端原样接受。
//!
//! 【为什么值得一个跨 crate 的测试】`MidiEditOp` 是枚举，变体名走 `rename_all`
//! （snake_case），变体**字段**名走 `rename_all_fields`（camelCase）。这两个属性
//! 住在两个名字空间里，只写前一个时编译器与类型检查都不会报错 —— 坏掉的只有
//! 运行时反序列化，而且只坏在"字段名含下划线"的那几个变体上。曾经的症状是
//! **内容长度完全改不动**：前端发 `{"type":"set_length","lengthSec":8}`，后端要
//! `length_sec`，`serde_json::from_value` 失败 → 命令层返回 `invalid_patch`，
//! 而前端当时把它静默丢弃，于是"点确定没有任何反应"。
//!
//! 这个测试的价值不在于断言"能解析"，而在于它**逐变体抄写前端源码里的字面量**。
//! 前端改键名而这里没改，测试就会红 —— 这正是上一轮缺的那道闸。

use hifishifter_kernel::midi_edit::{MidiEditOp, MidiEditPatch};

/// 前端 `toBackendNote` 产出的音符形状（`types.ts`）。
fn backend_note() -> serde_json::Value {
    serde_json::json!({
        "start_sec": 0.5,
        "end_sec": 1.0,
        "note": 60,
        "velocity": 100,
        "channel": 0,
        "muted": false,
        "release_velocity": 0
    })
}

/// 前端 `toBackendExpression` 产出的表情事件形状（`types.ts`）。
fn backend_expression() -> serde_json::Value {
    serde_json::json!({
        "time_sec": 0.25,
        "kind": { "type": "control_change", "channel": 0, "controller": 11, "value": 64 }
    })
}

/// 七个变体，逐条用**前端源码里的字面量**构造。
fn editor_payload() -> serde_json::Value {
    serde_json::json!([
        { "type": "insert_notes", "notes": [backend_note()] },
        { "type": "remove_notes", "indices": [0] },
        { "type": "update_notes", "updates": [{ "index": 0, "note": backend_note() }] },
        { "type": "replace_notes", "notes": [backend_note()] },
        { "type": "set_expression", "expression": [backend_expression()] },
        { "type": "set_length", "lengthSec": 8.0 },
        { "type": "set_name", "name": "Verse" }
    ])
}

#[test]
fn every_op_accepts_the_camel_case_payload_the_editor_sends() {
    let patch: MidiEditPatch = serde_json::from_value(
        serde_json::json!({ "expectedHash": "abc", "ops": editor_payload() }),
    )
    .expect("every op must accept the payload the editor actually sends");

    assert_eq!(patch.expected_hash, "abc");
    assert_eq!(patch.ops.len(), 7);

    // 逐变体确认它被解析成了**那个**变体（而不是悄悄落到某个默认值上）。
    assert!(matches!(&patch.ops[0], MidiEditOp::InsertNotes { notes } if notes.len() == 1));
    assert!(matches!(&patch.ops[1], MidiEditOp::RemoveNotes { indices } if indices == &[0]));
    assert!(matches!(&patch.ops[2], MidiEditOp::UpdateNotes { updates } if updates.len() == 1));
    assert!(matches!(&patch.ops[3], MidiEditOp::ReplaceNotes { notes } if notes.len() == 1));
    assert!(
        matches!(&patch.ops[4], MidiEditOp::SetExpression { expression } if expression.len() == 1)
    );
    assert!(
        matches!(&patch.ops[5], MidiEditOp::SetLength { length_sec } if (length_sec - 8.0).abs() < 1e-9),
        "set_length must read the length from the camelCase lengthSec key"
    );
    assert!(matches!(&patch.ops[6], MidiEditOp::SetName { name } if name == "Verse"));
}

/// 序列化方向同样钉住：后端回给前端 / 插件的补丁只有一种键名。
///
/// 【为什么要管序列化】补丁会被插件侧、脚本、日志原样转述。如果序列化发
/// `length_sec` 而反序列化只认 `lengthSec`，就会造出"自己写的补丁自己读不回来"
/// 的死循环。两边都用 camelCase，问题消失。
#[test]
fn set_length_serializes_with_the_same_key_it_deserializes() {
    let op = MidiEditOp::SetLength { length_sec: 4.5 };
    let json = serde_json::to_value(&op).expect("op must serialize");
    assert_eq!(json["type"], "set_length");
    assert_eq!(json["lengthSec"], 4.5);
    assert!(
        json.get("length_sec").is_none(),
        "the wire format must not carry the snake_case field name"
    );
}

/// 旧调用方（插件、脚本、缓存补丁）继续发 `length_sec` 也不能炸。
#[test]
fn set_length_still_accepts_the_legacy_snake_case_key() {
    let patch: MidiEditPatch = serde_json::from_value(
        serde_json::json!({ "ops": [{ "type": "set_length", "length_sec": 2.5 }] }),
    )
    .expect("legacy snake_case payload must keep working");
    assert!(
        matches!(&patch.ops[0], MidiEditOp::SetLength { length_sec } if (length_sec - 2.5).abs() < 1e-9)
    );
}
