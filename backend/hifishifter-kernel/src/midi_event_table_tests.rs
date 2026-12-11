//! `midi_event_table` 的行为回归。
//!
//! 这些测试只碰纯字节，不构造宿主；它们钉住的是“写回时不得丢数据”的四条底线：
//! 空表、mute flags、SysEx/Meta 原样、坏 delta 拒绝。

use super::{expression_message, MidiEvent, MidiEventTable};
use crate::midi_take::{MidiExpressionKind, MidiTakeData};

fn event(tick: i64, flags: u8, message: &[u8]) -> MidiEvent {
    MidiEvent::new(tick, flags, message.to_vec())
}

#[test]
fn an_empty_table_round_trips_as_an_empty_table() {
    let table = MidiEventTable::default();
    let bytes = table.encode().unwrap();
    assert!(bytes.is_empty());
    assert_eq!(MidiEventTable::decode(&bytes).unwrap(), table);
}

#[test]
fn a_note_on_and_note_off_round_trip() {
    let table = MidiEventTable::new(vec![
        event(0, 0, &[0x90, 60, 100]),
        event(480, 0, &[0x80, 60, 64]),
    ]);
    let bytes = table.encode().unwrap();
    let decoded = MidiEventTable::decode(&bytes).unwrap();
    assert_eq!(decoded.events, table.events);
    let notes = decoded.notes(|tick| Some(tick as f64 / 480.0));
    assert_eq!(notes.len(), 1);
    assert_eq!(notes[0].note, 60.0);
    assert_eq!(notes[0].velocity, 100);
    assert_eq!(notes[0].release_velocity, 64);
}

#[test]
fn note_off_sorts_before_note_on_at_the_same_tick() {
    let table = MidiEventTable::new(vec![
        event(120, 0, &[0x90, 62, 90]),
        event(120, 0, &[0x80, 60, 0]),
    ]);
    let decoded = MidiEventTable::decode(&table.encode().unwrap()).unwrap();
    assert_eq!(decoded.events[0].message[0], 0x80);
    assert_eq!(decoded.events[1].message[0], 0x90);
}

#[test]
fn mute_flags_survive_the_round_trip() {
    let table = MidiEventTable::new(vec![
        event(0, 2, &[0x90, 60, 100]),
        event(480, 2, &[0x80, 60, 0]),
    ]);
    let decoded = MidiEventTable::decode(&table.encode().unwrap()).unwrap();
    assert_eq!(decoded.events[0].flags, 2);
    let notes = decoded.notes(|tick| Some(tick as f64));
    assert_eq!(notes.len(), 1);
    assert!(notes[0].muted, "mute 是 flags bit 2，不是删除");
}

#[test]
fn sysex_and_meta_bytes_are_preserved_verbatim() {
    let sysex = vec![0xF0, 0x7E, 0x7F, 0x06, 0x01, 0xF7];
    let meta = vec![0xFF, 0x03, 0x05, b'h', b'e', b'l', b'l', b'o'];
    let table = MidiEventTable::new(vec![
        event(10, 0, &sysex),
        event(20, 0, &meta),
    ]);
    let bytes = table.encode().unwrap();
    let decoded = MidiEventTable::decode(&bytes).unwrap();
    assert_eq!(decoded.events[0].message, sysex);
    assert_eq!(decoded.events[1].message, meta);
    let expression = decoded.expression(|tick| Some(tick as f64));
    assert_eq!(expression.len(), 2);
    assert!(matches!(
        expression[0].kind,
        MidiExpressionKind::Raw { ref data } if data == &sysex
    ));
    assert!(matches!(
        expression[1].kind,
        MidiExpressionKind::Raw { ref data } if data == &meta
    ));
}

#[test]
fn raw_messages_can_be_encoded_back_without_changes() {
    let raw = vec![0xF4, 0x01, 0x02, 0x03];
    let message = expression_message(&MidiExpressionKind::Raw { data: raw.clone() }).unwrap();
    assert_eq!(message, raw);
}

#[test]
fn negative_delta_is_rejected() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(-1i32).to_le_bytes());
    bytes.push(0);
    bytes.extend_from_slice(&3i32.to_le_bytes());
    bytes.extend_from_slice(&[0x90, 60, 100]);
    assert!(MidiEventTable::decode(&bytes).is_err());
}

#[test]
fn oversized_message_is_rejected() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&0i32.to_le_bytes());
    bytes.push(0);
    bytes.extend_from_slice(&(super::MIDI_EVENT_MAX_MESSAGE_LEN as i32 + 1).to_le_bytes());
    assert!(MidiEventTable::decode(&bytes).is_err());
}

#[test]
fn empty_table_is_not_a_midi_take_data_error() {
    let table = MidiEventTable::default();
    let mut data = MidiTakeData::new_midi_take(Vec::new(), 4.0, "empty".into());
    data.notes = table.notes(|tick| Some(tick as f64));
    data.expression = table.expression(|tick| Some(tick as f64));
    data.normalize();
    data.refresh_hash();
    assert!(data.notes.is_empty());
    assert!(data.expression.is_empty());
    assert!(!data.content_hash.is_empty());
}
