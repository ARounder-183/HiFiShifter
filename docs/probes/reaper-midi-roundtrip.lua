-- reaper-midi-roundtrip.lua —— 宿主 MIDI **事件表**的真机探针（计划 I606 / I643）。
--
-- 【为什么必须真机】这一轮把"宿主事件表"变成唯一的内容表示，而它的三条前提只能在
-- 真实 REAPER 里成立：
--   1. 空 take 的 `MIDI_GetAllEvts` 到底返回什么（0 字节？还是 12 字节的 all-notes-off？）；
--   2. 静音音符是**事件表里的 flags 位**，不是"不存在"；
--   3. SysEx / Meta 原样写回之后字节不变。
-- 这三条错了都不会抛异常：用户看到的是"我静音的音符消失了"或"宿主里的一段私有状态
-- 自己没了"。
--
-- 【怎么跑】REAPER → Actions → Show action list → New action → Load ReaScript，
-- 选中本文件后运行。结论同时打到 ReaScript Console 与脚本同目录的
-- `reaper-midi-roundtrip.log`（可用 `HFS_PROBE_LOG` 覆盖路径）。
--
-- 【它会动工程】建议在新建的空工程里跑；脚本建一条临时轨道与一个 MIDI item，
-- 结束时**不删除**（保留现场，方便你在内置 MIDI 编辑器里核对）。

local script_path = ({ reaper.get_action_context() })[2]
if not script_path or script_path == "" then
    local source = debug.getinfo(1, "S").source or ""
    script_path = source:gsub("^@", "")
end
local script_dir = script_path:match("^(.*[\\/])") or ""
local log_path = _G.HFS_PROBE_LOG or (script_dir .. "reaper-midi-roundtrip.log")
local log_file = io.open(log_path, "w")

local failures = 0

local function log(fmt, ...)
    local line = string.format(fmt, ...)
    reaper.ShowConsoleMsg(line .. "\n")
    if log_file then
        log_file:write(line, "\n")
        log_file:flush()
    end
end

local function check(ok, name, detail)
    if ok then
        log("[PASS] %s%s", name, detail and ("  (" .. detail .. ")") or "")
    else
        failures = failures + 1
        log("[FAIL] %s%s", name, detail and ("  (" .. detail .. ")") or "")
    end
end

local function truthy(value)
    return value ~= nil and value ~= false and value ~= 0
end

local function hex_hash(hash)
    if not hash or #hash == 0 then return "<empty>" end
    local out = {}
    for i = 1, #hash do out[#out + 1] = string.format("%02x", hash:byte(i)) end
    return table.concat(out)
end

-- 【事件表的物理格式】每条事件 = delta(i32 LE) + flags(u8) + len(i32 LE) + message。
-- 解析只用于**读回证据**：产品写回时不经过这份解析（它按原始字节重排）。
local function parse_events(buffer)
    local events = {}
    local index = 1
    while index + 8 <= #buffer do
        local delta = string.unpack("<i4", buffer, index)
        local flags = string.byte(buffer, index + 4)
        local len = string.unpack("<i4", buffer, index + 5)
        local message = buffer:sub(index + 9, index + 8 + len)
        events[#events + 1] = { delta = delta, flags = flags, len = len, message = message }
        index = index + 9 + len
    end
    return events
end

local function read_events(take)
    local ok, buffer = reaper.MIDI_GetAllEvts(take, "")
    if not truthy(ok) then return nil, 0 end
    return buffer, #buffer
end

local function write_events(take, buffer)
    return truthy(reaper.MIDI_SetAllEvts(take, buffer))
end

local function read_hash(take)
    local ok, hash = reaper.MIDI_GetHash(take, true, "")
    if not truthy(ok) then return nil end
    return hash
end

log("== HiFiShifter REAPER MIDI round-trip probe ==")
log("REAPER %s  (%s)", tostring(reaper.GetAppVersion()), tostring(reaper.GetOS()))

local project = 0
reaper.InsertTrackAtIndex(0, true)
local track = reaper.GetTrack(project, 0)
reaper.GetSetMediaTrackInfo_String(track, "P_NAME", "HFS MIDI ROUNDTRIP", true)
local item = reaper.CreateNewMIDIItemInProj(track, 1.0, 5.0, false)
local take = reaper.GetActiveTake(item)
check(take ~= nil, "R0 新建 MIDI item 成功")
if not take then
    log("== 中止：没有 take ==")
    if log_file then log_file:close() end
    return
end

----------------------------------------------------------------------
-- R1 空 take：它是"空"，不是"坏"
----------------------------------------------------------------------
local is_midi = reaper.TakeIsMIDI(take)
check(truthy(is_midi), "R1 空 take 的 TakeIsMIDI 为 true")
local count_ok, note_count, cc_count, text_count = reaper.MIDI_CountEvts(take)
check(
    truthy(count_ok) and note_count == 0,
    "R1 空 take 的 MIDI_CountEvts 返回 true 且 n=0",
    string.format("ok=%s notes=%s cc=%s text=%s", tostring(count_ok), tostring(note_count), tostring(cc_count), tostring(text_count))
)
local empty_buffer, empty_len = read_events(take)
check(empty_buffer ~= nil, "R1 空 take 的 MIDI_GetAllEvts 可读", "len=" .. tostring(empty_len))
--[[【这条为什么要记录而不是断言】REAPER 对"刚建出来的空 item"会在事件表里放一条
12 字节的 all-notes-off（CC123）。它既不是音符也不是用户内容，但**它不是 0 字节** ——
所以"空"的判据只能是"没有音符"，不能是"表长度为 0"。这里把实测值打出来，
两个合法取值都算通过：0（我们写过之后）与 12（宿主自己的初始态）。
 ]]
local empty_events = empty_buffer and parse_events(empty_buffer) or {}
local only_all_notes_off = #empty_events == 0
for _, event in ipairs(empty_events) do
    local status = string.byte(event.message, 1) or 0
    local controller = string.byte(event.message, 2) or 0
    if status == 0xB0 and controller == 123 then only_all_notes_off = true end
end
check(
    empty_len == 0 or (empty_len == 12 and only_all_notes_off),
    "R1 空 take 的事件表是 0 字节，或恰好一条 12 字节的 all-notes-off",
    "len=" .. tostring(empty_len)
)

----------------------------------------------------------------------
-- R2 空内容写回：0 字节优先，且写完仍然是一条 MIDI take
----------------------------------------------------------------------
check(write_events(take, ""), "R2 用 0 字节写回空内容被宿主接受")
local after_empty_buffer, after_empty_len = read_events(take)
check(after_empty_len == 0, "R2 写回后事件表真的是 0 字节", "len=" .. tostring(after_empty_len))
check(truthy(reaper.TakeIsMIDI(take)), "R2 0 字节写回后仍然是 MIDI take")
check(
    truthy((reaper.MIDI_CountEvts(take))),
    "R2 0 字节写回后 MIDI_CountEvts 仍然可用"
)

----------------------------------------------------------------------
-- R3 mute 是 flags 位，不是删除
----------------------------------------------------------------------
local TICKS_PER_BEAT = 960
local function tick(seconds)
    -- 探针工程默认 120 BPM：一拍 0.5 秒。
    return math.floor(seconds * 2.0 * TICKS_PER_BEAT + 0.5)
end
reaper.MIDI_InsertNote(take, false, true, tick(0.5), tick(1.0), 0, 60, 100, false)
reaper.MIDI_Sort(take)
local muted_buffer = read_events(take)
local muted_events = muted_buffer and parse_events(muted_buffer) or {}
local note_on_flags = nil
for _, event in ipairs(muted_events) do
    local status = string.byte(event.message, 1) or 0
    if status >= 0x90 and status <= 0x9F then note_on_flags = event.flags end
end
check(
    note_on_flags == 2,
    "R3 静音音符的 note-on 事件 flags == 2（bit 2）",
    "flags=" .. tostring(note_on_flags) .. " events=" .. tostring(#muted_events)
)
check(#muted_events >= 2, "R3 静音音符仍然**在**事件表里（mute 不是删除）", "events=" .. tostring(#muted_events))

----------------------------------------------------------------------
-- R4 SysEx / Meta 原样写回
----------------------------------------------------------------------
local TEXT_EVENT_TYPE = 0x01 -- text event（meta）
local SYSEX_EVENT_TYPE = 0xF0
local text_payload = "HFS-PROBE-TEXT"
local sysex_payload = string.char(0xF0, 0x7E, 0x7F, 0x09, 0x01, 0xF7)
reaper.MIDI_InsertTextSysexEvt(take, false, false, tick(0.25), TEXT_EVENT_TYPE, text_payload)
reaper.MIDI_InsertTextSysexEvt(take, false, false, tick(0.75), SYSEX_EVENT_TYPE, sysex_payload)
reaper.MIDI_Sort(take)

local function find_text_event(payload)
    local ok, index = reaper.MIDI_GetTextSysexEvt(take, -1)
    local found = 0
    local total = 0
    -- 【为什么要遍历】`idx=-1` 只是拿总数；逐条读才知道内容有没有变。
    local scan = 0
    while true do
        local got, _selected, _muted, _ppq, evt_type, text = reaper.MIDI_GetTextSysexEvt(take, scan)
        if not truthy(got) then break end
        total = total + 1
        if text == payload then found = found + 1 end
        scan = scan + 1
        if scan > 10000 then break end
    end
    return found, total
end

local text_found, text_total = find_text_event(text_payload)
check(text_found == 1, "R4 写入的 text(meta) 事件读回逐字节一致", "found=" .. tostring(text_found) .. " total=" .. tostring(text_total))
local sysex_found = find_text_event(sysex_payload)
check(sysex_found == 1, "R4 写入的 SysEx 事件读回逐字节一致", "found=" .. tostring(sysex_found))

local before_write_buffer = read_events(take)
check(write_events(take, before_write_buffer), "R4 整表原样写回被宿主接受")
local after_write_buffer, after_write_len = read_events(take)
check(
    after_write_buffer == before_write_buffer,
    "R4 写回后事件表逐字节相同（SysEx / Meta 没有丢）",
    "before=" .. tostring(#before_write_buffer) .. " after=" .. tostring(after_write_len)
)

----------------------------------------------------------------------
-- R5 内容哈希：原样写回不变，改内容就变
----------------------------------------------------------------------
local hash_before = read_hash(take)
check(hash_before ~= nil and #hash_before > 0, "R5 写回前 MIDI_GetHash 可读", hex_hash(hash_before))
check(write_events(take, after_write_buffer), "R5 第二次原样写回被接受")
local hash_after = read_hash(take)
check(
    hash_before ~= nil and hash_after == hash_before,
    "R5 原样写回之后 contentHash 稳定",
    hex_hash(hash_before) .. " vs " .. hex_hash(hash_after)
)
reaper.MIDI_InsertNote(take, false, false, tick(1.5), tick(2.0), 0, 67, 90, false)
reaper.MIDI_Sort(take)
local hash_changed = read_hash(take)
check(
    hash_changed ~= nil and hash_changed ~= hash_before,
    "R5 插入音符之后 contentHash 变化",
    hex_hash(hash_changed)
)

----------------------------------------------------------------------
-- R6 音符往返：音高 / 力度 / tick 都不许变
----------------------------------------------------------------------
local found_note, found_velocity, found_start = false, -1, -1
local total_notes = select(2, reaper.MIDI_CountEvts(take))
for index = 0, math.max(0, total_notes - 1) do
    local got, _selected, _muted, start_ppq, _end_ppq, _channel, pitch, velocity = reaper.MIDI_GetNote(take, index)
    if truthy(got) and pitch == 67 then
        found_note, found_velocity, found_start = true, velocity, start_ppq
    end
end
check(found_note and found_velocity == 90, "R6 写入的音符读回音高与力度一致", string.format("velocity=%d", found_velocity))
check(
    found_start == tick(1.5),
    "R6 音符起点 tick 未被缩放",
    string.format("start=%d expected=%d", found_start, tick(1.5))
)

log("")
if failures == 0 then
    log("== 全部通过 ==")
else
    log("== 有 %d 项失败 ==", failures)
end
if log_file then log_file:close() end
