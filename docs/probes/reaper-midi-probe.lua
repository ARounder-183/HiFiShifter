-- reaper-midi-probe.lua —— HiFiShifter 插件 MIDI 写回的 Phase 0 探针。
--
-- 【为什么需要它】插件把音符写回宿主 MIDI take 时依赖三条**只能真机验证**的假设：
--   1. PPQ ↔ 工程秒 的换算与 item 的 POSITION / SOFFS / PLAYRATE 组合方式；
--   2. 写回之后 MIDI_GetHash 会变、读回与写入一致；
--   3. 一次手势只产生一个宿主 undo 步。
-- 这三条错了不会报错，只会让音符整体偏移或撤销栈炸开 —— 所以必须先在真机上量。
--
-- 【怎么跑】REAPER → Actions → Show action list → New action → Load ReaScript，
-- 选中本文件后运行。脚本会新建一条临时轨道并写入测试 item，报告同时打到
-- ReaScript Console 与脚本同目录的 reaper-midi-probe.log。
--
-- 【它会动工程】建议在**新建的空工程**里跑；脚本结束时不会自动删除测试轨道
-- （保留现场，方便你手动检查内置 MIDI 编辑器里的音符位置）。

local script_path = ({ reaper.get_action_context() })[2]
local script_dir = script_path:match("^(.*[\\/])") or ""
local log_path = script_dir .. "reaper-midi-probe.log"
local log_file = io.open(log_path, "w")

local failures = 0

local function log(fmt, ...)
    local line = string.format(fmt, ...)
    reaper.ShowConsoleMsg(line .. "\n")
    if log_file then log_file:write(line, "\n") end
end

local function check(ok, name, detail)
    if ok then
        log("[PASS] %s%s", name, detail and ("  (" .. detail .. ")") or "")
    else
        failures = failures + 1
        log("[FAIL] %s%s", name, detail and ("  (" .. detail .. ")") or "")
    end
end

local function hex_hash(hash)
    if not hash or #hash == 0 then return "<empty>" end
    local out = {}
    for i = 1, #hash do out[#out + 1] = string.format("%02x", hash:byte(i)) end
    return table.concat(out)
end

log("== HiFiShifter REAPER MIDI probe ==")
log("REAPER %s  (%s)", tostring(reaper.GetAppVersion()), tostring(reaper.GetOS()))

local project = 0

----------------------------------------------------------------------
-- P0.1 写回几何：PPQ ↔ 工程秒
----------------------------------------------------------------------
-- 场景：item 不在 0 秒、playrate 1.5、音符前有留白。
-- 期望：音符的工程时间 == item 起点 + (源域时间 - SOFFS) / playrate。
local ITEM_POSITION = 3.25
local ITEM_LENGTH = 4.0
local PLAYRATE = 1.5
local LEADING_GAP_SEC = 0.5
local TICKS_PER_BEAT = 960
local SOURCE_BPM = 120.0

reaper.InsertTrackAtIndex(0, true)
local track = reaper.GetTrack(project, 0)
reaper.GetSetMediaTrackInfo_String(track, "P_NAME", "HFS MIDI PROBE", true)

local item = reaper.CreateNewMIDIItemInProj(track, ITEM_POSITION, ITEM_POSITION + ITEM_LENGTH, false)
local take = reaper.GetActiveTake(item)
check(take ~= nil, "P0.1 新建 MIDI item 成功")
reaper.SetMediaItemTakeInfo_Value(take, "D_PLAYRATE", PLAYRATE)

local function source_sec_to_ppq(sec)
    return math.floor(sec * (SOURCE_BPM / 60.0) * TICKS_PER_BEAT + 0.5)
end

local note_source_start = LEADING_GAP_SEC
local note_source_end = LEADING_GAP_SEC + 0.75
local start_ppq = source_sec_to_ppq(note_source_start)
local end_ppq = source_sec_to_ppq(note_source_end)
reaper.MIDI_InsertNote(take, false, false, start_ppq, end_ppq, 0, 60, 100, false)
reaper.MIDI_Sort(take)

local count_ok, note_count = reaper.MIDI_CountEvts(take)
check(count_ok == true and note_count == 1, "P0.1 音符写入成功", "notes=" .. tostring(note_count))

local got_note, _sel, _muted, read_start_ppq = reaper.MIDI_GetNote(take, 0)
check(got_note == true, "P0.1 MIDI_GetNote 可读")
local start_proj_time = reaper.MIDI_GetProjTimeFromPPQPos(take, read_start_ppq)
local soffs = reaper.GetMediaItemTakeInfo_Value(take, "D_STARTOFFS")
local expected_proj_time = ITEM_POSITION + (note_source_start - soffs) / PLAYRATE
local delta_ms = (start_proj_time - expected_proj_time) * 1000.0
log("  读回起点 PPQ=%d → 工程时间 %.6fs（期望 %.6fs，误差 %.3fms，SOFFS=%.6f）",
    read_start_ppq, start_proj_time, expected_proj_time, delta_ms, soffs)
check(math.abs(delta_ms) < 1.0, "P0.1 PPQ↔工程秒 换算误差 < 1ms")

local round_trip_ppq = reaper.MIDI_GetPPQPosFromProjTime(take, start_proj_time)
check(math.abs(round_trip_ppq - read_start_ppq) < 2, "P0.1 工程秒→PPQ 往返一致",
    string.format("%d → %.1f", read_start_ppq, round_trip_ppq))

-- 留白：如果写回锚点按"最早音符"而不是"窗口起点"，差值就是会引入的偏移量。
local take_ppq_start = reaper.MIDI_GetPPQPosFromProjTime(take, ITEM_POSITION)
log("  item 起点对应 PPQ = %.1f；首个音符 PPQ = %d（差值即留白 %.1f tick）",
    take_ppq_start, read_start_ppq, read_start_ppq - take_ppq_start)

----------------------------------------------------------------------
-- P0.2 哈希 / 写回 / undo
----------------------------------------------------------------------
local hash_ok, hash_before = reaper.MIDI_GetHash(take, false)
check(hash_ok == true, "P0.2 MIDI_GetHash 可读", hex_hash(hash_before))
local evts_ok, evts = reaper.MIDI_GetAllEvts(take)
check(evts_ok == true and evts ~= nil and #evts > 0, "P0.2 MIDI_GetAllEvts 可读",
    "bytes=" .. tostring(evts and #evts or 0))

reaper.Undo_BeginBlock2(project)
reaper.PreventUIRefresh(1)
-- 只改力度（其余参数传 nil = 保持不变），随后排序。等价于插件"改一个字段再写回"。
local set_ok = reaper.MIDI_SetNote(take, 0, nil, nil, nil, nil, nil, nil, 90, true)
reaper.PreventUIRefresh(-1)
reaper.Undo_EndBlock2(project, "HFS probe: set note velocity", -1)
check(set_ok == true, "P0.2 MIDI_SetNote 返回 true")

local hash_ok2, hash_after = reaper.MIDI_GetHash(take, false)
check(hash_ok2 == true and hash_before ~= hash_after, "P0.2 写回后 hash 变化",
    hex_hash(hash_before) .. " → " .. hex_hash(hash_after))

local got_note2, _s2, _m2, _sp2, _ep2, _ch2, _p2, vel_after = reaper.MIDI_GetNote(take, 0)
check(got_note2 == true and vel_after == 90, "P0.2 读回力度与写入一致",
    "vel=" .. tostring(vel_after))

local can_undo, undo_label = reaper.Undo_CanUndo2(project)
check(can_undo ~= nil and undo_label ~= nil, "P0.2 撤销栈有可撤销步",
    tostring(undo_label))

----------------------------------------------------------------------
-- P0.3 宿主乐器检测
----------------------------------------------------------------------
local instrument_index = reaper.TrackFX_GetInstrument(track)
check(instrument_index == -1, "P0.3 无 VSTi 的轨道 TrackFX_GetInstrument == -1",
    "got " .. tostring(instrument_index))
log("  提示：手动给这条轨道插一个 VSTi 后重跑，应返回 >= 0。")

----------------------------------------------------------------------
-- P0.4 / P0.5 空 MIDI item 与 chunk 写回
----------------------------------------------------------------------
local empty_item = reaper.CreateNewMIDIItemInProj(track, ITEM_POSITION + 6.0,
    ITEM_POSITION + 8.0, false)
local empty_take = reaper.GetActiveTake(empty_item)
check(empty_take ~= nil, "P0.5 空 MIDI item 仍是 MIDI take")
local empty_ok, empty_notes, empty_cc, empty_sysex = reaper.MIDI_CountEvts(empty_take)
log("  空 take 事件数：notes=%s cc=%s sysex=%s",
    tostring(empty_notes), tostring(empty_cc), tostring(empty_sysex))
check(empty_ok == true and reaper.TakeIsMIDI(empty_take) == true,
    "P0.5 TakeIsMIDI 对空 take 为 true")

local chunk_ok, chunk = reaper.GetItemStateChunk(item, "", false)
check(chunk_ok == true, "P0.5 GetItemStateChunk 可读")
local set_chunk_ok = reaper.SetItemStateChunk(item, chunk, false)
check(set_chunk_ok == true, "P0.5 SetItemStateChunk 原样写回被接受",
    "若为 false，说明该 item 挂着在线 ARA FX（见 take FX 边界）")

----------------------------------------------------------------------
-- 汇总
----------------------------------------------------------------------
log("")
if failures == 0 then
    log("== 全部通过 ==")
else
    log("== %d 项失败 ==", failures)
end
log("日志已写入：%s", log_path)
if log_file then log_file:close() end
reaper.UpdateArrange()
