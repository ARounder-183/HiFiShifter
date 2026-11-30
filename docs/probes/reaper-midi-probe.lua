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

-- 【怎么拿到自己的路径】两种跑法都要能定位日志：
--   1. Actions → Load ReaScript：`get_action_context()` 给出脚本路径；
--   2. `__startup.lua` 里的 `dofile()`：那里**没有** action context，只能从
--      `debug.getinfo` 的 chunk source 反推。只认第一种会让"自动化跑一遍"在
--      第一行就崩（`attempt to index a nil value`），而那正是本轮要修的可重复性。
local script_path = ({ reaper.get_action_context() })[2]
if not script_path or script_path == "" then
    local source = debug.getinfo(1, "S").source or ""
    script_path = source:gsub("^@", "")
end
local script_dir = script_path:match("^(.*[\\/])") or ""
-- `HFS_PROBE_LOG` 让自动化把日志写到固定位置（默认与脚本同目录）。
local log_path = _G.HFS_PROBE_LOG or (script_dir .. "reaper-midi-probe.log")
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
-- P0.6 ARA 放置位置：这条 take 在宿主侧到底是什么
----------------------------------------------------------------------
-- 【为什么先量这个】插件在 ARA 下看到的"MIDI item"与音频 item 走的是**两条**
-- 几何路径。这一节把宿主真实字段打出来，任何"插件里看不到 / 不能编辑"的现场
-- 都能立刻分辨是"宿主没报"还是"插件读错"。
local function dump_take_facts(label, target_take)
    if not target_take then
        log("  [%s] <没有 take>", label)
        return
    end
    local is_midi = reaper.TakeIsMIDI(target_take) == true
    local hash_ok, hash = reaper.MIDI_GetHash(target_take, false)
    local rate = reaper.GetMediaItemTakeInfo_Value(target_take, "D_PLAYRATE")
    local soffs = reaper.GetMediaItemTakeInfo_Value(target_take, "D_STARTOFFS")
    local target_item = reaper.GetMediaItemTake_Item(target_take)
    local length = reaper.GetMediaItemInfo_Value(target_item, "D_LENGTH")
    local src_ok, src_file = reaper.GetMediaSourceFileName(
        reaper.GetMediaItemTake_Source(target_take), "")
    local sec_ok, sec_start, sec_end, sec_mode = reaper.PCM_Source_GetSectionInfo(
        reaper.GetMediaItemTake_Source(target_take))
    log("  [%s] TakeIsMIDI=%s  D_PLAYRATE=%.6f  D_STARTOFFS=%.6f  D_LENGTH=%.6f",
        label, tostring(is_midi), rate, soffs, length)
    log("  [%s] MIDI_GetHash=%s", label, hash_ok and hex_hash(hash) or "<不可读>")
    log("  [%s] GetMediaSourceFileName=%s (%s)",
        label, src_ok and tostring(src_file) or "<无源>", tostring(src_file))
    log("  [%s] PCM_Source_GetSectionInfo ok=%s start=%.6f end=%.6f mode=%s",
        label, tostring(sec_ok), sec_start or -1, sec_end or -1, tostring(sec_mode))
end

log("")
log("-- P0.6 ARA 放置位置与 take 字段 --")
dump_take_facts("MIDI", take)
check(reaper.TakeIsMIDI(take) == true, "P0.6 探针 take 是 MIDI take")
local midi_rate = reaper.GetMediaItemTakeInfo_Value(take, "D_PLAYRATE")
check(midi_rate ~= 0 and midi_rate == midi_rate, "P0.6 MIDI take 的 D_PLAYRATE 可读且非 0",
    string.format("%.6f", midi_rate))
local midi_hash_ok6, midi_hash6 = reaper.MIDI_GetHash(take, false)
check(midi_hash_ok6 == true and #tostring(midi_hash6) > 0, "P0.6 MIDI take 有 hash",
    hex_hash(midi_hash6))
log("  提示：在 take FX 里挂上 HiFiShifter 后重跑本节，确认 ARA 下的 take 仍报同样的字段。")

----------------------------------------------------------------------
-- P0.7 / P0.8 / P0.9：需要真实播放与宿主侧编辑，因此走 defer 链
----------------------------------------------------------------------
-- 【为什么必须异步】P0.7 要求"单 MIDI 工程连续播放 15 秒"，P0.8 要求"在 REAPER
-- 的内置 MIDI 编辑器里改一个音符、等 2 秒"。ReaScript 没有 sleep，同步等待只会
-- 卡住宿主（连播放都不会前进）。这里用 reaper.defer 把后续步骤挂到宿主空闲回调上。
local PLAY_SECONDS = 15
local play_started_at = reaper.time_precise()

local function finish()
    ------------------------------------------------------------------
    -- P0.8 REAPER 侧编辑：宿主改一个音符，插件必须能看见 hash 变化
    ------------------------------------------------------------------
    log("")
    log("-- P0.8 REAPER 侧编辑 --")
    local before_ok, before_hash = reaper.MIDI_GetHash(take, false)
    local edited = reaper.MIDI_SetNote(take, 0, nil, nil, nil, nil, nil, nil, 77, true)
    reaper.MIDI_Sort(take)
    local after_ok, after_hash = reaper.MIDI_GetHash(take, false)
    check(edited == true, "P0.8 宿主侧 MIDI_SetNote 成功")
    check(before_ok == true and after_ok == true and before_hash ~= after_hash,
        "P0.8 宿主侧编辑后 hash 变化",
        hex_hash(before_hash) .. " → " .. hex_hash(after_hash))
    log("  判据：2 秒内插件日志应出现新的 midi_hash，且 ui_geometry_revision 递增；")
    log("        插件里的 MIDI 块应显示 vel=77。")
    log("        若没有：检查清单的内容比较是否包含 midi_hash（docs/plans §3.11.3）。")

    ------------------------------------------------------------------
    -- P0.9 take FX：ARA 在 take FX 上时 MIDI 写回能力
    ------------------------------------------------------------------
    log("")
    log("-- P0.9 take FX --")
    local fx_index = reaper.TakeFX_AddByName(take, "HiFiShifter", false)
    check(fx_index ~= nil and fx_index >= 0, "P0.9 take FX 上能挂 HiFiShifter",
        "index=" .. tostring(fx_index))
    if fx_index ~= nil and fx_index >= 0 then
        local ok, fx_name = reaper.TakeFX_GetFXName(take, fx_index, "")
        log("  take FX[%d] = %s", fx_index, tostring(fx_name))
        log("  判据：插件应报 midi_write = true（take FX 不再被排除），")
        log("        且 midi_create = false（不能凭空建 item）。")
        log("        用前端命令面板触发一次『在播放头插入音符』，take 的 hash 必须变化：")
        local ok_before, hash_before9 = reaper.MIDI_GetHash(take, false)
        log("        当前 hash = %s", ok_before and hex_hash(hash_before9) or "<不可读>")
        -- 留出时间让用户观察插件侧，再报一次 hash。
        reaper.defer(function()
            local ok_after, hash_after9 = reaper.MIDI_GetHash(take, false)
            if ok_after and ok_before and hash_after9 ~= hash_before9 then
                log("[PASS] P0.9 插件写回后 take hash 变化（%s → %s）",
                    hex_hash(hash_before9), hex_hash(hash_after9))
            else
                log("[INFO] P0.9 hash 未变化（%s）：若尚未在插件里编辑，这是预期的。",
                    ok_after and hex_hash(hash_after9) or "<不可读>")
            end
            report_summary()
        end)
    else
        report_summary()
    end
end

function report_summary()
    log("")
    if failures == 0 then
        log("== 全部通过 ==")
    else
        log("== %d 项失败 ==", failures)
    end
    log("日志已写入：%s", log_path)
    if log_file then log_file:flush() end
    reaper.UpdateArrange()
end

local function tick()
    local playing = reaper.GetPlayState() & 1 == 1
    local elapsed = reaper.time_precise() - play_started_at
    if playing and elapsed < PLAY_SECONDS then
        reaper.defer(tick)
        return
    end
    reaper.Main_OnCommand(1016, 0) -- Transport: Stop
    check(elapsed >= PLAY_SECONDS - 0.5, "P0.7 单 MIDI 工程播放满 15 秒",
        string.format("%.1fs", elapsed))
    log("  判据：这 15 秒里插件状态栏**不得**出现")
    log("        'No audio reached the renderer for 10 s'；")
    log("        日志里应只有 render.silence，不应有 render.no-renderable。")
    finish()
end

log("")
log("-- P0.7 单 MIDI 工程 --")
log("  现在开始播放 15 秒。请让宿主保持前台，观察插件状态栏与日志。")
reaper.Main_OnCommand(1007, 0) -- Transport: Play
reaper.defer(tick)
