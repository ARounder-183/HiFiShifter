-- reaper-host-midi-nonara.lua —— **非 ARA**（普通 VST3 / CLAP 插入）的宿主 MIDI 探针。
--
-- 【它验证什么】普通插入没有 ARA 文档，旧实现因此把整个 MIDI 面判成不可用。这一轮
-- 用 `NativeHost` 的 UI 清单把它救回来了（`HostMidiWorkspace`）。这条链路只能在真机
-- 上证明，因为它依赖"宿主里真的有这条 item"这件事。
--
-- 【分工】本脚本只做**宿主那一半**：确认普通插入真的拿到了 native host、在同一条轨上
-- 建出一个只有 1 枚音符的 MIDI item，并把身份写进 `hfs-nonara-probe.json`。
-- 插件那一半（`get_timeline_state` 里有这条 clip、清空后 note_count=0 且不报错、
-- 音高来源真的打开）由 `scripts/checks/verify-reaper-midi-probe.mjs --nonara` 通过
-- CDP 读插件的 WebView 完成 —— ReaScript 读不到插件的 JS 状态。
--
-- 【怎么跑】
--   1. 用 `HIFISHIFTER_NO_ARA=1` 启动 REAPER（或在启动脚本里 setenv），让插件走普通插入；
--   2. 在**目标轨道**上插入 HiFiShifter（VST3），不要建 ARA 实例；
--   3. Actions → Load ReaScript → 选本文件 → Run；
--   4. 按日志里的提示跑 `node scripts/checks/verify-reaper-midi-probe.mjs --nonara`。
--
-- 【它会动工程】建一条 item，不删除（保留现场）。

local script_path = ({ reaper.get_action_context() })[2]
if not script_path or script_path == "" then
    local source = debug.getinfo(1, "S").source or ""
    script_path = source:gsub("^@", "")
end
local script_dir = script_path:match("^(.*[\\/])") or ""
local log_path = _G.HFS_PROBE_LOG or (script_dir .. "reaper-host-midi-nonara.log")
local handoff_path = script_dir .. "hfs-nonara-probe.json"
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

log("== HiFiShifter non-ARA host MIDI probe ==")
log("REAPER %s  (%s)", tostring(reaper.GetAppVersion()), tostring(reaper.GetOS()))

----------------------------------------------------------------------
-- N0 形态前提：必须是普通插入（HIFISHIFTER_NO_ARA=1）
----------------------------------------------------------------------
local no_ara = os.getenv("HIFISHIFTER_NO_ARA")
check(
    no_ara == "1",
    "N0 REAPER 以 HIFISHIFTER_NO_ARA=1 启动（否则测到的是 ARA 形态）",
    "HIFISHIFTER_NO_ARA=" .. tostring(no_ara)
)
if no_ara ~= "1" then
    log("== 中止：形态不对，后面的结论一律无效 ==")
    if log_file then log_file:close() end
    return
end

----------------------------------------------------------------------
-- N1 找到挂了 HiFiShifter 的那条轨道
----------------------------------------------------------------------
local function find_hifishifter_track()
    for track_index = 0, reaper.CountTracks(0) - 1 do
        local track = reaper.GetTrack(0, track_index)
        for fx_index = 0, reaper.TrackFX_GetCount(track) - 1 do
            local ok, name = reaper.TrackFX_GetFXName(track, fx_index, "")
            if truthy(ok) and name and name:lower():find("hifishifter", 1, true) then
                return track, name
            end
        end
    end
    return nil, nil
end

local track, fx_name = find_hifishifter_track()
check(track ~= nil, "N1 找到挂着 HiFiShifter 的轨道", tostring(fx_name))
if not track then
    log("== 中止：先在这条轨上插入 HiFiShifter（普通 VST3），再跑本脚本 ==")
    if log_file then log_file:close() end
    return
end

local _, track_guid = reaper.GetSetMediaTrackInfo_String(track, "GUID", "", false)
check(track_guid ~= nil and #track_guid > 0, "N1 轨道 GUID 可读", tostring(track_guid))

----------------------------------------------------------------------
-- N2 同轨建一个只有 1 枚音符的 MIDI item
----------------------------------------------------------------------
local START_SEC = 2.0
local LENGTH_SEC = 4.0
local item = reaper.CreateNewMIDIItemInProj(track, START_SEC, START_SEC + LENGTH_SEC, false)
local take = item and reaper.GetActiveTake(item)
check(take ~= nil, "N2 在插件所在轨道上建出 MIDI item")
if not take then
    log("== 中止：没有 take ==")
    if log_file then log_file:close() end
    return
end

local TICKS_PER_BEAT = 960
local function tick(seconds)
    return math.floor(seconds * 2.0 * TICKS_PER_BEAT + 0.5)
end
reaper.MIDI_InsertNote(take, false, false, tick(0.5), tick(1.0), 0, 60, 100, false)
reaper.MIDI_Sort(take)
local count_ok, note_count = reaper.MIDI_CountEvts(take)
check(
    truthy(count_ok) and note_count == 1,
    "N2 item 里恰好 1 枚音符",
    "notes=" .. tostring(note_count)
)
check(truthy(reaper.TakeIsMIDI(take)), "N2 item 是 MIDI take")
local _, item_guid = reaper.GetSetMediaItemInfo_String(item, "GUID", "", false)
check(item_guid ~= nil and #item_guid > 0, "N2 item GUID 可读", tostring(item_guid))

-- 【为什么要交出一个文件】插件侧的判据（时间线里有没有这条 clip、清空后是不是 0、
-- 音高来源开没开）只能从插件自己的 JS 状态读。把身份写下来，验证器才能断言
-- "我读到的就是刚才那条 item"，而不是"随便一条 MIDI clip"。
local handoff = io.open(handoff_path, "w")
if handoff then
    handoff:write(string.format(
        '{"track_guid":"%s","item_guid":"%s","start_sec":%.3f,"length_sec":%.3f,"note_count":1,"pitch":60}\n',
        tostring(track_guid), tostring(item_guid), START_SEC, LENGTH_SEC
    ))
    handoff:close()
    log("  交接文件：%s", handoff_path)
else
    log("  [warn] 交接文件写不出来：%s", handoff_path)
end

log("")
if failures == 0 then
    log("== 准备完成 ==")
    log("下一步：node scripts/checks/verify-reaper-midi-probe.mjs --nonara")
else
    log("== 有 %d 项失败 ==", failures)
end
if log_file then log_file:close() end
