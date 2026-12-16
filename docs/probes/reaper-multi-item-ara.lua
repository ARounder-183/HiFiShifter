-- 多 item ARA 探针：一个工程里有 N 个 item、每个 item 各自变成一个 playback region 时，
-- 插入 VST3-ARA 插件要按住宿主 UI 线程多久。
--
-- 【为什么必须真机】REAPER 的 ARA2 实现会为**每一个 playback region 建一个独立的插件实例**，
-- 而"插入一次 FX"在宿主看来是一次同步调用：插件在 bindDocumentToExtension / prepare 里做的
-- 任何等待都会直接变成"REAPER 卡死"。这条链路的耗时没有任何离线测试能代替。
--
-- 跑法：
--   1. 打开夹具工程（单轨 + 52 个 item + 全部 item 引用同一份长源）；
--   2. Actions → Show action list → New action → Load ReaScript… → 选本文件 → Run；
--   3. 脚本会把读数写进与自身同目录的 reaper-multi-item-ara.log；
--   4. 期间用进程外采样（每 500 ms 记 WorkingSet / PrivateBytes / Threads / Handles）
--      观察插入后的峰值，脚本本身不采内存。
--
-- 判据（方案 §7.4）：AddByName ≤ 1.5 s；WS ≤ 1 200 MB；Private ≤ 1 500 MB；
-- 线程数 ≤ 基线宿主 + 8；`first snapshot did not finish` ≤ 52 行 / 10 s；PANIC = 0；
-- 空闲 60 s 的 mixdown ≤ 实例数 × 2；空闲 60 s 的日志 ≤ 600 行；
-- `render PCM budget exceeded` = 0。

local PLUGIN_NAME = "VST3: HiFiShifter (HiFiShifter)"
local HOLD_SECONDS = 60
local EXPECTED_ITEMS = 52

local function script_dir()
  local path = debug.getinfo(1, "S").source:sub(2)
  return path:match("^(.*)[/\\]") or "."
end

local log_path = script_dir() .. "/reaper-multi-item-ara.log"
local out = io.open(log_path, "w")

local function w(line)
  out:write(line, "\n")
  out:flush()
end

local started = reaper.time_precise()

local function report_ready()
  local tracks = reaper.CountTracks(0)
  local items = reaper.CountMediaItems(0)
  if tracks < 1 or items < 1 then
    reaper.defer(report_ready)
    return
  end
  if items ~= EXPECTED_ITEMS then
    w(string.format("note: expected %d items, found %d (readings stay comparable)", EXPECTED_ITEMS, items))
  end
  w(string.format("ready tracks=%d items=%d t=%.3f", tracks, items, reaper.time_precise() - started))

  local track = reaper.GetTrack(0, 0)
  local t0 = reaper.time_precise()
  local index = reaper.TrackFX_AddByName(track, PLUGIN_NAME, false, -1)
  local elapsed = reaper.time_precise() - t0
  w(string.format("addfx index=%d elapsed=%.3f", index, elapsed))
  w("fx_count=" .. reaper.TrackFX_GetCount(track))
  if index >= 0 then
    local ok, name = reaper.TrackFX_GetFXName(track, index, "")
    w("fx_name=" .. tostring(ok) .. " " .. tostring(name))
  else
    w("addfx failed: the plug-in is not registered under that name")
  end

  local hold_started = reaper.time_precise()
  local function hold()
    local held = reaper.time_precise() - hold_started
    if held < HOLD_SECONDS then
      reaper.defer(hold)
      return
    end
    w(string.format("hold_done elapsed=%.1f", held))
    w("done; this script does not close the project")
    out:close()
  end
  reaper.defer(hold)
end

reaper.defer(report_ready)
