--[[
  reaper_ara_acceptance.lua —— ARA 编辑 / 撤销 / 日志预算的可重复真机验收。

  【为什么要有它】问题二（参数线编辑不进撤销栈）与问题三（粘贴卡住宿主）的验收
  此前靠人手点：点一次、看一眼日志、凭印象说"好像好一点了"。而这两件事真正需要的
  是两个**客观事实**：宿主有没有为这次操作建撤销点，以及插件在宿主线程上占了多久。
  它们都能从 REAPER 自己的 API 与插件日志里读出来，于是验收可以是一段脚本。

  【怎么用】
    1. 在 REAPER 里打开待测工程（脚本不写死工程名，也不替用户打开）。
    2. Actions -> Show action list -> New action -> Load ReaScript -> 选本文件。
    3. 运行。结果 JSON 写到 %TEMP%\hifishifter-acceptance-<时间戳>.json。
    4. 用同目录的 reaper_ara_acceptance.ps1 判读（它会把 JSON 与插件日志对起来）。

  【为什么用 Main_OnCommand 而不是直接改 item】直接改几何不会经过宿主的撤销系统，
  于是"宿主有没有建撤销点"这个问题会被脚本自己抹掉 —— 而那正是要测的东西。

  【为什么全部用 reaper.defer 串起来】每一步之间要等插件在宿主线程上收口。忙等会
  占住宿主主线程，而我们测的正是那条线程上的耗时 —— 量具不能挡住被量的东西。
]]

local STEPS = {}
local step = 0
local report = {
    started_at = os.time(),
    scenarios = {},
    --- 见 `note`：整句读的附带证据（撤销栈标签、动了几个 item）。
    notes = {},
}

-- ── 小工具 ────────────────────────────────────────────────────────────────

local function now_ms()
    return math.floor(reaper.time_precise() * 1000)
end

--- 当前工程的三个客观读数。
---
--- 【为什么是这三个】items 回答"操作生效了没有"，state_changes 回答"宿主有没有为它
--- 推进工程状态"，undo 回答"撤销栈里那一步叫什么"。参数线是否进撤销栈，最终就落在
--- undo 这一项上：没建撤销点时它会与操作前完全一样。
local function snapshot()
    local items = reaper.CountMediaItems(0)
    local undo = reaper.Undo_CanUndo2(0)
    return {
        items = items,
        state_changes = reaper.GetProjectStateChangeCount(0),
        undo_label = undo or "",
        at_ms = now_ms(),
    }
end

local function record(name, before, after)
    table.insert(report.scenarios, {
        scenario = name,
        items_before = before.items,
        items_after = after.items,
        undo_entry_before = before.undo_label,
        undo_entry_after = after.undo_label,
        state_change_count_delta = after.state_changes - before.state_changes,
        elapsed_ms = after.at_ms - before.at_ms,
    })
end

--- 一行"附带证据"。
---
--- 【为什么需要它】有些判据不是"前后两个数之差"，而是一条**只能整句读**的读数：
--- 撤销栈里那一步叫什么（A5/A6/A7）、这一步动了几个 item（A2/A3）。把它们塞进每个
--- 场景行的固定列里会让 JSON 变成一张稀疏表，而判读脚本要的是"这一条断言该看哪一
--- 个值"。键值对里 key 自己就是那句话。
local function note(key, value)
    report.notes[key] = tostring(value)
end

local function select_all()
    local count = reaper.CountMediaItems(0)
    for index = 0, count - 1 do
        reaper.SetMediaItemSelected(reaper.GetMediaItem(0, index), true)
    end
    return count
end

local function clear_selection()
    local count = reaper.CountMediaItems(0)
    for index = 0, count - 1 do
        reaper.SetMediaItemSelected(reaper.GetMediaItem(0, index), false)
    end
end

--- 选中位置落在 [from, +inf) 的 item（粘贴到工程末尾之后，这些就是新来的那些）。
local function select_from_position(from)
    local count = reaper.CountMediaItems(0)
    local picked = 0
    for index = 0, count - 1 do
        local item = reaper.GetMediaItem(0, index)
        local position = reaper.GetMediaItemInfo_Value(item, "D_POSITION")
        if position >= from - 0.001 then
            reaper.SetMediaItemSelected(item, true)
            picked = picked + 1
        end
    end
    return picked
end

-- ── 场景 ──────────────────────────────────────────────────────────────────

local paste_origin = nil

table.insert(STEPS, {
    name = "baseline",
    run = function()
        report.items = reaper.CountMediaItems(0)
        report.project_length_sec = reaper.GetProjectLength(0)
        report.baseline = snapshot()
        if report.items == 0 then
            error("这个工程里没有 item：先选一个含片段的工程再跑")
        end
    end,
})

table.insert(STEPS, {
    name = "paste",
    run = function()
        paste_origin = reaper.GetProjectLength(0)
        select_all()
        reaper.Main_OnCommand(40698, 0) -- Copy items
        reaper.SetEditCurPos(paste_origin, false, false)
        reaper.Main_OnCommand(40058, 0) -- Paste items
        clear_selection()
    end,
    settle_ms = 400,
    after = function(before)
        record("paste", before, snapshot())
    end,
})

table.insert(STEPS, {
    name = "delete",
    run = function()
        clear_selection()
        select_from_position(paste_origin)
        reaper.Main_OnCommand(40005, 0) -- Remove items
        clear_selection()
    end,
    settle_ms = 400,
    after = function(before)
        record("delete", before, snapshot())
    end,
})

-- 【A2 / A3：单个 item 的拖动与拉伸】
--
-- 批量那两条（paste / delete）回答的是"宿主卡不卡"，而 A2/A3 回答的是另一件事：
-- **一次**几何变化会不会被插件收口成恰好一次重映射。两者混在一起就分不开"一次编辑
-- 触发了 N 次收口"与"N 次编辑各触发一次收口"—— 前者是缺陷，后者是正常。
--
-- 因此这里只动**一个** item，并在报告里带上"这一步动了几个"。判读脚本据此把
-- `[pub] rounds` 的增量与移动次数对上。
local single_item = nil

table.insert(STEPS, {
    name = "drag-one",
    run = function()
        single_item = reaper.GetMediaItem(0, 0)
        if single_item == nil then
            error("这个工程里没有 item")
        end
        reaper.SetMediaItemSelected(single_item, true)
        local position = reaper.GetMediaItemInfo_Value(single_item, "D_POSITION")
        -- 0.25 s 足够跨过一次 ARA 几何事务，又不至于把 item 挪出可视区。
        reaper.SetMediaItemInfo_Value(single_item, "D_POSITION", position + 0.25)
        reaper.UpdateArrange()
    end,
    settle_ms = 300,
    after = function(before)
        record("drag-one", before, snapshot())
        report.drag_items = 1
    end,
})

table.insert(STEPS, {
    name = "stretch-one",
    run = function()
        single_item = reaper.GetMediaItem(0, 0)
        if single_item == nil then
            error("这个工程里没有 item")
        end
        local length = reaper.GetMediaItemInfo_Value(single_item, "D_LENGTH")
        -- 改**长度**而不是 `D_PLAYBACK_RATE`：长度变化才是 ARA 的"拉伸"
        -- （`durationInPlaybackTime` 与 `playback_rate` 一起变），而单独改速率在
        -- REAPER 里是另一条路径（`B_PPITCH` / preserve-pitch），会引入与本轮无关的
        -- 变量。
        reaper.SetMediaItemInfo_Value(single_item, "D_LENGTH", length * 0.9)
        reaper.UpdateArrange()
    end,
    settle_ms = 300,
    after = function(before)
        record("stretch-one", before, snapshot())
        report.stretch_items = 1
    end,
})

local geometry_moves = 0

table.insert(STEPS, {
    name = "move-stretch",
    run = function()
        local count = reaper.CountMediaItems(0)
        local limit = math.min(8, count)
        for index = 0, limit - 1 do
            local item = reaper.GetMediaItem(0, index)
            local position = reaper.GetMediaItemInfo_Value(item, "D_POSITION")
            local length = reaper.GetMediaItemInfo_Value(item, "D_LENGTH")
            reaper.SetMediaItemInfo_Value(item, "D_POSITION", position + 0.5)
            reaper.SetMediaItemInfo_Value(item, "D_LENGTH", length * 0.9)
            geometry_moves = geometry_moves + 1
        end
        reaper.UpdateArrange()
    end,
    settle_ms = 300,
    after = function(before)
        record("move-stretch", before, snapshot())
        report.geometry_moves = geometry_moves
    end,
})

table.insert(STEPS, {
    name = "undo",
    run = function() reaper.Main_OnCommand(40029, 0) end,
    settle_ms = 300,
    after = function(before)
        record("undo", before, snapshot())
        -- 【只抄读数，不判定】这一步撤销的是**脚本自己**刚才那些宿主命令，它们本来就
        -- 不该带 HiFiShifter 的标签。判定留给下面的 `undo-param`：那一步的前置条件是
        -- 用户真的在参数编辑器里画过一笔。
        note("undone_label", reaper.Undo_CanRedo2(0) or "")
    end,
})

table.insert(STEPS, {
    name = "redo",
    run = function() reaper.Main_OnCommand(40030, 0) end,
    settle_ms = 300,
    after = function(before)
        record("redo", before, snapshot())
        note("redone_label", reaper.Undo_CanUndo2(0) or "")
    end,
})

-- 【A5 / A6：参数编辑器里的那一笔进没进撤销栈】
--
-- 【为什么要让用户点一下】"在参数编辑器里画一笔"没有对应的宿主命令号：那是插件
-- 自己窗口里的指针操作。脚本能自动化的部分是它**之后**那两步 —— 按 Ctrl+Z 看撤销栈
-- 里被撤销的是谁、按 Ctrl+Shift+Z 看它有没有回来。模态提示是这里唯一诚实的做法：
-- 假装画过会让这条断言永远绿。
table.insert(STEPS, {
    name = "draw-prompt",
    run = function()
        reaper.ShowMessageBox(
            "接下来测 A5/A6：参数编辑进不进宿主撤销栈。\n\n"
                .. "请现在到 HiFiShifter 的参数编辑器里画一笔（任何手势都行），"
                .. "画完再点确定。",
            "HiFiShifter 验收：请先画一笔",
            0
        )
    end,
    settle_ms = 600,
})

table.insert(STEPS, {
    name = "undo-param",
    run = function() reaper.Main_OnCommand(40029, 0) end,
    settle_ms = 400,
    after = function(before)
        record("undo-param", before, snapshot())
        -- 【判据】`Undo_CanRedo2` = "再按一次 Ctrl+Shift+Z 会重做的那一步"，也就是刚
        -- 被撤销的那一步。插件每一笔手势都以 `HiFiShifter: <手势>` 入栈 —— 名字里没有
        -- 它就说明那一笔根本没进宿主撤销栈（问题二的形状）。
        local undone = reaper.Undo_CanRedo2(0) or ""
        note("param_undone_label", undone)
        note("param_undone_is_hifishifter", string.find(string.lower(undone), "hifishifter") ~= nil)
    end,
})

table.insert(STEPS, {
    name = "redo-param",
    run = function() reaper.Main_OnCommand(40030, 0) end,
    settle_ms = 400,
    after = function(before)
        record("redo-param", before, snapshot())
        -- 【A6】重做之后，"还能撤销的那一步"必须还是同一笔手势。
        local restored = reaper.Undo_CanUndo2(0) or ""
        note("param_redone_label", restored)
        note("param_redone_is_hifishifter", string.find(string.lower(restored), "hifishifter") ~= nil)
    end,
})

-- ── 输出 ──────────────────────────────────────────────────────────────────

local function json_string(value)
    return '"' .. tostring(value):gsub('\\', '\\\\'):gsub('"', '\\"'):gsub('\n', '\\n') .. '"'
end

local function write_report()
    local chunks = { "{" }
    table.insert(chunks, '"items":' .. tostring(report.items))
    table.insert(chunks, '"project_length_sec":' .. tostring(report.project_length_sec))
    table.insert(chunks, '"geometry_moves":' .. tostring(report.geometry_moves or 0))
    -- 【A2 / A3 的"这一步动了几个"】判读脚本拿它与 `[pub] rounds` 的增量对账：
    -- 一次几何变化应当只收口一次。缺省写 0 而不是省略，读侧就不必再判空。
    table.insert(chunks, '"drag_items":' .. tostring(report.drag_items or 0))
    table.insert(chunks, '"stretch_items":' .. tostring(report.stretch_items or 0))
    local rows = {}
    for _, row in ipairs(report.scenarios) do
        table.insert(rows, table.concat({
            "{",
            '"scenario":' .. json_string(row.scenario) .. ",",
            '"items_before":' .. tostring(row.items_before) .. ",",
            '"items_after":' .. tostring(row.items_after) .. ",",
            '"undo_entry_before":' .. json_string(row.undo_entry_before) .. ",",
            '"undo_entry_after":' .. json_string(row.undo_entry_after) .. ",",
            '"state_change_count_delta":' .. tostring(row.state_change_count_delta) .. ",",
            '"elapsed_ms":' .. tostring(row.elapsed_ms),
            "}",
        }))
    end
    table.insert(chunks, '"scenarios":[' .. table.concat(rows, ",") .. "]")
    -- 【`notes` 一律按字符串写出】见 `note`：它们是整句读的证据，不是数值读数；
    -- 让判读脚本自己决定哪一条要当布尔看（`_is_hifishifter` 后缀那几条）。
    local note_rows = {}
    local note_keys = {}
    for key in pairs(report.notes) do
        table.insert(note_keys, key)
    end
    table.sort(note_keys)
    for _, key in ipairs(note_keys) do
        table.insert(note_rows, json_string(key) .. ":" .. json_string(report.notes[key]))
    end
    table.insert(chunks, '"notes":{' .. table.concat(note_rows, ",") .. "}")
    table.insert(chunks, "}")

    local dir = os.getenv("TEMP") or os.getenv("TMP") or "."
    local path = dir .. string.format("\\hifishifter-acceptance-%d.json", os.time())
    local handle = io.open(path, "w")
    if not handle then
        reaper.ShowMessageBox("无法写入 " .. path, "HiFiShifter 验收", 0)
        return
    end
    handle:write(table.concat(chunks, ",\n"))
    handle:close()
    reaper.ShowMessageBox(
        "验收采样已写入：\n" .. path .. "\n\n下一步：用 reaper_ara_acceptance.ps1 判读。",
        "HiFiShifter 验收",
        0
    )
end

-- ── 驱动器 ────────────────────────────────────────────────────────────────

--- 等够 `ms` 再执行 `fn`，全程让出主循环。
---
--- 【为什么不 busy-wait】我们测的就是宿主主线程被占住多久。忙等会把它自己算进去，
--- 而且宿主在这段时间里画不出窗口 —— 量具不能挡住被量的东西。
local function wait_then(ms, fn)
    local deadline = reaper.time_precise() + (ms or 0) / 1000
    local function poll()
        if reaper.time_precise() >= deadline then
            fn()
        else
            reaper.defer(poll)
        end
    end
    reaper.defer(poll)
end

local tick

tick = function()
    step = step + 1
    local current = STEPS[step]
    if current == nil then
        write_report()
        return
    end
    local before = snapshot()
    local ok, err = pcall(current.run)
    if not ok then
        reaper.ShowMessageBox(
            "场景 " .. current.name .. " 失败：\n" .. tostring(err),
            "HiFiShifter 验收",
            0
        )
        return
    end
    -- 【为什么等 `settle_ms` 再采样】插件在宿主线程上的收口发生在命令返回**之后**
    -- （ARA 的 endEditing、参数投影、渲染入队都是后续回调）。一帧（约 30 ms）不够，
    -- 而立刻读会读到中间态 —— 那正是"看起来没变化"和"其实变了"的分界。
    wait_then(current.settle_ms or 0, function()
        if current.after then
            current.after(before)
        end
        reaper.defer(tick)
    end)
end

-- 【为什么这里**不** Undo_BeginBlock/EndBlock】那会在宿主撤销栈里多出一步，
-- 而"撤销栈里那一步叫什么"正是本脚本要读的读数 —— 量具不能改被量的东西。
tick()
