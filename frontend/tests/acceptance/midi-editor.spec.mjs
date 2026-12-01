#!/usr/bin/env node
/**
 * MIDI 音符编辑器的浏览器验收（计划 §12.2 的 B1–B20 中可自动化的部分）。
 *
 * # 怎么跑
 *
 *   cd frontend
 *   npm run dev -- --host 127.0.0.1 --port 5199 --strictPort   # 另一个终端
 *   node tests/acceptance/midi-editor.spec.mjs
 *
 * 用仓库已有的 `playwright-core` 驱动**本机已安装的 Edge**（不需要下载浏览器）。
 *
 * # 为什么用 store 打开面板，而不是双击时间线
 *
 * 时间线是 canvas：双击要按像素命中一条片段，而"像素"随缩放、DPI、字体一起变。
 * 那条路径量的是命中测试，不是 MIDI 编辑器。这里直接走 `openMidiEditor` 的**三步**
 * （写绑定 → openPanel → focusForm），与真实双击**完全同一条** dispatch 序列 ——
 * 差别只在"谁算出 clipId"。于是 B1/B2（单例、标题）量的是产品行为本身。
 *
 * # 判据
 *
 * 每一步打印 `[PASS]`/`[FAIL]`，退出码 1 表示有失败。
 */
import { existsSync } from "node:fs";
import { chromium } from "playwright-core";

const BASE = process.env.HFS_ACCEPTANCE_URL ?? "http://127.0.0.1:5199";
const failures = [];
const notes = [];

function check(ok, name, detail) {
    const line = detail ? `${name}  (${detail})` : name;
    if (ok) console.log("[PASS] " + line);
    else {
        failures.push(line);
        console.log("[FAIL] " + line);
    }
}

function note(text) {
    notes.push(text);
    console.log("  " + text);
}

/** 打开 MIDI 编辑器（与 `openMidiEditor` 逐字相同的三步）。 */
async function openMidiEditor(page, clipId) {
    return page.evaluate((id) => {
        const store = window.__hfsStore;
        if (!store) throw new Error("window.__hfsStore is missing (dev build required)");
        store.dispatch({
            type: "session/setMidiEditorBinding",
            payload: { clipId: id, takeId: null },
        });
        store.dispatch({
            type: "dock/openPanel",
            payload: {
                panelId: "midiEditor",
                placement: { side: "center", tabWith: "paramEditor" },
            },
        });
        const formId = store.getState().dock.activeFormId;
        if (formId) store.dispatch({ type: "dock/focusForm", payload: formId });
        return store.getState().session.midiEditorBinding;
    }, clipId);
}

// 【为什么允许指定可执行文件】这台机器的 Edge 在 `Program Files (x86)`，而
// playwright 的 `channel: "msedge"` 只找 `Program Files`。`HFS_BROWSER` 让同一份
// 脚本在任何装了 Chromium 系浏览器的机器上都能跑，不需要下载浏览器。
const executablePath =
    process.env.HFS_BROWSER ??
    [
        "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
        "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
    ].find((candidate) => existsSync(candidate));
const browser = await chromium.launch({ executablePath, headless: true });
try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
    const consoleErrors = [];
    page.on("console", (message) => {
        if (message.type() === "error") consoleErrors.push(message.text());
    });
    page.on("pageerror", (error) => consoleErrors.push("pageerror: " + error.message));

    await page.goto(BASE + "/?mock=1", { waitUntil: "load", timeout: 60_000 });
    await page.waitForFunction(() => Boolean(window.__hfsStore), null, { timeout: 30_000 });
    await page.waitForTimeout(1500);
    check(consoleErrors.length === 0, "启动无控制台错误", consoleErrors.slice(0, 3).join(" | "));

    // 取两条 MIDI clip：mock 里 MIDI clip 带 midi_note_count。
    const midiClips = await page.evaluate(() => {
        const state = window.__hfsStore.getState().session;
        return state.clips
            .filter((clip) => clip.midiNoteCount != null)
            .map((clip) => ({ id: clip.id, notes: clip.midiNoteCount }));
    });
    check(midiClips.length > 0, "mock 里有 MIDI 片段", "count=" + midiClips.length);
    if (midiClips.length === 0) throw new Error("no midi clip in the mock timeline");

    const first = midiClips[0].id;
    const second = midiClips[1]?.id ?? midiClips[0].id;

    // B1 + B2：单例与标题
    await openMidiEditor(page, first);
    await page.waitForTimeout(600);
    const tabsAfterFirst = await page.evaluate(() =>
        Array.from(document.querySelectorAll("[data-dock-tab]")).map(
            (tab) => tab.textContent ?? "",
        ),
    );
    const midiTabs = tabsAfterFirst.filter((text) => text.includes("MIDI"));
    check(
        midiTabs.length === 1,
        "B1 第一次打开只有 1 个 MIDI 标签",
        JSON.stringify(tabsAfterFirst),
    );
    check(midiTabs[0] === "MIDI 音符编辑器", "B2 标签文本就是面板名", JSON.stringify(midiTabs[0]));
    check(!(midiTabs[0] ?? "").includes("·"), "B2 标题不含 '·'");

    await openMidiEditor(page, second);
    await page.waitForTimeout(600);
    const afterSecond = await page.evaluate(() => ({
        tabs: Array.from(document.querySelectorAll("[data-dock-tab]")).map(
            (tab) => tab.textContent ?? "",
        ),
        binding: window.__hfsStore.getState().session.midiEditorBinding,
    }));
    const midiTabsSecond = afterSecond.tabs.filter((text) => text.includes("MIDI"));
    check(
        midiTabsSecond.length === 1,
        "B1 换源之后仍然只有 1 个 MIDI 标签",
        JSON.stringify(afterSecond.tabs),
    );
    check(
        afterSecond.binding?.clipId === second,
        "B1 绑定切到了第二个片段",
        JSON.stringify(afterSecond.binding),
    );

    // 面板本体存在（canvas + 滚动条）
    const surface = await page.evaluate(() => {
        const canvases = Array.from(document.querySelectorAll("canvas"));
        const h = document.querySelector('[data-hs-scrollbar-thumb="horizontal"]');
        const v = document.querySelector('[data-hs-scrollbar-thumb="vertical"]');
        return { canvases: canvases.length, h: Boolean(h), v: Boolean(v) };
    });
    check(surface.canvases > 0, "MIDI 面板渲染了画布", "canvases=" + surface.canvases);
    check(surface.h && surface.v, "两个自绘滚动条都在", JSON.stringify(surface));

    // 【先放大，再量滚动条】默认缩放下内容宽度 == 视口宽度（实测 1384 == 1384），
    // 于是水平滚动条**按设计**被整条隐藏（`syncDomScrollbar`：不可滚动就隐藏）。
    // 那不是缺陷，而是"现在没有可滚的东西"。要量"拖得动"，先让它有得滚。
    const zoomTarget = await page.evaluate(() => {
        const marker = document.querySelector("[data-midi-px-per-sec]");
        const scroller = marker?.parentElement?.parentElement?.parentElement ?? null;
        if (!scroller) return null;
        const box = scroller.getBoundingClientRect();
        return { x: box.left + box.width * 0.5, y: box.top + box.height * 0.5 };
    });
    if (zoomTarget) {
        await page.mouse.move(zoomTarget.x, zoomTarget.y);
        await page.keyboard.down("Control");
        for (let step = 0; step < 8; step += 1) {
            await page.mouse.wheel(0, -120);
            await page.waitForTimeout(40);
        }
        await page.keyboard.up("Control");
        await page.waitForTimeout(250);
    }

    /*
     * B6：拖**垂直** thumb，滚动位置必须跟着走。
     *
     * 【为什么这一条量垂直而不是水平】MIDI 面板在这个布局里只有 114 px 高，而
     * 片段长度 9 s 在默认缩放下正好铺满视口宽度 —— 水平滚动条按设计被隐藏
     * （`syncDomScrollbar`：不可滚动就整条隐藏），没有可拖的拇指。垂直方向则
     * 恒有 128 个琴键要滚。两者走的是**同一个** `attachDomScrollbar`，所以这一条
     * 仍然量得到"thumb 拖拽 → setScroll → 原生滚动位置跟随"这条链。
     */
    const panel = await page.evaluate(() => {
        const marker = document.querySelector("[data-midi-px-per-sec]");
        if (!marker) return { ok: false, reason: "no midi surface" };
        let root = marker;
        while (root && !root.querySelector?.('[data-hs-scrollbar-thumb="vertical"]')) {
            root = root.parentElement;
        }
        if (!root) return { ok: false, reason: "no panel root" };
        const thumb = Array.from(
            root.querySelectorAll('[data-hs-scrollbar-thumb="vertical"]'),
        ).find((element) => element.getBoundingClientRect().height > 0);
        const scroller = Array.from(root.querySelectorAll("div")).find(
            (element) =>
                element.scrollHeight > element.clientHeight + 8 && element.clientHeight > 40,
        );
        if (!thumb || !scroller) return { ok: false, reason: "no thumb/scroller" };
        const box = thumb.getBoundingClientRect();
        return {
            ok: true,
            thumb: { x: box.left + box.width / 2, y: box.top + box.height / 2 },
            before: scroller.scrollTop,
            scrollable: scroller.scrollHeight - scroller.clientHeight,
        };
    });
    check(panel.ok === true, "B6 找到 MIDI 面板的垂直滚动条与视口", JSON.stringify(panel));
    if (panel.ok) {
        await page.mouse.move(panel.thumb.x, panel.thumb.y);
        await page.mouse.down();
        await page.mouse.move(panel.thumb.x, panel.thumb.y + 60, { steps: 8 });
        await page.mouse.up();
        await page.waitForTimeout(200);
        const after = await page.evaluate(() => {
            const marker = document.querySelector("[data-midi-px-per-sec]");
            let root = marker;
            while (root && !root.querySelector?.('[data-hs-scrollbar-thumb="vertical"]')) {
                root = root.parentElement;
            }
            const scroller = Array.from(root.querySelectorAll("div")).find(
                (element) =>
                    element.scrollHeight > element.clientHeight + 8 && element.clientHeight > 40,
            );
            return scroller.scrollTop;
        });
        check(
            after > panel.before,
            "B6 拖动 thumb 让内容纵向滚动",
            JSON.stringify({ before: panel.before, after }),
        );
    }

    // B10：缩放时每一帧的网格偏移必须等于 live scrollLeft
    const zoom = await page.evaluate(() => {
        const marker = document.querySelector("[data-midi-px-per-sec]");
        let root = marker;
        while (root && !root.querySelector?.('[data-hs-scrollbar-thumb="horizontal"]')) {
            root = root.parentElement;
        }
        const scroller = Array.from(root.querySelectorAll("div")).find(
            (element) => element.scrollWidth > element.clientWidth + 8 && element.clientHeight > 40,
        );
        const box = scroller.getBoundingClientRect();
        return {
            x: box.left + box.width * 0.5,
            y: box.top + box.height * 0.5,
            hasLog: Array.isArray(window.__midiFrameLog),
        };
    });
    check(zoom.hasLog === true, "B10 dev 帧日志已挂到 window");
    if (zoom.hasLog) {
        await page.mouse.move(zoom.x, zoom.y);
        await page.keyboard.down("Control");
        for (let step = 0; step < 6; step += 1) {
            await page.mouse.wheel(0, -120);
            await page.waitForTimeout(60);
        }
        await page.keyboard.up("Control");
        await page.waitForTimeout(300);
        const frames = await page.evaluate(() => (window.__midiFrameLog ?? []).slice(-40));
        check(frames.length > 0, "B10 缩放产生了帧", "frames=" + frames.length);
        const mismatched = frames.filter((frame) => {
            const grid = Number(frame.gridScrollLeft);
            const live = Number(frame.scrollLeft);
            return Number.isFinite(grid) && Number.isFinite(live) && Math.abs(grid - live) > 0.5;
        });
        check(
            mismatched.length === 0,
            "B10 每一帧的网格偏移 === live scrollLeft",
            JSON.stringify(mismatched.slice(0, 2)),
        );

        /*
         * B12：**缩放事务**的产物必须带 `committedPxPerSec`，且等于该帧的 `pxPerSec`。
         *
         * 【为什么这一条比 B10 更强】B10 只问"网格用的偏移是不是 live"，两套时钟都在
         * 旧值上时它照样通过。B12 问的是"这一帧的**缩放**是不是一次显式提交的产物" ——
         * 只有走 rAF → flushSync → layout effect → kernel.commit 的帧才带这个字段。
         * 出现一条 `reason=zoom` 却没有 `committedPxPerSec` 的帧，说明有人绕过了事务。
         */
        /*
         * 【为什么两条 reason 都算】卷帘上 Ctrl+滚轮走的是**纵向**缩放
         * （`modifier.pianoRollVerticalZoom` 的默认绑定），横向缩放要另配修饰键。
         * 两者都是缩放事务；横向帧还额外要求 `committedPxPerSec === pxPerSec`
         * （纵向帧不改 pxPerSec，本来就没有这个字段）。
         */
        const zoomFrames = frames.filter(
            (frame) => frame.reason === "zoom" || frame.reason === "zoom-vertical",
        );
        check(
            zoomFrames.length > 0,
            "B12 缩放产生了缩放事务帧",
            "n=" + zoomFrames.length + " " + JSON.stringify(zoomFrames.slice(0, 1)),
        );
        const incoherent = zoomFrames
            .filter((frame) => frame.reason === "zoom")
            .filter((frame) => {
                const committed = Number(frame.committedPxPerSec);
                const live = Number(frame.pxPerSec);
                return !Number.isFinite(committed) || Math.abs(committed - live) > 1e-6;
            });
        check(
            incoherent.length === 0,
            "B12 每个缩放帧都带 committedPxPerSec 且 === pxPerSec",
            JSON.stringify(incoherent.slice(0, 2)),
        );
    }

    /*
     * B13：工具条里**没有读数**。
     *
     * 【判据为什么是"不含这些词"】读数是常驻文本（"8 音符 · 已选 3"）。它曾经是
     * 工具条右簇唯一的常驻内容，也是整套让位层级机制的唯一消费者。删除之后右簇只剩
     * 瞬时状态片（载入 / 保存 / 只读 / 错误）—— 那些词的集合与读数不重叠。
     */
    const toolbarText = await page.evaluate(() => {
        const lane = document.querySelector('[data-toolbar-control="midiLane"]');
        const channel = document.querySelector('[data-toolbar-control="midiChannelFilter"]');
        if (!lane || !channel) return null;
        let root = lane;
        while (root && !(root.contains(channel) && root.contains(lane))) root = root.parentElement;
        return root ? (root.textContent ?? "") : null;
    });
    check(toolbarText !== null, "B13 找到工具条根节点", String(toolbarText === null));
    if (toolbarText !== null) {
        const readoutWords = ["音符", "已选", "notes", "selected"];
        const leaked = readoutWords.filter((word) => toolbarText.includes(word));
        check(leaked.length === 0, "B13 工具条里没有读数字符串", JSON.stringify(leaked));
    }

    /*
     * B14：控制器行按钮 —— **左键翻转显隐且不弹菜单，右键弹菜单且没有「隐藏」**。
     *
     * 【为什么要真点】这两件事在源码里都"有一个 onClick"，区别只在按下哪个键之后
     * 发生了什么。jsdom 组件测试能覆盖语义，但覆盖不了"真的没有菜单弹出来"。
     */
    const laneBox = await page.evaluate(() => {
        const button = document.querySelector('[data-toolbar-control="midiLane"]');
        if (!button) return null;
        const box = button.getBoundingClientRect();
        return {
            x: box.left + box.width / 2,
            y: box.top + box.height / 2,
            pressed: button.getAttribute("aria-pressed"),
        };
    });
    check(laneBox !== null, "B14 找到控制器行按钮");
    if (laneBox) {
        await page.mouse.click(laneBox.x, laneBox.y);
        await page.waitForTimeout(200);
        const afterClick = await page.evaluate(() => ({
            pressed: document
                .querySelector('[data-toolbar-control="midiLane"]')
                ?.getAttribute("aria-pressed"),
            menu: Boolean(document.querySelector('[data-hs-context-menu="1"]')),
        }));
        check(
            afterClick.pressed !== laneBox.pressed,
            "B14 左键翻转了控制器行的显隐",
            JSON.stringify({ before: laneBox.pressed, after: afterClick.pressed }),
        );
        check(afterClick.menu === false, "B14 左键**没有**打开菜单");

        await page.mouse.click(laneBox.x, laneBox.y, { button: "right" });
        await page.waitForTimeout(200);
        const menuText = await page.evaluate(() => {
            const menu = document.querySelector('[data-hs-context-menu="1"]');
            return menu ? (menu.textContent ?? "") : null;
        });
        check(menuText !== null, "B14 右键打开了控制器行菜单");
        if (menuText !== null) {
            check(!menuText.includes("隐藏"), "B14 菜单里没有「隐藏」项", menuText.slice(0, 80));
        }
        await page.keyboard.press("Escape");
        await page.waitForTimeout(150);
    }

    /*
     * B15：「弹出展示参数」是四类读数的**唯一**开关。
     *
     * 用左轴（琴键）读数当探针：它走 React state，出现与消失都是确定的；
     * 关掉开关之后指针再动一次，气泡必须**不再出现**。
     */
    const keysBox = await page.evaluate(() => {
        const keys = document.querySelector("[data-hs-midi-keys]");
        if (!keys) return null;
        const box = keys.getBoundingClientRect();
        if (box.width < 4 || box.height < 8) return null;
        return { x: box.left + box.width / 2, y: box.top + box.height / 2 };
    });
    if (keysBox === null) {
        note("B15 跳过：琴键列没有可见尺寸（面板可能被折叠）");
    } else {
        await page.evaluate(() => {
            const state = window.__hfsStore.getState().session;
            if (!state.showParamValuePopup) {
                window.__hfsStore.dispatch({ type: "session/toggleParamValuePopup" });
            }
        });
        /*
         * 【判据看**可见性**，不是节点存在】读数层是命令式的：两个节点常驻 DOM，
         * 显隐由 style.display 控制（见 MidiReadout.tsx）。"节点还在"不代表
         * "字还看得见" —— 查 display 才是用户看到的那件事。
         */
        const readAxisVisible = () => {
            const node = document.querySelector('[data-hs-midi-readout="axis"]');
            if (!node) return false;
            const style = window.getComputedStyle(node);
            return style.display !== "none" && style.visibility !== "hidden";
        };
        await page.mouse.move(keysBox.x, keysBox.y);
        await page.waitForTimeout(200);
        const shown = await page.evaluate(readAxisVisible);
        check(shown, "B15 开关打开时琴键悬停出现读数");

        await page.evaluate(() => {
            window.__hfsStore.dispatch({ type: "session/toggleParamValuePopup" });
        });
        await page.mouse.move(keysBox.x, keysBox.y + 2);
        await page.waitForTimeout(200);
        const hidden = await page.evaluate(readAxisVisible);
        check(hidden === false, "B15 关掉「弹出展示参数」后读数不再出现");
    }

    for (const text of notes) console.log("[info] " + text);
} catch (error) {
    failures.push("运行异常：" + (error?.message ?? String(error)));
    console.log("[FAIL] 运行异常：" + (error?.stack ?? error));
} finally {
    await browser.close();
}

if (failures.length > 0) {
    console.error("\n" + failures.length + " 项未通过。");
    process.exit(1);
}
console.log("\n[PASS] MIDI 编辑器浏览器验收通过。");
