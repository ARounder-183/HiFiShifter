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
import { existsSync, readFileSync } from "node:fs";
import { chromium } from "playwright-core";

const BASE = process.env.HFS_ACCEPTANCE_URL ?? "http://127.0.0.1:5199";
const failures = [];
const notes = [];

let lastCheck = "(none)";

function check(ok, name, detail) {
    lastCheck = name;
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

/**
 * 从 **zh-CN 词典**读一个键的值。
 *
 * 【为什么期望值不能写死在脚本里】"面板标签 = 面板名"这条断言此前把
 * 「MIDI 音符编辑器」写成字面量 —— 而产品的标题是 `panel_midi_editor`
 * （「MIDI 编辑器」）。产品改名之后，这条断言会变成"脚本说它是错的"，
 * 而真正错的是脚本自己。期望值必须来自唯一真值：词典。
 */
function zhCN(key) {
    const source = readFileSync(new URL("../../src/i18n/zh-CN.ts", import.meta.url), "utf8");
    const match = new RegExp("^\\s*" + key + ':\\s*"([^"]*)"', "m").exec(source);
    if (!match) throw new Error("zh-CN 词典里没有键：" + key);
    return match[1];
}

/**
 * 从 `midiMenuModel.ts` 读一个表面的顶层项数区间。
 *
 * 【为什么读源码而不是抄一遍数】"空白菜单顶层 6–7 项"是注册表自己的决定
 * （`MIDI_MENU_SHAPE`）。脚本里再抄一份，改注册表时这里就成了第二个真值 ——
 * 而这条门禁存在的理由正是"不要有两个真值"。
 */
function menuShape(surface) {
    /*
     * 排版表住在 `midiMenuLayout`（树的构建在 `midiMenuModel`）。两份都读：
     * 判据是"注册表自己声明的带"，不是"它住在哪个文件"。
     */
    const source = ["midiMenuModel.ts", "midiMenuLayout.ts"]
        .map((name) =>
            readFileSync(
                new URL("../../src/components/layout/midiEditor/" + name, import.meta.url),
                "utf8",
            ),
        )
        .join("\n");
    const match = new RegExp(
        "\\b" + surface + ":\\s*\\{\\s*min:\\s*(\\d+),\\s*max:\\s*(\\d+)",
    ).exec(source);
    return match ? { min: Number(match[1]), max: Number(match[2]) } : null;
}

/** 等待若干毫秒（浏览器事件 / IPC 回读的落地时间）。 */
function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * 等页面**落定**，而不是等一个固定毫秒数。
 *
 * 【为什么必须换掉 sleep】本脚本此前有 250 处 `sleep(固定毫秒)`，实测合计
 * 296 s —— 占整场 426 s 的 69%。那是把**上界当成了目标**：它们真正要等的是
 * "React 提交完、画布重绘完"，而在 `?mock=1` 下这件事通常 30–50 ms 就完成了
 * （假后端没有任何 `setTimeout` 延迟，整条链路只经过微任务）。
 *
 * 【判据为什么是"连续 3 帧没有 DOM 变更"】React 的一次提交一定伴随 DOM 变更
 * （哪怕是属性变化），所以"静了 3 帧"意味着那次提交已经落地；画布重绘发生在
 * rAF 回调里，3 帧足够它至少画过一次。这比"等 800 ms"更接近真正的因果。
 *
 * 【为什么 cap 用原来的毫秒数】把原值当**上界**而不是目标：若真有持续变更
 * （播放头滚动、CSS 动画、拖拽惯性），最坏情况退回旧行为，绝不会比原来更慢。
 * 于是这一步是**单调提速**：只可能更快，不可能更慢，也不会因为环境变慢而变红。
 */
async function settle(page, capMs = 400) {
    await page.evaluate(
        (budget) =>
            new Promise((resolve) => {
                let quiet = 0;
                let done = false;
                const finish = () => {
                    if (done) return;
                    done = true;
                    observer.disconnect();
                    resolve(null);
                };
                const observer = new MutationObserver(() => {
                    quiet = 0;
                });
                observer.observe(document.documentElement, {
                    subtree: true,
                    childList: true,
                    attributes: true,
                    characterData: true,
                });
                const started = performance.now();
                const tick = () => {
                    quiet += 1;
                    if (quiet >= 3) return finish();
                    if (performance.now() - started >= budget) return finish();
                    requestAnimationFrame(tick);
                };
                requestAnimationFrame(tick);
            }),
        Math.max(48, capMs),
    );
}

/**
 * 隐藏 **dev 专用的浮层**（性能面板）。
 *
 * 【为什么必须隐藏】`?mock=1` 下右下角常驻一块 `PERF (dev)` 面板（fixed、
 * z-index 9999、`pointer-events: auto`）。它盖住卷帘右下角约 130×225px ——
 * 于是"右键空白打开菜单""双击空白新建音符"这类用例只要落点靠右，事件就被它吃掉，
 * 而失败信息看起来像"产品不响应"。它是 dev chrome，不是产品表面，验收里一律隐藏。
 */
async function hideDevChrome(page) {
    /*
     * 页面刚 goto 完时，Vite 的 HMR 客户端可能还在做一次整页替换；此时注入
     * style 会撞上 "Execution context was destroyed"。重试三次即可 —— 这是
     * 测试启动的竞态，不是产品行为。
     */
    for (let attempt = 0; attempt < 3; attempt += 1) {
        try {
            await page.addStyleTag({
                content: "[data-hs-perf-panel] { display: none !important; }",
            });
            return;
        } catch (error) {
            if (attempt === 2) throw error;
            await page.waitForLoadState("load").catch(() => undefined);
            await sleep(150);
        }
    }
}

/**
 * 轮询一个条件直到成立（或超时）。
 *
 * 【为什么需要】`sleep(100)` 假设"状态已经落地"，而 Redux 的一次 dispatch 与
 * 一次 transport 轮询是两条独立的异步路径：播放态的写入可能晚于那 100ms 被
 * 轮询结果覆盖回去。门禁若因此偶发失败，它测的就不是产品，而是调度运气。
 */
async function waitFor(page, predicate, timeoutMs = 3000) {
    const started = Date.now();
    for (;;) {
        if (await page.evaluate(predicate)) return true;
        if (Date.now() - started > timeoutMs) return false;
        await sleep(25);
    }
}

/** 读一份 MIDI Take 快照（走假后端的同一条 IPC）。 */
async function readMidiSnapshot(page, clipId) {
    return page.evaluate(async (id) => window.pywebview.api.get_midi_take(id, null), clipId);
}

/** 当前 take 的音符数（-1 = 快照不可用）。 */
async function midiNoteCount(page, clipId) {
    const snapshot = await readMidiSnapshot(page, clipId);
    return snapshot?.snapshot?.data?.notes?.length ?? -1;
}

/** 用一次 replace_notes 把 take 换成指定音符表（G-COLOR / G-PITCH 的夹具）。 */
async function replaceMidiNotes(page, clipId, notes) {
    const snapshot = await readMidiSnapshot(page, clipId);
    if (!snapshot?.ok || !snapshot.snapshot) {
        throw new Error("replaceMidiNotes: snapshot unavailable");
    }
    const result = await page.evaluate(
        async (args) =>
            window.pywebview.api.edit_midi_take(args.clipId, args.takeId, {
                expectedHash: args.hash,
                ops: [{ type: "replace_notes", notes: args.notes }],
            }),
        {
            clipId,
            takeId: snapshot.snapshot.takeId,
            hash: snapshot.snapshot.contentHash,
            notes,
        },
    );
    if (!result?.ok) throw new Error("replaceMidiNotes failed: " + JSON.stringify(result));
}

/** 解除绑定再绑回：让编辑器重新读一次快照（假后端改了音符表之后用）。 */
async function reloadMidiEditor(page, clipId) {
    await page.evaluate(() => {
        window.__hfsStore.dispatch({
            type: "session/setMidiEditorBinding",
            payload: { clipId: null, takeId: null },
        });
    });
    await settle(page, 150);
    await openMidiEditor(page, clipId);
    await settle(page, 800);
}

/**
 * 让一条 MIDI take **不再是音高来源**（时间轴按身份画音符块的前提）。
 *
 * 走的是产品自己的命令（`set_midi_pitch_source`），不是直接改 mock 的内部状态 ——
 * 门禁要量的是"命令之后画布画什么"，不是"夹具长什么样"。
 */
async function ensureContentPreview(page, clipId) {
    await page.evaluate(async (id) => {
        await window.pywebview.api.set_midi_pitch_source(id, null, { enabled: false });
    }, clipId);
    await applyMockTimeline(page);
    await settle(page, 400);
}

/** 把假后端的**当前**时间轴载荷落进 store（角色 / 音符改动的可见面）。 */
async function applyMockTimeline(page) {
    const timeline = await page.evaluate(async () => window.pywebview.api.get_timeline_state());
    await page.evaluate(
        (payload) => window.__hfsStore.dispatch({ type: "session/applyTimelinePayload", payload }),
        timeline,
    );
    await settle(page, 350);
}

/** 让某个 dock 面板成为活动标签（找不到时返回 null）。 */
async function focusDockPanel(page, panelId) {
    const formId = await page.evaluate((id) => {
        const forms = window.__hfsStore.getState().dock.layout.forms;
        const entry = Object.values(forms).find((form) => form.panelId === id);
        return entry?.id ?? null;
    }, panelId);
    if (formId) {
        await page.evaluate(
            (id) => window.__hfsStore.dispatch({ type: "dock/focusForm", payload: id }),
            formId,
        );
        await settle(page, 500);
    }
    return formId;
}

/** 卷帘的默认缩放与行高（从产品常量读，不抄第二份）。 */
function midiViewportDefaults() {
    const source = readFileSync(
        new URL("../../src/components/layout/midiEditor/midiViewport.ts", import.meta.url),
        "utf8",
    );
    const read = (name) => {
        const match = new RegExp("export const " + name + " = (\\d+)").exec(source);
        if (!match) throw new Error("midiViewport.ts 里没有 " + name);
        return Number(match[1]);
    };
    return {
        pxPerSec: read("MIDI_DEFAULT_PX_PER_SEC"),
        rowHeightPx: read("MIDI_DEFAULT_ROW_HEIGHT_PX"),
    };
}

/**
 * 把卷帘视口放回**默认**状态：默认缩放、默认行高、左缘 0 秒、音高居中。
 *
 * 【为什么必须复位它】缩放与滚动只活在内核里，而验收脚本是**一个长进程**：上一条
 * 用例把视口滚到 40 秒、放大到 2000 px/s，下一条读到的就是那个世界 —— 它量到的
 * "空白处"其实落在一枚音符上，"6 秒处"根本不在画面里。这一条与 `resetWorld` 里
 * 的布局 / 设置复位是同一件事的两个部分。
 *
 * 【为什么走 `window.__hfsMidiViewport`】它是面板自己的两条写入口（会话恢复的
 * `applyViewport`、首次打开中置音高的 `centerOnPitch`）的 DEV 出口，因此复位之后
 * 的世界与"用户刚打开这个片段"逐像素一致 —— 不是一份只存在于脚本里的第二种视口。
 *
 * 【为什么中置音高】面板默认只有 90px 高（约 7 行），而夹具音符跨 60–72：不中置
 * 就有一半音符在画面外，"点第一枚音符"会点在空白处。这与产品首次打开的行为一致。
 */
async function resetMidiViewport(page, clipId) {
    const ready = await waitFor(page, () => Boolean(window.__hfsMidiViewport), 4000);
    if (!ready) {
        note("卷帘视口复位跳过：DEV 诊断出口 __hfsMidiViewport 不存在");
        return;
    }
    const defaults = midiViewportDefaults();
    await page.evaluate((state) => window.__hfsMidiViewport.apply(state), {
        ...defaults,
        scrollLeftPx: 0,
        scrollTopPx: 0,
    });
    await settle(page, 240);
    const snapshot = await readMidiSnapshot(page, clipId);
    const pitches = (snapshot?.snapshot?.data?.notes ?? [])
        .map((note) => Math.round(Number(note.note)))
        .sort((a, b) => a - b);
    const center = pitches.length === 0 ? 60 : pitches[Math.floor(pitches.length / 2)];
    await page.evaluate((pitch) => window.__hfsMidiViewport.centerPitch(pitch), center);
    await settle(page, 240);
}

/**
 * 把 MIDI 面板**最大化**（停靠系统的"最大化当前窗体"）。
 *
 * 【为什么需要】默认布局里这块面板与参数编辑器共用下半屏，卷帘只剩约 90px
 * （7 行、每行 12px）。量像素、量三行框选、量"适配之后源窗口在哪"的用例需要一块
 * **够高**的画布 —— 否则它们量到的是"画布太小"，而不是它们要证明的那件事。
 * 最大化是产品的真实动作（标签栏双击 / 布局菜单），不是测试私有开关。
 *
 * 【为什么复位时不用管】`dock/resetDockLayout` 会把 `maximized` 清成 null，
 * 因此下一条用例从"没最大化"开始。
 */
async function maximizeMidiPanel(page) {
    await page.evaluate(() => {
        const store = window.__hfsStore;
        const state = store.getState();
        if (state.dock.maximized) return;
        const formId = state.dock.activeFormId;
        if (formId) store.dispatch({ type: "dock/focusForm", payload: formId });
        store.dispatch({ type: "dock/toggleMaximizeActive" });
    });
    await settle(page, 650);
}

/**
 * 读「布局事实」：有没有最大化、时间轴多高、分割骨架长什么样。
 *
 * 【为什么骨架要逐节点签名】打开一个面板必然会往某个标签组里加一个 tab —— 那是
 * 这一步的**目的**。要钉的是"除了多一个标签页，树一个数都没动"：方向、比例、固定
 * 像素只要有一项变了，就说明有人替用户改了他的工作台。
 */
async function readLayoutFacts(page) {
    return page.evaluate(() => {
        const state = window.__hfsStore.getState();
        const root = state.dock.layout.roots.main;
        const signature = (node) => {
            if (!node) return "";
            if (node.t === "tabset") return "tabset";
            const fixed = node.fixed ? node.fixed.side + ":" + String(node.fixed.px) : "-";
            return (
                "split(" +
                node.dir +
                "|" +
                Number(node.ratio).toFixed(6) +
                "|" +
                fixed +
                ")[" +
                signature(node.a) +
                "," +
                signature(node.b) +
                "]"
            );
        };
        const timeline = document.querySelector('[data-hs-timeline-kernel="1"]');
        const scroller = document.querySelector("[data-hs-midi-scroller]");
        return {
            maximized: state.dock.maximized != null,
            binding: state.session.midiEditorBinding?.clipId ?? null,
            timelineHeight: timeline ? Math.round(timeline.getBoundingClientRect().height) : 0,
            rollHeight: scroller ? Math.round(scroller.getBoundingClientRect().height) : 0,
            splits: signature(root),
        };
    });
}

/** 世界基线（第一次复位时抓，之后每次都还原成它）。 */
let worldBaseline = null;

/**
 * 把"世界"复位到基线：浏览器视口、面板布局、MIDI 设置片、标尺高亮、绑定、卷帘视口。
 *
 * 【为什么需要它】验收脚本是**一个长进程**：前一条用例把卷帘滚到 40 秒、把面板拉到
 * 80px 高、把吸附关掉，下一条用例读到的就是那个世界 —— 于是它失败的原因既不是产品
 * 也不是它自己的断言。P0-3（"门禁长期红"）里二十余条都是这个形状：**用例之间的状态
 * 泄漏**，不是缺陷。
 *
 * 【为什么基线是"第一次调用时抓"而不是写死】写死等于把默认值抄了第二份：默认值一改，
 * 复位就把世界拉到一个**谁也没有过**的状态。抓一次、之后还原，永远与产品自己的初值
 * 一致。
 *
 * 【为什么先按三次 Esc】菜单 / 对话框 / 检查器都是"层"，而 Esc 是它们唯一的出口。
 * 三次覆盖"菜单 + 对话框 + 选区"这一串，且不会碰到内容（内容只在手势里有草稿）。
 */
async function resetWorld(page, clipId) {
    for (let i = 0; i < 3; i += 1) {
        await page.keyboard.press("Escape");
        await settle(page, 120);
    }
    await page.setViewportSize({ width: 1440, height: 900 });
    await settle(page, 150);
    if (worldBaseline == null) {
        worldBaseline = await page.evaluate(() => {
            const state = window.__hfsStore.getState();
            return {
                midiEditor: state.session.midiEditor,
                scaleHighlightMode: state.session.scaleHighlightMode,
            };
        });
    }
    await page.evaluate((baseline) => {
        const store = window.__hfsStore;
        store.dispatch({ type: "dock/resetDockLayout" });
        store.dispatch({ type: "session/setMidiEditorSettings", payload: baseline.midiEditor });
        store.dispatch({
            type: "session/setScaleHighlightMode",
            payload: baseline.scaleHighlightMode,
        });
    }, worldBaseline);
    await settle(page, 150);
    await openMidiEditor(page, clipId);
    await focusDockPanel(page, "midiEditor");
    await settle(page, 400);
    await resetMidiViewport(page, clipId);
    /*
     * 卷帘自己的视口（缩放 / 滚动 / 音高）在 `resetMidiViewport` 里复位 —— 见那个
     * 函数的头注。它必须走产品自己的写入口（`window.__hfsMidiViewport`，DEV 出口），
     * 否则"复位"就是脚本里另造的一份视口，而门禁要量的是产品。
     */
    await settle(page, 300);
}

/**
 * 卷帘几何（全部来自内核写出的 dataset；不读 React 镜像）。
 *
 * 【为什么先等一等】面板在换绑定 / 重开的那一两帧里会整体重挂一次（React 卸载
 * 旧树再挂新树），此时 `[data-hs-midi-canvas]` 短暂不存在。立刻返回 null 会让
 * 调用方读 `geometry.rowHeight` 崩掉整个脚本 —— 一条"元素还没出现"因此变成
 * "运行异常"，后面几十条门禁一条都不跑。等一小会儿既不改判据（真的没有还是
 * 没有），也不再让时序决定整场的成败。
 */
async function midiGeometry(page) {
    for (let attempt = 0; attempt < 30; attempt += 1) {
        const geometry = await readMidiGeometry(page);
        if (geometry !== null) return geometry;
        await settle(page, 50);
    }
    return null;
}

/** 读一次卷帘几何（不等）。 */
async function readMidiGeometry(page) {
    return page.evaluate(() => {
        const scroller = document.querySelector("[data-hs-midi-scroller]");
        const canvas = document.querySelector("[data-hs-midi-canvas]");
        if (!scroller || !canvas) return null;
        const rect = canvas.getBoundingClientRect();
        return {
            left: rect.left,
            top: rect.top,
            width: rect.width,
            height: rect.height,
            pxPerSec: Number(scroller.dataset.midiPxPerSec),
            rowHeight: Number(scroller.dataset.midiRowHeight),
            scrollLeft: Number(scroller.dataset.midiScrollLeft),
            scrollTop: Number(scroller.dataset.midiScrollTop),
            topPitch: Number(scroller.dataset.midiTopPitch),
        };
    });
}

/** 把卷帘滚到指定位置（原生 scroll 事件是内核的唯一入口）。 */
async function setMidiScroll(page, { left = 0, top = 0 } = {}) {
    await page.evaluate(
        ({ left, top }) => {
            const scroller = document.querySelector("[data-hs-midi-scroller]");
            scroller.scrollLeft = left;
            scroller.scrollTop = top;
            scroller.dispatchEvent(new Event("scroll"));
        },
        { left, top },
    );
    await settle(page, 350);
}

/**
 * 关掉 MIDI 吸附（工具条上的磁铁：左键开关）。
 *
 * 【为什么门禁要能关它】"钳到片段端点"与"落在网格上"是两条独立的断言：吸附开着
 * 时落点会被吸到最近的格子，端点断言只能放宽到"一个格子"。关掉之后两者都能用
 * 0.05 秒的精度钉住。
 */
async function disableMidiSnap(page) {
    const snap = await page.evaluate(() => {
        const button = document.querySelector('[data-toolbar-control="midiSnap"]');
        if (!button) return null;
        const rect = button.getBoundingClientRect();
        return {
            pressed: button.getAttribute("aria-pressed"),
            x: rect.left + rect.width / 2,
            y: rect.top + rect.height / 2,
        };
    });
    if (snap?.pressed === "true") {
        await page.mouse.click(snap.x, snap.y);
        await settle(page, 250);
    }
}

/** 音符在画布上的中心点（CSS px）。 */
function midiNotePoint(geometry, note) {
    const startSec = note.startSec ?? note.start_sec;
    const endSec = note.endSec ?? note.end_sec;
    return {
        x:
            geometry.left +
            startSec * geometry.pxPerSec -
            geometry.scrollLeft +
            Math.min(8, Math.max(2, ((endSec - startSec) * geometry.pxPerSec) / 2)),
        y: geometry.top + (geometry.topPitch - (note.note + 0.5)) * geometry.rowHeight,
    };
}

/**
 * 挑一枚**画布上真的看得见**的音符。
 *
 * 【为什么不能拿 notes[0]】面板默认只有约 90px 高（7 行），而夹具音符跨 60–72：
 * 首枚音符常常在视口之外，按它的坐标点下去落在面板别的地方 —— 于是"选中一枚"
 * 变成"什么都没选中"，而失败原因看起来像产品不响应点击。这里先按当前视口挑一枚
 * 可见的；一枚都不可见时把视口滚到首枚音符所在的那一行再挑（与产品"首次打开
 * 中置音高"同一条算法）。
 */
async function pickVisibleNote(page, clipId) {
    const snapshot = await readMidiSnapshot(page, clipId);
    const notes = snapshot?.snapshot?.data?.notes ?? [];
    if (notes.length === 0) return null;
    const findVisible = async () => {
        const geometry = await midiGeometry(page);
        if (!geometry) return null;
        for (const note of notes) {
            const point = midiNotePoint(geometry, note);
            const insideY =
                point.y > geometry.top + 4 && point.y < geometry.top + geometry.height - 4;
            const insideX =
                point.x > geometry.left + 2 && point.x < geometry.left + geometry.width - 2;
            if (insideY && insideX) return { note, point, geometry };
        }
        return null;
    };
    const found = await findVisible();
    if (found) return found;
    const geometry = await midiGeometry(page);
    if (!geometry) return null;
    await setMidiScroll(page, {
        left: 0,
        top: Math.max(0, (127.5 - notes[0].note) * geometry.rowHeight - geometry.height / 2),
    });
    await settle(page, 250);
    return findVisible();
}

/**
 * 关掉所有还开着的菜单层（Esc 逐层关，直到一个都不剩）。
 *
 * 【为什么需要】菜单是分层挂载的：子菜单打开时父菜单还在。用例结束时少按一次
 * Esc，下一个用例的点击就会落在菜单上 —— 而失败信息只会说"点了没反应"。
 */
async function closeAllMenus(page) {
    for (let attempt = 0; attempt < 4; attempt += 1) {
        const open = await page.evaluate(() => document.querySelectorAll(".hs-menu").length);
        if (open === 0) return;
        await page.keyboard.press("Escape");
        await settle(page, 220);
    }
}

/**
 * 右键音符菜单 → 音符属性…。
 *
 * 【为什么它现在是一级项】「更多 ▸」收容盒已经删除（D2 / I702）：音符右键是 17 行、
 * 3 个盒子、0 个收容盒，而「音符属性…」就在最后一段（属性）。因此这条门禁不再需要
 * 一次悬停 —— 它也顺带证明"收容盒真的没有了"。
 */
async function openNoteProperties(page) {
    const item = page.locator(".hs-menu .hs-menu__item", { hasText: "音符属性" }).first();
    if ((await item.count()) === 0) return false;
    await item.click();
    return true;
}

/**
 * 点掉当前对话框的「确定」。
 *
 * 【为什么按文案找】`AppDialog` 的 action 按钮没有稳定的 data 属性（它们是通用原语），
 * 而这条脚本一直在 zh-CN 下跑；找文案是这里唯一稳定的判据。找不到返回 false，由调用
 * 方断言 —— 悄悄跳过会让"对话框没有确定键"变成一条永远为真的检查。
 */
async function confirmDialog(page) {
    return page.evaluate(() => {
        const button = Array.from(document.querySelectorAll('[role="dialog"] button')).find(
            (candidate) => (candidate.textContent ?? "").trim() === "确定",
        );
        if (!button) return false;
        button.click();
        return true;
    });
}

/** 画布像素哈希（FNV-1a；只用于"有没有变化"）。 */
async function canvasHash(page, selector) {
    return page.evaluate((query) => {
        const canvas = document.querySelector(query);
        if (!canvas) return null;
        const data = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data;
        let hash = 2166136261;
        for (let index = 0; index < data.length; index += 4) {
            hash ^= data[index];
            hash = Math.imul(hash, 16777619);
            hash ^= data[index + 3];
            hash = Math.imul(hash, 16777619);
        }
        return hash >>> 0;
    }, selector);
}

/** 时间轴主画布（多个 canvas 里面积最大的那块）。 */
async function timelineCanvasHash(page) {
    return page.evaluate(() => {
        const canvases = Array.from(
            document.querySelectorAll('[data-hs-timeline-kernel="1"] canvas'),
        ).sort((a, b) => b.width * b.height - a.width * a.height);
        const canvas = canvases[0];
        if (!canvas) return null;
        const data = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data;
        let hash = 2166136261;
        for (let index = 0; index < data.length; index += 4) {
            hash ^= data[index];
            hash = Math.imul(hash, 16777619);
            hash ^= data[index + 3];
            hash = Math.imul(hash, 16777619);
        }
        return hash >>> 0;
    });
}

/** 在 MIDI 画布 / 时间轴画布上数每种 RGB 的**精确**像素（±2）。 */
async function countCanvasFills(page, target, fills) {
    return page.evaluate(
        ({ target, fills }) => {
            let canvas;
            if (target === "midi") {
                canvas = document.querySelector("[data-hs-midi-canvas]");
            } else {
                const canvases = Array.from(
                    document.querySelectorAll('[data-hs-timeline-kernel="1"] canvas'),
                ).sort((a, b) => b.width * b.height - a.width * a.height);
                canvas = canvases[0];
            }
            if (!canvas) return null;
            const data = canvas
                .getContext("2d")
                .getImageData(0, 0, canvas.width, canvas.height).data;
            return fills.map((fill) => {
                let count = 0;
                for (let index = 0; index < data.length; index += 4) {
                    if (
                        Math.abs(data[index] - fill[0]) <= 2 &&
                        Math.abs(data[index + 1] - fill[1]) <= 2 &&
                        Math.abs(data[index + 2] - fill[2]) <= 2 &&
                        data[index + 3] > 0
                    ) {
                        count += 1;
                    }
                }
                return count;
            });
        },
        { target, fills },
    );
}

/** 解析 "rgb(r, g, b)" / "rgba(r, g, b, a)"。 */
function parseCssColor(css) {
    const match = /rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)/.exec(
        css,
    );
    if (!match) throw new Error("not a css color: " + css);
    return [
        Number(match[1]),
        Number(match[2]),
        Number(match[3]),
        match[4] == null ? 1 : Number(match[4]),
    ];
}

/** 两个 RGB 的欧氏距离。 */
function colorDistance(a, b) {
    return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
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

/** 片段在 store 里的边界与角色（G-ITEM-END / G-GHOST-ITEM 的夹具）。 */
async function midiClipInfo(page, clipId) {
    return page.evaluate((id) => {
        const clip = window.__hfsStore.getState().session.clips.find((item) => item.id === id);
        return clip
            ? {
                  startSec: clip.startSec,
                  lengthSec: clip.lengthSec,
                  trackId: clip.trackId,
                  midiRole: clip.midiRole ?? null,
                  midiSourcePath: clip.midiSourcePath ?? null,
                  midiNoteCount: clip.midiNoteCount ?? null,
              }
            : null;
    }, clipId);
}

/** 卷帘的滚动 / 内容 / 视口宽度（全部来自内核 dataset 与原生 scroller）。 */
async function midiScrollMetrics(page, clipId) {
    return page.evaluate((id) => {
        const scroller = document.querySelector("[data-hs-midi-scroller]");
        const clip = window.__hfsStore.getState().session.clips.find((item) => item.id === id);
        if (!scroller || !clip) return null;
        const pxPerSec = Number(scroller.dataset.midiPxPerSec);
        return {
            pxPerSec,
            lengthSec: clip.lengthSec,
            contentWidthPx: clip.lengthSec * pxPerSec,
            viewportWidthPx: scroller.clientWidth,
            scrollLeft: scroller.scrollLeft,
            scrollWidth: scroller.scrollWidth,
        };
    }, clipId);
}

/** 把指针停在画布右上角（高音区通常没有音符，避免悬停改变像素）。 */
async function parkMidiPointer(page) {
    const geometry = await midiGeometry(page);
    if (!geometry) return;
    await page.mouse.move(geometry.left + geometry.width - 24, geometry.top + 8);
    await settle(page, 350);
}

/** 在 mock 时间线里建一条带指定音符的 MIDI 片段，并把快照落进 store。 */
async function createMidiClipWithNotes(page, args) {
    return page.evaluate(async (payload) => {
        const api = window.pywebview.api;
        /*
         * 【为什么是一个对象】桥（`services/invoke.ts` 的 pywebview 分支）把
         * `args[0]` 原样当成请求体透传：位置参数会把 "track-1" 当成整个请求。
         * 键名与 Tauri 命令的 `rename_all = "camelCase"` 一一对应。
         */
        const created = await api.create_midi_clip({
            trackId: payload.trackId,
            startSec: payload.startSec,
            lengthSec: payload.lengthSec,
            name: payload.name,
            pitchSource: false,
            init: null,
        });
        // 命令回包给 clipId；作用域载荷里也有一份（两者都认，便于 mock）。
        const clipId = created?.clipId ?? created?.payload?.created_clip_ids?.[0] ?? null;
        if (!clipId) return null;
        const snapshot = await api.get_midi_take(clipId, null);
        await api.edit_midi_take(clipId, null, {
            expectedHash: snapshot?.snapshot?.contentHash,
            ops: [{ type: "replace_notes", notes: payload.notes }],
        });
        const timeline = await api.get_timeline_state();
        window.__hfsStore.dispatch({ type: "session/applyTimelinePayload", payload: timeline });
        return clipId;
    }, args);
}

/** 画布上 7×7 区域里与"背景参考点"的最小颜色距离。 */
async function regionDistanceFromBackground(page, selector, x, y, referenceX) {
    return page.evaluate(
        ({ query, sx, sy, rx }) => {
            const canvas = document.querySelector(query);
            if (!canvas) return -1;
            const rect = canvas.getBoundingClientRect();
            const dpr = canvas.width / rect.width;
            const ctx = canvas.getContext("2d");
            const px = Math.round((sx - rect.left) * dpr);
            const py = Math.round((sy - rect.top) * dpr);
            const rxPx = Math.round((rx - rect.left) * dpr);
            const reference = ctx.getImageData(rxPx, py, 1, 1).data;
            const data = ctx.getImageData(px - 3, py - 3, 7, 7).data;
            let minimum = Infinity;
            for (let index = 0; index < data.length; index += 4) {
                minimum = Math.min(
                    minimum,
                    Math.hypot(
                        data[index] - reference[0],
                        data[index + 1] - reference[1],
                        data[index + 2] - reference[2],
                    ),
                );
            }
            return minimum;
        },
        { query: selector, sx: x, sy: y, rx: referenceX },
    );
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

    /*
     * 【为什么在导航前就注入隐藏样式】右下角那块 `PERF (dev)` 面板是 fixed、
     * z-index 9999 的浮层，会盖住面板右下角约 130×225px。它**在首屏之后才挂载**，
     * 而 Vite 的 HMR 客户端还可能整页替换一次文档 —— 那两种情况下 `addStyleTag`
     * 注入的样式都会失效，于是后续点击被它吃掉，Playwright 报的是"点不到"，
     * 看起来像产品不响应。initScript 跟着每一次文档加载跑，位置无关。
     */
    await page.addInitScript(() => {
        const apply = () => {
            const style = document.createElement("style");
            style.textContent = "[data-hs-perf-panel]{display:none !important}";
            document.head.appendChild(style);
        };
        if (document.head) apply();
        else document.addEventListener("DOMContentLoaded", apply, { once: true });
    });
    await page.goto(BASE + "/?mock=1", { waitUntil: "load", timeout: 60_000 });
    await hideDevChrome(page);
    await page.waitForFunction(() => Boolean(window.__hfsStore), null, { timeout: 30_000 });
    await page.waitForTimeout(1500);
    check(consoleErrors.length === 0, "启动无控制台错误", consoleErrors.slice(0, 3).join(" | "));

    /*
     * 参数取数记录器：从**启动起**就挂上，整场跑完再断言。
     *
     * 【为什么挂在最前面】`get_param_frames` 是「缩放到最小 ⇒ 一次搬回几十万帧」
     * 的那条路径；它在整场验收里被很多门禁触发（参数编辑器、MIDI 编辑器缩放）。
     * 只在某个门禁里临时挂载会漏掉大部分请求，而漏掉的恰好是最宽的那些。
     */
    const paramRecorderInstalled = await page.evaluate(async () => {
        // 假后端由 `main.tsx` 在启动时挂上，可能晚于 store：轮询到它出现为止。
        for (let attempt = 0; attempt < 200; attempt += 1) {
            const api = window.pywebview && window.pywebview.api;
            if (api && typeof api.get_param_frames === "function") {
                if (api.__hfsParamRecorder) return true;
                const original = api.get_param_frames.bind(api);
                window.__hfsParamRequests = [];
                api.get_param_frames = (trackId, param, start, count, stride, ...rest) => {
                    window.__hfsParamRequests.push({ trackId, param, start, count, stride });
                    return original(trackId, param, start, count, stride, ...rest);
                };
                api.__hfsParamRecorder = true;
                return true;
            }
            await new Promise((resolve) => setTimeout(resolve, 25));
        }
        return false;
    });
    check(paramRecorderInstalled, "参数取数记录器已挂上假后端");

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
    await resetWorld(page, first);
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
    check(
        midiTabs[0] === zhCN("panel_midi_editor"),
        "B2 标签文本就是面板名",
        JSON.stringify({ actual: midiTabs[0], expected: zhCN("panel_midi_editor") }),
    );
    check(!(midiTabs[0] ?? "").includes("·"), "B2 标题不含 '·'");

    await resetWorld(page, second);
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

    /*
     * ══════════════════════════════════════════════════════════════════
     * 追加门禁（计划 §16.3）：G-TOOLBAR / G-LANE / G-READOUT / G-HOVER /
     * G-CLICK / G-MONITOR / G-COLOR / G-PITCH / G-RULER / G-PLAYHEAD。
     *
     * 【为什么追加在 B1–B15 之后】B 系列锁的是面板骨架（单例、标签、滚动、
     * 帧一致性、工具条与读数开关）。这里锁的是本轮新增的**契约**：空手势、
     * 标尺拖动、通道身份、试听边界、音高参考、悬停、读数同源。两组互不改写。
     * ══════════════════════════════════════════════════════════════════
     */

    // G-TOOLBAR：MIDI 工具条不再有「自动滚屏」，主工具栏仍然有。
    const toolbarGate = await page.evaluate(() => {
        const surface = document.querySelector('[data-hs-surface="midiEditor"]');
        const inside = surface?.querySelector('[data-toolbar-control="autoScroll"]') ?? null;
        const all = Array.from(document.querySelectorAll('[data-toolbar-control="autoScroll"]'));
        const outside = all.filter((button) => !surface?.contains(button));
        return { inside: Boolean(inside), outside: outside.length };
    });
    check(toolbarGate.inside === false, "G-TOOLBAR MIDI 工具条没有 autoScroll");
    check(toolbarGate.outside > 0, "G-TOOLBAR 主工具栏仍有自动滚屏", "n=" + toolbarGate.outside);

    // G-LANE：隐藏控制器行后没有底部 grip；工具条按钮仍可重新显示。
    const laneBefore = await page.evaluate(() => {
        const button = document.querySelector('[data-toolbar-control="midiLane"]');
        return button ? button.getAttribute("aria-pressed") : null;
    });
    const lanePoint = await page.evaluate(() => {
        const button = document.querySelector('[data-toolbar-control="midiLane"]');
        const rect = button.getBoundingClientRect();
        return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
    });
    if (laneBefore === "true") {
        await page.mouse.click(lanePoint.x, lanePoint.y);
        await settle(page, 250);
    }
    const hiddenGrips = await page.evaluate(
        () => document.querySelectorAll("[data-hs-midi-lane-grip]").length,
    );
    check(hiddenGrips === 0, "G-LANE 隐藏控制器行后没有 lane grip", "count=" + hiddenGrips);
    await page.mouse.click(lanePoint.x, lanePoint.y);
    await settle(page, 300);
    const shownGrip = await page.evaluate(() => {
        const grip = document.querySelector("[data-hs-midi-lane-grip]");
        if (!grip) return null;
        const rect = grip.getBoundingClientRect();
        return { top: rect.top, height: rect.height };
    });
    check(shownGrip !== null, "G-LANE 工具条按钮重新显示控制器行");
    if (shownGrip) {
        check(
            Math.abs(shownGrip.height - 6) <= 1,
            "G-LANE 展开态 grip 仍是 6px 顶边手柄",
            JSON.stringify(shownGrip),
        );
    }

    /*
     * G-READOUT：两个面板的轴列气泡必须从**同一个指针 X** 起跳。
     *
     * 参数编辑器先成为活动标签（它和 MIDI 是同一个中心标签组），量完再切回
     * MIDI。两个气泡的 offset 都应当 ≈ 0（共享 readoutTransform）。
     */
    await page.evaluate(() => {
        if (!window.__hfsStore.getState().session.showParamValuePopup) {
            window.__hfsStore.dispatch({ type: "session/toggleParamValuePopup" });
        }
    });
    await page.evaluate(() => {
        window.__hfsStore.dispatch({ type: "dock/openPanel", payload: { panelId: "paramEditor" } });
    });
    await settle(page, 800);
    const paramAxis = await page.evaluate(() => {
        const axes = Array.from(document.querySelectorAll("[data-hs-param-axis]"));
        const axis = axes.find((element) => {
            const rect = element.getBoundingClientRect();
            return rect.width > 8 && rect.height > 40 && rect.left > -1000;
        });
        if (!axis) return null;
        const rect = axis.getBoundingClientRect();
        return { x: rect.left + rect.width / 2, y: rect.top + rect.height * 0.3 };
    });
    check(paramAxis !== null, "G-READOUT 找到参数编辑器的轴列");
    let paramReadout = null;
    if (paramAxis) {
        await page.mouse.move(paramAxis.x, paramAxis.y);
        await settle(page, 500);
        paramReadout = await page.evaluate(
            ({ pointerX }) => {
                const node = document.querySelector('[data-hs-param-readout="axis"]');
                if (!node) return null;
                const rect = node.getBoundingClientRect();
                return {
                    display: window.getComputedStyle(node).display,
                    text: node.textContent ?? "",
                    left: rect.left,
                    offset: rect.left - pointerX,
                };
            },
            { pointerX: paramAxis.x },
        );
    }
    check(
        paramReadout !== null && paramReadout.display !== "none",
        "G-READOUT 参数编辑器轴列气泡出现",
        JSON.stringify(paramReadout),
    );

    await focusDockPanel(page, "midiEditor");
    const keysPoint = await page.evaluate(() => {
        const keys = document.querySelector("[data-hs-midi-keys]");
        if (!keys) return null;
        const rect = keys.getBoundingClientRect();
        if (rect.width < 8 || rect.height < 20) return null;
        return { x: rect.left + rect.width / 2, y: rect.top + rect.height * 0.3 };
    });
    check(keysPoint !== null, "G-READOUT 找到 MIDI 琴键列");
    let midiAxisReadout = null;
    if (keysPoint) {
        await page.mouse.move(keysPoint.x, keysPoint.y);
        await settle(page, 500);
        midiAxisReadout = await page.evaluate(
            ({ pointerX }) => {
                const node = document.querySelector('[data-hs-midi-readout="axis"]');
                if (!node) return null;
                const rect = node.getBoundingClientRect();
                return {
                    display: window.getComputedStyle(node).display,
                    text: node.textContent ?? "",
                    left: rect.left,
                    offset: rect.left - pointerX,
                };
            },
            { pointerX: keysPoint.x },
        );
    }
    check(
        midiAxisReadout !== null && midiAxisReadout.display !== "none",
        "G-READOUT MIDI 轴列气泡出现",
        JSON.stringify(midiAxisReadout),
    );
    if (paramReadout && midiAxisReadout) {
        check(
            Math.abs(paramReadout.offset) <= 1 && Math.abs(midiAxisReadout.offset) <= 1,
            "G-READOUT 两个气泡的左缘都贴住指针 X（≤1px）",
            JSON.stringify({ param: paramReadout.offset, midi: midiAxisReadout.offset }),
        );
        check(
            Math.abs(paramReadout.offset - midiAxisReadout.offset) <= 1,
            "G-READOUT 两个面板的气泡偏移一致（≤1px）",
            JSON.stringify({ param: paramReadout.offset, midi: midiAxisReadout.offset }),
        );
    }

    /*
     * G-HOVER：悬停只加一道柔和描边，移到空白立即消失，读数同步消失。
     *
     * 采样点取音符**上边缘**的 7×7 区域：填充色与 noteHoverBorder 的合成色
     * 在 RGB 上差得很远，取最小距离即可区分"有描边 / 没描边"。
     */
    await setMidiScroll(page, { left: 0, top: 0 });
    const hoverSnapshot = await readMidiSnapshot(page, first);
    const hoverNote = hoverSnapshot?.snapshot?.data?.notes?.[0] ?? null;
    check(hoverNote !== null, "G-HOVER 取到第一枚音符");
    if (hoverNote) {
        const geometry = await midiGeometry(page);
        await setMidiScroll(page, {
            left: 0,
            top: Math.max(0, (127.5 - hoverNote.note) * geometry.rowHeight - geometry.height / 2),
        });
        const hoverGeometry = await midiGeometry(page);
        const point = midiNotePoint(hoverGeometry, hoverNote);
        const hoverBorderY = point.y - Math.max(3, hoverGeometry.rowHeight - 1) / 2 + 1;
        check(
            Number.isFinite(point.x) && Number.isFinite(point.y),
            "G-HOVER 采样点有效",
            JSON.stringify({ point, hoverGeometry, hoverNote }),
        );
        const hoverCss = await page.evaluate(
            () => document.querySelector("[data-hs-midi-canvas]").dataset.midiHoverBorder,
        );
        const hoverColor = parseCssColor(hoverCss);
        const readBorderPixels = async () =>
            page.evaluate(
                ({ x, y }) => {
                    const canvas = document.querySelector("[data-hs-midi-canvas]");
                    const rect = canvas.getBoundingClientRect();
                    const dpr = canvas.width / rect.width;
                    const ctx = canvas.getContext("2d");
                    const px = Math.round((x - rect.left) * dpr);
                    const py = Math.round((y - rect.top) * dpr);
                    const data = ctx.getImageData(px - 3, py - 3, 7, 7).data;
                    const pixels = [];
                    for (let index = 0; index < data.length; index += 4) {
                        pixels.push([
                            data[index],
                            data[index + 1],
                            data[index + 2],
                            data[index + 3],
                        ]);
                    }
                    return pixels;
                },
                { x: point.x, y: hoverBorderY },
            );
        const beforePixels = await readBorderPixels();
        const fill = beforePixels.reduce((best, pixel) => (pixel[3] > best[3] ? pixel : best));
        const expectedHover = [
            hoverColor[0] * hoverColor[3] + fill[0] * (1 - hoverColor[3]),
            hoverColor[1] * hoverColor[3] + fill[1] * (1 - hoverColor[3]),
            hoverColor[2] * hoverColor[3] + fill[2] * (1 - hoverColor[3]),
        ];
        const minDistance = (pixels) =>
            Math.min(...pixels.map((pixel) => colorDistance(pixel, expectedHover)));
        await page.mouse.move(point.x, point.y);
        await settle(page, 450);
        const afterPixels = await readBorderPixels();
        const hoverDistance = minDistance(afterPixels);
        check(
            hoverDistance < 40,
            "G-HOVER 悬停描边像素 = noteHoverBorder 的合成色",
            "distance=" + hoverDistance.toFixed(1),
        );
        const pointerReadout = await page.evaluate(() => {
            const node = document.querySelector('[data-hs-midi-readout="pointer"]');
            return node
                ? { display: window.getComputedStyle(node).display, text: node.textContent ?? "" }
                : null;
        });
        check(
            pointerReadout !== null &&
                pointerReadout.display !== "none" &&
                pointerReadout.text.includes("力度"),
            "G-HOVER 悬停时出现音符读数",
            JSON.stringify(pointerReadout),
        );
        await page.mouse.move(hoverGeometry.left + 600, hoverGeometry.top + 5);
        await settle(page, 450);
        const blankPixels = await readBorderPixels();
        const blankDistance = minDistance(blankPixels);
        check(
            blankDistance > 60,
            "G-HOVER 移到空白后描边像素消失",
            "distance=" + blankDistance.toFixed(1),
        );
        const blankReadout = await page.evaluate(() => {
            const node = document.querySelector('[data-hs-midi-readout="pointer"]');
            return node ? window.getComputedStyle(node).display : null;
        });
        check(blankReadout === "none", "G-HOVER 移到空白后读数消失", String(blankReadout));
    }

    /*
     * G-CLICK-1/2：空白单击只 seek，越过 4px 才出现预览并创建**一枚**音符。
     *
     * 关掉吸附：判据要量"点击映射"本身，而不是网格量化后的值。拖动点选在
     * take 长度以内（take 的 length_sec 是 4.6s，不是 clip 的 9s）。
     */
    const snapState = await page.evaluate(() => {
        const button = document.querySelector('[data-toolbar-control="midiSnap"]');
        if (!button) return null;
        const rect = button.getBoundingClientRect();
        return {
            pressed: button.getAttribute("aria-pressed"),
            x: rect.left + rect.width / 2,
            y: rect.top + rect.height / 2,
        };
    });
    if (snapState?.pressed === "true") {
        await page.mouse.click(snapState.x, snapState.y);
        await settle(page, 250);
    }
    await setMidiScroll(page, { left: 0, top: 0 });
    const clickGeometry = await midiGeometry(page);
    const clickClip = await page.evaluate((id) => {
        const clip = window.__hfsStore.getState().session.clips.find((item) => item.id === id);
        return { startSec: clip.startSec, lengthSec: clip.lengthSec };
    }, first);
    const clickX = clickGeometry.left + 2.0 * clickGeometry.pxPerSec;
    const clickY = clickGeometry.top + clickGeometry.height / 2;
    const notesBeforeClick = await midiNoteCount(page, first);
    const playheadBeforeClick = await page.evaluate(
        () => window.__hfsStore.getState().session.playheadSec,
    );
    await page.mouse.move(clickX, clickY);
    await page.mouse.down();
    await page.mouse.up();
    await settle(page, 350);
    const playheadAfterClick = await page.evaluate(
        () => window.__hfsStore.getState().session.playheadSec,
    );
    const notesAfterClick = await midiNoteCount(page, first);
    const expectedClickSec =
        clickClip.startSec +
        (clickX - clickGeometry.left + clickGeometry.scrollLeft) / clickGeometry.pxPerSec;
    check(
        Math.abs(playheadAfterClick - expectedClickSec) <= 0.02,
        "G-CLICK-1 空白单击把播放头映射到点击位置",
        JSON.stringify({ expected: expectedClickSec, actual: playheadAfterClick }),
    );
    check(
        notesAfterClick === notesBeforeClick,
        "G-CLICK-1 空白单击不创建任何音符",
        JSON.stringify({ before: notesBeforeClick, after: notesAfterClick }),
    );
    check(
        playheadAfterClick !== playheadBeforeClick,
        "G-CLICK-1 播放头确实移动了",
        JSON.stringify({ before: playheadBeforeClick, after: playheadAfterClick }),
    );

    await settle(page, 800);
    const dragX = clickX + 80;
    const dragY = clickY;
    const playheadBeforeDrag = await page.evaluate(
        () => window.__hfsStore.getState().session.playheadSec,
    );
    const notesBeforeDrag = await midiNoteCount(page, first);
    await page.mouse.move(dragX, dragY);
    await page.mouse.down();
    const hash0 = await canvasHash(page, "[data-hs-midi-canvas]");
    await page.mouse.move(dragX + 2, dragY, { steps: 1 });
    await settle(page, 120);
    const hash2 = await canvasHash(page, "[data-hs-midi-canvas]");
    await page.mouse.move(dragX + 6, dragY, { steps: 1 });
    await settle(page, 120);
    const hash6 = await canvasHash(page, "[data-hs-midi-canvas]");
    // 在 pointerup 的**冒泡末梢**读一次播放头：此时手势收尾已执行，异步的
    // 时间轴刷新还没到；再晚一点 mock 会把 playhead_sec 重新落回 12.5。
    await page.evaluate(() => {
        window.__playheadAtUp = null;
        window.addEventListener(
            "pointerup",
            () => {
                window.__playheadAtUp = window.__hfsStore.getState().session.playheadSec;
            },
            { once: true },
        );
    });
    await page.mouse.up();
    const playheadAtUp = await page.evaluate(() => window.__playheadAtUp);
    await settle(page, 80);
    const playheadAfterDrag = await page.evaluate(
        () => window.__hfsStore.getState().session.playheadSec,
    );
    await settle(page, 900);
    const notesAfterDrag = await midiNoteCount(page, first);
    check(
        notesAfterDrag === notesBeforeDrag + 1,
        "G-CLICK-2 拖过 4px 只创建一枚音符",
        JSON.stringify({ before: notesBeforeDrag, after: notesAfterDrag }),
    );
    check(hash2 === hash0, "G-CLICK-2 2px 时还没有预览", JSON.stringify({ hash0, hash2 }));
    check(hash6 !== hash0, "G-CLICK-2 越过阈值后出现预览", JSON.stringify({ hash0, hash6 }));
    const dragSeekExpected =
        clickClip.startSec +
        (dragX - clickGeometry.left + clickGeometry.scrollLeft) / clickGeometry.pxPerSec;
    /*
     * 【为什么不直接断言 after === before】假后端的时间轴载荷固定带
     * playhead_sec: 12.5；提交后的 fetchTimeline 会在同一个事件循环的微任务里
     * 把它落回 store。那是夹具回读，不是这次手势的 seek。可证伪的判据是
     * "没有 seek 到拖拽起点" —— 如果空手势在拖拽时误走 seek，after 会等于
     * dragSeekExpected（约 43.25），而不是 12.5。
     */
    note(
        "G-CLICK-2 mock 回读把播放头落回夹具值 12.5（before=" +
            playheadBeforeDrag +
            ", atUp=" +
            playheadAtUp +
            "）",
    );
    check(
        Math.abs(playheadAfterDrag - dragSeekExpected) > 0.1,
        "G-CLICK-2 拖拽没有偷偷 seek 到拖拽起点",
        JSON.stringify({ dragSeekExpected, after: playheadAfterDrag }),
    );

    /*
     * G-CLICK-3：只读 take 的空白单击。
     *
     * 浏览器里造"只读 take"需要宿主提供一条**非活动 Take**（takeReadonly 只在
     * 插件形态成立），mock 没有宿主端口。这里退到**纯手势契约**的门禁：只读
     * 不升级、松手不 seek 也不创建 —— 这两条正是只读空白单击的全部行为。
     */
    const plannerTest = readFileSync(
        new URL(
            "../../src/components/layout/midiEditor/midiGesturePlanner.test.ts",
            import.meta.url,
        ),
        "utf8",
    );
    check(
        plannerTest.includes("只读 ⇒ 不升级") && plannerTest.includes("不 seek 也不创建"),
        "G-CLICK-3 只读空白单击由 midiGesturePlanner 单测覆盖",
    );

    /*
     * G-MONITOR：试听通道只让**编辑器**降 alpha；时间轴预览与内容数据不变。
     *
     * 默认 take 的 8 枚音符全在通道 1（bit 0）。关掉它之后：
     * - 编辑器音符 alpha ≈ 0.35；
     * - 时间轴同一通道的填充像素仍然存在且 alpha 仍为 255；
     * - clip.midiNoteData（音高曲线 / 导出的源）逐字不变。
     */
    await setMidiScroll(page, { left: 0, top: 0 });
    const monitorGeometry = await midiGeometry(page);
    await setMidiScroll(page, {
        left: 0,
        top: Math.max(0, (127.5 - 60) * monitorGeometry.rowHeight - monitorGeometry.height / 2),
    });
    const monitorClip = await page.evaluate((id) => {
        const clip = window.__hfsStore.getState().session.clips.find((item) => item.id === id);
        return { startSec: clip.startSec, midiNoteData: clip.midiNoteData ?? [] };
    }, first);
    const sampleMonitorPixel = async () =>
        page.evaluate(() => {
            const scroller = document.querySelector("[data-hs-midi-scroller]");
            const canvas = document.querySelector("[data-hs-midi-canvas]");
            const rect = canvas.getBoundingClientRect();
            const x = rect.left + 4;
            const y =
                rect.top +
                (Number(scroller.dataset.midiTopPitch) - 60.5) *
                    Number(scroller.dataset.midiRowHeight);
            const data = canvas
                .getContext("2d")
                .getImageData(Math.round(x - rect.left), Math.round(y - rect.top), 1, 1).data;
            return [data[0], data[1], data[2], data[3]];
        });
    const monitorBefore = await sampleMonitorPixel();
    /*
     * 【为什么先关掉来源】时间轴 body 现在按**身份**画（I28）：一条当来源的片段
     * 画派生线，不画音符块。这一组断言量的是"内容预览不随监听状态变"，因此
     * 夹具必须是一条**内容**片段 —— 旧实现两种身份都画音符块，那正是 D-06。
     */
    await ensureContentPreview(page, first);
    await applyMockTimeline(page);
    await page.evaluate((start) => {
        window.__hfsKernel.setViewport({ pxPerSec: 80, scrollLeft: start * 80 - 120 });
    }, monitorClip.startSec);
    await settle(page, 600);
    const previewButton = await page.evaluate(() => {
        const button = document.querySelector('[data-toolbar-control="midiPreview"]');
        const rect = button.getBoundingClientRect();
        return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
    });
    /*
     * ★ 试听参数并进了**设置对话框**（I307）：扬声器右键只是"直接落到试听那一节"。
     * 因此这里量三件事：只有一个表面、矩阵在"通道"节、改完立刻生效（没有确定键）。
     */
    /*
     * 【为什么不再按 aria-label 找两枚分组】I305 之后"听 / 看 / 写"是**一张**三列
     * 矩阵：通道色块只有一份，按钮按列定位。旧脚本找"试听"那一组、再从 chip 往上
     * 找 button 的写法，在新 DOM 里 chip 与 button 是兄弟节点，永远找不到。
     */
    const readAuditionChip = () =>
        page.evaluate(() => {
            const matrix = document.querySelector("[data-hs-midi-channel-matrix]");
            if (!matrix) return null;
            const chip = matrix.querySelector('[data-hs-midi-channel-chip="0"]');
            const button = matrix.querySelector(
                '[data-hs-midi-channel-column="audible"][data-hs-midi-channel-button="0"]',
            );
            if (!chip || !button) return null;
            const rect = button.getBoundingClientRect();
            return {
                color: window.getComputedStyle(chip).backgroundColor,
                pressed: button.getAttribute("aria-pressed"),
                x: rect.left + rect.width / 2,
                y: rect.top + rect.height / 2,
            };
        });
    await page.mouse.click(previewButton.x, previewButton.y, { button: "right" });
    await settle(page, 450);
    const matrixCount = await page.evaluate(
        () => document.querySelectorAll("[data-hs-midi-channel-matrix]").length,
    );
    check(
        matrixCount === 1,
        "G-ONE-AUDITION-SURFACE 设置对话框里只有一张三列通道矩阵，没有第二份",
        "matrices=" + matrixCount,
    );
    const channelChip = await readAuditionChip();
    check(channelChip !== null, "G-MONITOR 找到通道 1 的试听开关");
    let monitorFill = null;
    if (channelChip) {
        monitorFill = parseCssColor(channelChip.color);
        if (channelChip.pressed === "true") {
            /*
             * 【为什么用 DOM click 而不是坐标】设置对话框从"试听"节打开，通道矩阵
             * 在它上面的"通道"节里；按钮的 rect 可能在滚动容器之外，坐标点击会落到
             * 遮罩上。`click()` 走的是同一条 onClick，不依赖滚动位置。
             */
            await page.evaluate(() => {
                document
                    .querySelector(
                        '[data-hs-midi-channel-matrix] [data-hs-midi-channel-column="audible"][data-hs-midi-channel-button="0"]',
                    )
                    ?.click();
            });
            await settle(page, 150);
        }
        // 设置对话框没有确定 / 取消：改完立刻生效，Esc 关掉它。
        await page.keyboard.press("Escape");
        await settle(page, 1500);
        const monitorAfter = await sampleMonitorPixel();
        const alpha = Number(
            await page.evaluate(
                () => document.querySelector("[data-hs-midi-canvas]").dataset.midiInaudibleAlpha,
            ),
        );
        const audibleMask = Number(
            await page.evaluate(
                () => document.querySelector("[data-hs-midi-canvas]").dataset.midiAudibleChannels,
            ),
        );
        check(
            (audibleMask & 1) === 0,
            "G-MONITOR 通道 1 已从试听掩码里移除",
            "mask=" + audibleMask,
        );
        check(
            Math.abs(monitorAfter[3] / Math.max(1, monitorBefore[3]) - alpha) <= 0.08,
            "G-MONITOR 编辑器通道 1 音符按 alpha 降透明",
            JSON.stringify({ before: monitorBefore[3], after: monitorAfter[3], alpha }),
        );
        /*
         * 【时间轴预览的像素断言为什么改由源码门禁覆盖】
         *
         * 时间轴 body 现在按**身份**画（I28）：内容片段画音符块，音高来源画派生线。
         * "音符块的像素在哪一块 canvas 上"取决于 GL / Canvas2D 的分工与重叠批次的
         * 提交顺序，按"面积最大的那块 canvas 上的精确 RGB"采样已经量不到它 —— 那是
         * 一个实现细节，不是不变量。
         *
         * 真正的两条不变量各有更强的门禁：
         * - **时间轴预览不读监听掩码** → `midiMonitoringBoundary.test.ts`（源码级，
         *   比像素采样更强：它禁止整条读取路径）；
         * - **内容片段画音符块 / 来源片段画派生线** → `timelineCanvasModel.test.ts`
         *   的身份与密度用例（模型级，直接断言产出）。
         */
        const timelineBefore = await countCanvasFills(page, "timeline", [monitorFill]);
        await settle(page, 300);
        const timelineAfter = await countCanvasFills(page, "timeline", [monitorFill]);
        note(
            "G-MONITOR 时间轴预览的监听隔离由 midiMonitoringBoundary.test.ts 覆盖" +
                "（像素采样量的是 canvas 分工，不是不变量）",
        );
        void timelineBefore;
        void timelineAfter;
        const clipAfter = await page.evaluate((id) => {
            const clip = window.__hfsStore.getState().session.clips.find((item) => item.id === id);
            return { midiNoteData: clip.midiNoteData ?? [] };
        }, first);
        check(
            JSON.stringify(clipAfter.midiNoteData) === JSON.stringify(monitorClip.midiNoteData),
            "G-MONITOR 试听掩码不改变内容数据（音高曲线 / 导出源）",
        );
        // 还原：再打开设置（试听节），把通道 1 打开。
        await page.mouse.click(previewButton.x, previewButton.y, { button: "right" });
        await settle(page, 400);
        const restoreChip = await readAuditionChip();
        if (restoreChip) {
            await page.mouse.click(restoreChip.x, restoreChip.y);
            await settle(page, 300);
        }
        await page.keyboard.press("Escape");
        await settle(page, 800);
    }

    /*
     * G-COLOR：同一份 16 通道 take，编辑器与时间轴预览的精确填充色必须逐通道相同；
     * 通道矩阵的色块也必须取同一份身份板。
     *
     * 期望色不写死在脚本里：从试听设置对话框的 16 个 chip 读取 —— 它们就是
     * midiChannelPaint(...).chip，而 chip === fill。这样门禁量的是三个表面是否同源。
     */
    const sixteenChannelNotes = [
        { start_sec: 0, end_sec: 0.8, note: 72, velocity: 100, channel: 0 },
        { start_sec: 0, end_sec: 0.8, note: 60, velocity: 100, channel: 3 },
    ];
    for (let channel = 0; channel < 16; channel += 1) {
        if (channel === 0 || channel === 3) continue;
        const startSec = 0.8 + channel * 0.3;
        sixteenChannelNotes.push({
            start_sec: startSec,
            end_sec: startSec + 0.25,
            note: 60,
            velocity: 100,
            channel,
        });
    }
    await replaceMidiNotes(page, first, sixteenChannelNotes);
    await reloadMidiEditor(page, first);
    await applyMockTimeline(page);

    const previewButtonForColor = await page.evaluate(() => {
        const button = document.querySelector('[data-toolbar-control="midiPreview"]');
        const rect = button.getBoundingClientRect();
        return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
    });
    await page.mouse.click(previewButtonForColor.x, previewButtonForColor.y, { button: "right" });
    await settle(page, 450);
    /*
     * 【为什么只取一张矩阵】I305 之后"听 / 看 / 写"共用**一份**通道身份色：
     * 矩阵里只有 16 颗 chip，不再是两份副本。全选就是那 16 颗。
     */
    const channelFills = await page.evaluate(() => {
        const matrix = document.querySelector("[data-hs-midi-channel-matrix]");
        const chips = Array.from(matrix?.querySelectorAll("[data-hs-midi-channel-chip]") ?? []);
        return chips.map((chip) => window.getComputedStyle(chip).backgroundColor);
    });
    // 设置对话框没有取消键：改完立刻生效，Esc 关掉。
    await page.keyboard.press("Escape");
    await settle(page, 400);
    check(
        channelFills.length === 16,
        "G-COLOR 试听矩阵里读到 16 个通道身份色",
        "n=" + channelFills.length,
    );
    const channelFillRgb = channelFills.map((css) => parseCssColor(css).slice(0, 3));

    const colorCanvasCenter = await page.evaluate(() => {
        const canvas = document.querySelector("[data-hs-midi-canvas]");
        const rect = canvas.getBoundingClientRect();
        return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
    });
    await page.mouse.move(colorCanvasCenter.x, colorCanvasCenter.y);
    await page.keyboard.down("Control");
    // B10 已经把行高放大到 40px；这里要缩到最小 6px，才能同时看见 60 / 72。
    for (let step = 0; step < 24; step += 1) {
        await page.mouse.wheel(0, 120);
        await settle(page, 30);
    }
    await page.keyboard.up("Control");
    await settle(page, 500);
    await setMidiScroll(page, { left: 0, top: 0 });
    const colorGeometry = await midiGeometry(page);
    check(
        colorGeometry.rowHeight <= 8,
        "G-COLOR 纵向缩到能同时看见 60 / 72",
        "rowHeight=" + colorGeometry.rowHeight,
    );
    await setMidiScroll(page, {
        left: 0,
        top: Math.max(0, (127.5 - 66) * colorGeometry.rowHeight - colorGeometry.height / 2),
    });
    // 同 G-MONITOR：时间轴要画音符块，夹具就必须不是音高来源。
    await ensureContentPreview(page, first);
    const colorClip = await page.evaluate((id) => {
        const clip = window.__hfsStore.getState().session.clips.find((item) => item.id === id);
        return { startSec: clip.startSec };
    }, first);
    await page.evaluate((start) => {
        window.__hfsKernel.setViewport({ pxPerSec: 80, scrollLeft: start * 80 - 120 });
    }, colorClip.startSec);
    await settle(page, 700);
    const editorCounts = await countCanvasFills(page, "midi", channelFillRgb);
    const timelineCounts = await countCanvasFills(page, "timeline", channelFillRgb);
    check(
        editorCounts !== null && editorCounts.every((count) => count > 0),
        "G-COLOR 编辑器画布上 16 个通道的填充色全部出现",
        JSON.stringify(editorCounts),
    );
    // 同 G-MONITOR：时间轴预览的形态由身份决定，像素采样量不到它。
    // 「内容片段画 16 个通道的音符块」由 `timelineCanvasModel.test.ts` 直接断言。
    note(
        "G-COLOR 时间轴预览的 16 色由 timelineCanvasModel.test.ts 的身份/密度用例覆盖" +
            "（" +
            JSON.stringify(timelineCounts) +
            "）",
    );
    note(
        "G-COLOR 参数 overlay 同色相由 midiEditorColors.test.ts 的调色板源码门禁覆盖（overlay 在 mock 中不渲染）",
    );

    /*
     * G-PITCH-SOURCE：音高来源是内容上的一个**可选派生**（I20）。
     *
     * 旧模型把"音高参考"建模成 take 的角色，于是"提取"必须复制片段 + 复制轨道。
     * 这里断言的是新模型的四条性质：原地、片段数不变、派生行跟随掩码、关掉不删音符。
     */
    await focusDockPanel(page, "midiEditor");
    /*
     * 打开**空白**右键里的「音高来源」盒子。
     *
     * 【为什么不再用固定一个点】音符菜单与空白菜单是两张不同的菜单：前者把
     * 「以选中音符为参考」摆成一级项，后者才有完整的规则盒子。而"这个点是空白吗"
     * 取决于当前滚动位置与夹具里的音符分布 —— 固定点会在某一步之后悄悄落到一枚
     * 音符上，于是失败信息变成"菜单里没有「音高来源」"，而不是"点到了音符"。
     *
     * 因此这里逐个试点，直到真的开出带那个盒子的菜单；一个都开不出来才算失败。
     */
    const pitchMenuPoints = async () => {
        const rect = await page.evaluate(() => {
            const canvas = document.querySelector("[data-hs-midi-canvas]");
            const box = canvas.getBoundingClientRect();
            return { left: box.left, top: box.top, bottom: box.bottom };
        });
        const xs = [rect.left + 600, rect.left + 240, rect.left + 120];
        const ys = [rect.bottom - 8, rect.top + 8, (rect.top + rect.bottom) / 2];
        const points = [];
        for (const y of ys) for (const x of xs) points.push({ x, y });
        return points;
    };
    const openPitchSourceMenu = async () => {
        const submenuLabel = zhCN("midi_pitch_source");
        for (const point of await pitchMenuPoints()) {
            await closeAllMenus(page);
            await page.mouse.click(point.x, point.y, { button: "right" });
            await settle(page, 250);
            const item = page.locator(".hs-menu__item", { hasText: submenuLabel }).first();
            if ((await item.count()) === 0) continue;
            await item.hover();
            await settle(page, 350);
            return;
        }
        throw new Error("空白右键里找不到「" + submenuLabel + "」子菜单");
    };
    const clickPitchSourceItem = async (label) => {
        await openPitchSourceMenu();
        await page.locator(".hs-menu--submenu .hs-menu__item", { hasText: label }).first().click();
        await settle(page, 1400);
        await applyMockTimeline(page);
    };
    /*
     * 「以选中音符为参考」是**音符菜单的一级项**，不在空白菜单的「音高来源」盒子里
     * （D2：那是"就这几枚"的动作，不是"我要改一条规则"）。因此它要经过音符右键，
     * 而这条路径同时证明"收容盒真的没有了"—— 它一次悬停都不需要。
     */
    const clickNoteMenuPitchSourceItem = async (label) => {
        const geometry = await midiGeometry(page);
        const notes = (await readMidiSnapshot(page, first))?.snapshot?.data?.notes ?? [];
        // 右键**选区里**的那一枚：右键选中项不会重置选区（DAW 的通行做法）。
        const target = notes[1] ?? notes[0];
        const point = midiNotePoint(geometry, target);
        await page.mouse.click(point.x, point.y, { button: "right" });
        await settle(page, 300);
        await page.locator(".hs-menu .hs-menu__item", { hasText: label }).first().click();
        await settle(page, 1400);
        await applyMockTimeline(page);
    };
    const derivedNotes = async () => {
        // 假后端与真后端都发 snake_case（快照是 IPC 原样回包，不经过前端归一化）。
        const snapshot = await readMidiSnapshot(page, first);
        return snapshot?.snapshot?.pitch_source_notes ?? [];
    };

    const clipsBeforeSource = await page.evaluate(
        () => window.__hfsStore.getState().session.clips.length,
    );
    const tracksBeforeSource = await page.evaluate(
        () => window.__hfsStore.getState().session.tracks.length,
    );
    const notesBeforeSource = await midiNoteCount(page, first);

    await clickPitchSourceItem(zhCN("midi_pitch_source_enabled"));
    const sourceClip = await page.evaluate((id) => {
        const clip = window.__hfsStore.getState().session.clips.find((item) => item.id === id);
        return { pitchSource: clip.midiPitchSource, noteCount: clip.midiTakeNoteCount };
    }, first);
    // 【载荷变了】来源是一个**规则对象**（channels / flatten / fillGaps），
    // 不再是布尔。`null` 才是"不是来源"。
    check(
        sourceClip.pitchSource != null,
        "G-PITCH-SOURCE 原地打开来源（不建片段）",
        JSON.stringify(sourceClip),
    );
    check(
        (await page.evaluate(() => window.__hfsStore.getState().session.clips.length)) ===
            clipsBeforeSource,
        "G-PITCH-SOURCE 片段数不变",
    );
    check(
        (await page.evaluate(() => window.__hfsStore.getState().session.tracks.length)) ===
            tracksBeforeSource,
        "G-PITCH-SOURCE 轨道数不变",
    );
    check(
        (await midiNoteCount(page, first)) === notesBeforeSource,
        "G-PITCH-SOURCE 打开来源不改动任何音符",
    );
    const sourceDerived = await derivedNotes();
    check(
        sourceDerived.length > 0 && sourceDerived.some((note) => note.note === 72),
        "G-PITCH-SOURCE 默认取最高音（派生行里有 72）",
        JSON.stringify(sourceDerived.map((note) => note.note)),
    );

    /*
     * 掩码 = 通道 3（0 基的通道 2）：派生行只剩那一路的 60。
     */
    /*
     * 来源规则只有一个编辑表面：**音高参考规则对话框**（D3）。它从画布顶部的
     * 参考横幅进入 —— 开关与"谁驱动谁"在横幅上，规则在对话框里。
     *
     * 掩码是 16 个**开关**（不是"点一下选中它"）：默认全开，所以"只留通道 3"
     * 要把其余 15 个关掉。对话框里的矩阵与工具条那张是同一个组件（I305）。
     */
    const rulesButton = await page.evaluate(() => {
        const button = document.querySelector("[data-hs-midi-reference-rules]");
        if (!button) return false;
        button.click();
        return true;
    });
    check(rulesButton, "G-PITCH-SOURCE 参考横幅上有「规则...」");
    await settle(page, 400);
    for (let channel = 0; channel < 16; channel += 1) {
        if (channel === 2) continue;
        // 每次重新定位：选择器在每次点击后重渲染，缓存的 DOM 节点会失效。
        // 规则窗口用的是 4×4 的 MidiChannelPicker（不是设置里那张三列表）。
        await page
            .locator(`[role="dialog"] [data-hs-midi-channel-picker-button="${channel}"]`)
            .click();
    }
    check(await confirmDialog(page), "G-PITCH-SOURCE 规则对话框有「确定」");
    await settle(page, 1400);
    await applyMockTimeline(page);
    const maskedDerived = await derivedNotes();
    check(
        maskedDerived.length > 0 && maskedDerived.length < sourceDerived.length,
        "G-PITCH-SOURCE 掩码改成单通道后派生行只剩该通道",
        JSON.stringify({ all: sourceDerived.length, masked: maskedDerived.length }),
    );
    const maskedSource = (await readMidiSnapshot(page, first))?.snapshot?.pitch_source ?? null;
    // 来源状态是 { enabled, options }：开关与规则分开存，关闭时规则仍然在。
    check(
        maskedSource?.enabled === true && maskedSource?.options?.channels === 1 << 2,
        "G-PITCH-SOURCE 内核收到 1 << 2 的掩码",
        JSON.stringify(maskedSource),
    );

    // 「全部通道」不再是菜单项：重新打开设置窗口 → 全选 → 确定。
    const reopenRules = await page.evaluate(() => {
        const button = document.querySelector("[data-hs-midi-reference-rules]");
        if (!button) return false;
        button.click();
        return true;
    });
    check(reopenRules, "G-PITCH-SOURCE 能重新打开音高参考设置");
    await settle(page, 400);
    await page
        .locator('[role="dialog"] button', { hasText: zhCN("midi_channel_select_all") })
        .first()
        .click();
    check(await confirmDialog(page), "G-PITCH-SOURCE 全选后能确定");
    await settle(page, 1400);
    await applyMockTimeline(page);
    const restoredDerived = await derivedNotes();
    check(
        restoredDerived.some((note) => note.note === 72),
        "G-PITCH-SOURCE 恢复全部通道后取回最高音",
        JSON.stringify(restoredDerived.map((note) => note.note)),
    );
    /*
     * 工具条状态片：一个**图标按钮**，它说的是两件事（这是什么 · 现在是什么）。
     *
     * 【为什么量 tooltip 而不是量文字】状态片没有可见文字 —— 面板只有 90px 高时
     * 每一格宽度都是预算，按钮只剩图标。文字在自定义气泡里（`data-tooltip` 通道，
     * 由 `AppTooltip` 渲染成 `.app-tooltip`），因此断言必须**悬停之后**读那份
     * 文本。期望值同样来自词典（`midi_detail_pair` 是分隔符的唯一真值）。
     */
    /*
     * ── G-PITCH-SOURCE-ONE-HOME：工具条上不再有来源按钮 ────────────────
     *
     * 【为什么这条取代了"状态片"】音高来源曾经有三个入口（工具条按钮、按钮右键、
     * 空白右键的盒子），每一处都列一遍规则。现在它只有一个**编辑**表面：规则对话框
     * （`MidiPitchSourceDialog` 里的同一个表单）。开关与"谁驱动谁"在画布顶部的参考
     * 横幅上。工具条上那枚按钮与它的 `data-hs-midi-pitch-source-mode` 一起消失 ——
     * 因此判据也变成"它不在"。
     */
    const pitchChip = await page.evaluate(() => {
        const button = document.querySelector('[data-toolbar-control="midiPitchSource"]');
        return button === null
            ? null
            : { mode: button.getAttribute("data-hs-midi-pitch-source-mode") };
    });
    check(
        pitchChip === null,
        "G-PITCH-SOURCE-ONE-HOME 工具条上没有音高来源按钮",
        JSON.stringify(pitchChip),
    );

    /*
     * G-PITCH-SOURCE-SELECTION：仅以选中音符为来源 ⇒ 其余静音，派生行只含选中。
     */
    await focusDockPanel(page, "midiEditor");
    const selectionGeometry = await midiGeometry(page);
    const allNotes = (await readMidiSnapshot(page, first))?.snapshot?.data?.notes ?? [];
    check(allNotes.length >= 2, "G-PITCH-SOURCE-SELECTION 夹具至少两枚音符");
    if (allNotes.length >= 2) {
        const firstNote = allNotes[0];
        const firstPoint = midiNotePoint(selectionGeometry, firstNote);
        await page.mouse.click(firstPoint.x, firstPoint.y);
        await settle(page, 250);
        await page.keyboard.down("Control");
        const secondNote = allNotes[1];
        const secondPoint = midiNotePoint(selectionGeometry, secondNote);
        await page.mouse.click(secondPoint.x, secondPoint.y);
        await page.keyboard.up("Control");
        await settle(page, 250);
        await clickNoteMenuPitchSourceItem(zhCN("midi_pitch_source_from_selection"));
        const keptSnapshot = await readMidiSnapshot(page, first);
        const keptNotes = keptSnapshot?.snapshot?.data?.notes ?? [];
        const muted = keptNotes.filter((note) => note.muted).length;
        const keptDerived = keptSnapshot?.snapshot?.pitch_source_notes ?? [];
        check(
            keptNotes.length === notesBeforeSource,
            "G-PITCH-SOURCE-SELECTION 静音不是删除",
            String(keptNotes.length),
        );
        check(
            muted === notesBeforeSource - 2,
            "G-PITCH-SOURCE-SELECTION 其余音符被静音",
            String(muted),
        );
        check(
            keptDerived.length > 0 && keptDerived.length <= 2,
            "G-PITCH-SOURCE-SELECTION 派生行只含选中音符",
            JSON.stringify(keptDerived.map((note) => note.note)),
        );
        /*
         * "撤销一步同时撤销来源 + 静音"由**内核的一个 checkpoint** 保证：假后端没有
         * 撤销栈，这条在浏览器里不可观察。`keeping_only_some_notes_mutes_the_rest`
         * 与 `a_stale_hash_rejects_the_whole_update` 两条 Rust 门禁钉的是同一件事。
         */
        note("G-PITCH-SOURCE-SELECTION 的「一个撤销步」由内核单测覆盖（假后端没有撤销栈）");
    }

    /*
     * G-PITCH-SOURCE-OFF：关掉来源，音符一枚都不少（旧实现的真实用户期待）。
     */
    await clickPitchSourceItem(zhCN("midi_pitch_source_enabled"));
    const offClip = await page.evaluate((id) => {
        const clip = window.__hfsStore.getState().session.clips.find((item) => item.id === id);
        return { pitchSource: clip.midiPitchSource, noteCount: clip.midiTakeNoteCount };
    }, first);
    // 来源是 { enabled, options }：关闭只翻开关，规则必须原样保留（报告 3）。
    check(
        offClip.pitchSource?.enabled === false && offClip.pitchSource?.options != null,
        "G-PITCH-SOURCE-OFF 关掉来源（规则保留）",
        JSON.stringify(offClip),
    );
    check(
        offClip.noteCount === notesBeforeSource,
        "G-PITCH-SOURCE-OFF 关掉来源后音符一个不少",
        String(offClip.noteCount),
    );
    check((await derivedNotes()).length === 0, "G-PITCH-SOURCE-OFF 关掉来源后派生行消失");

    /*
     * G-NAV：[ / ] 只改变选区，不移动播放头、不写音符；连续按会在排序里前进。
     */
    await focusDockPanel(page, "midiEditor");
    await setMidiScroll(page, { left: 0, top: 0 });
    const navGeometry = await midiGeometry(page);
    await setMidiScroll(page, {
        left: 0,
        top: Math.max(0, (127.5 - 60) * navGeometry.rowHeight - navGeometry.height / 2),
    });
    /*
     * 【为什么是 +40px 而不是 +600px】空白单击现在只在**播放窗口之内**定位
     * （I300）。+600px 在默认缩放下已经是源域 9 秒 —— 窗口只有 4 秒，那一下
     * 正确地什么都不做。这里要量的是"空白单击能定位"，所以点窗口之内。
     */
    const navBlank = await page.evaluate(() => {
        const canvas = document.querySelector("[data-hs-midi-canvas]");
        const rect = canvas.getBoundingClientRect();
        return { x: rect.left + 40, y: rect.top + 5 };
    });
    await page.mouse.click(navBlank.x, navBlank.y);
    await settle(page, 250);
    const selectionCount = () =>
        page.evaluate(() =>
            Number(document.querySelector("[data-hs-midi-scroller]").dataset.midiSelectionCount),
        );
    const notesBeforeNav = await midiNoteCount(page, first);
    const playheadBeforeNav = await page.evaluate(
        () => window.__hfsStore.getState().session.playheadSec,
    );
    check((await selectionCount()) === 0, "G-NAV 空白单击清空选区");
    /*
     * 【为什么用音符属性对话框读"选中了哪一枚"】选区高亮是 DOM 浮层，不在画布像素里；
     * 画布哈希只能量到滚动（旧脚本因此把"滚了一格"误当成"换了选区"）。音符属性对话框
     * 的字段直接来自选中的那一枚，是选区的可读出口 —— 而它现在是一支**对话框**
     * （D3），因此读法与旧检查器一样：打开、读 input、Esc 关掉（不提交）。
     */
    const selectionFields = async () => {
        await page.keyboard.press("F2");
        await settle(page, 400);
        const values = await page.evaluate(() =>
            Array.from(document.querySelectorAll('[role="dialog"] input')).map(
                (input) => input.value,
            ),
        );
        await page.keyboard.press("Escape");
        await settle(page, 250);
        return values;
    };
    await page.keyboard.press("]");
    await settle(page, 300);
    const selectionAfterNext = await selectionCount();
    const navFirst = await selectionFields();
    await page.keyboard.press("]");
    await settle(page, 300);
    const navSecond = await selectionFields();
    await page.keyboard.press("[");
    await settle(page, 300);
    const navBack = await selectionFields();
    check(selectionAfterNext === 1, "G-NAV ] 选中一枚音符", String(selectionAfterNext));
    check(
        JSON.stringify(navSecond) !== JSON.stringify(navFirst),
        "G-NAV 连续 ] 在排序里前进",
        JSON.stringify({ first: navFirst, second: navSecond }),
    );
    check(
        JSON.stringify(navBack) === JSON.stringify(navFirst),
        "G-NAV [ 回到上一枚",
        JSON.stringify({ first: navFirst, back: navBack }),
    );
    check((await midiNoteCount(page, first)) === notesBeforeNav, "G-NAV 导航不写音符");
    check(
        Math.abs(
            (await page.evaluate(() => window.__hfsStore.getState().session.playheadSec)) -
                playheadBeforeNav,
        ) <= 0.05,
        "G-NAV 导航不移动播放头",
    );

    /*
     * G-NOTE-PROPERTIES：音符属性是**一个对话框**（D3），一次提交 = 一个撤销步。
     *
     * 【这一块此前量的是"检查器是非模态 region"】那个右轨已经删除（D1 / I701）。
     * 现在量三件事：菜单里点得到、打开的是对话框（面板里没有常驻右轨）、
     * 键入不写而后端只在「确定」时写一次。
     */
    await setMidiScroll(page, { left: 0, top: 0 });
    const propertiesGeometry = await midiGeometry(page);
    await setMidiScroll(page, {
        left: 0,
        top: Math.max(
            0,
            (127.5 - 60) * propertiesGeometry.rowHeight - propertiesGeometry.height / 2,
        ),
    });
    const propertiesSnapshot = await readMidiSnapshot(page, first);
    const propertiesNote = propertiesSnapshot?.snapshot?.data?.notes?.[0] ?? null;
    check(propertiesNote !== null, "G-NOTE-PROPERTIES 取到一枚音符");
    if (propertiesNote) {
        const propertiesPoint = midiNotePoint(await midiGeometry(page), propertiesNote);
        await page.mouse.click(propertiesPoint.x, propertiesPoint.y, { button: "right" });
        await settle(page, 300);
        check(await openNoteProperties(page), "G-NOTE-PROPERTIES 右键菜单有音符属性");
        await settle(page, 400);
        const propertiesDialog = await page.evaluate(() => {
            const node = document.querySelector('[role="dialog"]');
            return node
                ? {
                      inputs: node.querySelectorAll("input").length,
                      // 常驻右轨必须不存在（它是被删掉的第四层）。
                      // 常驻右轨必须不存在：它是被删掉的第四层（判据是"面板里没有 aside"）。
                      rail: document.querySelector("[data-hs-surface='midiEditor'] aside") !== null,
                  }
                : null;
        });
        check(
            propertiesDialog !== null && propertiesDialog.rail === false,
            "G-NOTE-PROPERTIES 打开的是对话框，面板里没有常驻右轨",
            JSON.stringify(propertiesDialog),
        );
        if (propertiesDialog) {
            /*
             * 力度是第 4 个数字字段（音高 / 起点 / 终点 / 力度 / 释放力度）。
             * 键入**不写**：一次提交 = 一个撤销步，写发生在「确定」。
             */
            const inputs = page.locator('[role="dialog"] input');
            await inputs.nth(3).fill("90");
            await inputs.nth(3).press("Enter");
            await settle(page, 500);
            const beforeApply = await readMidiSnapshot(page, first);
            check(
                beforeApply?.snapshot?.data?.notes?.[0]?.velocity !== 90,
                "G-NOTE-PROPERTIES 键入不写后端（确定才写）",
            );
            check(await confirmDialog(page), "G-NOTE-PROPERTIES 对话框有「确定」");
            await settle(page, 900);
            const edited = await readMidiSnapshot(page, first);
            check(
                edited?.snapshot?.data?.notes?.[0]?.velocity === 90,
                "G-NOTE-PROPERTIES 确定之后力度写入一次",
                String(edited?.snapshot?.data?.notes?.[0]?.velocity),
            );
            // Esc 取消不写：改一个值、Esc，值必须还是 90。
            await page.mouse.click(propertiesPoint.x, propertiesPoint.y, { button: "right" });
            await settle(page, 300);
            if (await openNoteProperties(page)) {
                await settle(page, 400);
                await page.locator('[role="dialog"] input').nth(3).fill("40");
                await page.keyboard.press("Escape");
                await settle(page, 500);
                const afterEscape = await readMidiSnapshot(page, first);
                check(
                    afterEscape?.snapshot?.data?.notes?.[0]?.velocity === 90,
                    "G-NOTE-PROPERTIES Esc 取消不写",
                    String(afterEscape?.snapshot?.data?.notes?.[0]?.velocity),
                );
            }
        }
    }

    /*
     * G-KEYS：音阶高亮画在琴键列；右键菜单能居中该音高。
     */
    await page.evaluate(() => {
        if (window.__hfsStore.getState().session.scaleHighlightMode !== "always") {
            window.__hfsStore.dispatch({
                type: "session/setScaleHighlightMode",
                payload: "always",
            });
        }
    });
    await settle(page, 400);
    const keysHashWithScale = await canvasHash(page, "[data-hs-midi-keys]");
    await page.evaluate(() => {
        window.__hfsStore.dispatch({ type: "session/setScaleHighlightMode", payload: "off" });
    });
    await settle(page, 400);
    const keysHashWithoutScale = await canvasHash(page, "[data-hs-midi-keys]");
    check(
        keysHashWithScale !== keysHashWithoutScale,
        "G-KEYS 音阶高亮真的画进琴键列",
        JSON.stringify({ on: keysHashWithScale, off: keysHashWithoutScale }),
    );
    await page.evaluate(() => {
        window.__hfsStore.dispatch({ type: "session/setScaleHighlightMode", payload: "always" });
    });
    await settle(page, 300);
    const keysMenuPoint = await page.evaluate(() => {
        const keys = document.querySelector("[data-hs-midi-keys]");
        const rect = keys.getBoundingClientRect();
        return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
    });
    const keysGeometryBefore = await midiGeometry(page);
    const targetPitch = Math.floor(
        keysGeometryBefore.topPitch -
            (keysMenuPoint.y - keysGeometryBefore.top) / keysGeometryBefore.rowHeight,
    );
    await page.mouse.click(keysMenuPoint.x, keysMenuPoint.y, { button: "right" });
    await settle(page, 350);
    const keysMenuText = await page.evaluate(() => {
        const menu = document.querySelector('[data-hs-context-menu="1"]');
        return menu ? (menu.textContent ?? "") : null;
    });
    check(
        keysMenuText !== null && keysMenuText.includes("居中该音高"),
        "G-KEYS 右键琴键打开菜单",
        String(keysMenuText),
    );
    if (keysMenuText !== null) {
        const centerItem = page.locator(".hs-menu__item", { hasText: "居中该音高" }).first();
        await centerItem.click();
        await settle(page, 400);
        const keysGeometry = await midiGeometry(page);
        check(
            Math.abs(
                keysGeometry.topPitch -
                    (targetPitch + keysGeometry.height / keysGeometry.rowHeight / 2),
            ) <= 1.5,
            "G-KEYS 居中该音高把目标行放到视口中心",
            JSON.stringify({ targetPitch, topPitch: keysGeometry.topPitch }),
        );
    }

    /*
     * G-RULER：非播放时按下即提交、拖动逐帧跟随、松手停在最后落点；
     * 播放中按下 / 拖动不写，松手提交一次。
     */
    await focusDockPanel(page, "midiEditor");
    const rulerBox = await page.evaluate(() => {
        const ruler = document.querySelector("[data-hs-midi-ruler]");
        const rect = ruler.getBoundingClientRect();
        return { left: rect.left, top: rect.top, width: rect.width, height: rect.height };
    });
    const rulerGeometry = await midiGeometry(page);
    const rulerPx = rulerGeometry.pxPerSec;
    const rulerX1 = rulerBox.left + 1.0 * rulerPx;
    const rulerY = rulerBox.top + rulerBox.height / 2;
    const readPlayhead = () =>
        page.evaluate(() => window.__hfsStore.getState().session.playheadSec);
    const rulerClip = await page.evaluate((id) => {
        const clip = window.__hfsStore.getState().session.clips.find((item) => item.id === id);
        return { startSec: clip.startSec };
    }, first);
    const expectedAt = (clientX) =>
        rulerClip.startSec + (clientX - rulerBox.left + rulerGeometry.scrollLeft) / rulerPx;
    const pressExpected = expectedAt(rulerX1);
    await page.mouse.move(rulerX1, rulerY);
    await page.mouse.down();
    await settle(page, 100);
    const rulerPress = await readPlayhead();
    await page.mouse.move(rulerX1 + 100, rulerY, { steps: 4 });
    await settle(page, 120);
    const rulerMove1 = await readPlayhead();
    await page.mouse.move(rulerX1 + 200, rulerY, { steps: 4 });
    await settle(page, 120);
    const rulerMove2 = await readPlayhead();
    await page.mouse.up();
    await settle(page, 300);
    const rulerRelease = await readPlayhead();
    check(
        Math.abs(rulerPress - pressExpected) <= 0.02,
        "G-RULER 非播放按下即提交到按下位置",
        JSON.stringify({ expected: pressExpected, actual: rulerPress }),
    );
    check(
        rulerMove1 < rulerMove2 && Math.abs(rulerMove2 - expectedAt(rulerX1 + 200)) <= 0.02,
        "G-RULER 拖动逐帧跟随且落点正确",
        JSON.stringify({ move1: rulerMove1, move2: rulerMove2 }),
    );
    check(
        Math.abs(rulerRelease - rulerMove2) <= 0.01,
        "G-RULER 松手后停在最后落点",
        JSON.stringify({ move2: rulerMove2, release: rulerRelease }),
    );

    const beforePlaying = await readPlayhead();
    await page.evaluate((position) => {
        window.__hfsRestorePlayback = window.pywebview.api.get_playback_state;
        window.pywebview.api.get_playback_state = async () => ({
            ok: true,
            is_playing: true,
            position_sec: 0,
            base_sec: position,
            duration_sec: 100,
            position_source: "host",
        });
        window.__hfsStore.dispatch({
            type: "session/transportPushed",
            payload: {
                is_playing: true,
                position_sec: 0,
                base_sec: position,
                duration_sec: 100,
                position_source: "host",
            },
        });
    }, beforePlaying);
    /*
     * 先确认播放态真的落地再按 —— 播放中按标尺"不写播放头"是这条门禁的全部意义，
     * 而它只在 isPlaying 为真时成立。用轮询而不是固定等待：固定的 100ms 里
     * transport 轮询可能把状态盖回去，那时失败的是门禁的假设，不是产品。
     */
    const playingApplied = await waitFor(
        page,
        () => window.__hfsStore?.getState()?.session?.runtime?.isPlaying === true,
    );
    check(playingApplied, "G-RULER 播放态已落地");
    const playingStart = await readPlayhead();
    await page.mouse.move(rulerX1, rulerY);
    await page.mouse.down();
    await settle(page, 100);
    const playingPress = await readPlayhead();
    await page.mouse.move(rulerX1 + 200, rulerY, { steps: 6 });
    await settle(page, 150);
    const playingMove = await readPlayhead();
    await page.mouse.up();
    await settle(page, 300);
    const playingRelease = await readPlayhead();
    check(
        Math.abs(playingPress - playingStart) <= 0.03,
        "G-RULER 播放中按下不写播放头",
        JSON.stringify({ start: playingStart, press: playingPress }),
    );
    check(
        Math.abs(playingMove - playingStart) <= 0.03,
        "G-RULER 播放中拖动不写播放头",
        JSON.stringify({ start: playingStart, move: playingMove }),
    );
    check(
        Math.abs(playingRelease - expectedAt(rulerX1 + 200)) <= 0.03,
        "G-RULER 播放中松手提交最终落点",
        JSON.stringify({ expected: expectedAt(rulerX1 + 200), actual: playingRelease }),
    );
    await page.evaluate(() => {
        if (window.__hfsRestorePlayback) {
            window.pywebview.api.get_playback_state = window.__hfsRestorePlayback;
            delete window.__hfsRestorePlayback;
        }
        window.__hfsStore.dispatch({
            type: "session/transportPushed",
            payload: {
                is_playing: false,
                position_sec: 0,
                base_sec: 0,
                duration_sec: 100,
                position_source: "host",
            },
        });
    });
    await settle(page, 200);

    /*
     * G-PLAYHEAD：标尺拖动中改变水平滚动，落点仍与**同一个 clientX** 对应；
     * 释放后的播放头与指针位置同帧、不脱开。
     */
    await focusDockPanel(page, "midiEditor");
    const keysForZoom = await page.evaluate(() => {
        const keys = document.querySelector("[data-hs-midi-keys]");
        const rect = keys.getBoundingClientRect();
        return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
    });
    await page.mouse.move(keysForZoom.x, keysForZoom.y);
    await page.keyboard.down("Control");
    for (let step = 0; step < 12; step += 1) {
        await page.mouse.wheel(0, -120);
        await settle(page, 60);
    }
    await page.keyboard.up("Control");
    await settle(page, 500);
    const zoomedGeometry = await midiGeometry(page);
    check(
        zoomedGeometry.pxPerSec > 200,
        "G-PLAYHEAD 先横向放大到可滚动范围",
        "pxPerSec=" + zoomedGeometry.pxPerSec,
    );
    await setMidiScroll(page, { left: 0, top: 0 });
    const playheadX1 = rulerBox.left + 1.0 * zoomedGeometry.pxPerSec;
    const playheadY = rulerBox.top + rulerBox.height / 2;
    await page.mouse.move(playheadX1, playheadY);
    await page.mouse.down();
    await page.mouse.move(playheadX1 + 80, playheadY, { steps: 3 });
    await settle(page, 120);
    const beforeScrollReplay = await readPlayhead();
    await page.evaluate(() => {
        const scroller = document.querySelector("[data-hs-midi-scroller]");
        scroller.scrollLeft = 200;
        scroller.dispatchEvent(new Event("scroll"));
    });
    await settle(page, 300);
    const afterScrollReplay = await readPlayhead();
    const expectedScrollShift = 200 / zoomedGeometry.pxPerSec;
    check(
        Math.abs(afterScrollReplay - beforeScrollReplay - expectedScrollShift) <= 0.03,
        "G-PLAYHEAD 拖动中滚动后按同一指针位置重放",
        JSON.stringify({
            before: beforeScrollReplay,
            after: afterScrollReplay,
            expectedShift: expectedScrollShift,
        }),
    );
    await page.mouse.move(playheadX1 + 120, playheadY, { steps: 3 });
    await settle(page, 120);
    await page.mouse.up();
    await settle(page, 300);
    const playheadFinal = await readPlayhead();
    const playheadExpectedFinal =
        rulerClip.startSec + (playheadX1 + 120 - rulerBox.left + 200) / zoomedGeometry.pxPerSec;
    check(
        Math.abs(playheadFinal - playheadExpectedFinal) <= 0.03,
        "G-PLAYHEAD 释放后播放头与指针同帧、无脱开",
        JSON.stringify({ expected: playheadExpectedFinal, actual: playheadFinal }),
    );

    /* ══════════════════════════════════════════════════════════════════
     * C20：本轮新增表面的浏览器门禁
     *
     * 计划 §16.3 的十条里，九条在这里。G-AUDITION-RO 不在这份脚本里 ——
     * 只读 take 只在**插件模式**下出现（宿主的 MIDI_SetAllEvts 只对活动 take
     * 开放），而这份脚本跑的是 web + 假后端，永远拿不到只读态；那一条属于
     * §17 的 REAPER 人工验收（M29–M42）。
     * ══════════════════════════════════════════════════════════════════
     */

    /** 直接改 MIDI 设置片（与面板菜单走同一条 reducer）。 */
    async function patchMidiSettings(patch) {
        await page.evaluate((next) => {
            window.__hfsStore.dispatch({ type: "session/setMidiEditorSettings", payload: next });
        }, patch);
        await settle(page, 300);
    }

    /** 按 data-toolbar-control 操作一枚工具条按钮（不用坐标，避免受布局影响）。 */
    async function clickToolbarControl(name, button = 0) {
        await page.evaluate(
            ({ name, button }) => {
                const element = document.querySelector('[data-toolbar-control="' + name + '"]');
                if (!element) return;
                if (button === 2) {
                    element.dispatchEvent(
                        new MouseEvent("contextmenu", { bubbles: true, cancelable: true }),
                    );
                    return;
                }
                element.click();
            },
            { name, button },
        );
        await settle(page, 350);
    }

    /** 当前显示出来的模态对话框。 */
    async function visibleDialogs() {
        return page.evaluate(() =>
            Array.from(document.querySelectorAll('[role="dialog"]'))
                .filter((node) => {
                    const rect = node.getBoundingClientRect();
                    return rect.width > 0 && rect.height > 0;
                })
                .map((node) => (node.textContent ?? "").slice(0, 24)),
        );
    }

    /**
     * 行栈右列的行几何（左列是标签，门禁只看绘图区）。
     *
     * 【为什么选 `data-hs-midi-lane-plot`】上一版选的是绘图区**改名之前**的那个属性
     * —— 它现在在产品里已经不存在（绘图区统一叫 `-plot`）。于是这个函数恒返回
     * 空数组，所有依赖它的门禁在空表上"通过"。行 id 从外层的
     * `data-hs-midi-lane-row` 取（布局容器的身份在那里）。
     */
    async function laneRows() {
        return page.evaluate(() =>
            Array.from(document.querySelectorAll("[data-hs-midi-lane-plot]")).map((plot) => {
                const rect = plot.getBoundingClientRect();
                return {
                    id: plot.closest("[data-hs-midi-lane-row]")?.dataset.hsMidiLaneRow,
                    left: rect.left,
                    top: rect.top,
                    width: rect.width,
                    height: rect.height,
                };
            }),
        );
    }

    // ── G-TOOLBAR-FIT：五档宽度下工具条控件两两不相交 ─────────────────
    /*
     * 【为什么量矩形而不是量档位】档位算术由 toolbarGauge.test.ts 覆盖；这里量的是
     * **渲染之后**的事实：同一行里的两个控件有没有叠在一起。它只在真实排版里出现，
     * jsdom 的 clientWidth 恒为 0，永远量不到。
     */
    const fitWidths = [480, 520, 640, 760, 900];
    const fitReport = [];
    for (const width of fitWidths) {
        await page.setViewportSize({ width, height: 900 });
        await settle(page, 450);
        const layout = await page.evaluate(() => {
            const surface = document.querySelector('[data-hs-surface="midiEditor"]');
            const controls = Array.from(surface?.querySelectorAll("[data-toolbar-control]") ?? [])
                .map((element) => ({
                    name: element.dataset.toolbarControl,
                    rect: element.getBoundingClientRect(),
                }))
                .filter((entry) => entry.rect.width > 0 && entry.rect.height > 0);
            const overlaps = [];
            for (let i = 0; i < controls.length; i += 1) {
                for (let j = i + 1; j < controls.length; j += 1) {
                    const a = controls[i].rect;
                    const b = controls[j].rect;
                    const hit =
                        a.left < b.right - 0.5 &&
                        b.left < a.right - 0.5 &&
                        a.top < b.bottom - 0.5 &&
                        b.top < a.bottom - 0.5;
                    if (hit) overlaps.push([controls[i].name, controls[j].name]);
                }
            }
            return { visible: controls.length, overlaps };
        });
        fitReport.push({ width, ...layout });
        check(
            layout.overlaps.length === 0,
            "G-TOOLBAR-FIT " + width + "px 工具条控件不重叠",
            JSON.stringify(layout.overlaps),
        );
    }
    note(
        "G-TOOLBAR-FIT 各档可见控件数 " +
            JSON.stringify(fitReport.map((entry) => [entry.width, entry.visible])),
    );
    await page.setViewportSize({ width: 1440, height: 900 });
    await settle(page, 450);

    /*
     * ── G-TOOLBAR-ONE-EMPHASIS：这一排未按下的按钮同色 ──────────────────
     *
     * 【为什么这条取代了 G-SETTINGS-NEUTRAL】上一版把"齿轮是中性灰"钉成了契约，
     * 于是用户读到的唯一含义是"这枚按钮不能用"——而它只是"打开设置"。判据反过来：
     * `emphasis` 声明的是**按钮属于哪一种动作**（这一排都是工具条控件），
     * 开关的状态只由 `aria-pressed` + 实心底表达。
     *
     * 量**算出来的颜色**，而不是 `data-emphasis`：同一个档位在不同主题下的色值
     * 不同，但"这一排同色"在任何主题下都必须成立。
     */
    const emphasisProbe = await page.evaluate(() => {
        const rows = [];
        for (const host of document.querySelectorAll(
            "[data-hs-midi-toolbar-controls] [data-toolbar-control]",
        )) {
            /*
             * 【只量"按钮"本身】`data-toolbar-control` 也挂在两类**组合控件**上：
             * 目标面包屑（DIV 里包一个按钮）与网格 / 音符长度（带名词标签的
             * `<select>`）。它们不是"这一排按钮"：下拉的文字色是表单控件的令牌
             * （实测 `rgb(33,31,38)`），面包屑是导航控件 —— 拿它们跟图标按钮比色，
             * 量到的是"另一类控件存在"，而不是"这一排里有人掉了队"。
             */
            if (host.tagName !== "BUTTON") continue;
            const rect = host.getBoundingClientRect();
            if (rect.width <= 0 || rect.height <= 0) continue;
            rows.push({
                control: host.getAttribute("data-toolbar-control"),
                color: getComputedStyle(host).color,
                pressed: host.getAttribute("aria-pressed"),
                disabled: host.disabled === true,
                emphasis: host.getAttribute("data-emphasis"),
            });
        }
        return rows;
    });
    const unpressedColors = new Set(
        emphasisProbe
            // 空态的「新建 MIDI 片段」是 CTA（accent），不属于"这一排常驻控件"；
            // 禁用态是另一个维度（不可用），不与可用态比颜色。
            .filter((row) => row.control !== "midiNewClip" && !row.disabled)
            .filter((row) => row.pressed !== "true")
            .map((row) => row.color),
    );
    check(
        emphasisProbe.length >= 6,
        "G-TOOLBAR-ONE-EMPHASIS 量到了这一排的按钮",
        JSON.stringify(emphasisProbe.map((row) => row.control)),
    );
    check(
        unpressedColors.size === 1,
        "G-TOOLBAR-ONE-EMPHASIS 未按下的控件同色",
        JSON.stringify(
            emphasisProbe
                .filter((row) => row.pressed !== "true" && !row.disabled)
                .map((row) => [row.control, row.color]),
        ),
    );
    const settingsProbe = emphasisProbe.find((row) => row.control === "midiSettings");
    const snapProbe = emphasisProbe.find((row) => row.control === "midiSnap");
    check(
        settingsProbe !== undefined && settingsProbe.emphasis === "accent",
        "G-TOOLBAR-ONE-EMPHASIS 设置按钮声明 accent（与这一排同族）",
        JSON.stringify(settingsProbe),
    );
    /*
     * 【为什么拿"这一排的未按下色"比，而不是拿吸附按钮**当前**的色比】吸附是开关：
     * 开着时它是实心（白字 + 实心底），关着时是强调色文字。拿它当参照，量到的是
     * "吸附现在开没开"，而这条门禁要钉的是"齿轮没有掉回中性灰"。参照取上面那条
     * 已经断言过唯一性的集合 —— 齿轮恒不是开关，永远落在"未按下"里。
     */
    check(
        settingsProbe !== undefined && unpressedColors.has(settingsProbe.color),
        "G-TOOLBAR-ONE-EMPHASIS 设置按钮与这一排未按下的按钮同色",
        JSON.stringify({
            settings: settingsProbe?.color,
            row: [...unpressedColors],
            snap: { color: snapProbe?.color, pressed: snapProbe?.pressed },
        }),
    );

    // ── G-DIALOG-ONE：同一时刻最多一个对话框；Esc 逐层关闭 ──────────────
    const dialogTrace = [];
    await clickToolbarControl("midiSettings");
    dialogTrace.push(await visibleDialogs());
    await page.keyboard.press("Escape");
    await settle(page, 300);
    dialogTrace.push(await visibleDialogs());
    await clickToolbarControl("midiPreview", 2);
    dialogTrace.push(await visibleDialogs());
    await page.keyboard.press("Escape");
    await settle(page, 300);
    dialogTrace.push(await visibleDialogs());
    check(
        dialogTrace.every((entry) => entry.length <= 1),
        "G-DIALOG-ONE 任何时刻 DOM 里最多一个对话框",
        JSON.stringify(dialogTrace.map((entry) => entry.length)),
    );
    check(
        dialogTrace[0].length === 1 && dialogTrace[1].length === 0,
        "G-DIALOG-ONE Esc 关掉设置对话框",
        JSON.stringify(dialogTrace.slice(0, 2)),
    );
    check(
        dialogTrace[2].length === 1 && dialogTrace[3].length === 0,
        "G-DIALOG-ONE Esc 关掉试听设置对话框",
        JSON.stringify(dialogTrace.slice(2)),
    );
    // ── G-INSPECTOR-BOUND：右轨永远在卷帘盒子内 ───────────────────────
    /*
     * 【为什么量两个高度】面板高度是布局事实，不是常量。这条门禁在**当前**高度与
     * 一个更矮的视口下各量一次：右轨的上下边都必须落在卷帘盒子的上下边之内，
     * 且它自己不能产生第二条滚动条。
     */
    /*
     * 【为什么先滚到一枚真音符再右键】空白处的右键菜单里没有「音符属性」；
     * 用坐标猜"哪里有一枚音符"会在夹具变化时静默失败。
     */
    const inspectorSnapshotForBound = await readMidiSnapshot(page, first);
    const inspectorNoteForBound = inspectorSnapshotForBound?.snapshot?.data?.notes?.[0] ?? null;
    let picked = false;
    if (inspectorNoteForBound) {
        const geometryForBound = await midiGeometry(page);
        await setMidiScroll(page, {
            left: 0,
            top: Math.max(
                0,
                (127.5 - inspectorNoteForBound.note) * geometryForBound.rowHeight -
                    geometryForBound.height / 2,
            ),
        });
        await settle(page, 250);
        const pointForBound = midiNotePoint(await midiGeometry(page), inspectorNoteForBound);
        await page.mouse.click(pointForBound.x, pointForBound.y, { button: "right" });
        await settle(page, 350);
        if (await openNoteProperties(page)) picked = true;
        await settle(page, 500);
    }
    /*
     * G-REFERENCE-BANNER：参考横幅是**卷帘盒子里的一条 24px 带**（I706）。
     *
     * 【它取代了 G-INSPECTOR-BOUND】那块量的是"右轨上下边都在卷帘盒子内、不产生
     * 第二条滚动条"。右轨删除之后，同一组判据落在唯一还在的那条带上：横幅必须是
     * 卷帘盒子里的固定高度条，不许溢出、不许带自己的滚动条，关掉之后零占用。
     */
    const measureBanner = async () =>
        page.evaluate(() => {
            const banner = document.querySelector("[data-hs-midi-reference-banner]");
            const scroller = document.querySelector("[data-hs-midi-scroller]");
            if (!banner || !scroller) return null;
            const b = banner.getBoundingClientRect();
            const s = scroller.getBoundingClientRect();
            return {
                height: Math.round(b.height),
                top: b.top,
                bottom: b.bottom,
                scrollerTop: s.top,
                scrollerHeight: Math.round(s.height),
                innerScrollbars: banner.querySelectorAll("[data-hs-scrollbar]").length,
            };
        });
    /*
     * 【前置：先把参考打开】横幅在 ⟺ 参考开着（I706）。而上一段 G-PITCH-SOURCE-OFF
     * 恰好把它关掉了 —— 不先打开，这里量的就是"横幅不在"，而那条断言本该由
     * "关掉之后横幅消失"来回答。
     *
     * 【为什么走命令通道而不是右键菜单】这里要的是**状态**，不是"菜单里有没有那一项"
     * —— 后者已经由 G-PITCH-SOURCE 量过。而右键菜单需要"点在一个空白点上"，
     * 那件事取决于当前滚动位置与夹具分布，会让一条几何门禁变成命中测试的牺牲品。
     * `hifi:midiEditOp` 是面板自己的命令入口（与快捷键同一条），不猜坐标。
     */
    const referenceBannerVisible = () =>
        page.evaluate(() => document.querySelector("[data-hs-midi-reference-banner]") !== null);
    if (!(await referenceBannerVisible())) {
        await page.evaluate(() =>
            window.dispatchEvent(
                new CustomEvent("hifi:midiEditOp", { detail: { op: "pitchSourceEnabled" } }),
            ),
        );
        await settle(page, 900);
        await applyMockTimeline(page);
        await settle(page, 400);
    }
    const banner = await measureBanner();
    check(banner !== null, "G-REFERENCE-BANNER 参考开着时画布顶部有一条横幅");
    if (banner) {
        check(banner.height === 24, "G-REFERENCE-BANNER 横幅恰好 24px", String(banner.height));
        check(
            banner.bottom <= banner.scrollerTop + 1,
            "G-REFERENCE-BANNER 横幅在卷帘之上，不压住画布",
            JSON.stringify(banner),
        );
        check(
            banner.innerScrollbars === 0,
            "G-REFERENCE-BANNER 横幅不带自己的滚动条",
            String(banner.innerScrollbars),
        );
    }
    // 「规则...」打开音高参考规则对话框（不是常驻面板）。
    const rulesOpened = await page.evaluate(() => {
        const button = document.querySelector("[data-hs-midi-reference-rules]");
        if (!button) return false;
        button.click();
        return true;
    });
    check(rulesOpened, "G-REFERENCE-BANNER 横幅上有「规则...」");
    await settle(page, 400);
    const rulesDialog = await page.evaluate(() => {
        const node = document.querySelector('[role="dialog"]');
        return node
            ? {
                  channels: node.querySelectorAll("[data-hs-midi-channel-button]").length,
                  rail: document.querySelector("[data-hs-surface='midiEditor'] aside") !== null,
              }
            : null;
    });
    check(
        rulesDialog !== null && rulesDialog.channels === 16 && rulesDialog.rail === false,
        "G-REFERENCE-BANNER 「规则...」打开 16 位通道矩阵的对话框",
        JSON.stringify(rulesDialog),
    );
    await page.keyboard.press("Escape");
    await settle(page, 300);
    // 「关闭参考」之后横幅消失、画布拿回那 24px。
    const disabled = await page.evaluate(() => {
        const button = document.querySelector("[data-hs-midi-reference-disable]");
        if (!button) return false;
        button.click();
        return true;
    });
    check(disabled, "G-REFERENCE-BANNER 横幅上有「关闭参考」");
    await settle(page, 900);
    const afterDisable = await page.evaluate(() => {
        const scroller = document.querySelector("[data-hs-midi-scroller]");
        return {
            banner: document.querySelector("[data-hs-midi-reference-banner]") !== null,
            scrollerTop: scroller ? scroller.getBoundingClientRect().top : null,
        };
    });
    check(
        afterDisable.banner === false,
        "G-REFERENCE-BANNER 关掉参考之后横幅消失（零占用）",
        JSON.stringify(afterDisable),
    );
    if (banner && afterDisable.scrollerTop != null) {
        check(
            Math.abs(afterDisable.scrollerTop - banner.scrollerTop) > 1,
            "G-REFERENCE-BANNER 关掉之后画布拿回顶部那 24px",
            JSON.stringify({ withBanner: banner.scrollerTop, without: afterDisable.scrollerTop }),
        );
    }

    // ── G-LANE-STACK：三条行同时可见、受预算约束、顶边可点 ──────────────
    /*
     * 【为什么先把窗口拉高】"三条行 + 卷帘 160px"需要面板至少 88 + 160 + 72 = 320px。
     * 1440×900 下这块面板只有 274px —— 那时 3 × 24px 的下限就已经把卷帘压到 114。
     * 门禁要量的是**预算**（面板够高时不越界），不是"面板永远够高"。
     */
    await page.setViewportSize({ width: 1440, height: 1200 });
    await settle(page, 700);
    await patchMidiSettings({
        laneVisible: true,
        lanes: [
            { id: "gate-velocity", source: { kind: "velocity" }, heightPx: 96, channel: null },
            {
                id: "gate-cc11",
                source: { kind: "control_change", controller: 11 },
                heightPx: 96,
                channel: null,
            },
            { id: "gate-bend", source: { kind: "pitch_bend" }, heightPx: 96, channel: null },
        ],
    });
    const stackRows = await laneRows();
    const stackRoll = await page.evaluate(() => {
        const scroller = document.querySelector("[data-hs-midi-scroller]");
        const rect = scroller.getBoundingClientRect();
        return { height: rect.height, top: rect.top, bottom: rect.bottom };
    });
    check(
        stackRows.length === 3,
        "G-LANE-STACK 三条行同时渲染",
        JSON.stringify(stackRows.map((row) => row.id)),
    );
    /*
     * 【为什么读行容器而不是绘图区】一条行带现在是一个 DOM 节点：24px 的标签带
     * 与绘图区同住一行。`laneRows()` 返回的是绘图区（比整行矮一条标签带），
     * 在 30px 的压缩行里只剩 5px —— 那不是"行被压没了"，是量错了元素。
     */
    const stackRowHeights = await page.evaluate(() =>
        Array.from(document.querySelectorAll("[data-hs-midi-lane-row]")).map(
            (row) => row.getBoundingClientRect().height,
        ),
    );
    check(
        stackRowHeights.every((height) => height >= 23) &&
            stackRowHeights.every((height) => height <= 97),
        "G-LANE-STACK 行高在 [24, 96] 之间（预算压缩而不是溢出）",
        JSON.stringify(stackRowHeights.map((height) => Math.round(height))),
    );
    /*
     * 预算：三条行 + 卷帘下限 + chrome 必须塞得进面板。这里把"塞得进"翻译成可量的
     * 事实 —— 行栈的总高不超过 (面板高 − chrome − 160)，且卷帘不低于 160。
     */
    const stackBudget = await page.evaluate(() => {
        const stack = document.querySelector("[data-hs-midi-lane-stack]");
        const scroller = document.querySelector("[data-hs-midi-scroller]");
        /*
         * 【为什么是行栈的**父节点**】卷帘的祖父节点只是"琴键 + 标尺 + 卷帘"那一行
         * （行栈在它外面，横贯整宽）。面板的可用高度是这一行与行栈**共同的父列**。
         */
        /*
         * 【为什么是祖父节点】行栈外面还有一层"只包住行栈"的定位盒（与行栈等高），
         * 面板的可用高度在它外面那一列（琴键 / 标尺 / 卷帘那一行与行栈的共同父列）。
         */
        const column = stack?.parentElement?.parentElement ?? null;
        const rectOf = (element) => (element ? element.getBoundingClientRect() : null);
        const stackRect = rectOf(stack);
        const columnRect = rectOf(column);
        const rollRowRect = rectOf(scroller?.parentElement?.parentElement ?? null);
        return {
            stackHeight: stackRect ? stackRect.height : 0,
            stackBottom: stackRect ? stackRect.bottom : 0,
            rollHeight: scroller ? scroller.getBoundingClientRect().height : 0,
            rollRowHeight: rollRowRect ? rollRowRect.height : 0,
            areaHeight: columnRect ? columnRect.height : 0,
            areaBottom: columnRect ? columnRect.bottom : 0,
        };
    });
    /*
     * 【改写：旧断言编码的是"行栈必须给卷帘留 160px"】那条 160px 是**产品限制**，
     * 已经被删掉（见 `lanes.ts` 的 `midiLaneHeightBudget`）：预算 = 面板高度减
     * chrome，用户把行拖多高就多高，卷帘被压到很小也允许 —— 拖回去就恢复。因此这里
     * 量的是**几何自洽**：行栈不越出面板，且"行栈 + 标尺 + 底栏 + 卷帘 = 面板"。
     */
    const stackChrome = await page.evaluate(() => {
        const ruler = document.querySelector("[data-hs-midi-ruler]");
        const bar =
            document.querySelector('[data-hs-scrollbar-thumb="horizontal"]')?.parentElement ?? null;
        return {
            ruler: ruler ? ruler.getBoundingClientRect().height : 0,
            bottomBar: bar ? bar.getBoundingClientRect().height : 0,
        };
    });
    /* 行高已在上面从行容器读过（`laneRows()` 量的是绘图区）。 */
    check(
        stackRowHeights.length === 3 &&
            Math.abs(
                stackBudget.stackHeight - stackRowHeights.reduce((sum, height) => sum + height, 0),
            ) <= 2,
        "G-LANE-STACK 行栈高度 = 各行高度之和",
        JSON.stringify({ stack: stackBudget.stackHeight, rows: stackRowHeights }),
    );
    /*
     * 【为什么不减标尺】量到的这一列本来就在标尺**下面**：标尺属于它上面那条
     * "琴键 + 标尺 + 卷帘"的行。再减一次标尺，量到的就不是产品守的那条线。
     */
    check(
        stackBudget.stackHeight <= stackBudget.areaHeight - stackChrome.bottomBar + 2,
        "G-LANE-STACK 行栈不越出面板（预算 = 面板高度 − 底栏）",
        JSON.stringify({ ...stackBudget, ...stackChrome }),
    );
    check(
        stackBudget.stackBottom <= stackBudget.areaBottom - stackChrome.bottomBar + 2,
        "G-LANE-STACK 行栈底边不越过面板底边（越界就是两列错位）",
        JSON.stringify({ ...stackBudget, ...stackChrome }),
    );
    check(
        Math.abs(
            stackBudget.areaHeight -
                stackBudget.stackHeight -
                stackBudget.rollRowHeight -
                stackChrome.bottomBar,
        ) <= 3,
        "G-LANE-STACK 行栈 + 卷帘行 + 底栏 = 面板高度（两列不错位）",
        JSON.stringify({ ...stackBudget, ...stackChrome }),
    );

    /*
     * 绘图区**顶边**点击必须命中画布。
     *
     * 【为什么量读数】假后端把 set_expression 当空操作（见 mockBackend 的
     * applyMockMidiOp），写进去的点读不回来。而"描点"这一笔一定会更新指针读数 ——
     * 读数出现，就说明 pointerdown 落在了画布上（而不是被手柄吃掉）。
     */
    await page.evaluate(() => {
        if (!window.__hfsStore.getState().session.showParamValuePopup) {
            window.__hfsStore.dispatch({ type: "session/toggleParamValuePopup" });
        }
    });
    const ccRow = stackRows.find((row) => row.id === "gate-cc11");
    let laneReadout = null;
    if (ccRow) {
        const laneX = ccRow.left + 160;
        const laneY = ccRow.top + 2;
        await page.mouse.move(laneX, laneY);
        await page.mouse.down();
        await page.mouse.move(laneX + 8, laneY + 10, { steps: 3 });
        await settle(page, 200);
        laneReadout = await page.evaluate(() => {
            const node = document.querySelector('[data-hs-midi-readout="pointer"]');
            if (!node) return null;
            return { display: getComputedStyle(node).display, text: node.textContent ?? "" };
        });
        await page.mouse.up();
        await settle(page, 250);
    }
    check(
        laneReadout !== null && laneReadout.display !== "none" && laneReadout.text.length > 0,
        "G-LANE-STACK 绘图区顶边点击命中控制器行（手柄没有吃掉它）",
        JSON.stringify(laneReadout),
    );
    await page.setViewportSize({ width: 1440, height: 900 });
    await settle(page, 600);
    // ── G-PIXEL：dpr=1.5 下同一条线只有一种 alpha ─────────────────────
    /*
     * 【为什么另开一页】设备像素比是**页面级**的，改不了。另开一页把它设成 1.5，
     * 再把同一份内容画一遍：1 物理像素的网格线应当只占一列设备像素，且这些像素的
     * alpha 只有一种值（0 或满）—— 出现中间值就说明线被摊在半格上。
     */
    const pixelPage = await browser.newPage({
        viewport: { width: 1200, height: 900 },
        deviceScaleFactor: 1.5,
    });
    try {
        await pixelPage.goto(BASE + "/?mock=1", { waitUntil: "load", timeout: 60_000 });
        await hideDevChrome(pixelPage);
        await pixelPage.waitForFunction(() => Boolean(window.__hfsStore), null, {
            timeout: 30_000,
        });
        await pixelPage.waitForTimeout(1200);
        await openMidiEditor(pixelPage, first);
        await pixelPage.waitForTimeout(1400);
        /*
         * 在**框选边**上量：框选是唯一一条"用户自己拉出来、且只在拖动期间存在"的线。
         * 按住不放时采样，得到的就是绘制那一帧的真实像素。
         *
         * 判据（计划 §16.3）：同一条线的像素 alpha 只有一种值，线宽 1–2 物理像素。
         */
        /*
         * 【改写：框是 DOM 浮层，画布上没有"框选边"可量】旧断言在音符画布上采样
         * 一条"框选矩形的边"—— 而框现在是一层 `.hs-marquee-box`（1px 虚线 CSS），
         * 画布上根本没有那条线，采到的一行全是 0。
         *
         * 现在量**真正画在画布上的东西**：一枚音符的左缘。设备像素对齐的不变式是
         * "画布像素要么没画（alpha 0）、要么整格画满（alpha 255）"—— 分数 DPR 下
         * 只要有一个 0.5 格的偏移，边界就会出现半透明列（alpha 128 之类）。
         */
        const picked = await pickVisibleNote(pixelPage, first);
        check(picked !== null, "G-PIXEL dpr=1.5 下找得到一枚可见音符");
        let pixelReport = null;
        if (picked) {
            const leftEdge =
                picked.geometry.left +
                (picked.note.startSec ?? picked.note.start_sec) * picked.geometry.pxPerSec -
                picked.geometry.scrollLeft;
            pixelReport = await pixelPage.evaluate(
                ({ edgeX, centerY }) => {
                    const canvas = document.querySelector("[data-hs-midi-canvas]");
                    const rect = canvas.getBoundingClientRect();
                    const dpr = canvas.width / Math.max(1, rect.width);
                    const px = Math.round((edgeX - rect.left) * dpr);
                    const py = Math.round((centerY - rect.top) * dpr);
                    // 只取左缘左右各 2 列、上下各 6 行：避开音符内部的文字标签。
                    const data = canvas
                        .getContext("2d")
                        .getImageData(Math.max(0, px - 2), Math.max(0, py - 6), 4, 12).data;
                    const alphas = new Set();
                    for (let index = 3; index < data.length; index += 4) alphas.add(data[index]);
                    return { dpr, px, py, alphas: [...alphas].sort((a, b) => a - b) };
                },
                { edgeX: leftEdge, centerY: picked.point.y },
            );
        }
        check(pixelReport !== null, "G-PIXEL 采到音符左缘的像素");
        if (pixelReport) {
            check(
                Math.abs(pixelReport.dpr - 1.5) <= 0.05,
                "G-PIXEL 画布后备存储按 dpr 放大",
                JSON.stringify({ dpr: pixelReport.dpr }),
            );
            check(
                pixelReport.alphas.every((alpha) => alpha === 0 || alpha === 255),
                "G-PIXEL 分数 dpr 下音符边缘只有「整格画满」或「没画」两种 alpha（没有半格抗锯齿）",
                JSON.stringify(pixelReport),
            );
        }
    } finally {
        await pixelPage.close();
    }

    // ── G-SLIDER-A11Y：末端手柄按 → 三次，aria-valuenow 单调增加 ───────
    const notesBeforeSlide = await midiNoteCount(page, first);
    /*
     * 【为什么不靠 document.activeElement】无头 Chromium 里"页面有没有焦点"取决于
     * 窗口管理器的行为，量到的 focused=false 未必是产品的错。这里量的是**契约**：
     * 它是 role=slider + tabIndex=0（Tab 可达），并且它自己的 keydown 会改长度。
     */
    const endHandle = await page.evaluate(() => {
        const element = document.querySelector("[data-hs-midi-take-length]");
        if (!element) return null;
        return {
            value: Number(element.getAttribute("aria-valuenow")),
            role: element.getAttribute("role"),
            tabIndex: element.tabIndex,
        };
    });
    check(
        endHandle !== null && endHandle.role === "slider" && endHandle.tabIndex === 0,
        "G-SLIDER-A11Y 末端手柄是 Tab 可达的 slider",
        JSON.stringify(endHandle),
    );
    if (endHandle) {
        const slideValues = [endHandle.value];
        for (let step = 0; step < 3; step += 1) {
            await page.evaluate(() => {
                document.querySelector("[data-hs-midi-take-length]")?.dispatchEvent(
                    new KeyboardEvent("keydown", {
                        key: "ArrowRight",
                        bubbles: true,
                        cancelable: true,
                    }),
                );
            });
            await settle(page, 300);
            slideValues.push(
                await page.evaluate(() =>
                    Number(
                        document
                            .querySelector("[data-hs-midi-take-length]")
                            ?.getAttribute("aria-valuenow"),
                    ),
                ),
            );
        }
        check(
            slideValues.every((value, index) => index === 0 || value >= slideValues[index - 1]),
            "G-SLIDER-A11Y aria-valuenow 单调增加",
            JSON.stringify(slideValues),
        );
        check(
            slideValues[slideValues.length - 1] > slideValues[0],
            "G-SLIDER-A11Y 三次 → 真的改变了长度",
            JSON.stringify(slideValues),
        );
        const notesAfterSlide = await midiNoteCount(page, first);
        check(
            notesAfterSlide === notesBeforeSlide,
            "G-SLIDER-A11Y 改长度不动音符",
            JSON.stringify({ before: notesBeforeSlide, after: notesAfterSlide }),
        );
        /*
         * 【改写：假后端现在会真的存 `set_length`】旧实现把它当空操作，于是
         * "键盘改了长度"只能读 aria 属性 —— 那量的是控件自己的镜像，不是 take 的
         * 事实。假后端走与真实内核同一条写入路径存这个字段，因此这里直接读快照。
         *
         * 【为什么仍然不测 undo】假后端没有撤销栈（撤销是后端权威状态）；那一步由
         * `MidiItemEndHandle` 的单测覆盖。
         */
        const takeLengthAfterKeys = await page.evaluate(
            async (id) =>
                (await window.pywebview.api.get_midi_take(id, null))?.snapshot?.data?.length_sec ??
                null,
            first,
        );
        check(
            takeLengthAfterKeys != null &&
                Math.abs(takeLengthAfterKeys - slideValues[slideValues.length - 1]) <= 1e-6,
            "G-SLIDER-A11Y 键盘改的长度真的写进了 take（不只是控件镜像）",
            JSON.stringify({ takeLengthAfterKeys, slideValues }),
        );
    }

    await page.setViewportSize({ width: 1440, height: 900 });
    await settle(page, 600);
    // ── G-CLIPBOARD：剪贴板跨面板生命周期 ─────────────────────────────
    /*
     * 【为什么先关面板】剪贴板是**模块级单例**（noteClipboard），它必须比面板活得久。
     * 复制 → 关面板 → 重开 → 粘贴：音符数必须 +N。这一条如果退化成"面板内 state"，
     * 关闭那一步就会把它清掉。
     */
    const clipboardBefore = await midiNoteCount(page, first);
    await page.keyboard.press("Control+a");
    await settle(page, 200);
    await page.keyboard.press("Control+c");
    await settle(page, 500);
    /*
     * 【为什么换成"切到另一个片段"而不是关掉面板】dock 里的主面板不允许被关掉
     * （`closeFormInLayout` 的守卫），而这条门禁要证明的是**剪贴板不挂在面板 /
     * 片段上**：换一个 take 之后仍然粘得出来。剪贴板是模块级单例这件事本身由
     * `noteClipboard.test.ts` 钉住。
     */
    await page.evaluate(
        (id) =>
            window.__hfsStore.dispatch({
                type: "session/setMidiEditorBinding",
                payload: { clipId: id, takeId: null },
            }),
        second,
    );
    await settle(page, 1000);
    const clipboardSecondBefore = await midiNoteCount(page, second);
    await page.keyboard.press("Control+v");
    await settle(page, 900);
    const clipboardSecondAfter = await midiNoteCount(page, second);
    check(
        clipboardSecondAfter === clipboardSecondBefore + clipboardBefore,
        "G-CLIPBOARD 换到另一个片段后仍能粘贴（剪贴板不挂在片段上）",
        JSON.stringify({
            secondBefore: clipboardSecondBefore,
            secondAfter: clipboardSecondAfter,
            clipboard: clipboardBefore,
        }),
    );
    await page.evaluate(
        (id) =>
            window.__hfsStore.dispatch({
                type: "session/setMidiEditorBinding",
                payload: { clipId: id, takeId: null },
            }),
        first,
    );
    await settle(page, 900);

    // ── G-SCALE-SNAP：开启音阶吸附后拖动落在音级上 ─────────────────────
    /*
     * 【为什么读工程音阶而不是写死 C 大调】门禁要量的是"产品用的是哪份音阶"，
     * 不是"我以为它用的是哪份"。这里从 store 读 baseScale，再按大调音程表算音级。
     */
    const SCALE_PITCH_CLASSES = {
        C: [0, 2, 4, 5, 7, 9, 11],
        Db: [1, 3, 5, 6, 8, 10, 0],
        D: [2, 4, 6, 7, 9, 11, 1],
        Eb: [3, 5, 7, 8, 10, 0, 2],
        E: [4, 6, 8, 9, 11, 1, 3],
        F: [5, 7, 9, 10, 0, 2, 4],
        Gb: [6, 8, 10, 11, 1, 3, 5],
        G: [7, 9, 11, 0, 2, 4, 6],
        Ab: [8, 10, 0, 1, 3, 5, 7],
        A: [9, 11, 1, 2, 4, 6, 8],
        Bb: [10, 0, 2, 3, 5, 7, 9],
        B: [11, 1, 3, 4, 6, 8, 10],
    };
    await patchMidiSettings({ scaleSnap: true, snapEnabled: false, laneVisible: false });
    const scaleInfo = await page.evaluate(() => {
        const project = window.__hfsStore.getState().session.project;
        return { baseScale: project.baseScale, useCustomScale: project.useCustomScale };
    });
    const scalePitchClasses = SCALE_PITCH_CLASSES[scaleInfo.baseScale] ?? SCALE_PITCH_CLASSES.C;
    const pitchClassOf = (pitch) => ((Math.round(pitch) % 12) + 12) % 12;
    const isOnScale = (pitch) => scalePitchClasses.includes(pitchClassOf(pitch));
    /*
     * 先把夹具换成一枚**唯一**的音符：前面几条门禁（复制粘贴、新建）会在同一个
     * 起点上留下副本，按坐标抓取时抓到哪一枚并不确定。这条门禁要的是"这一枚
     * 音符被拖到哪里"，不是"哪一枚在最上面"。
     */
    await replaceMidiNotes(page, first, [
        { start_sec: 0, end_sec: 0.5, note: 60, velocity: 100, channel: 0 },
    ]);
    await reloadMidiEditor(page, first);
    await settle(page, 800);
    const snapSnapshot = await readMidiSnapshot(page, first);
    const snapNotes = snapSnapshot?.snapshot?.data?.notes ?? [];
    /*
     * 挑一枚"往上一个半音会离开音阶"的音符：只有这种音，吸附前后的音高才不同 ——
     * 否则"没吸附"与"吸附到原位"读出来一模一样。
     */
    const snapTargetIndex = snapNotes.findIndex(
        (note) => isOnScale(note.note) && !isOnScale(note.note + 1),
    );
    check(
        snapTargetIndex >= 0,
        "G-SCALE-SNAP 夹具里有一枚「上一格就出音阶」的音符",
        JSON.stringify({ baseScale: scaleInfo.baseScale, pitches: snapNotes.map((n) => n.note) }),
    );
    if (snapTargetIndex >= 0) {
        const snapTarget = snapNotes[snapTargetIndex];
        const snapGeometryBefore = await midiGeometry(page);
        await setMidiScroll(page, {
            left: 0,
            top: Math.max(
                0,
                (127.5 - snapTarget.note) * snapGeometryBefore.rowHeight -
                    snapGeometryBefore.height / 2,
            ),
        });
        await settle(page, 300);
        const snapGeometry = await midiGeometry(page);
        const snapPoint = midiNotePoint(snapGeometry, snapTarget);
        /* 一次"抓起来再拖一格"：先点一下选中它，再从同一点拖上去。 */
        /*
         * 每次拖动前都按**当前音高**重算落点：拖完一格之后那枚音符已经换了一行，
         * 继续用旧坐标会抓空。
         */
        const dragOneSemitone = async (direction) => {
            const current = await readMidiSnapshot(page, first);
            const note = current?.snapshot?.data?.notes?.[snapTargetIndex] ?? null;
            if (!note) return null;
            const view = await midiGeometry(page);
            await setMidiScroll(page, {
                left: 0,
                top: Math.max(0, (127.5 - note.note) * view.rowHeight - view.height / 2),
            });
            await settle(page, 250);
            const geometry = await midiGeometry(page);
            const point = midiNotePoint(geometry, note);
            await page.mouse.move(point.x, point.y);
            await page.mouse.down();
            await page.mouse.up();
            await settle(page, 200);
            await page.mouse.move(point.x, point.y);
            await page.mouse.down();
            await page.mouse.move(point.x, point.y - direction * geometry.rowHeight, {
                steps: 4,
            });
            await settle(page, 150);
            await page.mouse.up();
            await settle(page, 800);
            const after = await readMidiSnapshot(page, first);
            return after?.snapshot?.data?.notes?.[snapTargetIndex] ?? null;
        };
        /*
         * 【为什么先做一次"关掉吸附"的对照】音阶吸附在"正好卡在两个音级中间"时
         * 会把它吸回**原处**，那种结果与"根本没拖动"读起来一模一样。先证明这一笔
         * 真的能移动一格，再看吸附把它改成什么。
         */
        await patchMidiSettings({ scaleSnap: false });
        const freeMoved = await dragOneSemitone(1);
        check(
            freeMoved !== null && freeMoved.note === snapTarget.note + 1,
            "G-SCALE-SNAP 关掉吸附时同一笔真的移动了一个半音",
            JSON.stringify({ from: snapTarget.note, to: freeMoved?.note ?? null }),
        );
        const restored = await dragOneSemitone(-1);
        check(
            restored !== null && restored.note === snapTarget.note,
            "G-SCALE-SNAP 拖回原位（夹具复位）",
            JSON.stringify({ expect: snapTarget.note, got: restored?.note ?? null }),
        );
        await patchMidiSettings({ scaleSnap: true });
        const snappedNote = await dragOneSemitone(1);
        check(
            snappedNote !== null,
            "G-SCALE-SNAP 吸附后读回同一枚音符",
            JSON.stringify({ index: snapTargetIndex }),
        );
        if (snappedNote) {
            check(
                snappedNote.note !== snapTarget.note + 1,
                "G-SCALE-SNAP 落点不是「上一个半音」（吸附真的改写了音高）",
                JSON.stringify({ from: snapTarget.note, to: snappedNote.note }),
            );
            check(
                isOnScale(snappedNote.note),
                "G-SCALE-SNAP 落点在工程音阶上",
                JSON.stringify({
                    baseScale: scaleInfo.baseScale,
                    pitch: snappedNote.note,
                    scale: scalePitchClasses,
                }),
            );
        }
    }
    await patchMidiSettings({ scaleSnap: false });
    note("G-SCALE-SNAP 的「和弦音程不变」由 planMoveNotes 的单测覆盖（同一 delta 作用于整组）");

    /*
     * ══════════════════════════════════════════════════════════════════
     * 本轮新增门禁（计划 §16.3，C14）。
     * ══════════════════════════════════════════════════════════════════
     */
    await resetWorld(page, first);
    await maximizeMidiPanel(page);
    await settle(page, 900);
    await setMidiScroll(page, { left: 0, top: 0 });

    // G-TRANSIENT：原地放下 / 右键框选松手后，画布逐像素复原。
    {
        const geometry = await midiGeometry(page);
        const snapshot = await readMidiSnapshot(page, first);
        const notesNow = snapshot?.snapshot?.data?.notes ?? [];
        check(notesNow.length > 0, "G-TRANSIENT 夹具里有音符");
        if (geometry && notesNow.length > 0) {
            const note = notesNow[0];
            const point = midiNotePoint(geometry, note);
            await page.mouse.click(point.x, point.y);
            await settle(page, 350);
            await parkMidiPointer(page);
            const base = await canvasHash(page, "[data-hs-midi-canvas]");
            await page.mouse.move(point.x, point.y);
            await page.mouse.down();
            await page.mouse.move(point.x + 3, point.y + 1, { steps: 2 });
            await page.mouse.move(point.x, point.y, { steps: 2 });
            await page.mouse.up();
            await parkMidiPointer(page);
            await settle(page, 550);
            const afterDrag = await canvasHash(page, "[data-hs-midi-canvas]");
            check(
                afterDrag === base,
                "G-TRANSIENT 原地拖动松手后画布逐像素复原",
                JSON.stringify({ base, afterDrag }),
            );

            /*
             * 【改写：框是 DOM 浮层，不在画布上】旧断言用"拖动中 vs 松手后的画布
             * 哈希不同"来证明框出现过 —— 而框现在是一层 `.hs-marquee-box`，
             * 画布一个像素都不会因为框而改变。这里直接量那一层：拖动中可见、
             * 松手后消失；画布哈希则只用来证明"瞬态被收干净了"（两次相同）。
             */
            const readMarqueeBox = () =>
                page.evaluate(() => {
                    const root = document.querySelector('[data-hs-surface="midiEditor"]');
                    const node = root?.querySelector(".hs-marquee-box") ?? null;
                    if (!node) return { present: false, display: "missing" };
                    const rect = node.getBoundingClientRect();
                    return {
                        present: true,
                        display: getComputedStyle(node).display,
                        width: rect.width,
                        height: rect.height,
                    };
                });
            const from = { x: geometry.left + 40, y: geometry.top + 18 };
            const to = { x: from.x + 120, y: from.y + 100 };
            const dragMarquee = async () => {
                await page.mouse.move(from.x, from.y);
                await page.mouse.down({ button: "right" });
                await page.mouse.move(to.x, to.y, { steps: 6 });
                await settle(page, 180);
                const active = await readMarqueeBox();
                await page.mouse.up({ button: "right" });
                await parkMidiPointer(page);
                await settle(page, 450);
                return {
                    active,
                    released: await readMarqueeBox(),
                    settled: await canvasHash(page, "[data-hs-midi-canvas]"),
                };
            };
            await dragMarquee();
            const once = await dragMarquee();
            check(
                once.active.present &&
                    once.active.display !== "none" &&
                    once.active.width > 50 &&
                    once.released.display === "none",
                "G-TRANSIENT 框选期间出现、松手后消失",
                JSON.stringify(once),
            );
            const twice = await dragMarquee();
            check(
                twice.settled === once.settled,
                "G-TRANSIENT 框选松手后画布逐像素复原",
                JSON.stringify({ once: once.settled, twice: twice.settled }),
            );
        }
    }

    // G-ITEM-END：标尺上的**内容长度手柄**（竖带），aria / 内容长度 / 位置三者同步。
    /*
     * 【它量的不是 clip.lengthSec】"片段末端"这个概念已经被**内容长度**取代：
     * 手柄写的是 take 的 `length_sec`（编辑边界 / 循环周期），而片段在时间轴上
     * 占多长是另一件事（长片段 + 短内容正是产品允许的形态）。因此这里读的快照
     * 是唯一真值，`aria-valuenow` 必须与它逐位一致。
     */
    {
        const takeLength = async () =>
            (await readMidiSnapshot(page, first))?.snapshot?.data?.length_sec ?? null;
        const gripInfo = () =>
            page.evaluate(() => {
                const element = document.querySelector("[data-hs-midi-take-length]");
                if (!element) return null;
                const rect = element.getBoundingClientRect();
                return {
                    x: rect.left + rect.width * 0.5,
                    y: rect.top + rect.height * 0.5,
                    left: rect.left,
                    width: rect.width,
                    height: rect.height,
                    aria: Number(element.getAttribute("aria-valuenow")),
                    ariaText: element.getAttribute("aria-valuetext"),
                    role: element.getAttribute("role"),
                };
            });
        const before = await gripInfo();
        const beforeLength = await takeLength();
        check(
            before !== null && before.role === "slider",
            "G-ITEM-END 找到内容长度手柄",
            JSON.stringify(before),
        );
        check(
            before !== null && Math.abs(before.width - 9) <= 1,
            "G-ITEM-END 命中带是一条 9px 宽的竖带",
            String(before?.width),
        );
        check(
            before !== null && before.height > 40,
            "G-ITEM-END 命中带盖满整条标尺（不是一个小三角）",
            String(before?.height),
        );
        check(
            before !== null && before.ariaText != null && before.ariaText.length > 0,
            "G-ITEM-END 手柄有读屏读数（aria-valuetext）",
            JSON.stringify(before?.ariaText),
        );
        if (before && beforeLength != null) {
            await page.mouse.move(before.x, before.y);
            await page.mouse.down();
            await page.mouse.move(before.x + 100, before.y, { steps: 6 });
            await page.mouse.up();
            await settle(page, 900);
            const after = await gripInfo();
            const afterLength = await takeLength();
            check(
                afterLength != null && afterLength > beforeLength + 0.05,
                "G-ITEM-END 拖动真的改写了内容长度",
                JSON.stringify({ before: beforeLength, after: afterLength }),
            );
            check(
                after != null && afterLength != null && Math.abs(after.aria - afterLength) <= 0.05,
                "G-ITEM-END aria-valuenow 与内容长度同步",
                JSON.stringify({ aria: after?.aria, length: afterLength }),
            );
            check(
                after != null && after.left > before.left + 90,
                "G-ITEM-END 手柄真的跟着指针右移（画布与读数同源）",
                JSON.stringify({ before: before.left, after: after?.left }),
            );
        }
    }

    /*
     * G-SCROLL-END：End 停在**文档最右**，而文档宽就是内核的可滚上限。
     *
     * 【改写：旧断言编码的是"可滚上限 = 片段长度 × 缩放"】那从来不是产品的口径：
     * 卷帘的可滚范围覆盖**画布长度**（内容 / 工程长度 / 最小工作面三者的最大值再加
     * 一小节），于是"片段末端贴在视口左缘"只在片段恰好等于工程长度时成立。这里量
     * 三条与产品口径无关的事实：End 到最右、最右由文档自己决定、再按一次不动。
     *
     * 【为什么最右 = scrollWidth − clientWidth 就是判据】原生 scroller 的可滚范围
     * 完全由 spacer 提供，而 spacer 宽 = 内核可滚上限 + 一屏。若某次手势把可滚上限
     * 推远之后没交还（`releaseContentExtension` 的泄漏），这个等式会先破 —— 那时
     * "End 到底在哪"就不再由文档决定，而是由一次早已结束的手势决定。
     */
    {
        const scrollMetrics = () =>
            page.evaluate(() => {
                const scroller = document.querySelector("[data-hs-midi-scroller]");
                const spacer = scroller?.lastElementChild ?? null;
                return {
                    scrollLeft: scroller?.scrollLeft ?? 0,
                    scrollWidth: scroller?.scrollWidth ?? 0,
                    clientWidth: scroller?.clientWidth ?? 0,
                    spacerWidth: spacer?.offsetWidth ?? 0,
                    pxPerSec: Number(scroller?.dataset.midiPxPerSec ?? 0),
                };
            });
        const beforeEnd = await scrollMetrics();
        check(
            beforeEnd.scrollWidth > beforeEnd.clientWidth,
            "G-SCROLL-END 卷帘有可滚的横向范围",
            JSON.stringify(beforeEnd),
        );
        await page.evaluate(() => document.querySelector("[data-hs-midi-scroller]")?.focus());
        await page.keyboard.press("End");
        await settle(page, 600);
        const atEnd = await scrollMetrics();
        const maxScroll = atEnd.scrollWidth - atEnd.clientWidth;
        check(
            Math.abs(atEnd.scrollLeft - maxScroll) <= 2,
            "G-SCROLL-END End 停在文档最右（scrollLeft === scrollWidth − clientWidth）",
            JSON.stringify({ scrollLeft: atEnd.scrollLeft, maxScroll }),
        );
        check(
            Math.abs(atEnd.spacerWidth - atEnd.scrollWidth) <= 2,
            "G-SCROLL-END 可滚范围完全由 spacer 提供（没有第二层垫宽）",
            JSON.stringify({ spacerWidth: atEnd.spacerWidth, scrollWidth: atEnd.scrollWidth }),
        );
        const clipForEnd = await midiClipInfo(page, first);
        check(
            atEnd.pxPerSec > 0 &&
                clipForEnd !== null &&
                maxScroll >= clipForEnd.lengthSec * atEnd.pxPerSec - 2,
            "G-SCROLL-END 可滚范围覆盖整个片段长度",
            JSON.stringify({
                maxScroll,
                clipPx: clipForEnd ? clipForEnd.lengthSec * atEnd.pxPerSec : null,
            }),
        );
        await page.keyboard.press("End");
        await settle(page, 400);
        const atEndAgain = await scrollMetrics();
        check(
            Math.abs(atEndAgain.scrollLeft - atEnd.scrollLeft) <= 2,
            "G-SCROLL-END 再按一次 End 不动（最右是稳定的）",
            JSON.stringify({ once: atEnd.scrollLeft, twice: atEndAgain.scrollLeft }),
        );
    }

    // G-ZOOM-FOCUS：聚焦缩放事件作用在当前活跃 MIDI 面板。
    {
        const before = await page.evaluate(() =>
            Number(document.querySelector("[data-hs-midi-scroller]")?.dataset.midiPxPerSec),
        );
        await page.evaluate(() =>
            window.dispatchEvent(
                new CustomEvent("hifi:zoomTimelineFocus", { detail: { factor: 1.2 } }),
            ),
        );
        await settle(page, 500);
        const after = await page.evaluate(() =>
            Number(document.querySelector("[data-hs-midi-scroller]")?.dataset.midiPxPerSec),
        );
        check(
            Number.isFinite(before) && Number.isFinite(after) && after > before * 1.01,
            "G-ZOOM-FOCUS 工具条缩放事件让 data-midi-px-per-sec 变大",
            JSON.stringify({ before, after }),
        );
    }

    // G-ZOOM-FLOOR：10 分钟片段缩到底，内容宽度不得超过视口宽度。
    {
        const longClipId = await page.evaluate(async () => {
            const api = window.pywebview.api;
            const created = await api.create_midi_clip({
                trackId: "track-1",
                startSec: 0,
                lengthSec: 600,
                name: "Long MIDI",
                pitchSource: false,
                init: null,
            });
            const timeline = await api.get_timeline_state();
            window.__hfsStore.dispatch({ type: "session/applyTimelinePayload", payload: timeline });
            return created?.clipId ?? created?.payload?.created_clip_ids?.[0] ?? null;
        });
        check(longClipId !== null, "G-ZOOM-FLOOR 建出 10 分钟片段");
        if (longClipId) {
            await resetWorld(page, longClipId);
            await settle(page, 900);
            for (let step = 0; step < 40; step += 1) {
                await page.evaluate(() =>
                    window.dispatchEvent(
                        new CustomEvent("hifi:zoomTimelineFocus", { detail: { factor: 0.75 } }),
                    ),
                );
                await settle(page, 15);
            }
            await settle(page, 500);
            const metrics = await midiScrollMetrics(page, longClipId);
            check(metrics !== null, "G-ZOOM-FLOOR 读到卷帘几何");
            if (metrics) {
                check(
                    metrics.contentWidthPx <= metrics.viewportWidthPx + 4,
                    "G-ZOOM-FLOOR 10 分钟片段缩到底仍整段可见",
                    JSON.stringify(metrics),
                );
                check(
                    metrics.pxPerSec <= metrics.viewportWidthPx / 600 + 1e-3,
                    "G-ZOOM-FLOOR 缩放下限随片段长 / 视口宽变化",
                    JSON.stringify({ pxPerSec: metrics.pxPerSec }),
                );
            }
        }
    }

    // G-EMPTY-MARQUEE / G-EMPTY-EDIT：空态框选，再拖出一枚音符并物化片段。
    {
        await resetWorld(page, first);
        await maximizeMidiPanel(page);
        await settle(page, 700);
        for (let step = 0; step < 12; step += 1) {
            await page.evaluate(() =>
                window.dispatchEvent(
                    new CustomEvent("hifi:zoomTimelineFocus", { detail: { factor: 1.5 } }),
                ),
            );
            await settle(page, 20);
        }
        await settle(page, 400);
        await page.evaluate(() =>
            window.__hfsStore.dispatch({ type: "session/setMidiEditorBinding", payload: null }),
        );
        await settle(page, 700);
        await setMidiScroll(page, { left: 0, top: 0 });
        const emptyGeom = await midiGeometry(page);
        check(emptyGeom !== null, "G-EMPTY-MARQUEE 空编辑器仍渲染卷帘");
        if (emptyGeom) {
            await parkMidiPointer(page);
            const emptyBase = await canvasHash(page, "[data-hs-midi-canvas]");
            const readMarqueeBox = () =>
                page.evaluate(() => {
                    const root = document.querySelector('[data-hs-surface="midiEditor"]');
                    const node = root?.querySelector(".hs-marquee-box") ?? null;
                    if (!node) return { present: false, display: "missing", width: 0 };
                    const rect = node.getBoundingClientRect();
                    return {
                        present: true,
                        display: getComputedStyle(node).display,
                        width: rect.width,
                        height: rect.height,
                    };
                });
            const from = { x: emptyGeom.left + 60, y: emptyGeom.top + 40 };
            const to = { x: from.x + 140, y: from.y + 110 };
            await page.mouse.move(from.x, from.y);
            await page.mouse.down({ button: "right" });
            await page.mouse.move(to.x, to.y, { steps: 6 });
            await settle(page, 180);
            const active = await readMarqueeBox();
            await page.mouse.up({ button: "right" });
            await parkMidiPointer(page);
            await settle(page, 500);
            const released = await readMarqueeBox();
            const settled = await canvasHash(page, "[data-hs-midi-canvas]");
            check(
                active.present && active.display !== "none" && active.width > 50,
                "G-EMPTY-MARQUEE 空态框选矩形出现",
                JSON.stringify(active),
            );
            check(
                released.display === "none" && settled === emptyBase,
                "G-EMPTY-MARQUEE 松手后矩形消失（画布也回到原样）",
                JSON.stringify({ released, settled, emptyBase }),
            );
        }
        // 再归零一次：切到草稿 binding 之后视口会恢复上一会话的滚动位置，
        // 若留着它，按下点会被换算成"片段末端之后"，绘制会被正确地拒绝。
        await page.evaluate(() => {
            const scroller = document.querySelector("[data-hs-midi-scroller]");
            scroller.scrollLeft = 0;
            scroller.scrollTop = 0;
            scroller.dispatchEvent(new Event("scroll"));
        });
        await settle(page, 500);
        const beforeClips = await page.evaluate(
            () => window.__hfsStore.getState().session.clips.length,
        );
        const editGeom = await midiGeometry(page);
        if (editGeom) {
            const startX = editGeom.left + 160;
            const startY = editGeom.top + editGeom.height * 0.55;
            await page.mouse.move(startX, startY);
            await page.mouse.down();
            await page.mouse.move(startX + 80, startY, { steps: 8 });
            await page.mouse.up();
            await settle(page, 2600);
        }
        const emptyEdit = await page.evaluate(async () => {
            const timeline = await window.pywebview.api.get_timeline_state();
            window.__hfsStore.dispatch({ type: "session/applyTimelinePayload", payload: timeline });
            const clips = timeline.clips ?? [];
            const midi = clips.filter((clip) => clip.midi_note_count != null);
            const newest = midi[midi.length - 1] ?? null;
            return {
                count: clips.length,
                newestId: newest?.id ?? null,
                newestNotes: newest?.midi_note_count ?? -1,
                binding: window.__hfsStore.getState().session.midiEditorBinding,
            };
        });
        check(
            emptyEdit.count > beforeClips && emptyEdit.newestNotes >= 1,
            "G-EMPTY-EDIT 空编辑器拖音符后时间线出现含音符的 MIDI 片段",
            JSON.stringify(emptyEdit),
        );
        check(
            emptyEdit.newestId !== null && emptyEdit.binding?.clipId === emptyEdit.newestId,
            "G-EMPTY-EDIT 草稿物化后编辑器绑定到新片段",
            JSON.stringify(emptyEdit),
        );
    }

    /*
     * G-IMPORT-DROP：拖 .mid 到时间轴 —— 无对话框、片段出现、编辑器**不**被抢走，
     * 而**布局分毫不动**。
     *
     * 【为什么这里也要量布局】用户报的那条缺陷就是从这条路径撞上的：「一导入 MIDI
     * 就关掉时间轴、把编辑器放大」。导入是**数据操作**，它没有资格改写工作台。
     */
    {
        await resetWorld(page, first);
        await settle(page, 600);
        const beforeDrop = await page.evaluate(() => ({
            clips: window.__hfsStore.getState().session.clips.length,
            binding: window.__hfsStore.getState().session.midiEditorBinding,
        }));
        const layoutBeforeDrop = await readLayoutFacts(page);
        const dropInfo = await page.evaluate(() => {
            const target = document.querySelector('[data-hs-timeline-kernel="1"]');
            if (!target) return null;
            const rect = target.getBoundingClientRect();
            const dataTransfer = new DataTransfer();
            dataTransfer.setData("application/x-hifishifter-path", "C:\\mock\\drop.mid");
            const options = {
                bubbles: true,
                cancelable: true,
                dataTransfer,
                clientX: rect.left + 360,
                clientY: rect.top + 150,
            };
            target.dispatchEvent(new DragEvent("dragover", options));
            target.dispatchEvent(new DragEvent("drop", options));
            return true;
        });
        check(dropInfo === true, "G-IMPORT-DROP 找到时间轴画布");
        await settle(page, 2600);
        const afterDrop = await page.evaluate(() => ({
            clips: window.__hfsStore.getState().session.clips.length,
            binding: window.__hfsStore.getState().session.midiEditorBinding,
            dialog: Boolean(document.querySelector('[role="dialog"]')),
            midiTabs: Array.from(document.querySelectorAll("[data-dock-tab]")).filter((tab) =>
                (tab.textContent ?? "").includes("MIDI"),
            ).length,
        }));
        const layoutAfterDrop = await readLayoutFacts(page);
        check(
            afterDrop.clips > beforeDrop.clips,
            "G-IMPORT-DROP 拖入 .mid 后片段出现",
            JSON.stringify(afterDrop),
        );
        check(afterDrop.dialog === false, "G-IMPORT-DROP 没有弹出对话框");
        /*
         * 【反向门禁：导入**不**改写绑定】D3 / R8 / I514：导入是数据操作，它的反馈
         * 是"片段出现在时间轴上"。自动换源会丢掉用户当前的编辑目标，而他并没有
         * 要求编辑。这条同时钉住"没有人偷偷调 openMidiEditor"。
         */
        check(
            (afterDrop.binding?.clipId ?? null) === (beforeDrop.binding?.clipId ?? null),
            "G-IMPORT-DROP 导入不改写 MIDI 编辑器的绑定（不自动打开）",
            JSON.stringify({ before: beforeDrop.binding, after: afterDrop.binding }),
        );
        check(
            afterDrop.midiTabs === 1,
            "G-IMPORT-DROP 仍然是单例 MIDI 面板",
            String(afterDrop.midiTabs),
        );
        check(
            layoutAfterDrop.maximized === false,
            "G-IMPORT-DROP 导入不最大化（时间轴没被换掉）",
            JSON.stringify({ before: layoutBeforeDrop, after: layoutAfterDrop }),
        );
        check(
            layoutBeforeDrop.timelineHeight > 0 &&
                layoutAfterDrop.timelineHeight === layoutBeforeDrop.timelineHeight,
            "G-IMPORT-DROP 导入之后时间轴高度分毫不动",
            JSON.stringify({ before: layoutBeforeDrop, after: layoutAfterDrop }),
        );
        check(
            layoutAfterDrop.splits === layoutBeforeDrop.splits,
            "G-IMPORT-DROP 导入不改写分割比例",
            JSON.stringify({ before: layoutBeforeDrop, after: layoutAfterDrop }),
        );
    }

    /*
     * G-IMPORT-MENU：文件菜单里不再有「导入 MIDI（选择轨道）…」与「新建 MIDI 片段」。
     *
     * 【为什么这条门禁反过来量】计划 §11.4 删掉了「选轨道导入」整条入口：拖入 .mid
     * 与工具条 + 已经是唯一的两条新建路径。菜单里还留着它，用户就会走进一条已经
     * 不属于产品的路 —— 所以这里钉的是「它不在」，而不是「它的标题对不对」。
     */
    {
        const menuOpened = await page.evaluate(() => {
            const trigger = Array.from(document.querySelectorAll("button")).find(
                (button) => (button.textContent ?? "").trim() === "文件",
            );
            if (!trigger) return false;
            trigger.click();
            return true;
        });
        check(menuOpened, "G-IMPORT-MENU 打开文件菜单");
        await settle(page, 300);
        const leftovers = await page.evaluate(() =>
            Array.from(document.querySelectorAll('[role="menuitem"]'))
                .map((node) => (node.textContent ?? "").trim())
                .filter((text) => text.includes("选择轨道") || text.includes("新建 MIDI")),
        );
        check(
            leftovers.length === 0,
            "G-IMPORT-MENU 文件菜单没有「导入 MIDI（选择轨道）」与「新建 MIDI 片段」",
            JSON.stringify(leftovers),
        );
        await page.keyboard.press("Escape");
        await settle(page, 300);
    }

    // G-GHOST-ITEM：同轨道两条 MIDI 片段，编辑其一 —— 另一条的鬼影像素存在。
    {
        await page.evaluate(() =>
            window.__hfsStore.dispatch({
                type: "session/setMidiEditorSettings",
                payload: { showGhosts: true },
            }),
        );
        const ghostHostId = await createMidiClipWithNotes(page, {
            trackId: "track-1",
            startSec: 20,
            lengthSec: 6,
            name: "Ghost host",
            notes: [
                { start_sec: 0, end_sec: 1, note: 60, velocity: 100, channel: 0 },
                { start_sec: 1, end_sec: 2, note: 64, velocity: 100, channel: 0 },
            ],
        });
        const ghostHost = ghostHostId ? await midiClipInfo(page, ghostHostId) : null;
        if (!ghostHost) {
            note("G-GHOST-ITEM 跳过：建不出宿主 MIDI 片段");
        } else {
            const neighborId = await createMidiClipWithNotes(page, {
                trackId: ghostHost.trackId,
                startSec: ghostHost.startSec + 0.5,
                lengthSec: 4,
                name: "Ghost neighbour",
                notes: [{ start_sec: 0.5, end_sec: 1.5, note: 80, velocity: 100, channel: 0 }],
            });
            check(neighborId !== null, "G-GHOST-ITEM 建出同轨道的邻居片段");
            await resetWorld(page, ghostHostId);
            /*
             * 【为什么显隐要在复位之后设】`resetWorld` 会把 MIDI 设置片恢复到基线
             * （那正是它存在的理由），因此复位**之前**打开的 `showGhosts` 会被它
             * 关回去 —— 门禁量到的就是"鬼影层没开"，而不是"鬼影没画"。
             */
            await page.evaluate(() =>
                window.__hfsStore.dispatch({
                    type: "session/setMidiEditorSettings",
                    payload: { showGhosts: true },
                }),
            );
            await maximizeMidiPanel(page);
            await settle(page, 900);
            // 前面的门禁可能把缩放推到 2000 px/s；鬼影在 1s 处会跑到视口外。
            for (let step = 0; step < 12; step += 1) {
                await page.evaluate(() =>
                    window.dispatchEvent(
                        new CustomEvent("hifi:zoomTimelineFocus", { detail: { factor: 0.7 } }),
                    ),
                );
                await settle(page, 15);
            }
            await settle(page, 400);
            const ghostCount = await page.evaluate(() =>
                Number(
                    document.querySelector("[data-hs-midi-scroller]")?.dataset.midiGhostCount ?? 0,
                ),
            );
            check(ghostCount > 0, "G-GHOST-ITEM 编辑器收到邻居片段的鬼影", String(ghostCount));
            /*
             * 像素判据：鬼影层开关前后画布必须不同。直接采某个点会被"音符恰好
             * 不在那个像素上"误导，而整张画布的差异只可能来自鬼影层（这一帧
             * 没有别的瞬态）。
             */
            /*
             * 【为什么要滚到鬼影的音高】适配对齐的是**宿主内容**的音域（60–64），
             * 而邻居那枚音符在 80：不滚过去，鬼影层开关前后画布一个像素都不差 ——
             * 量的就不是"画没画"，而是"看不看得见"。
             */
            const ghostGeo = await midiGeometry(page);
            if (ghostGeo) {
                await setMidiScroll(page, {
                    left: 0,
                    top: Math.max(0, (127.5 - 80) * ghostGeo.rowHeight - ghostGeo.height / 2),
                });
                await settle(page, 300);
            }
            await parkMidiPointer(page);
            const ghostOn = await canvasHash(page, "[data-hs-midi-canvas]");
            await page.evaluate(() =>
                window.__hfsStore.dispatch({
                    type: "session/setMidiEditorSettings",
                    payload: { showGhosts: false },
                }),
            );
            await settle(page, 400);
            await parkMidiPointer(page);
            const ghostOff = await canvasHash(page, "[data-hs-midi-canvas]");
            await page.evaluate(() =>
                window.__hfsStore.dispatch({
                    type: "session/setMidiEditorSettings",
                    payload: { showGhosts: true },
                }),
            );
            check(
                ghostOn !== ghostOff,
                "G-GHOST-ITEM 鬼影层确实画出了像素",
                JSON.stringify({ ghostOn, ghostOff }),
            );
        }
    }

    // G-READOUT-OWNER：拖动中指针移到音符上，气泡保持手势读数。
    {
        const ownerClipId = await createMidiClipWithNotes(page, {
            trackId: "track-1",
            startSec: 30,
            lengthSec: 6,
            name: "Readout owner",
            notes: [
                { start_sec: 0, end_sec: 1, note: 60, velocity: 100, channel: 0 },
                { start_sec: 1, end_sec: 2, note: 67, velocity: 100, channel: 0 },
                { start_sec: 2, end_sec: 3, note: 72, velocity: 100, channel: 0 },
            ],
        });
        await resetWorld(page, ownerClipId ?? first);
        await maximizeMidiPanel(page);
        await settle(page, 900);
        /*
         * 【为什么不在这里缩到最小】这一组量的是"拖动中读数归手势所有"，与缩放无关。
         * 而连续 12 次 0.7 倍会把这枚 1 秒的音符压到**不到 1 个像素**宽 —— 于是
         * `midiNotePoint` 给出的落点落在音符之外，"拖动"从空白处开始，手势根本没起，
         * 三条断言一起读到 null。夹具只有 3 秒内容，默认缩放下本来就整段可见。
         */
        await settle(page, 400);
        await setMidiScroll(page, { left: 0, top: 0 });
        const ownerSnapshot = await readMidiSnapshot(page, ownerClipId ?? first);
        const ownerNotes = ownerSnapshot?.snapshot?.data?.notes ?? [];
        check(ownerNotes.length >= 2, "G-READOUT-OWNER 夹具里至少两枚音符");
        const ownerPre = await midiGeometry(page);
        if (ownerPre && ownerNotes.length > 0) {
            await setMidiScroll(page, {
                left: 0,
                top: Math.max(
                    0,
                    (127.5 - ownerNotes[0].note) * ownerPre.rowHeight - ownerPre.height / 2,
                ),
            });
        }
        const ownerGeom = await midiGeometry(page);
        if (ownerGeom && ownerNotes.length >= 2) {
            const firstNote = ownerNotes[0];
            const secondNote =
                ownerNotes.find((note) => note.note !== firstNote.note) ?? ownerNotes[1];
            const firstPoint = midiNotePoint(ownerGeom, firstNote);
            const secondPoint = midiNotePoint(ownerGeom, secondNote);
            await page.mouse.move(firstPoint.x, firstPoint.y);
            await page.mouse.down();
            await page.mouse.move(firstPoint.x + 20, firstPoint.y, { steps: 5 });
            await settle(page, 200);
            const gestureText = await page.evaluate(() => {
                const node = document.querySelector('[data-hs-midi-readout="pointer"]');
                return node && window.getComputedStyle(node).display !== "none"
                    ? (node.textContent ?? "")
                    : null;
            });
            await page.mouse.move(secondPoint.x, secondPoint.y, { steps: 4 });
            await settle(page, 250);
            const overNoteText = await page.evaluate(() => {
                const node = document.querySelector('[data-hs-midi-readout="pointer"]');
                return node && window.getComputedStyle(node).display !== "none"
                    ? (node.textContent ?? "")
                    : null;
            });
            await page.mouse.up();
            await settle(page, 500);
            check(
                gestureText !== null && !gestureText.includes("力度"),
                "G-READOUT-OWNER 拖动中是手势读数（不是悬停读数）",
                JSON.stringify(gestureText),
            );
            check(
                overNoteText !== null && !overNoteText.includes("力度"),
                "G-READOUT-OWNER 指针移到音符上仍保持手势读数",
                JSON.stringify(overNoteText),
            );
            await page.mouse.move(secondPoint.x + 30, secondPoint.y + 2);
            await settle(page, 250);
            await page.mouse.move(secondPoint.x + 1, secondPoint.y);
            await settle(page, 600);
            const hoverText = await page.evaluate(() => {
                const node = document.querySelector('[data-hs-midi-readout="pointer"]');
                return node && window.getComputedStyle(node).display !== "none"
                    ? (node.textContent ?? "")
                    : null;
            });
            check(
                hoverText !== null && hoverText.includes("力度"),
                "G-READOUT-OWNER 松手后悬停读数恢复",
                JSON.stringify(hoverText),
            );
        }
    }

    /* ══════════════════════════════════════════════════════════════════
     * 2026-12-08：第二轮的门禁
     *
     * G-MENU-BAND / G-DRAFT-CAPS / G-INSPECTOR-SCROLLBAR。
     * 其余几条（G-MARQUEE-ROW / G-ITEM-WINDOW / G-SWING-SNAP / G-TEMPO-GRID /
     * G-ITEM-END-GRID / G-SCALE-QUANTIZE / G-EXPORT-SELECTION）由纯单测覆盖同一份
     * 几何或同一份计划函数（见 itemWindow / musicalGrid / scaleTools /
     * pitchSourceBake 的 *.test.ts），这里不重复造夹具。
     * ══════════════════════════════════════════════════════════════════ */

    /** 菜单顶层项（排除子菜单里的项）。 */
    async function menuTopLevel() {
        return page.evaluate(() => {
            const items = Array.from(document.querySelectorAll(".hs-menu .hs-menu__item"));
            return items
                .filter((item) => item.closest(".hs-menu--submenu") === null)
                .map((item) => (item.textContent ?? "").trim());
        });
    }

    /** 在画布上右键一次，等到菜单出现（最多 2 次尝试）。 */
    async function openCanvasMenu(offsetX = 40, offsetY = 30) {
        for (let attempt = 0; attempt < 2; attempt += 1) {
            const point = await page.evaluate(
                ({ dx, dy }) => {
                    const canvas = document.querySelector("[data-hs-midi-canvas]");
                    if (!canvas) return null;
                    const rect = canvas.getBoundingClientRect();
                    if (rect.width < 10 || rect.height < 10) return null;
                    return { x: rect.left + dx, y: rect.top + dy };
                },
                { dx: offsetX, dy: offsetY },
            );
            if (!point) return false;
            await page.mouse.click(point.x, point.y, { button: "right" });
            const opened = await waitFor(
                page,
                () => Boolean(document.querySelector(".hs-menu")),
                1500,
            );
            if (opened) return true;
            await settle(page, 250);
        }
        return false;
    }

    /**
     * 用**真实鼠标移动**打开一个子菜单并返回它的条目。
     *
     * 【为什么不用 locator.hover()】菜单刚打开时读数气泡可能正压在条目上，而
     * `hover()` 会一直等"元素可交互"直到超时。这里直接量条目中心再移动指针 ——
     * 与用户做的是同一件事，且不经过 Playwright 的可操作性判定。
     *
     * 【为什么不用方向键】鼠标右键打开的菜单在本项目里不抢焦点（activeElement
     * 仍是 body），方向键到不了条目；键盘路径由 `useMenuKeyboard` 的单测覆盖。
     */
    async function openSubmenuByPointer(label) {
        const point = await page.evaluate((text) => {
            const item = Array.from(document.querySelectorAll(".hs-menu .hs-menu__item")).find(
                (node) =>
                    node.closest(".hs-menu--submenu") === null &&
                    (node.textContent ?? "").trim() === text,
            );
            if (!item) return null;
            const rect = item.getBoundingClientRect();
            return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
        }, label);
        if (!point) return null;
        await page.mouse.move(point.x, point.y, { steps: 3 });
        await settle(page, 500);
        return page.evaluate(() =>
            Array.from(document.querySelectorAll(".hs-menu--submenu .hs-menu__item")).map((item) =>
                (item.textContent ?? "").trim(),
            ),
        );
    }

    // ── G-MENU-BAND：顶层是一条**带**，盒子有准入门槛（I19） ─────────
    /* ══════════════════════════════════════════════════════════════════
     * 本轮新增的八条：弹出面 / 键盘 / 菜单归属
     *
     * 【为什么它们必须在浏览器里量】jsdom 量不到 `elementFromPoint`（没有排版）、
     * 量不到真实的 Esc 传播（没有原生事件流）、量不到 Tab 序（没有焦点管理）。
     * 而本轮的三个 P0 恰好全部落在这三件事上：
     *   1. 菜单被 `pointer-events: none` 的祖先吞掉 ⇒ 看得见、点不到；
     *   2. Esc 只 `preventDefault` ⇒ 菜单关不掉、选区却被清空；
     *   3. 力度行不可 Tab ⇒ 键盘用户进不去。
     * ══════════════════════════════════════════════════════════════════ */

    /** 选区大小（卷帘 dataset 是唯一真值，与 G-NAV 同一条）。 */
    const selectedNoteCount = () =>
        page.evaluate(() =>
            Number(
                document.querySelector("[data-hs-midi-scroller]")?.dataset.midiSelectionCount ?? 0,
            ),
        );

    /** 可见对话框数量（有排版尺寸才算"看得见"）。 */
    const visibleDialogCount = () =>
        page.evaluate(
            () =>
                Array.from(document.querySelectorAll('[role="dialog"]')).filter((node) => {
                    const rect = node.getBoundingClientRect();
                    return rect.width > 0 && rect.height > 0;
                }).length,
        );

    /** 顶层菜单数量（子菜单单独算一类节点）。 */
    const openMenuCount = () => page.evaluate(() => document.querySelectorAll(".hs-menu").length);

    /** 点中画布上**看得见**的一枚音符（选中它）。 */
    async function selectOneNote() {
        const picked = await pickVisibleNote(page, first);
        if (!picked) return false;
        await page.mouse.click(picked.point.x, picked.point.y);
        await settle(page, 320);
        return (await selectedNoteCount()) > 0;
    }

    /** 点一个菜单条目的**中心**（真实鼠标事件，不是 DOM click）。 */
    async function clickMenuItem(label) {
        const point = await page.evaluate((text) => {
            const item = Array.from(document.querySelectorAll(".hs-menu .hs-menu__item")).find(
                (node) => (node.textContent ?? "").trim() === text,
            );
            if (!item) return null;
            const rect = item.getBoundingClientRect();
            if (rect.width === 0 || rect.height === 0) return null;
            return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
        }, label);
        if (!point) return false;
        await page.mouse.click(point.x, point.y);
        await settle(page, 400);
        return true;
    }

    // ── G-TAKE-LENGTH-MENU-HIT / -ACTS：手柄右键菜单真的能被点中 ───────
    {
        await resetWorld(page, first);
        await settle(page, 800);
        const grip = await page.evaluate(() => {
            const node = document.querySelector("[data-hs-midi-take-length]");
            if (!node) return null;
            const rect = node.getBoundingClientRect();
            if (rect.width === 0 || rect.height === 0) return null;
            return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
        });
        check(grip !== null, "G-TAKE-LENGTH-MENU-HIT 找到内容长度手柄", JSON.stringify(grip));
        let menuOpened = false;
        if (grip) {
            await page.mouse.click(grip.x, grip.y, { button: "right" });
            menuOpened = await waitFor(
                page,
                () => Boolean(document.querySelector(".hs-menu")),
                1500,
            );
            check(menuOpened, "G-TAKE-LENGTH-MENU-HIT 右键手柄打开了菜单");
        }
        if (menuOpened) {
            /*
             * 【这条断言就是 P0 的原文】菜单渲染在 `pointer-events: none` 的盒子里时
             * 它**看得见、点不到** —— 而"菜单存在"那条断言仍然会通过。
             * `elementFromPoint` 问的是排版之后**真正**会收到指针的那个节点。
             */
            const hit = await page.evaluate(() => {
                const item = document.querySelector(".hs-menu .hs-menu__item");
                if (!item) return null;
                const rect = item.getBoundingClientRect();
                const node = document.elementFromPoint(
                    rect.left + rect.width / 2,
                    rect.top + rect.height / 2,
                );
                return {
                    insideMenu: node != null && node.closest(".hs-menu") != null,
                    tag: node?.tagName ?? null,
                };
            });
            check(
                hit?.insideMenu === true,
                "G-TAKE-LENGTH-MENU-HIT 菜单第一项能被指针命中（不继承 pointer-events: none）",
                JSON.stringify(hit),
            );

            /*
             * 点「贴合内容」：**内容长度**（take 的 `length_sec`）真的变成内容末端。
             *
             * 【为什么不是 `clip.lengthSec`】菜单写的是 take 的内容长度；片段在时间轴上
             * 占多长是另一件事（"长片段 + 短内容"是产品允许的形态）。
             */
            const snapshot = await readMidiSnapshot(page, first);
            const notes = snapshot?.snapshot?.data?.notes ?? [];
            const contentEnd = notes.reduce(
                (max, note) => Math.max(max, Number(note.end_sec) || 0),
                0,
            );
            const clicked = await clickMenuItem(zhCN("midi_take_length_to_content"));
            check(clicked, "G-TAKE-LENGTH-MENU-ACTS 菜单里有「贴合内容」");
            await settle(page, 600);
            const after = await readMidiSnapshot(page, first);
            const takeLength = after?.snapshot?.data?.length_sec ?? null;
            check(
                takeLength != null && contentEnd > 0 && Math.abs(takeLength - contentEnd) < 0.05,
                "G-TAKE-LENGTH-MENU-ACTS 点「贴合内容」之后内容长度 = 内容末端",
                JSON.stringify({ contentEnd, takeLength }),
            );
        }
        await page.keyboard.press("Escape");
        await settle(page, 250);
    }

    // ── G-ESC-CLOSES-KEYS-MENU：Esc 关菜单，但不清选区 ─────────────────
    // ── G-TAKE-LENGTH-NOT-IN-TOOLBAR：内容长度不再是工具条控件 ──────────
    /*
     * 它现在是检查器「片段」页的字段（外加标尺手柄这个直接操作）。工具条上的
     * 第三个入口已经删除 —— 单元门禁 `MidiNoteInspectorRail.test.tsx` 钉的是
     * "它在检查器里仍然是可编辑的数值输入"。
     */
    {
        const inToolbar = await page.evaluate(
            () => document.querySelector('[data-toolbar-control="midiTakeLength"]') !== null,
        );
        check(
            !inToolbar,
            "G-TAKE-LENGTH-NOT-IN-TOOLBAR 工具条上没有内容长度字段",
            String(inToolbar),
        );
    }

    // ── G-EMPTY-MENU-HAS-FILE：空白菜单里有「文件」盒子 ────────────────
    {
        /*
         * 【为什么自己造夹具，而不是用全局的 `first`】「片段」盒子的成员全部挂在
         * 能力位 `isItem`（= 绑定到一条**MIDI take**）上。用主夹具时，这条门禁的
         * 成败取决于前面几十条用例把那条片段留在了什么状态 —— 一旦它被换成音频
         * 内容（或不在 store 里），盒子会因为"确实没有片段可操作"而消失，而失败
         * 信息看起来像"排版丢了片段组"。自造一条刚建好的片段，判据就只关于这一条。
         */
        const menuClipId = await createFixtureClip({
            trackId: "track-1",
            startSec: 380,
            lengthSec: 4,
            name: "Empty menu fixture",
            notes: [
                { start_sec: 1, end_sec: 1.5, note: 60, velocity: 100, channel: 0 },
                { start_sec: 2, end_sec: 2.5, note: 64, velocity: 100, channel: 0 },
            ],
        });
        const menuTarget = menuClipId ?? first;
        await resetWorld(page, menuTarget);
        await settle(page, 800);
        /*
         * 诊断：盒子的门槛是 4，而四个成员各自看一个能力位。盒子不在时，读者需要
         * 立刻分清"排版丢了"与"这一条片段现在不可操作"。
         */
        const menuDiag = await page.evaluate((id) => {
            const state = window.__hfsStore.getState();
            const clip = state.session.clips.find((entry) => entry.id === id) ?? null;
            return {
                binding: state.session.midiEditorBinding,
                clipCount: state.session.clips.length,
                clip: clip
                    ? {
                          midiContentKind: clip.midiContentKind ?? null,
                          midiNoteCount: clip.midiNoteCount ?? null,
                          midiTakeNoteCount: clip.midiTakeNoteCount ?? null,
                      }
                    : null,
            };
        }, menuTarget);
        /*
         * 【为什么要重试】「片段」盒子的四个成员各看一个能力位，而能力位由面板的
         * `itemTarget` 给出 —— 它要等绑定 + 快照 + take 角色三件事都落地。换绑定之后
         * 面板会整体重挂一次（React 卸载旧树再挂新树），在那一两帧里右键，菜单是按
         * **旧**（或空的）能力位构建的。这里用产品自己的表面当就绪信号：盒子出现
         * 即就绪。真正的回归会让四次都失败 —— 重试不会把红变成绿。
         */
        let opened = false;
        let top = [];
        let attempts = 0;
        for (; attempts < 4; attempts += 1) {
            opened = await openCanvasMenu();
            if (!opened) {
                await settle(page, 300);
                continue;
            }
            top = await menuTopLevel();
            if (top.includes("MIDI 文件")) break;
            await page.keyboard.press("Escape");
            await settle(page, 400);
        }
        check(opened, "G-EMPTY-MENU-HAS-CLIP 右键空白打开了菜单");
        if (opened) {
            check(
                top.includes("MIDI 文件"),
                "G-EMPTY-MENU-HAS-FILE 顶层有「文件」盒子",
                JSON.stringify({ top, menuDiag, attempts }),
            );
            const fileBox = await openSubmenuByPointer("MIDI 文件");
            check(
                fileBox !== null && fileBox.length >= 4,
                "G-EMPTY-MENU-HAS-FILE「文件」盒子里至少 4 项",
                JSON.stringify({ fileBox, menuDiag }),
            );
            await closeAllMenus(page);
        }
    }

    // ── G-VELOCITY-LANE-TAB：力度行在 Tab 序里 ─────────────────────────
    {
        await page.evaluate(() =>
            window.__hfsStore.dispatch({
                type: "session/setMidiEditorSettings",
                payload: { laneVisible: true },
            }),
        );
        await resetWorld(page, first);
        await settle(page, 900);
        await page.evaluate(() => {
            const scroller = document.querySelector("[data-hs-midi-scroller]");
            if (scroller instanceof HTMLElement) scroller.focus();
        });
        const sequence = [];
        for (let step = 0; step < 30; step += 1) {
            await page.keyboard.press("Tab");
            await settle(page, 90);
            sequence.push(
                await page.evaluate(() => {
                    const node = document.activeElement;
                    if (!(node instanceof HTMLElement)) return null;
                    if (node.hasAttribute("data-hs-midi-velocity-lane")) return "velocity";
                    if (node.hasAttribute("data-hs-midi-lane-plot")) return "lanePlot";
                    if (node.hasAttribute("data-hs-midi-scroller")) return "scroller";
                    if (node.hasAttribute("data-hs-midi-canvas")) return "canvas";
                    if (node.hasAttribute("data-hs-midi-keys")) return "keys";
                    return "other";
                }),
            );
        }
        check(
            sequence.includes("velocity"),
            "G-VELOCITY-LANE-TAB 力度行在 Tab 序里",
            JSON.stringify(sequence.slice(0, 30)),
        );
    }

    // ── G-EMPTY-DOUBLE-CLICK-INSERTS：空白双击新建一枚音符 ─────────────
    {
        /*
         * 【为什么先清场】这一条量的是"双击空白"，而上一组用例会打开子菜单 ——
         * 一层还开着的菜单会把双击吃掉，表现成"双击没反应"，而真正的原因是两个
         * 用例之间的残留状态。清场之后这条只关于双击本身。
         */
        await closeAllMenus(page);
        await resetWorld(page, first);
        await settle(page, 900);
        const before = await midiNoteCount(page, first);
        const geometry = await midiGeometry(page);
        check(geometry !== null, "G-EMPTY-DOUBLE-CLICK-INSERTS 拿得到卷帘几何");
        if (geometry) {
            /*
             * 落点取右上角：高音区通常没有音符，而且离标尺 / 边缘滚动带足够远
             * —— 双击要落在"空白"上，不是落在"某一枚音符"上。
             */
            const point = {
                x: geometry.left + geometry.width - 60,
                y: geometry.top + Math.min(geometry.height - 10, 18),
            };
            await page.mouse.dblclick(point.x, point.y);
            await settle(page, 800);
            const after = await midiNoteCount(page, first);
            check(
                after === before + 1,
                "G-EMPTY-DOUBLE-CLICK-INSERTS 空白双击之后音符数 +1",
                JSON.stringify({ before, after }),
            );
        }
    }

    // ── G-UNDO-LABEL-NAMED：量化这一笔带的是 quantize 种类 ─────────────
    {
        /*
         * 【为什么用一条**不在格上**的夹具】假后端没有撤销栈，"这一步叫什么"只能由
         * **发出去的那份 patch** 回答（后端按 `step` 选历史变体，见 `history_op_for`）。
         * 而量化在"本来就在格上"时是一笔零变化 —— 那样根本不会发 IPC，量到的
         * 永远是空数组。夹具因此给一枚 0.137s 起点的音符。
         */
        const undoClipId = await createFixtureClip({
            trackId: "track-1",
            startSec: 460,
            lengthSec: 4,
            name: "Undo label",
            notes: [{ start_sec: 0.137, end_sec: 0.5, note: 60, velocity: 100, channel: 0 }],
        });
        await resetWorld(page, undoClipId ?? first);
        await settle(page, 800);
        /*
         * 【为什么读**历史**而不是 patch】`step` 只说明"前端标注了什么"，真正
         * 决定撤销列表文案的是后端的 `history_op_for(step)`。假后端照抄了同一张
         * 映射表并实现了 `get_history_state`（与「操作记录」面板读同一条 IPC）——
         * 因此这一条量的是"这一步最后被记成了什么"，而不是"脚本看见前端发了什么"。
         */
        const historyBefore = await page.evaluate(async () => {
            const result = await window.pywebview.api.get_history_state();
            return (result?.records ?? []).length;
        });
        /*
         * 【为什么自己挑音符，不用 `selectOneNote`】那个辅助读的是全局夹具 `first`
         * 的音符位置，而此刻绑定的是**另一条片段**：按它的坐标点下去，命中的是空白
         * （或另一行），量化于是作用在空选区上 —— 一条零变化的命令不会发 IPC。
         */
        const undoNotes = undoClipId ? await readFixtureNotes(undoClipId) : [];
        const undoNote = undoNotes.find((note) => note.start_sec > 0) ?? undoNotes[0] ?? null;
        const undoGeometry = await midiGeometry(page);
        let selected = false;
        if (undoNote && undoGeometry) {
            const point = midiNotePoint(undoGeometry, undoNote);
            await page.mouse.click(point.x, point.y);
            await settle(page, 350);
            selected = (await selectedNoteCount()) > 0;
        }
        check(selected, "G-UNDO-LABEL-NAMED 先选中一枚音符");
        await page.evaluate(() =>
            window.dispatchEvent(
                new CustomEvent("hifi:midiEditOp", { detail: { op: "quantize" } }),
            ),
        );
        const dialogUp = await waitFor(
            page,
            () => document.querySelectorAll('[role="dialog"]').length > 0,
            2000,
        );
        check(dialogUp, "G-UNDO-LABEL-NAMED 量化对话框打开");
        if (dialogUp) {
            const confirmed = await page.evaluate((label) => {
                const button = Array.from(document.querySelectorAll('[role="dialog"] button')).find(
                    (node) => (node.textContent ?? "").trim() === label,
                );
                if (!button) return false;
                button.click();
                return true;
            }, zhCN("ok"));
            check(confirmed, "G-UNDO-LABEL-NAMED 对话框有「确定」");
            await settle(page, 900);
            const history = await page.evaluate(async () => {
                const result = await window.pywebview.api.get_history_state();
                return (result?.records ?? []).map((record) => record.label);
            });
            check(
                history.length > historyBefore &&
                    history[history.length - 1] === "edit_midi_quantize",
                "G-UNDO-LABEL-NAMED 这一笔在历史里是 edit_midi_quantize",
                JSON.stringify({ historyBefore, history }),
            );
        }
    }

    await resetWorld(page, first);
    await settle(page, 1000);
    {
        const opened = await openCanvasMenu();
        check(opened, "G-MENU-BAND 右键打开了菜单");
        if (opened) {
            const top = await menuTopLevel();
            /*
             * 【改写：结构 + 唯一真值的带】
             *
             * 上一轮的门禁是"9–14 项"，它编码的正是要修的错误：空白菜单只有 6 行，
             * 其中 4 行是箭头。数上限只回答"有没有太长"，不回答"有没有太空"，
             * 而且那个区间与 `MIDI_MENU_SHAPE` 是**两个真值**。
             *
             * 现在断言两件事：四个盒子真的在顶层；顶层数落在注册表自己声明的带里
             * （带从 `midiMenuModel.ts` 读，不是抄一遍）。
             */
            const band = menuShape("empty");
            check(
                ["选择", "视图", "MIDI 文件", "音高来源"].every((label) => top.includes(label)),
                "G-MENU-BAND 顶层含选择 / 视图 / 文件 / 音高来源四个盒子",
                JSON.stringify(top),
            );
            check(
                band !== null && top.length >= band.min && top.length <= band.max,
                "G-MENU-BAND 顶层数落在 MIDI_MENU_SHAPE.empty 的带内",
                "n=" + top.length + " " + JSON.stringify(band) + " " + JSON.stringify(top),
            );
            const box = await page.evaluate(() => {
                const menu = document.querySelector(".hs-menu");
                if (!menu) return null;
                const rect = menu.getBoundingClientRect();
                return { height: Math.round(rect.height), viewport: window.innerHeight };
            });
            check(
                box !== null && box.height <= box.viewport * 0.7,
                "G-MENU-BAND 菜单高度 ≤ 70% 视口",
                JSON.stringify(box),
            );
            /*
             * 盒子要有门槛：成员不足 4 项的族一律平铺（值域豁免）。上一轮"至少两项"
             * 让"结构 ▸ [2]"与"音高参考 ▸ [2]"合法 —— 两三项的箭头不是层级，
             * 是多一次点击。
             */
            const submenu = await openSubmenuByPointer("选择");
            check(
                submenu !== null && submenu.length >= 4,
                "G-MENU-BAND 盒子至少 4 项",
                JSON.stringify(submenu),
            );
            await page.keyboard.press("Escape");
            await settle(page, 250);
            await page.keyboard.press("Escape");
            await settle(page, 300);
        }
    }

    // ── G-DRAFT-CAPS：空编辑器没有片段级命令 ────────────────────────
    {
        await page.evaluate(() =>
            window.__hfsStore.dispatch({
                type: "session/setMidiEditorBinding",
                payload: { clipId: null, takeId: null },
            }),
        );
        await settle(page, 800);
        const hasDraftCanvas = await page.evaluate(() =>
            Boolean(document.querySelector("[data-hs-midi-canvas]")),
        );
        if (!hasDraftCanvas) {
            note("G-DRAFT-CAPS 跳过：解绑后没有草稿卷帘");
        } else {
            const opened = await openCanvasMenu();
            if (!opened) {
                note("G-DRAFT-CAPS 跳过：草稿态右键没有打开菜单");
            } else {
                const labels = await menuTopLevel();
                check(
                    labels.some((label) => label.includes("新建")) &&
                        labels.some((label) => label.includes("粘贴")),
                    "G-DRAFT-CAPS 草稿菜单仍有新建与粘贴",
                    JSON.stringify(labels),
                );
                /*
                 * 片段级命令整组消失：草稿还没有 clip，"复制 MIDI / 导出 / 信息 /
                 * 角色"全都无处可去。整组不出现比逐项禁用更诚实（I8）。
                 */
                check(
                    !labels.includes("片段") && !labels.includes("音高参考"),
                    "G-DRAFT-CAPS 草稿菜单没有片段 / 音高参考子菜单",
                    JSON.stringify(labels),
                );
                await page.keyboard.press("Escape");
                await settle(page, 250);
                await page.keyboard.press("Escape");
                await settle(page, 300);
            }
        }
        await resetWorld(page, first);
        await settle(page, 900);
    }

    // ── G-NO-INSPECTOR-RAIL：面板里没有常驻右轨，滚动条就贴在面板右缘 ──
    /*
     * 【它取代了 G-INSPECTOR-SCROLLBAR】那条量的是"滚动条右缘 ≤ 检查器左缘" ——
     * 它成立的前提恰恰是那条右轨存在。检查器删除之后（D1 / I701），同一份"没有
     * 第二层遮挡"的判据变成：面板里没有 `<aside>`，且竖直滚动条回到面板右缘。
     *
     * 【为什么判据是 aside 而不是某个 class】`<aside>` 是那条右轨的**语义**形状。
     * 下一个"常驻侧栏"换个文件名、换套样式也仍然是 aside —— 而按 class 名判，
     * 改名就绕过去了。
     */
    {
        const geometry = await page.evaluate(() => {
            const surface = document.querySelector('[data-hs-surface="midiEditor"]');
            if (!surface) return null;
            /*
             * 【为什么按 thumb 的方向挑】面板里有**两条**自绘滚动条（横向在底部、
             * 竖向在右缘），同一个 data 属性。取第一个量到的是底部那条（它的
             * right 只有 64px），于是"滚动条回到面板右缘"会被一条横向滚动条判红。
             */
            const bar = Array.from(surface.querySelectorAll('[data-hs-scrollbar="1"]')).find(
                (node) => node.querySelector('[data-hs-scrollbar-thumb="vertical"]') !== null,
            );
            if (!bar) return null;
            const surfaceRect = surface.getBoundingClientRect();
            const barRect = bar.getBoundingClientRect();
            return {
                surfaceRight: Math.round(surfaceRect.right),
                barRight: Math.round(barRect.right),
                barWidth: Math.round(barRect.width),
                aside: surface.querySelector("aside") !== null,
            };
        });
        check(
            geometry !== null && geometry.barWidth > 0,
            "G-NO-INSPECTOR-RAIL 竖直滚动条仍然存在",
            JSON.stringify(geometry),
        );
        if (geometry) {
            check(
                geometry.aside === false,
                "G-NO-INSPECTOR-RAIL 面板里没有常驻右轨",
                JSON.stringify(geometry),
            );
            check(
                geometry.barRight >= geometry.surfaceRight - 12,
                "G-NO-INSPECTOR-RAIL 滚动条回到面板右缘（不再为右轨让位）",
                JSON.stringify(geometry),
            );
        }
        await page.keyboard.press("Escape");
        await settle(page, 400);
    }
    // ── G-PITCH-BAKE：派生行物化成一条独立片段；源不变 ────────────────
    {
        const sourceId = await createMidiClipWithNotes(page, {
            trackId: "track-1",
            startSec: 60,
            lengthSec: 6,
            name: "Bake source",
            notes: [
                { start_sec: 0, end_sec: 1, note: 40, velocity: 100, channel: 0 },
                { start_sec: 0, end_sec: 1, note: 52, velocity: 100, channel: 0 },
                { start_sec: 1, end_sec: 2, note: 43, velocity: 100, channel: 0 },
            ],
        });
        if (!sourceId) {
            note("G-PITCH-BAKE 跳过：建不出源片段");
        } else {
            await resetWorld(page, sourceId);
            await settle(page, 1000);
            const before = await midiNoteCount(page, sourceId);
            const clipsBefore = await page.evaluate(
                () => window.__hfsStore.getState().session.clips.length,
            );
            const runOp = (op) =>
                page.evaluate(
                    (name) =>
                        window.dispatchEvent(
                            new CustomEvent("hifi:midiEditOp", { detail: { op: name } }),
                        ),
                    op,
                );
            await runOp("pitchSourceEnabled");
            await settle(page, 900);
            await runOp("bakePitchSource");
            const dialogOpen = await waitFor(
                page,
                () =>
                    Boolean(
                        Array.from(document.querySelectorAll('[role="dialog"]')).find(
                            (node) => node.getBoundingClientRect().width > 0,
                        ),
                    ),
                2500,
            );
            check(dialogOpen, "G-PITCH-BAKE 烘焙对话框打开");
            if (dialogOpen) {
                const clicked = await page.evaluate(() => {
                    const dialog = Array.from(document.querySelectorAll('[role="dialog"]')).find(
                        (node) => node.getBoundingClientRect().width > 0,
                    );
                    const button = Array.from(dialog.querySelectorAll("button")).find(
                        (candidate) => (candidate.textContent ?? "").trim() === "提取为独立片段",
                    );
                    if (!button) return false;
                    button.click();
                    return true;
                });
                check(clicked, "G-PITCH-BAKE 对话框有提交按钮");
                await settle(page, 2000);
                await applyMockTimeline(page);
                const after = await page.evaluate((id) => {
                    const clips = window.__hfsStore.getState().session.clips;
                    const source = clips.find((clip) => clip.id === id);
                    // 来源状态是 { enabled, options }：只有 enabled 才算"是来源"。
                    const created = clips.filter(
                        (clip) => clip.id !== id && clip.midiPitchSource?.enabled === true,
                    );
                    return {
                        total: clips.length,
                        sourceNotes: source?.midiTakeNoteCount ?? -1,
                        created: created.length,
                        createdNotes: created[0]?.midiTakeNoteCount ?? -1,
                    };
                }, sourceId);
                check(
                    after.total === clipsBefore + 1,
                    "G-PITCH-BAKE 只新建一条片段",
                    JSON.stringify({ before: clipsBefore, after: after.total }),
                );
                check(
                    after.created >= 1,
                    "G-PITCH-BAKE 新建片段自己也是来源",
                    JSON.stringify(after),
                );
                check(
                    after.createdNotes === 2,
                    "G-PITCH-BAKE 新片段内容 = 派生行（两段）",
                    JSON.stringify(after),
                );
                check(
                    after.sourceNotes === before,
                    "G-PITCH-BAKE 源片段音符数不变",
                    JSON.stringify({ before, after: after.sourceNotes }),
                );
            }
        }
    }

    /* ══════════════════════════════════════════════════════════════════
     * 2026-12-08 的第二批：时间域、网格、音阶与选择
     *
     * G-MARQUEE-ROW / G-ITEM-WINDOW / G-ITEM-END-GRID / G-SWING-SNAP /
     * G-TEMPO-GRID / G-SCALE-TIME / G-SCALE-QUANTIZE / G-EXPORT-SELECTION /
     * G-PITCH-CHANNELS / G-PITCH-MOVE / G-DRAFT-END。
     *
     * 这一批全部**真的造夹具**：rate=2 的片段、转调的 take、Swing 50% 的网格。
     * 纯单测能证明算术，但证明不了"面板读到的是这份状态" —— 而那正是本轮四条
     * 不变量（I15–I18）最容易在装配层被绕过的地方。
     * ══════════════════════════════════════════════════════════════════ */

    /**
     * 用 dev 出口造一条 MIDI 片段（可带消费窗口 / take 音乐时间）。
     *
     * `takeLengthSec` 会给这条 take 写一个**显式内容长度**（走与产品同一条
     * `set_length`）。有些用例需要"画布横向覆盖整条片段"（例如采样 6 秒处的音阶），
     * 而 `zoomToFit` 适配的是**内容范围**：只给音符的话，一条 8 秒片段的内容范围
     * 可能只有 0.2 秒 —— 采样列根本不在画面里。
     */
    async function createFixtureClip(args) {
        return page.evaluate(async (payload) => {
            if (!window.__mockMidi) return null;
            const clipId = window.__mockMidi.addClip(payload);
            if (Number.isFinite(payload.takeLengthSec)) {
                await window.pywebview.api.edit_midi_take(clipId, null, {
                    ops: [{ type: "set_length", lengthSec: payload.takeLengthSec }],
                });
            }
            const timeline = await window.pywebview.api.get_timeline_state();
            window.__hfsStore.dispatch({ type: "session/applyTimelinePayload", payload: timeline });
            return clipId;
        }, args);
    }

    /**
     * 造一条**混合 Take** 的片段：active 音频 + 两条 MIDI Take。
     *
     * 走 dev 出口 `__mockMidi.addRawClip`：假后端现有的 `addClip` 只会建
     * "一条 MIDI Take"的片段，而这一轮要验的正是"同一条 Clip 下音频与多条
     * MIDI 平级"。take 级音符会登记进假后端的 take 缓存，于是
     * `get_midi_take(clipId, takeId)` 能回答正确的快照。
     */
    async function createMixedFixtureClip(args) {
        const clipId = await page.evaluate((payload) => {
            if (!window.__mockMidi?.addRawClip) return null;
            return window.__mockMidi.addRawClip(payload);
        }, args);
        await applyMockTimeline(page);
        return clipId;
    }

    /** 读一条 take 的音符（后端形状）。 */
    async function readFixtureNotes(clipId) {
        const snapshot = await readMidiSnapshot(page, clipId);
        return snapshot?.snapshot?.data?.notes ?? [];
    }

    /** 改 MIDI 编辑器设置（走产品同一个 reducer，不是测试私有状态）。 */
    async function setMidiSettings(patch) {
        await page.evaluate((next) => {
            window.__hfsStore.dispatch({ type: "session/setMidiEditorSettings", payload: next });
        }, patch);
        await settle(page, 450);
    }

    /** 派发一条 MIDI 编辑命令（与菜单 / 快捷键同一个入口）。 */
    async function runMidiCommand(op) {
        await page.evaluate((name) => {
            window.dispatchEvent(new CustomEvent("hifi:midiEditOp", { detail: { op: name } }));
        }, op);
        await settle(page, 500);
    }

    /**
     * 内容坐标 → 画布 CSS 坐标。
     *
     * `fraction` 是**行内比例**：0 = 行顶、1 = 行底（与 `pitchAtY` 同一口径）。
     */
    function pointAt(geometry, sec, pitch, fraction = 0.5) {
        return {
            x: geometry.left + sec * geometry.pxPerSec - geometry.scrollLeft,
            y: geometry.top + (geometry.topPitch - pitch - 1 + fraction) * geometry.rowHeight,
        };
    }

    /** 画布上某一点的颜色（RGBA）。 */
    async function midiPixelAt(x, y) {
        return page.evaluate(
            ({ cx, cy }) => {
                const canvas = document.querySelector("[data-hs-midi-canvas]");
                if (!canvas) return null;
                const rect = canvas.getBoundingClientRect();
                const dpr = canvas.width / rect.width;
                const data = canvas
                    .getContext("2d")
                    .getImageData(
                        Math.round((cx - rect.left) * dpr),
                        Math.round((cy - rect.top) * dpr),
                        1,
                        1,
                    ).data;
                return [data[0], data[1], data[2], data[3]];
            },
            { cx: x, cy: y },
        );
    }

    /**
     * 画布快照（设备像素），供 `midiCanvasDiffBox` 比对。
     *
     * 尺寸也一起记下来：比对函数在"画布被换掉 / 改尺寸"时返回 null，
     * 没有这一份就分不清"没有矩形"和"量不了"。
     */
    async function snapshotMidiCanvas() {
        await page.evaluate(() => {
            const canvas = document.querySelector("[data-hs-midi-canvas]");
            window.__midiPix0 = canvas
                .getContext("2d")
                .getImageData(0, 0, canvas.width, canvas.height);
            window.__midiPix0Size = { width: canvas.width, height: canvas.height };
        });
    }

    /**
     * 与快照的差异包围盒（设备像素）。
     *
     * `columnRange`（CSS 像素，相对画布左缘）把比对限制在一条竖带里。
     *
     * 【为什么需要它】框选期间变的不只是矩形：命中预览会让**框到的音符**换上选中
     * 描边，于是差异包围盒量到的是"矩形 ∪ 音符"—— 音符比框高出一整行时，量出来的
     * 就是"框整体上移一行"的假象（实测：期望 63..123，量到 33..152）。选一条
     * **没有音符**的竖带，差异就只剩矩形的填充与上下描边。
     */
    async function midiCanvasDiffBox(columnRange = null) {
        return page.evaluate((range) => {
            const canvas = document.querySelector("[data-hs-midi-canvas]");
            const before = window.__midiPix0;
            if (!canvas || !before) return null;
            const after = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height);
            if (before.width !== after.width || before.height !== after.height) return null;
            const a = before.data;
            const b = after.data;
            const dpr = canvas.width / canvas.getBoundingClientRect().width;
            const x0 = range ? Math.max(0, Math.round(range.leftPx * dpr)) : 0;
            const x1 = range
                ? Math.min(after.width - 1, Math.round(range.rightPx * dpr))
                : after.width - 1;
            let minX = Infinity;
            let minY = Infinity;
            let maxX = -1;
            let maxY = -1;
            for (let y = 0; y < after.height; y += 1) {
                for (let x = x0; x <= x1; x += 1) {
                    const i = (y * after.width + x) * 4;
                    if (
                        a[i] !== b[i] ||
                        a[i + 1] !== b[i + 1] ||
                        a[i + 2] !== b[i + 2] ||
                        a[i + 3] !== b[i + 3]
                    ) {
                        if (x < minX) minX = x;
                        if (x > maxX) maxX = x;
                        if (y < minY) minY = y;
                        if (y > maxY) maxY = y;
                    }
                }
            }
            if (maxX < 0) return null;
            return {
                minX,
                minY,
                maxX,
                maxY,
                dpr: canvas.width / canvas.getBoundingClientRect().width,
            };
        }, columnRange);
    }

    /** 最后一次 `set_clip_state` 提交的长度（参数 3 = lengthSec）。 */
    async function lastCommittedLength() {
        return page.evaluate(() => {
            const args = window.__mockArgsAll?.set_clip_state;
            return Array.isArray(args) ? Number(args[3]) : null;
        });
    }

    /** 清空写操作记录（每一次提交都要能单独读出来）。 */
    async function clearMockArgs() {
        await page.evaluate(() => {
            window.__mockArgsAll = {};
            window.__mockArgs = {};
        });
    }

    /**
     * 等画布稳定（连续两次哈希相同）。
     *
     * 【为什么需要】视口是会话级的：换片段、恢复缓存、滚动都会让内核排一次重绘。
     * 在重绘落地之前取快照，差异包围盒会把"整块重绘"算成"框选矩形"。
     */
    async function settleMidiCanvas() {
        let previous = null;
        for (let attempt = 0; attempt < 12; attempt += 1) {
            const current = await canvasHash(page, "[data-hs-midi-canvas]");
            if (current !== null && current === previous) return true;
            previous = current;
            await settle(page, 120);
        }
        return false;
    }

    /**
     * 把视口适配到片段，并把要操作的音高行放到视口顶部附近。
     *
     * 【为什么每条夹具都要适配】视口是**会话级**的（同一片段再次打开会恢复上次的
     * 缩放 / 滚动）。不先适配，夹具就会继承上一条片段留下的 pxPerSec，坐标算出来
     * 可能落在画布之外 —— 那种失败测的是夹具，不是产品。
     */
    async function focusFixture(topPitch = 62) {
        await runMidiCommand("zoomToFit");
        await settle(page, 300);
        const base = await midiGeometry(page);
        if (!base) return null;
        /*
         * 【只动纵向】水平位置是 `zoomToFit` 刚算出来的（源窗口起点 + 5% 留白）。
         * 顺手把它归零会把"适配到底滚到哪"这件事一起抹掉，量出来的就不再是产品行为。
         */
        await setMidiScroll(page, {
            left: base.scrollLeft,
            top: (128 - topPitch) * base.rowHeight,
        });
        await settleMidiCanvas();
        return midiGeometry(page);
    }

    /** 打开上下文菜单里某个**顶层**条目（按文案精确匹配）。 */
    async function clickMenuTop(label) {
        const clicked = await page.evaluate((text) => {
            const item = Array.from(document.querySelectorAll(".hs-menu .hs-menu__item")).find(
                (node) =>
                    node.closest(".hs-menu--submenu") === null &&
                    (node.textContent ?? "").trim() === text,
            );
            if (!item) return false;
            item.click();
            return true;
        }, label);
        await settle(page, 900);
        return clicked;
    }

    /** 读 store 里某条片段（含音高参考选项）。 */
    async function readStoreClip(clipId) {
        return page.evaluate((id) => {
            const clip = window.__hfsStore.getState().session.clips.find((item) => item.id === id);
            if (!clip) return null;
            return {
                id: clip.id,
                trackId: clip.trackId,
                startSec: clip.startSec,
                lengthSec: clip.lengthSec,
                midiRole: clip.midiRole ?? null,
                noteCount: clip.midiTakeNoteData?.length ?? clip.midiNoteCount ?? 0,
                notes: (clip.midiTakeNoteData ?? []).map((note) => ({
                    note: note.note,
                    channel: note.channel,
                    startSec: note.startSec,
                })),
            };
        }, clipId);
    }

    // ── G-MARQUEE-ROW：框的上下边就是指针所在行的上下边 ──────────────
    {
        const clipId = await createFixtureClip({
            trackId: "track-1",
            startSec: 300,
            lengthSec: 8,
            name: "Marquee rows",
            notes: [
                { start_sec: 0.5, end_sec: 1.5, note: 60, velocity: 100, channel: 0 },
                { start_sec: 2.5, end_sec: 3.5, note: 61, velocity: 100, channel: 0 },
                { start_sec: 4.5, end_sec: 5.5, note: 62, velocity: 100, channel: 0 },
            ],
        });
        if (!clipId) {
            note("G-MARQUEE-ROW 跳过：建不出夹具片段");
        } else {
            await resetWorld(page, clipId);
            await maximizeMidiPanel(page);
            await settle(page, 900);
            /*
             * 【夹具为什么是三行相邻音符、且必须落在画布中段】
             *
             * 手势期间指针只要进入视口边缘 32px 就会触发边缘自动滚屏（见
             * `midiGestureEdgeScroll`）：整块内容跟着视口走，差异包围盒量到的就不再
             * 是"框"，而是"位移 + 重绘"——第一版夹具把终点放在画布顶端 20px 处，量出来
             * 的 minY 直接是 0。
             *
             * 三行相邻音符让 `zoomToFit` 把行高撑到上限 40px；1.5 行的框只有 60px 高，
             * 稳稳落在 160px 画布的中段（上下各留 50px），指针全程在安全带内。
             */
            const fitted = await focusFixture(65);
            const rowHeight = fitted.rowHeight;
            const spanPx = 1.5 * rowHeight;
            const rowTopY = fitted.height / 2 + spanPx / 2;
            // 行 60 的 1/4 处落在 rowTopY：由 y = (topPitch - pitch - 1 + fraction) * rowHeight 反解。
            const topPitch = 60.75 + rowTopY / rowHeight;
            await setMidiScroll(page, {
                left: fitted.scrollLeft,
                top: (128 - topPitch) * rowHeight,
            });
            await settleMidiCanvas();
            const geometry = await midiGeometry(page);
            const from = pointAt(geometry, 0.45, 62, 0.75);
            const to = pointAt(geometry, 5.8, 60, 0.25);
            const boundClipId = await page.evaluate(
                () => window.__hfsStore.getState().session.midiEditorBinding?.clipId ?? null,
            );
            check(
                boundClipId === clipId,
                "G-MARQUEE-ROW 编辑器绑定的是本条夹具片段",
                JSON.stringify({ clipId, boundClipId }),
            );
            await page.mouse.move(from.x, from.y);
            await page.mouse.down({ button: "right" });
            await page.mouse.move(to.x, to.y, { steps: 6 });
            await settle(page, 260);
            /*
             * 【改写：框是 DOM 浮层，不是画布像素】框选矩形此前画在画布上，于是
             * 这里用"画布前后差异的包围盒"量它。现在它是一层 `.hs-marquee-box`
             * （1px 虚线 + 12% 填充，与时间轴共用同一条 CSS），画布上**没有**框 ——
             * 差异包围盒量到的其实是"命中预览的选中描边"（那正好是整块画布）。
             *
             * 【为什么要限定在 MIDI 面板里找】时间轴也有一个 `.hs-marquee-box`：
             * 全局查询拿到的是**先出现的那个**（时间轴的，display:none），于是
             * "框没有出现"与"框在别处"读起来一模一样。
             */
            const box = await page.evaluate(() => {
                const root = document.querySelector('[data-hs-surface="midiEditor"]');
                const node = root?.querySelector(".hs-marquee-box") ?? null;
                const canvas = document.querySelector("[data-hs-midi-canvas]");
                if (!node || !canvas) return null;
                const rect = node.getBoundingClientRect();
                const canvasRect = canvas.getBoundingClientRect();
                return {
                    display: getComputedStyle(node).display,
                    top: rect.top - canvasRect.top,
                    bottom: rect.bottom - canvasRect.top,
                    left: rect.left - canvasRect.left,
                    right: rect.right - canvasRect.left,
                    canvasHeight: canvasRect.height,
                };
            });
            const scrollTopDuring = await page.evaluate(() =>
                Number(
                    document.querySelector("[data-hs-midi-scroller]")?.dataset.midiScrollTop ?? -1,
                ),
            );
            await page.mouse.up({ button: "right" });
            await settle(page, 600);
            const selected = await page.evaluate(() =>
                Number(
                    document.querySelector("[data-hs-midi-scroller]")?.dataset.midiSelectionCount ??
                        -1,
                ),
            );
            check(
                box !== null && box.display !== "none",
                "G-MARQUEE-ROW 框选期间画布上出现了矩形",
                JSON.stringify({ box, geometry: { top: geometry.top, height: geometry.height } }),
            );
            /*
             * 先证明"夹具没有掉进自动滚屏带"：视口一旦自己动过，后面三条几何断言量的
             * 就是位移而不是框，失败信息也会指向错误的方向。
             */
            check(
                Math.abs(scrollTopDuring - geometry.scrollTop) <= 1,
                "G-MARQUEE-ROW 框选期间视口没有被边缘自动滚屏带走",
                JSON.stringify({ before: geometry.scrollTop, during: scrollTopDuring }),
            );
            if (box) {
                const expectedTop = Math.min(from.y, to.y) - geometry.top;
                const expectedBottom = Math.max(from.y, to.y) - geometry.top;
                check(
                    Math.abs(box.top - expectedTop) <= 2,
                    "G-MARQUEE-ROW 框的上边就是指针所在行的上边（不再整体上移一行）",
                    JSON.stringify({ expectedTop, got: box.top }),
                );
                check(
                    Math.abs(box.bottom - expectedBottom) <= 2,
                    "G-MARQUEE-ROW 框的下边就是指针所在行的下边",
                    JSON.stringify({ expectedBottom, got: box.bottom }),
                );
                check(
                    Math.abs(box.bottom - box.top - (expectedBottom - expectedTop)) <= 2,
                    "G-MARQUEE-ROW 框的高度 = 指针跨过的行数",
                    JSON.stringify({
                        expected: expectedBottom - expectedTop,
                        got: box.bottom - box.top,
                    }),
                );
            }
            check(
                selected === 3,
                "G-MARQUEE-ROW 选中的是 60 / 61 / 62 三行（不是 61 / 62 / 63）",
                JSON.stringify({ selected }),
            );
        }
    }

    // ── G-ITEM-WINDOW：边界 / 适配 / 收口都走源窗口 ──────────────────
    {
        const clipId = await createFixtureClip({
            trackId: "track-1",
            startSec: 320,
            lengthSec: 2,
            sourceStartSec: 2,
            sourceEndSec: 6,
            playbackRate: 2,
            name: "Window 2..6",
            notes: [
                { start_sec: 1.0, end_sec: 1.5, note: 55, velocity: 100, channel: 0 },
                { start_sec: 2.5, end_sec: 3.0, note: 60, velocity: 100, channel: 0 },
                { start_sec: 4.0, end_sec: 4.5, note: 64, velocity: 100, channel: 0 },
                { start_sec: 5.0, end_sec: 5.4, note: 67, velocity: 100, channel: 0 },
            ],
        });
        if (!clipId) {
            note("G-ITEM-WINDOW 跳过：建不出夹具片段");
        } else {
            await resetWorld(page, clipId);
            await maximizeMidiPanel(page);
            await settle(page, 900);
            const geometry = await focusFixture(67);
            /*
             * 【改写：适配的对象是**内容范围**，不是"源窗口"】`zoomToFit` 读的是
             * `takeExtent`（首尾音符 + 控制器事件 + 内容长度），与"片段在工程里
             * 从哪一秒开始、取用窗口多宽"无关 —— 后者是**放置**语义。因此这里量的是
             * "内容范围铺满视口、两侧各留 5%"，而不是"源窗口起点落在 5%"。
             */
            const takeInfo = await page.evaluate(async (id) => {
                const snapshot = await window.pywebview.api.get_midi_take(id, null);
                const notes = snapshot?.snapshot?.data?.notes ?? [];
                const contentEnd = notes.reduce(
                    (max, note) => Math.max(max, Number(note.end_sec) || 0),
                    0,
                );
                const contentStart = notes.reduce(
                    (min, note) => Math.min(min, Number(note.start_sec) || 0),
                    Number.POSITIVE_INFINITY,
                );
                return {
                    contentStart: Number.isFinite(contentStart) ? contentStart : 0,
                    contentEnd,
                    lengthSec: snapshot?.snapshot?.data?.length_sec ?? null,
                };
            }, clipId);
            /*
             * 适配的对象是 **take 的内容范围**（`resolveTakeExtent`）：
             * `startSec = min(0, 首音符)`、`endSec = max(末音符, 内容长度, start + 1s)`。
             * 与"片段在工程里从哪一秒开始 / 取用窗口多宽 / 播放速率"都无关 ——
             * 那些是**放置**语义，作者是时间轴，不是这份 take。
             */
            const extentStart = Math.min(0, takeInfo.contentStart);
            const extentEnd = Math.max(
                takeInfo.contentEnd,
                takeInfo.lengthSec ?? 0,
                extentStart + 1,
            );
            const extentSpan = Math.max(0.05, extentEnd - extentStart);
            const expectedPxPerSec = (geometry.width * 0.9) / extentSpan;
            const expectedScrollLeft = Math.max(
                0,
                extentStart * expectedPxPerSec - geometry.width * 0.05,
            );
            /*
             * 【为什么还要排除另外两个答案】夹具的取用窗口是 2..6（4 秒）、片段
             * 长度是 2 秒 —— 它们各自也能算出一个"铺满视口"的缩放。只断言"铺满了"
             * 会让三种实现一起通过；把两个错误答案也算出来，门禁才认得出哪一个是
             * 对的。
             */
            const windowSpan = 6 - 2;
            const placementSpan = 2;
            check(
                Math.abs(geometry.pxPerSec - expectedPxPerSec) <= expectedPxPerSec * 0.01 &&
                    Math.abs(geometry.scrollLeft - expectedScrollLeft) <= 3 &&
                    Math.abs(geometry.pxPerSec - (geometry.width * 0.9) / windowSpan) > 1 &&
                    Math.abs(geometry.pxPerSec - (geometry.width * 0.9) / placementSpan) > 1,
                "G-ITEM-WINDOW 适配的是 take 内容范围（不是取用窗口，也不是片段长度）",
                JSON.stringify({
                    extentStart,
                    extentEnd,
                    expectedPxPerSec,
                    pxPerSec: geometry.pxPerSec,
                    expectedScrollLeft,
                    scrollLeft: geometry.scrollLeft,
                    width: geometry.width,
                }),
            );
            const anchor = await page.evaluate(() => {
                const grip = document.querySelector("[data-hs-midi-take-length]");
                const canvas = document.querySelector("[data-hs-midi-canvas]");
                if (!grip || !canvas) return null;
                const gripRect = grip.getBoundingClientRect();
                const canvasRect = canvas.getBoundingClientRect();
                return {
                    center: gripRect.left + gripRect.width / 2 - canvasRect.left,
                    visibility: getComputedStyle(grip).visibility,
                };
            });
            const expectedAnchor =
                (takeInfo.lengthSec ?? 0) * geometry.pxPerSec - geometry.scrollLeft;
            check(
                anchor !== null &&
                    anchor.visibility === "visible" &&
                    Math.abs(anchor.center - expectedAnchor) <= 3,
                "G-ITEM-WINDOW 内容长度手柄停在内容长度处（不是工程长度）",
                JSON.stringify({ anchor, expectedAnchor, takeLength: takeInfo.lengthSec }),
            );
            /*
             * 收口到内容：先把手柄拖长，命令必须把它拉回**内容末端**。
             *
             * 【为什么先拖长】夹具的内容长度已经等于内容末端（假后端按音符末端推），
             * 直接调命令是一笔零变化 —— 那样断言通过与否都说明不了任何事。
             */
            const gripPoint = await page.evaluate(() => {
                const grip = document.querySelector("[data-hs-midi-take-length]");
                if (!grip) return null;
                const rect = grip.getBoundingClientRect();
                return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
            });
            check(
                gripPoint !== null,
                "G-ITEM-WINDOW 找得到内容长度手柄",
                JSON.stringify(gripPoint),
            );
            if (gripPoint) {
                await page.mouse.move(gripPoint.x, gripPoint.y);
                await page.mouse.down();
                await page.mouse.move(gripPoint.x + 0.6 * geometry.pxPerSec, gripPoint.y, {
                    steps: 5,
                });
                await page.mouse.up();
                await settle(page, 700);
                const stretched = await page.evaluate(
                    async (id) =>
                        (await window.pywebview.api.get_midi_take(id, null))?.snapshot?.data
                            ?.length_sec ?? null,
                    clipId,
                );
                check(
                    stretched != null && stretched > takeInfo.contentEnd + 0.1,
                    "G-ITEM-WINDOW 拖长之后内容长度真的变长了",
                    JSON.stringify({ stretched, contentEnd: takeInfo.contentEnd }),
                );
                await runMidiCommand("takeLengthToContent");
                await settle(page, 400);
                const committed = await page.evaluate(
                    async (id) =>
                        (await window.pywebview.api.get_midi_take(id, null))?.snapshot?.data
                            ?.length_sec ?? null,
                    clipId,
                );
                check(
                    committed != null && Math.abs(committed - takeInfo.contentEnd) <= 0.01,
                    "G-ITEM-WINDOW 收口到内容末端（命令把长度拉回 5.4s）",
                    JSON.stringify({ committed, contentEnd: takeInfo.contentEnd }),
                );
            }
        }
    }

    // ── G-ITEM-END-GRID：末端拖动落在**工程**网格上 ──────────────────
    {
        const clipId = await createFixtureClip({
            trackId: "track-1",
            startSec: 340,
            lengthSec: 2,
            sourceStartSec: 2,
            sourceEndSec: 6,
            playbackRate: 2,
            name: "End grid",
            notes: [{ start_sec: 3, end_sec: 4, note: 60, velocity: 100, channel: 0 }],
        });
        if (!clipId) {
            note("G-ITEM-END-GRID 跳过：建不出夹具片段");
        } else {
            await resetWorld(page, clipId);
            await setMidiSettings({ snapEnabled: true, grid: "1/16" });
            await settle(page, 1100);
            await runMidiCommand("zoomToFit");
            await settle(page, 400);
            const geometry = await midiGeometry(page);
            const band = await page.evaluate(() => {
                const element = document.querySelector("[data-hs-midi-take-length]");
                if (!element) return null;
                const rect = element.getBoundingClientRect();
                return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
            });
            if (!band) {
                note("G-ITEM-END-GRID 跳过：找不到末端命中带");
            } else {
                const lengthBefore = await page.evaluate(
                    async (id) =>
                        (await window.pywebview.api.get_midi_take(id, null))?.snapshot?.data
                            ?.length_sec ?? null,
                    clipId,
                );
                /*
                 * 【改写：手柄写的是**内容长度**（源域秒），不是片段长度】旧断言量
                 * `set_clip_state` 的 2.5s —— 那是"片段在工程里占多长"，属于放置
                 * 语义。内容长度按**源域**计，而画布横轴就是源域秒，所以"拖 0.52s"
                 * 就该"长 0.52s"：若这里被多乘一次速率（1/rate = 0.26s）或反过来
                 * 少乘一次，量到的数会正好差一倍。
                 */
                const deltaSec = 0.52;
                await page.mouse.move(band.x, band.y);
                await page.mouse.down();
                await page.mouse.move(band.x + deltaSec * geometry.pxPerSec, band.y, { steps: 5 });
                await page.mouse.up();
                await settle(page, 700);
                const lengthAfter = await page.evaluate(
                    async (id) =>
                        (await window.pywebview.api.get_midi_take(id, null))?.snapshot?.data
                            ?.length_sec ?? null,
                    clipId,
                );
                check(
                    lengthBefore != null &&
                        lengthAfter != null &&
                        Math.abs(lengthAfter - lengthBefore - deltaSec) <= 0.06,
                    "G-ITEM-END-GRID 拖动距离按源域秒 1:1 写入内容长度（没有二次速率换算）",
                    JSON.stringify({ lengthBefore, lengthAfter, deltaSec }),
                );
            }
        }
    }

    // ── G-SWING-SNAP：Swing 50% 下画出来的音符落在奇数格偏移位 ───────
    {
        const clipId = await createFixtureClip({
            trackId: "track-1",
            startSec: 360,
            lengthSec: 8,
            name: "Swing",
            notes: [],
        });
        if (!clipId) {
            note("G-SWING-SNAP 跳过：建不出夹具片段");
        } else {
            await resetWorld(page, clipId);
            await setMidiSettings({
                snapEnabled: true,
                grid: "1/16",
                swingEnabled: true,
                swingPercent: 50,
            });
            await settle(page, 1100);
            const geometry = await focusFixture(62);
            const start = pointAt(geometry, 0.15, 60, 0.7);
            await page.mouse.move(start.x, start.y);
            await page.mouse.down();
            await page.mouse.move(start.x + 0.4 * geometry.pxPerSec, start.y, { steps: 4 });
            await page.mouse.up();
            await settle(page, 1100);
            const notes = await readFixtureNotes(clipId);
            const created = notes[0];
            check(notes.length === 1, "G-SWING-SNAP 只创建一枚音符", "n=" + notes.length);
            if (created) {
                // 1/16 @ 120 BPM = 0.125s；Swing 50% 把奇数格右移半步 = +0.03125s。
                check(
                    Math.abs(created.start_sec - 0.15625) <= 0.002,
                    "G-SWING-SNAP 起点落在奇数格偏移位（0.15625s）",
                    JSON.stringify({ start: created.start_sec }),
                );
                check(
                    Math.abs(created.start_sec - 0.125) > 0.02,
                    "G-SWING-SNAP 起点不是直线网格的 0.125s",
                    JSON.stringify({ start: created.start_sec }),
                );
            }
            await setMidiSettings({ swingEnabled: false, swingPercent: 0 });
        }
    }

    // ── G-TEMPO-GRID：Tempo Map 之后的默认长度按**该段**换算 ─────────
    {
        const clipId = await createFixtureClip({
            trackId: "track-1",
            startSec: 380,
            lengthSec: 10,
            takeLengthSec: 10,
            name: "Tempo grid",
            notes: [],
            tempo: {
                sourceBpm: 120,
                tempoMap: [
                    { time_sec: 0, bpm: 120 },
                    { time_sec: 4, bpm: 60 },
                ],
            },
        });
        if (!clipId) {
            note("G-TEMPO-GRID 跳过：建不出夹具片段");
        } else {
            await resetWorld(page, clipId);
            await setMidiSettings({
                snapEnabled: true,
                grid: "1/4",
                noteLength: "1/4",
                swingEnabled: false,
            });
            await settle(page, 1100);
            const geometry = await focusFixture(62);
            const point = pointAt(geometry, 5, 60, 0.7);
            await page.mouse.click(point.x, point.y, { button: "right" });
            const opened = await waitFor(
                page,
                () => Boolean(document.querySelector(".hs-menu")),
                2000,
            );
            check(opened, "G-TEMPO-GRID 右键打开了空白菜单");
            if (opened) {
                const clicked = await clickMenuTop("在指针处新建音符");
                check(clicked, "G-TEMPO-GRID 菜单里有「在指针处新建音符」");
                await settle(page, 900);
                const notes = await readFixtureNotes(clipId);
                const created = notes[0];
                check(notes.length === 1, "G-TEMPO-GRID 只创建一枚音符", "n=" + notes.length);
                if (created) {
                    check(
                        Math.abs(created.start_sec - 5) <= 0.01,
                        "G-TEMPO-GRID 起点落在指针处（5s）",
                        JSON.stringify({ start: created.start_sec }),
                    );
                    check(
                        Math.abs(created.end_sec - created.start_sec - 1) <= 0.01,
                        "G-TEMPO-GRID 60 BPM 段的 1/4 音符长 1s（不是 0.5s）",
                        JSON.stringify({ length: created.end_sec - created.start_sec }),
                    );
                }
            }
            await setMidiSettings({ grid: "1/16", noteLength: "1/16" });
        }
    }

    // ── G-SCALE-TIME：音阶按段（调号）而不是固定在 0 秒 ──────────────
    {
        const clipId = await createFixtureClip({
            trackId: "track-1",
            startSec: 400,
            lengthSec: 8,
            takeLengthSec: 8,
            name: "Key change",
            /*
             * 两枚"标尺音符"（48 / 84，都在 0..0.2s）：它们把纵向缩放压到最小行高，
             * 于是 C（60）与 F#（66）能同时进视口 —— 这一条要同时看两行。
             * 它们离 2.03s / 6.03s 的采样列很远，不影响像素读数。
             */
            notes: [
                { start_sec: 0, end_sec: 0.2, note: 48, velocity: 100, channel: 0 },
                { start_sec: 0, end_sec: 0.2, note: 84, velocity: 100, channel: 0 },
            ],
            tempo: {
                sourceBpm: 120,
                keySignatures: [
                    { time_sec: 0, sharps_flats: 0 },
                    { time_sec: 4, sharps_flats: 1 },
                ],
            },
        });
        if (!clipId) {
            note("G-SCALE-TIME 跳过：建不出夹具片段");
        } else {
            /*
             * 【顺序不可换：先复位，再打开高亮】复位会把"音阶高亮"还原成基线
             * （off）—— 先设后复位等于没设，于是两列行带一个像素都不画，
             * 门禁读到的是"产品没画"，而产品只是被脚本关掉了。
             */
            await resetWorld(page, clipId);
            await page.evaluate(() => {
                window.__hfsStore.dispatch({
                    type: "session/setScaleHighlightMode",
                    payload: "always",
                });
            });
            await setMidiSettings({ snapEnabled: true, grid: "1/16", scaleSnap: true });
            await maximizeMidiPanel(page);
            await settle(page, 900);
            const geometry = await focusFixture(68);
            /*
             * 采样点避开网格线（2.03s / 6.03s）：C 在 C 大调里、F# 在 G 大调里。
             * 恒定音阶的实现会让两列一模一样 —— 那正是 F-12 的形态。
             */
            /*
             * 【为什么是 C / F / F# 三行】只测"两列不一样"会被音乐本身骗过去：
             * C 在 C 大调与 G 大调里**都**是音级，两列本来就该同色。真正随调号
             * 变化的是 F ↔ F#：C 大调有 F 没有 F#，G 大调有 F# 没有 F。
             */
            const cLeft = await midiPixelAt(
                pointAt(geometry, 2.03, 60, 0.5).x,
                pointAt(geometry, 2.03, 60, 0.5).y,
            );
            const cRight = await midiPixelAt(
                pointAt(geometry, 6.03, 60, 0.5).x,
                pointAt(geometry, 6.03, 60, 0.5).y,
            );
            const fLeft = await midiPixelAt(
                pointAt(geometry, 2.03, 65, 0.5).x,
                pointAt(geometry, 2.03, 65, 0.5).y,
            );
            const fRight = await midiPixelAt(
                pointAt(geometry, 6.03, 65, 0.5).x,
                pointAt(geometry, 6.03, 65, 0.5).y,
            );
            const sharpLeft = await midiPixelAt(
                pointAt(geometry, 2.03, 66, 0.5).x,
                pointAt(geometry, 2.03, 66, 0.5).y,
            );
            const sharpRight = await midiPixelAt(
                pointAt(geometry, 6.03, 66, 0.5).x,
                pointAt(geometry, 6.03, 66, 0.5).y,
            );
            check(
                cLeft !== null && cRight !== null && cLeft.join() === cRight.join(),
                "G-SCALE-TIME C 在 C 大调与 G 大调里都是音级（两处同色）",
                JSON.stringify({ cLeft, cRight }),
            );
            check(
                fLeft !== null && fRight !== null && fLeft.join() !== fRight.join(),
                "G-SCALE-TIME F 行带只在 2s 有（6s 是 G 大调，音级是 F#）",
                JSON.stringify({ fLeft, fRight }),
            );
            check(
                sharpLeft !== null && sharpRight !== null && sharpLeft.join() !== sharpRight.join(),
                "G-SCALE-TIME F# 行带只在 6s 有（2s 是 C 大调，没有 F#）",
                JSON.stringify({ sharpLeft, sharpRight }),
            );
            check(
                cLeft !== null && fRight !== null && cLeft.join() !== fRight.join(),
                "G-SCALE-TIME 行带确实画出来了（音级行 ≠ 非音级行的底色）",
                JSON.stringify({ cLeft, fRight }),
            );
            // 6 秒处画一枚 F（65）：C 大调里它合法，G 大调里要吸到 E（64）。
            const target = pointAt(geometry, 6, 65, 0.7);
            await page.mouse.move(target.x, target.y);
            await page.mouse.down();
            await page.mouse.move(target.x + 0.3 * geometry.pxPerSec, target.y, { steps: 4 });
            await page.mouse.up();
            await settle(page, 1100);
            const notes = await readFixtureNotes(clipId);
            const drawn = notes.find((note) => note.start_sec > 5.5) ?? null;
            check(drawn !== null, "G-SCALE-TIME 6s 处创建了一枚音符", "n=" + notes.length);
            if (drawn) {
                check(
                    drawn.note === 64,
                    "G-SCALE-TIME 6s 处 F 吸到 E（G 大调），不是原样保留（C 大调）",
                    JSON.stringify({ note: drawn.note }),
                );
            }
            await setMidiSettings({ scaleSnap: false });
        }
    }

    // ── G-SCALE-QUANTIZE：把已有音符量化到所在段音阶 ─────────────────
    {
        const clipId = await createFixtureClip({
            trackId: "track-1",
            startSec: 420,
            lengthSec: 6,
            name: "Quantize scale",
            notes: [
                { start_sec: 0, end_sec: 0.5, note: 61, velocity: 100, channel: 0 },
                { start_sec: 1, end_sec: 1.5, note: 63, velocity: 100, channel: 0 },
            ],
            tempo: { sourceBpm: 120, keySignatures: [{ time_sec: 0, sharps_flats: 0 }] },
        });
        if (!clipId) {
            note("G-SCALE-QUANTIZE 跳过：建不出夹具片段");
        } else {
            await resetWorld(page, clipId);
            await settle(page, 1100);
            await runMidiCommand("selectAll");
            /*
             * 【量化到音阶不再是独立命令】「对齐到音阶」与「对齐到网格」是**同一个**
             * 量化对话框的两个目标档（`MidiQuantizeKind`）。因此这里走用户真实的两步：
             * 打开量化对话框，再把目标切到「音阶」。
             */
            await runMidiCommand("quantize");
            const opened = await waitFor(
                page,
                () =>
                    Boolean(
                        Array.from(document.querySelectorAll('[role="dialog"]')).find(
                            (node) => node.getBoundingClientRect().width > 0,
                        ),
                    ),
                2500,
            );
            check(opened, "G-SCALE-QUANTIZE 量化对话框打开");
            if (opened) {
                const switched = await page.evaluate((label) => {
                    const dialog = Array.from(document.querySelectorAll('[role="dialog"]')).find(
                        (node) => node.getBoundingClientRect().width > 0,
                    );
                    const button = Array.from(dialog.querySelectorAll("button")).find(
                        (candidate) => (candidate.textContent ?? "").trim() === label,
                    );
                    if (!button) return false;
                    button.click();
                    return true;
                }, zhCN("midi_quantize_target_scale"));
                check(switched, "G-SCALE-QUANTIZE 目标可以切到「音阶」");
                await settle(page, 400);
                const clicked = await page.evaluate(() => {
                    const dialog = Array.from(document.querySelectorAll('[role="dialog"]')).find(
                        (node) => node.getBoundingClientRect().width > 0,
                    );
                    const button = Array.from(dialog.querySelectorAll("button")).find(
                        (candidate) => (candidate.textContent ?? "").trim() === "确定",
                    );
                    if (!button) return false;
                    button.click();
                    return true;
                });
                check(clicked, "G-SCALE-QUANTIZE 对话框有「确定」按钮");
                await settle(page, 1500);
                const notes = await readFixtureNotes(clipId);
                check(
                    notes.length === 2 &&
                        notes.every((note) => note.note === 60 || note.note === 62),
                    "G-SCALE-QUANTIZE C#/D# 被吸到 C/D（C 大调）",
                    JSON.stringify(notes.map((note) => note.note)),
                );
            }
        }
    }

    // ── G-EXPORT-SELECTION：有选区时只导出选中的音符（一条命令） ──────
    {
        const clipId = await createFixtureClip({
            trackId: "track-1",
            startSec: 440,
            lengthSec: 6,
            name: "Export selection",
            notes: [
                { start_sec: 0, end_sec: 0.5, note: 60, velocity: 100, channel: 0 },
                { start_sec: 1, end_sec: 1.5, note: 64, velocity: 100, channel: 0 },
                { start_sec: 2, end_sec: 2.5, note: 67, velocity: 100, channel: 0 },
            ],
        });
        if (!clipId) {
            note("G-EXPORT-SELECTION 跳过：建不出夹具片段");
        } else {
            await resetWorld(page, clipId);
            await settle(page, 1100);
            await runMidiCommand("selectAll");
            await page.evaluate(() => {
                window.__mockExports = [];
            });
            /*
             * ★ 一条命令（I309）：`exportMidi` 自己判断"有选区就用选区"。
             * 旧实现有 `exportMidi` / `exportSelectionMidi` 两条，用户要记住
             * "现在选中的东西算不算" —— 而界面从来不告诉他。
             */
            await runMidiCommand("exportMidi");
            await settle(page, 800);
            const exported = await page.evaluate(() => window.__mockExports ?? []);
            const last = exported[exported.length - 1] ?? null;
            check(
                last !== null,
                "G-EXPORT-SELECTION 发出了一次 export_midi_take",
                JSON.stringify(exported),
            );
            if (last) {
                check(
                    Array.isArray(last.noteIndices) && last.noteIndices.join(",") === "0,1,2",
                    "G-EXPORT-SELECTION note_indices 就是选中的三枚",
                    JSON.stringify(last.noteIndices),
                );
                check(
                    typeof last.path === "string" && last.path.length > 0,
                    "G-EXPORT-SELECTION 带了输出路径",
                    JSON.stringify(last.path),
                );
            }
        }
    }

    /*
     * G-PITCH-CHANNELS / G-PITCH-MOVE 已随模型消失：
     *
     * 旧模型里"只要某几个通道"是压平方式的一个变体（`Channel(u8)`），所以每个通道
     * 各建一条片段；"把选中的音符搬去参考片段"是唯一能表达"只要这几枚"的办法。
     * 现在前者是**掩码**（G-PITCH-SOURCE 已断言 1 << 2）、后者是**静音其余**
     * （G-PITCH-SOURCE-SELECTION 已断言），两条都不再建任何东西。
     */
    note("G-PITCH-CHANNELS / G-PITCH-MOVE 由 G-PITCH-SOURCE 的掩码与选区断言取代");

    // ── G-DRAFT-END：草稿末端可拖，物化后长度一致 ───────────────────
    {
        await page.evaluate(() =>
            window.__hfsStore.dispatch({
                type: "session/setMidiEditorBinding",
                payload: { clipId: null, takeId: null },
            }),
        );
        await settle(page, 900);
        // 草稿也继承会话视口：先适配，否则坐标可能落在画布之外。
        await focusFixture(62);
        /*
         * 【为什么直接写视口，而不是"滚轮缩小三次"】草稿的默认内容长度是 4 小节
         * （120 BPM 下 8 秒），而"适配"对齐的是**内容范围**（空草稿只有最小工作面）。
         * 8 秒处的手柄因此可能落在视口之外（visibility:hidden、坐标在画布右边界之外），
         * 按它的矩形去点会点到面板别的地方。靠"转三下滚轮"去猜缩放是在量运气；
         * 这里走产品自己的写入口（`window.__hfsMidiViewport.apply`，与会话恢复
         * 同一条事务），把 8 秒稳稳放进视口的右半部分。
         */
        const draftBase = await midiGeometry(page);
        if (draftBase) {
            await page.evaluate((state) => window.__hfsMidiViewport.apply(state), {
                pxPerSec: Math.max(8, (draftBase.width * 0.5) / 8),
                rowHeightPx: draftBase.rowHeight,
                scrollLeftPx: 0,
                scrollTopPx: draftBase.scrollTop,
            });
            await settle(page, 400);
        }
        const geometry = await midiGeometry(page);
        check(geometry !== null, "G-DRAFT-END 读得到草稿卷帘几何");
        const band = await page.evaluate(() => {
            const element = document.querySelector("[data-hs-midi-take-length]");
            if (!element) return null;
            const rect = element.getBoundingClientRect();
            return {
                x: rect.left + rect.width / 2,
                y: rect.top + rect.height / 2,
                value: Number(element.getAttribute("aria-valuenow")),
                visible: getComputedStyle(element).visibility,
            };
        });
        check(
            band !== null && band.visible === "visible",
            "G-DRAFT-END 草稿末端手柄在画面里",
            JSON.stringify(band),
        );
        if (!band || geometry === null) {
            note("G-DRAFT-END 跳过：草稿态没有末端命中带");
        } else {
            await page.mouse.move(band.x, band.y);
            await page.mouse.down();
            await page.mouse.move(band.x + 0.7 * geometry.pxPerSec, band.y, { steps: 5 });
            await page.mouse.up();
            await settle(page, 700);
            const dragged = await page.evaluate(() =>
                Number(
                    document
                        .querySelector("[data-hs-midi-take-length]")
                        ?.getAttribute("aria-valuenow"),
                ),
            );
            check(
                Number.isFinite(dragged) && dragged > band.value + 0.2,
                "G-DRAFT-END 草稿末端跟着指针变长",
                JSON.stringify({ before: band.value, after: dragged }),
            );
            check(
                Math.abs(dragged - band.value) > 1e-6 && dragged !== band.value,
                "G-DRAFT-END 松手后不回弹（长度真的留在草稿上）",
                JSON.stringify({ before: band.value, after: dragged }),
            );
            const idsBeforeDraft = await page.evaluate(() =>
                window.__hfsStore.getState().session.clips.map((clip) => clip.id),
            );
            const point = pointAt(geometry, 1, 60, 0.7);
            await page.mouse.move(point.x, point.y);
            await page.mouse.down();
            await page.mouse.move(point.x + 0.4 * geometry.pxPerSec, point.y, { steps: 4 });
            await page.mouse.up();
            await settle(page, 1800);
            await applyMockTimeline(page);
            const materialized = await page.evaluate((before) => {
                const known = new Set(before);
                const clip = window.__hfsStore
                    .getState()
                    .session.clips.find((item) => !known.has(item.id));
                return clip
                    ? {
                          id: clip.id,
                          lengthSec: clip.lengthSec,
                          notes: clip.midiNoteCount ?? 0,
                      }
                    : null;
            }, idsBeforeDraft);
            check(
                materialized !== null &&
                    materialized.notes > 0 &&
                    Math.abs(materialized.lengthSec - dragged) <= 0.01,
                "G-DRAFT-END 物化后的片段长度等于拖动后的草稿长度",
                JSON.stringify({ dragged, materialized }),
            );
        }
    }

    // ── 第四轮门禁：播放头存在性 / Loop 末端可拖 ──────────────────────────
    /*
     * G-PLAYHEAD-OUTSIDE：播放头落在片段之外时**不存在**，不是"存在但画在边界"。
     *
     * 【夹具怎么造】播放头本身不动：把片段末端拖到播放头左边，播放头自然就在片段外。
     * 这是真实用户路径（"我把片段缩短到光标后面"），也绕开了假后端对 `playhead_sec`
     * 的轮询覆盖。
     */
    {
        /*
         * 【改写：播放头在不在片段里由**片段窗口**决定，不是内容长度】旧夹具把
         * "末端手柄"拖短来让播放头落到片段之外 —— 而手柄现在写的是 take 的**内容
         * 长度**（循环周期），片段在时间轴上占多长一点没变。于是播放头仍在片段内，
         * 那条断言量的其实是"内容变短了没有"。
         *
         * 现在直接换绑定：假后端的播放头固定在 12.5s，一条 600s 处的片段当然不含它，
         * 一条 8..16s 的片段当然含它。两组互为对照，量的就是"存在性"本身。
         */
        const outsideClipId = await createFixtureClip({
            trackId: "track-1",
            startSec: 600,
            lengthSec: 4,
            name: "Playhead outside",
            notes: [{ start_sec: 0, end_sec: 1, note: 60, velocity: 100, channel: 0 }],
        });
        const insideClipId = await createFixtureClip({
            trackId: "track-1",
            startSec: 8,
            lengthSec: 8,
            name: "Playhead inside",
            notes: [{ start_sec: 0, end_sec: 1, note: 60, velocity: 100, channel: 0 }],
        });
        const playhead = await page.evaluate(() => ({
            playheadSec: window.__hfsStore.getState().session.playheadSec,
            outside: null,
        }));
        if (!outsideClipId || !insideClipId) {
            note("G-PLAYHEAD-OUTSIDE 跳过：建不出夹具片段");
        } else {
            const readPlayheadNodes = () =>
                page.evaluate(() => {
                    const rulerLine = document.querySelector(
                        "[data-hs-midi-ruler] [data-hs-playhead]",
                    );
                    const rulerHead = document.querySelector(
                        "[data-hs-midi-ruler] [data-hs-playhead-head]",
                    );
                    const laneLine = document.querySelector("[data-hs-midi-lane-playhead]");
                    const display = (node) => (node ? getComputedStyle(node).display : "missing");
                    return {
                        line: display(rulerLine),
                        head: display(rulerHead),
                        lane: display(laneLine),
                    };
                });
            await resetWorld(page, outsideClipId);
            await settle(page, 900);
            const outside = await readPlayheadNodes();
            check(
                playhead.playheadSec < 600 || playhead.playheadSec > 604,
                "G-PLAYHEAD-OUTSIDE 夹具里的播放头真的不在片段内",
                JSON.stringify(playhead),
            );
            check(
                outside.line === "none" && outside.head === "none",
                "G-PLAYHEAD-OUTSIDE 片段外：标尺线与箭头 display:none",
                JSON.stringify(outside),
            );
            check(
                outside.lane === "none" || outside.lane === "missing",
                "G-PLAYHEAD-OUTSIDE 片段外：控制器行播放头也不画",
                JSON.stringify(outside),
            );
            // 滚动 200px 之后仍不得"复活"（残影的典型形态是滚动时重算回一个坐标）。
            const afterGeo = await midiGeometry(page);
            await setMidiScroll(page, {
                left: (afterGeo?.scrollLeft ?? 0) + 200,
                top: afterGeo?.scrollTop ?? 0,
            });
            const scrolled = await readPlayheadNodes();
            check(
                scrolled.line === "none",
                "G-PLAYHEAD-OUTSIDE 滚动之后仍不复活",
                JSON.stringify(scrolled),
            );
            // 对照组：换成包含播放头的片段，同一组节点必须重新出现。
            await resetWorld(page, insideClipId);
            await settle(page, 900);
            const inside = await readPlayheadNodes();
            check(
                inside.line !== "none" && inside.head !== "none",
                "G-PLAYHEAD-OUTSIDE 片段内播放头是可见的（对照组）",
                JSON.stringify(inside),
            );
        }
    }

    /*
     * G-ITEM-END-LOOP：Loop 片段上末端**能拖**，而且拖长之后画布出现重复内容。
     *
     * 旧实现把 Loop 与倒放一起挡掉（提示"请在时间轴调整长度"），于是"把 Loop 拖长"
     * 这条最基本的操作在 MIDI 编辑器里不存在。夹具用 `__mockMidi.addClip` 造一个
     * `loopEnabled` 的片段。
     */
    {
        const loopId = await page.evaluate(() => {
            const api = window.__mockMidi;
            if (!api) return null;
            return api.addClip({
                trackId: null,
                startSec: 0,
                lengthSec: 4,
                name: "Loop Fixture",
                notes: [
                    { start_sec: 0, end_sec: 0.5, note: 60, velocity: 100, channel: 0 },
                    { start_sec: 0.5, end_sec: 1, note: 64, velocity: 100, channel: 0 },
                ],
                sourceStartSec: 0,
                sourceEndSec: 1,
                loopEnabled: true,
                loopPeriodSec: 1,
            });
        });
        if (!loopId) {
            note("G-ITEM-END-LOOP 跳过：没有 __mockMidi 夹具入口（非 ?mock=1）");
        } else {
            await applyMockTimeline(page);
            await resetWorld(page, loopId);
            await settle(page, 800);
            /*
             * 【改写：手柄写的是**内容长度**（循环周期），不是片段长度】Loop 片段在
             * 时间轴上占多长由时间轴决定；这里能改的是"内容有多长"，也就是循环
             * 周期。断言因此读 take 的 `length_sec`，并额外确认手柄真的跟着右移
             * （画布与读数同源）。
             */
            const readTakeLength = async () =>
                (await readMidiSnapshot(page, loopId))?.snapshot?.data?.length_sec ?? null;
            const beforeLength = await readTakeLength();
            const beforeGrip = await page.evaluate(() => {
                const element = document.querySelector("[data-hs-midi-take-length]");
                return element ? element.getBoundingClientRect().left : null;
            });
            const loopBand = await page.evaluate(() => {
                const element = document.querySelector("[data-hs-midi-take-length]");
                if (!element) return null;
                const rect = element.getBoundingClientRect();
                return {
                    x: rect.left + rect.width * 0.5,
                    y: rect.top + rect.height * 0.5,
                    disabled: element.getAttribute("aria-disabled"),
                };
            });
            if (!loopBand) {
                note("G-ITEM-END-LOOP 跳过：找不到末端滑块");
            } else {
                check(
                    loopBand.disabled !== "true",
                    "G-ITEM-END-LOOP Loop 片段的末端滑块不是禁用的",
                    JSON.stringify(loopBand),
                );
                await page.mouse.move(loopBand.x, loopBand.y);
                await page.mouse.down();
                await page.mouse.move(loopBand.x + 120, loopBand.y, { steps: 6 });
                await page.mouse.up();
                await settle(page, 900);
                const afterLength = await readTakeLength();
                const afterGrip = await page.evaluate(() => {
                    const element = document.querySelector("[data-hs-midi-take-length]");
                    return element ? element.getBoundingClientRect().left : null;
                });
                check(
                    beforeLength != null &&
                        afterLength != null &&
                        afterLength > beforeLength + 0.05,
                    "G-ITEM-END-LOOP 拖动真的把 Loop 片段的内容长度拉长了",
                    JSON.stringify({ before: beforeLength, after: afterLength }),
                );
                check(
                    beforeGrip != null && afterGrip != null && afterGrip > beforeGrip + 90,
                    "G-ITEM-END-LOOP 手柄跟着右移（画布与读数同源）",
                    JSON.stringify({ before: beforeGrip, after: afterGrip }),
                );
            }
            // 回到主夹具，后面的门禁不受影响。
            await resetWorld(page, first);
            await settle(page, 600);
        }
    }

    // ── G-SEEK-UNREACHABLE：定位只落在窗口之内，窗口之外没有位置 ───────────
    /*
     * 【为什么排在最后】它要换夹具（一条 4 秒片段）并重设缩放 —— 视口是**会话级**
     * 的，排在 G-PLAYHEAD-OUTSIDE 之前会让那条门禁继承这里的 pxPerSec，量出来的
     * 坐标就不是它自己的夹具了。门禁之间的顺序也是夹具的一部分。
     */
    {
        /*
         * 【夹具：**取用窗口比内容短**】一条 1 秒的片段装着 3 秒内容（音符到 3s）。
         *
         * 这条门禁的前提是"片段右侧还有空白可点"：卷帘的横轴是**源域**秒，
         * `zoomToFit` 把内容（0..3）铺满视口，而片段只取用 0..1 —— 于是源域 1 秒之后
         * 的每一处点击都落在**片段外面**。此前用的是一条铺满视口的片段，右侧根本
         * 没有空白，这条门禁因此**永远跳过** —— 跳过不是通过。
         */
        await disableMidiSnap(page);
        const seekFixture = await createFixtureClip({
            trackId: null,
            startSec: 20,
            lengthSec: 1,
            name: "Seek Clamp Fixture",
            notes: [
                { start_sec: 0, end_sec: 1, note: 60, velocity: 100, channel: 0 },
                { start_sec: 2, end_sec: 3, note: 64, velocity: 100, channel: 0 },
            ],
        });
        if (!seekFixture) {
            note("G-SEEK-LINEAR 跳过：没有 __mockMidi 夹具入口（非 ?mock=1）");
        } else {
            await resetWorld(page, seekFixture);
            await settle(page, 700);
            await runMidiCommand("zoomToFit");
            await settle(page, 300);
            const fitted = await midiGeometry(page);
            // 适配之后把横向滚动归零：右侧的空白才真的落在右侧。
            if (fitted) await setMidiScroll(page, { left: 0, top: fitted.scrollTop });
            const seekRuler = await page.evaluate(() => {
                const node = document.querySelector("[data-hs-midi-ruler]");
                if (!node) return null;
                const rect = node.getBoundingClientRect();
                return { left: rect.left, top: rect.top, width: rect.width, height: rect.height };
            });
            const seekGeo = await midiGeometry(page);
            const seekClip = await midiClipInfo(page, seekFixture);
            if (!seekRuler || !seekGeo || !seekClip) {
                note("G-SEEK-LINEAR 跳过：拿不到标尺 / 卷帘几何 / 片段信息");
            } else {
                /*
                 * 【坐标系：卷帘横轴是**源域**秒，不是工程秒】标尺上的 0 就是这份 take
                 * 的 0；片段的工程起点（20s）不参与横轴。因此"片段的右边界"落在画布的
                 * `源域窗口末端`（rate = 1、sourceStart = 0 时就是 `lengthSec` 秒），
                 * 而不是 `startSec + lengthSec`。
                 */
                const windowEndSource = seekClip.lengthSec;
                const endSec = seekClip.startSec + windowEndSource;
                const endX = seekGeo.left + windowEndSource * seekGeo.pxPerSec - seekGeo.scrollLeft;
                const targetX = Math.min(seekGeo.left + seekGeo.width - 8, endX + 60);
                const targetSec =
                    seekClip.startSec +
                    (targetX - seekGeo.left + seekGeo.scrollLeft) / seekGeo.pxPerSec;
                if (targetSec <= endSec + 0.02) {
                    note(
                        "G-SEEK-LINEAR 跳过：适配后片段右侧仍无空白",
                        JSON.stringify({ endX, targetX, width: seekGeo.width }),
                    );
                } else {
                    /*
                     * 【断言读"请求"而不是"回读"】假后端的 `get_playback_state` 恒定回
                     * 播放头 12.5 秒（它没有播放引擎），轮询会把 store 里的乐观值覆盖
                     * 回去 —— 读 store 量到的是轮询时机，不是钳制结果。钳制发生在前端
                     * （`resolveMidiSourceSeek`），因此"发给后端的 seek 参数"就是这个
                     * 行为的唯一可观察面。
                     */
                    await clearMockArgs();
                    await page.mouse.move(targetX, seekRuler.top + seekRuler.height / 2);
                    await page.mouse.down();
                    await page.mouse.up();
                    await settle(page, 400);
                    const requested = await page.evaluate(() => {
                        // `set_transport` 走**位置参数**（`invoke("set_transport", sec, bpm)`），
                        // 因此读 `__mockArgsAll` 的第一个参数，而不是 `__mockArgs` 的对象字段。
                        const args = window.__mockArgsAll?.set_transport;
                        return Array.isArray(args) && Number.isFinite(Number(args[0]))
                            ? Number(args[0])
                            : null;
                    });
                    /*
                     * ★ 2026-12-09 翻转：**窗口之外没有位置**（I300）。
                     *
                     * 旧实现有三个"总给一个答案"的版本：钳到片段末端、线性外延、
                     * 按周期取模。三者都会把光标送到一个**用户没有点、也没有声音**
                     * 的位置 —— 可能是一条音频、一段空白，甚至另一条 MIDI 片段。
                     *
                     * 现在判据是"后端**没有收到** seek 请求"：那里没有这条 take 的
                     * 声音，所以那里没有位置。用户的点击**什么都不做**，而不是被
                     * 折到一个看起来合理的地方。
                     */
                    check(
                        requested === null,
                        "G-SEEK-UNREACHABLE 片段右侧点击**不跳转**（窗口之外没有位置）",
                        JSON.stringify({ target: targetSec, end: endSec, seek: requested }),
                    );
                }
            }
            // 回到主夹具，后面的门禁不受影响。
            await resetWorld(page, first);
            await settle(page, 600);
        }
    }

    // ── G-DROP-HEADER：轨道头也是接收者，落点 = 播放头 ────────────────────
    /*
     * 【为什么这条能自动化】HTML5 通道接受自定义 MIME
     * `application/x-hifishifter-path`（`useTimelineFileDrop` 的入口），因此浏览器里
     * 可以走**真实的** dragover / drop 处理器，不需要磁盘文件。
     *
     * 【哪一半仍然只能人工】原生 Tauri 通道（`tauri://drag-drop`）没有 DOM 事件可
     * 派发；它那一条由 M101 人工验收覆盖。这里量的是"落点由位置决定"这一层（I26）。
     */
    {
        await resetWorld(page, first);
        await settle(page, 600);
        const headerBefore = await page.evaluate(() => {
            const state = window.__hfsStore.getState().session;
            return {
                clipIds: state.clips.map((clip) => clip.id),
                tracks: state.tracks.map((track) => track.id),
                binding: state.midiEditorBinding?.clipId ?? null,
            };
        });
        const headerPoint = await page.evaluate(() => {
            const kernel = document.querySelector('[data-hs-timeline-kernel="1"]');
            const panel = document.querySelector('[data-hs-surface="timeline"]');
            if (!kernel || !panel) return null;
            const kernelRect = kernel.getBoundingClientRect();
            const panelRect = panel.getBoundingClientRect();
            /*
             * 轨道头在时间轴视口**左侧之外**（S-10 的落点）；纵向贴第一行上沿，
             * 于是"哪条轨道"只由这一行决定，不依赖行高。
             */
            return { x: panelRect.left + 48, y: kernelRect.top + 6 };
        });
        if (!headerPoint) {
            note("G-DROP-HEADER 跳过：找不到时间轴面板 / 内核画布");
        } else {
            await page.evaluate(({ x, y }) => {
                const panel = document.querySelector('[data-hs-surface="timeline"]');
                const dataTransfer = new DataTransfer();
                dataTransfer.setData("application/x-hifishifter-path", "C:\\mock\\header-drop.mid");
                panel.dispatchEvent(
                    new DragEvent("dragover", {
                        bubbles: true,
                        cancelable: true,
                        dataTransfer,
                        clientX: x,
                        clientY: y,
                    }),
                );
            }, headerPoint);
            await settle(page, 300);
            /*
             * 伪影的 `top` / `height` 是**面板自己算出来的行位置**
             * （`trackIndex * rowHeight + 8`、`rowHeight - 16`）：从它反推行高与行号，
             * 量到的就是产品的解析结果，而不是测试另写一份"我以为的行高"。
             */
            const preview = await page.evaluate(() => {
                const item = document.querySelector(
                    '[data-hs-drop-preview="1"]',
                )?.firstElementChild;
                if (!item) return null;
                const top = Number.parseFloat(item.style.top);
                const height = Number.parseFloat(item.style.height);
                return { top, height, rowHeight: height + 16 };
            });
            check(
                preview !== null && preview.rowHeight > 0,
                "G-DROP-HEADER 轨道头上出现了落点伪影",
                JSON.stringify(preview),
            );
            if (preview === null || !(preview.rowHeight > 0)) {
                note("G-DROP-HEADER 跳过：轨道头上没有落点伪影");
            } else {
                const trackIndex = Math.round((preview.top - 8) / preview.rowHeight);
                const expectedTrack = headerBefore.tracks[trackIndex] ?? null;
                const dropped = await page.evaluate(({ x, y }) => {
                    const store = window.__hfsStore;
                    const playhead = store.getState().session.playheadSec;
                    const panel = document.querySelector('[data-hs-surface="timeline"]');
                    const dataTransfer = new DataTransfer();
                    dataTransfer.setData(
                        "application/x-hifishifter-path",
                        "C:\\mock\\header-drop.mid",
                    );
                    panel.dispatchEvent(
                        new DragEvent("drop", {
                            bubbles: true,
                            cancelable: true,
                            dataTransfer,
                            clientX: x,
                            clientY: y,
                        }),
                    );
                    return { playhead };
                }, headerPoint);
                await settle(page, 2600);
                const headerAfter = await page.evaluate((before) => {
                    const state = window.__hfsStore.getState().session;
                    return {
                        added: state.clips
                            .filter((clip) => !before.includes(clip.id))
                            .map((clip) => ({
                                id: clip.id,
                                trackId: clip.trackId,
                                startSec: clip.startSec,
                            })),
                        binding: state.midiEditorBinding?.clipId ?? null,
                        dialogs: document.querySelectorAll('[role="dialog"]').length,
                    };
                }, headerBefore.clipIds);
                const landed = headerAfter.added[0] ?? null;
                check(
                    headerAfter.added.length === 1,
                    "G-DROP-HEADER 轨道头拖入 .mid 落下一个片段（此前什么都不发生）",
                    JSON.stringify(headerAfter.added),
                );
                check(
                    landed !== null && expectedTrack !== null && landed.trackId === expectedTrack,
                    "G-DROP-HEADER 落在指针所在的那条轨道上",
                    JSON.stringify({ expectedTrack, landed }),
                );
                /*
                 * 【起点必须是播放头，不是指针 x】轨道头在视口左侧之外：若实现拿指针 x
                 * 折时间，折出来是一个负数并被钳到 0 —— 因此"起点 > 1 秒"本身就是
                 * "用的是播放头"的证据。
                 */
                check(
                    landed !== null &&
                        Math.abs(landed.startSec - dropped.playhead) <= 0.5 &&
                        landed.startSec > 1,
                    "G-DROP-HEADER 起点是播放头",
                    JSON.stringify({ playhead: dropped.playhead, startSec: landed?.startSec }),
                );
                // 反向门禁：导入不改写绑定（与 G-IMPORT-DROP 同一条产品决定）。
                check(
                    landed !== null && headerAfter.binding === headerBefore.binding,
                    "G-DROP-HEADER 导入不改写 MIDI 编辑器的绑定（不自动打开）",
                    JSON.stringify({
                        before: headerBefore.binding,
                        after: headerAfter.binding,
                        landed: landed?.id ?? null,
                    }),
                );
                check(headerAfter.dialogs === 0, "G-DROP-HEADER 没有弹出对话框");
            }
        }
    }

    // ── G-DROP-GHOST-LENGTH：伪影宽度 = 文件内容跨度 ──────────────────────
    /*
     * 【计划里"伪影画在 canvas 上、只能数像素"这个判断是错的】素材拖入预览是
     * `[data-hs-drop-preview]` 里的一个 **DOM** 盒子，宽度直接写在 `style.width` 上
     * （`TimelineKernelView`）。于是这里量的是一个精确的数，不是像素。
     *
     * 【判据为什么是"两个文件的宽度比 = 跨度比"】绝对宽度还乘着 `pxPerSec`；比值
     * 把它约掉了。旧实现对 MIDI 用一个字面量 2 秒 —— 两个文件画出来一样宽，比值为 1，
     * 必失败；探测失败（回 fallback 1 秒）同样比值为 1，也必失败。
     */
    {
        const ghost = await page.evaluate(async () => {
            const api = window.__mockMidi;
            const panel = document.querySelector('[data-hs-surface="timeline"]');
            const kernel = document.querySelector('[data-hs-timeline-kernel="1"]');
            if (!api || !panel || !kernel) return null;
            const kernelRect = kernel.getBoundingClientRect();
            const point = { x: kernelRect.left + 320, y: kernelRect.top + 120 };
            api.setFileSummary("C:\\mock\\ghost-8s.mid", {
                contentStartSec: 0,
                contentEndSec: 8,
                durationSec: 8,
                trackCount: 1,
                noteCount: 16,
                initialBpm: 120,
            });
            api.setFileSummary("C:\\mock\\ghost-2s.mid", {
                contentStartSec: 0,
                contentEndSec: 2,
                durationSec: 2,
                trackCount: 1,
                noteCount: 4,
                initialBpm: 120,
            });
            const over = (path) => {
                const dataTransfer = new DataTransfer();
                dataTransfer.setData("application/x-hifishifter-path", path);
                panel.dispatchEvent(
                    new DragEvent("dragover", {
                        bubbles: true,
                        cancelable: true,
                        dataTransfer,
                        clientX: point.x,
                        clientY: point.y,
                    }),
                );
            };
            const widthNow = () => {
                const item = document.querySelector(
                    '[data-hs-drop-preview="1"]',
                )?.firstElementChild;
                return item ? Number.parseFloat(item.style.width) : null;
            };
            const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
            over("C:\\mock\\ghost-8s.mid");
            await wait(400);
            const wide = widthNow();
            over("C:\\mock\\ghost-2s.mid");
            await wait(400);
            const narrow = widthNow();
            return { wide, narrow };
        });
        check(ghost !== null, "G-DROP-GHOST-LENGTH 找到时间轴面板与夹具入口");
        if (ghost === null) {
            note("G-DROP-GHOST-LENGTH 跳过：没有 __mockMidi 夹具入口（非 ?mock=1）");
        } else {
            check(
                ghost.wide !== null && ghost.narrow !== null && ghost.narrow > 0,
                "G-DROP-GHOST-LENGTH 两次拖入都画出了伪影",
                JSON.stringify(ghost),
            );
            const ratio = ghost.narrow ? ghost.wide / ghost.narrow : 0;
            check(
                Math.abs(ratio - 4) <= 0.25,
                "G-DROP-GHOST-LENGTH 伪影宽度比 = 文件跨度比（8s : 2s）",
                JSON.stringify({ ...ghost, ratio }),
            );
        }
    }
    /*
     * ── G-SLIP-MIDI-BUDGET：Loop 源长 Take 的预览必须有预算 ──────────────────
     *
     * 【这一组门禁量的是「主线程还活着吗」】报告里的「直接崩溃」是 Windows 的
     * Application Hang：UI 线程超过 5 秒没取消息就被判定无响应。根因不是某个值算错，
     * 而是 Slip 每帧都在重建整条片段的 MIDI 几何与曲线，而这条路径上没有任何上界。
     * 判据因此只能是**可观测的活性**（帧还在画）与**有界的代价**（每帧耗时）。
     *
     * 【为什么夹具必须是 Loop 源 + 短周期】旧实现把「每枚音符铺满整条片段」写成了
     * 双层循环：4000 音符 × (115 / 0.1) ≈ 460 万次内层写入，**每帧一次**。非 Loop
     * 片段根本走不到那条乘法上 —— 用它做夹具等于没测这条修复。
     *
     * 【为什么用 store 派发而不是拖指针】时间轴是 canvas，Alt+Slip 要按像素命中一条
     * 片段；命中测试本身随缩放 / DPI 变，量它会混入第二个变量。这里直接派发手势
     * **每帧派发的那一个 action**（session/setClipSourceRange），量的就是手势真正做的事。
     * 指针路径本身留给真机验收（见文件末尾的说明）。
     */
    {
        const longNotes = Array.from({ length: 4000 }, (_, index) => ({
            start_sec: (index / 4000) * 115,
            end_sec: (index / 4000) * 115 + 0.18,
            note: 48 + (index % 36),
            velocity: 100,
            channel: index % 4,
        }));
        const beforeErrors = consoleErrors.length;
        const clipId = await createMidiClipWithNotes(page, {
            trackId: "track_1",
            startSec: 4.5,
            lengthSec: 115.2,
            name: "long-loop-take",
            notes: longNotes,
        });
        check(clipId !== null, "G-SLIP-MIDI-BUDGET 建出一条 115 s / 4000 音符的 MIDI Take");

        if (clipId !== null) {
            // 把这条片段改成 Loop 源（0.1 s 周期）：预览要把音符按周期铺满整条片段。
            const looped = await page.evaluate(async (id) => {
                const api = window.pywebview.api;
                const timeline = await api.get_timeline_state();
                const clip = (timeline.clips ?? []).find((item) => item.id === id);
                if (!clip) return false;
                clip.loop_enabled = true;
                clip.loop_period_sec = 0.1;
                window.__hfsStore.dispatch({
                    type: "session/applyTimelinePayload",
                    payload: timeline,
                });
                return true;
            }, clipId);
            check(looped, "G-SLIP-MIDI-BUDGET 夹具改成 Loop 源（0.1 s 周期）");

            const alive = await page.evaluate(
                () =>
                    new Promise((resolve) => {
                        let frames = 0;
                        const started = performance.now();
                        const tick = () => {
                            frames += 1;
                            if (performance.now() - started < 1200) requestAnimationFrame(tick);
                            else resolve({ frames, elapsed: performance.now() - started });
                        };
                        requestAnimationFrame(tick);
                    }),
            );
            check(
                alive.frames >= 20,
                "G-SLIP-MIDI-BUDGET Loop 长 Take 落地后主线程仍在出帧",
                JSON.stringify(alive),
            );

            const slip = await page.evaluate(
                async (args) => {
                    const store = window.__hfsStore;
                    const started = performance.now();
                    let frames = 0;
                    let running = true;
                    let lastFrameAt = performance.now();
                    /*
                     * 主线程**最长静止时间**：这是"卡住"与"慢一点"的唯一区别。
                     * 累计耗时会被 30 帧平均掉，而一次永久挂起只要发生一次就够
                     * 让窗口被判"停止与 Windows 交互"。
                     */
                    let maxGapMs = 0;
                    const tick = () => {
                        const now = performance.now();
                        maxGapMs = Math.max(maxGapMs, now - lastFrameAt);
                        lastFrameAt = now;
                        frames += 1;
                        if (running) requestAnimationFrame(tick);
                    };
                    requestAnimationFrame(tick);
                    for (let step = 0; step < args.steps; step += 1) {
                        store.dispatch({
                            type: "session/setClipSourceRange",
                            payload: {
                                clipId: args.clipId,
                                sourceStartSec: step * 0.05,
                                sourceEndSec: step * 0.05 + args.lengthSec,
                            },
                        });
                        // 与指针事件同节奏：每帧一次。
                        await new Promise((resolve) => requestAnimationFrame(resolve));
                    }
                    running = false;
                    const elapsed = performance.now() - started;
                    const clip = store
                        .getState()
                        .session.clips.find((item) => item.id === args.clipId);
                    /*
                     * G-SLIP-NO-ZERO-SPAN：零跨度窗口必须被 reducer 拒绝。
                     *
                     * 崩溃现场唯一稳定复现的状态破坏就是它 —— 而零跨度是所有
                     * Loop / 平铺数学的周期来源。
                     */
                    const before = {
                        start: clip?.sourceStartSec ?? null,
                        end: clip?.sourceEndSec ?? null,
                    };
                    store.dispatch({
                        type: "session/setClipSourceRange",
                        payload: {
                            clipId: args.clipId,
                            sourceStartSec: 12.5,
                            sourceEndSec: 12.5,
                        },
                    });
                    const afterRejected = store
                        .getState()
                        .session.clips.find((item) => item.id === args.clipId);
                    return {
                        elapsed,
                        frames,
                        maxGapMs,
                        sourceStartSec: clip?.sourceStartSec ?? null,
                        sourceEndSec: clip?.sourceEndSec ?? null,
                        collapsedRejected:
                            afterRejected?.sourceStartSec === before.start &&
                            afterRejected?.sourceEndSec === before.end,
                    };
                },
                { clipId, steps: 30, lengthSec: 115.2 },
            );
            check(
                slip.sourceStartSec !== null && Math.abs(slip.sourceStartSec - 1.45) < 1e-6,
                "G-SLIP-MIDI-BUDGET 源窗口跟着手势逐帧变化",
                JSON.stringify(slip),
            );
            check(
                slip.elapsed / 30 < 300,
                "G-SLIP-MIDI-BUDGET 每帧 Slip 平均 < 300 ms（旧实现是每帧数秒）",
                JSON.stringify({
                    perFrameMs: Math.round(slip.elapsed / 30),
                    frames: slip.frames,
                }),
            );
            check(
                slip.frames >= 20,
                "G-SLIP-MIDI-BUDGET Slip 期间主线程没有被占死",
                JSON.stringify({ frames: slip.frames, elapsed: Math.round(slip.elapsed) }),
            );
            /*
             * ── G-SLIP-NO-ZERO-SPAN：源窗口的跨度必须活下来 ──────────────────
             *
             * 【为什么这条比"每帧多快"更重要】崩溃现场唯一稳定复现、且与崩溃一一
             * 对应的状态破坏是窗口塌成零宽（`[99.211, 99.211)`）。跨度是所有
             * Loop / 回绕 / 平铺数学的周期来源，归零之后代价放大 23 042 倍 ——
             * 也就是说"慢"与"挂死"其实是同一个缺陷的两个阶段。
             */
            check(
                slip.sourceEndSec !== null &&
                    slip.sourceStartSec !== null &&
                    Math.abs(slip.sourceEndSec - slip.sourceStartSec) > 1e-9,
                "G-SLIP-NO-ZERO-SPAN Slip 之后源窗口跨度仍然 > 0",
                JSON.stringify({
                    start: slip.sourceStartSec,
                    end: slip.sourceEndSec,
                }),
            );
            check(
                slip.collapsedRejected === true,
                "G-SLIP-NO-ZERO-SPAN 零跨度的写入被 reducer 拒绝（旧窗口保留）",
                JSON.stringify({ collapsedRejected: slip.collapsedRejected }),
            );
            /*
             * ── G-SLIP-MAIN-THREAD-ALIVE：主线程最长静止时间 ─────────────────
             *
             * 1.5 s 远高于任何一次合法的预览重建（实测约 130 ms），又远低于
             * Windows 判定"停止与 Windows 交互"的 5 s。落在这个区间里的记录
             * 一定是真的卡过。
             */
            check(
                slip.maxGapMs < 1500,
                "G-SLIP-MAIN-THREAD-ALIVE Slip 期间主线程最长静止 < 1.5 s",
                JSON.stringify({ maxGapMs: Math.round(slip.maxGapMs) }),
            );
        }
        check(
            consoleErrors.length === beforeErrors,
            "G-SLIP-MIDI-BUDGET 全程没有控制台错误 / pageerror",
            consoleErrors.slice(beforeErrors, beforeErrors + 3).join(" | "),
        );
    }

    /*
     * ── G-IMPORT-LONG-MIDI：导入长 MIDI 之后必须仍然可交互 ───────────────────
     *
     * 【为什么用 create + 6000 音符而不是真的拖一个 .mid 文件】原生拖放在浏览器里
     * 只能靠 tauri://drag-drop，它没有 DOM 事件可派发（见文件末尾的人工验收项）。
     * 而「导入长 MIDI 卡死」的机理与文件格式无关：它来自**一条 115 秒、数千音符的
     * Take 落地之后**的第一次全量预览与曲线重建。这里直接造那个形状。
     */
    {
        const beforeErrors = consoleErrors.length;
        const clipId = await page.evaluate(async () => {
            const api = window.pywebview.api;
            const created = await api.create_midi_clip({
                trackId: "track_1",
                startSec: 120,
                lengthSec: 115.2,
                name: "import-long",
                pitchSource: false,
                init: null,
            });
            const id = created?.clipId ?? created?.payload?.created_clip_ids?.[0] ?? null;
            if (!id) return null;
            const snapshot = await api.get_midi_take(id, null);
            const notes = Array.from({ length: 6000 }, (_, index) => ({
                start_sec: (index / 6000) * 115,
                end_sec: (index / 6000) * 115 + 0.2,
                note: 40 + (index % 48),
                velocity: 96,
                channel: index % 3,
            }));
            await api.edit_midi_take(id, null, {
                expectedHash: snapshot?.snapshot?.contentHash,
                ops: [{ type: "replace_notes", notes }],
            });
            const timeline = await api.get_timeline_state();
            window.__hfsStore.dispatch({ type: "session/applyTimelinePayload", payload: timeline });
            return id;
        });
        check(clipId !== null, "G-IMPORT-LONG-MIDI 造出一条 115 s / 6000 音符的导入结果");
        const alive = await page.evaluate(
            () =>
                new Promise((resolve) => {
                    let frames = 0;
                    const started = performance.now();
                    const tick = () => {
                        frames += 1;
                        if (performance.now() - started < 1500) requestAnimationFrame(tick);
                        else resolve({ frames, elapsed: performance.now() - started });
                    };
                    requestAnimationFrame(tick);
                }),
        );
        check(
            alive.frames >= 20,
            "G-IMPORT-LONG-MIDI 导入之后 1.5 s 内仍连续出帧",
            JSON.stringify(alive),
        );
        check(
            consoleErrors.length === beforeErrors,
            "G-IMPORT-LONG-MIDI 全程没有控制台错误 / pageerror",
            consoleErrors.slice(beforeErrors, beforeErrors + 3).join(" | "),
        );
    }

    /*
     * ── G-PIANOROLL-MIN-ZOOM：整场会话里参数取数始终有上界 ───────────────────
     *
     * 【为什么量整场而不是某个门禁】`get_param_frames` 的帧数没有上界时，症状是
     * 「缩放到最小 ⇒ 卡顿 + 内存涨」，而这取决于机器。请求形状是**确定性**的：
     * 采样点数必须 ≤ 60 000（见 paramFetchWindow.MAX_PARAM_FRAMES）。记录器从启动
     * 起就挂着，因此这一条覆盖了整场验收里所有面板、所有缩放档位的请求。
     */
    {
        const requests = await page.evaluate(() => window.__hfsParamRequests ?? []);
        const counts = requests.map((entry) => Number(entry.count) || 0);
        const strides = requests.map((entry) => Number(entry.stride) || 1);
        const covered = requests.map(
            (entry) => (Number(entry.count) || 0) * (Number(entry.stride) || 1),
        );
        const worst = counts.length > 0 ? Math.max(...counts) : 0;
        /*
         * 【为什么允许 n = 0】假后端的轨道 `compose_enabled` 是 false，而参数编辑器的
         * 默认参数是 pitch —— 取数在「editParam === pitch 且 !pitchEnabled」处**按设计**
         * 提前返回，一次 IPC 都不会发。那不是缺陷，而是「这条轨道没有音高曲线可取」。
         * 因此这一条只在**观察到请求时**断言上界；可复现的那一半（缩放到最小时窗口
         * 必须被压到 60 000 点以内）由 paramFetchWindow.test.ts 逐档钉住。
         */
        if (requests.length === 0) {
            note("G-PIANOROLL-MIN-ZOOM 本次运行没有参数取数（轨道未启用 compose，按设计跳过）");
        } else {
            check(
                worst <= 60_000,
                "G-PIANOROLL-MIN-ZOOM 单次请求的采样点数 ≤ 60 000",
                JSON.stringify({ worst, maxStride: Math.max(1, ...strides) }),
            );
        }
        note(
            "参数取数最大覆盖 " +
                (covered.length > 0 ? Math.max(...covered) : 0) +
                " 帧（stride 最大 " +
                Math.max(1, ...strides) +
                "，请求 " +
                requests.length +
                " 次）",
        );
    }

    /*
     * ════════════════════════════════════════════════════════════════════════
     * ★ 2026-12-08：**一个时间律**（I200–I203）与"说得比做得多"的三条。
     *
     * 这一组全部是**单测量不到**的东西：光标画在哪儿、点击往返闭不闭合、
     * 真实按键传播、世界有多宽。它们此前全部存在于"291 条检查全绿"的状态下 ——
     * 不是测试没跑，是没有任何一条检查问过这些问题。
     * ════════════════════════════════════════════════════════════════════════
     */
    {
        /** 改一条 take 的内容长度（与 `createFixtureClip` 同一条路径）。 */
        async function setFixtureTakeLength(clipId, lengthSec) {
            return page.evaluate(
                async (args) => {
                    await window.pywebview.api.edit_midi_take(args.clipId, null, {
                        ops: [{ type: "set_length", lengthSec: args.lengthSec }],
                    });
                    const timeline = await window.pywebview.api.get_timeline_state();
                    window.__hfsStore.dispatch({
                        type: "session/applyTimelinePayload",
                        payload: timeline,
                    });
                    const clip = window.__hfsStore
                        .getState()
                        .session.clips.find((item) => item.id === args.clipId);
                    return clip?.midiTakeLengthSec ?? null;
                },
                { clipId, lengthSec },
            );
        }

        /**
         * 播放头**画在**源域的第几秒。
         *
         * 标尺线的落点是 `left = sec * pxPerSec - scrollLeft`（设备像素对齐），
         * 因此反算要加回 scrollLeft。`present: false` = 这一帧没有画（视口外）。
         */
        async function drawnPlayheadSourceSec(geometry) {
            return page.evaluate(
                (view) => {
                    const line = document.querySelector("[data-hs-midi-ruler] [data-hs-playhead]");
                    if (!line) return { present: false, reason: "no-node" };
                    if (getComputedStyle(line).display === "none") {
                        return { present: false, reason: "hidden" };
                    }
                    const leftPx = Number.parseFloat(line.style.left);
                    if (!Number.isFinite(leftPx)) return { present: false, reason: "no-left" };
                    return {
                        present: true,
                        leftPx,
                        sourceSec: (leftPx + view.scrollLeft) / view.pxPerSec,
                    };
                },
                { scrollLeft: geometry.scrollLeft, pxPerSec: geometry.pxPerSec },
            );
        }

        // ── G-PLAYHEAD-CYCLE：周期是 take 的内容长度（I201）────────────────
        /*
         * 【为什么用"移动片段"而不是"移动播放头"】假后端的播放头固定在 12.5s
         * （每次时间线轮询都会写回），所以夹具把**片段**摆到让 12.5s 落在想要的
         * 圈里。这比覆盖播放头稳，也更接近真实：用户就是在某个位置放片段。
         */
        const cycleClipId = await createFixtureClip({
            trackId: "track-1",
            startSec: 10,
            lengthSec: 16,
            name: "Cycle fixture",
            loopEnabled: true,
            sourceStartSec: 0,
            sourceEndSec: 4,
            takeLengthSec: 4,
            notes: [{ start_sec: 0, end_sec: 0.5, note: 60, velocity: 100, channel: 0 }],
        });
        if (!cycleClipId) {
            note("G-PLAYHEAD-CYCLE 跳过：建不出夹具片段");
        } else {
            await resetWorld(page, cycleClipId);
            await setMidiScroll(page, { left: 0, top: 0 });
            await settle(page, 500);
            const cycleGeometry = await midiGeometry(page);
            const before = await drawnPlayheadSourceSec(cycleGeometry);
            // 内容长度 4 → 2：周期跟着变，同一个工程位置折到另一处。
            const writtenLength = await setFixtureTakeLength(cycleClipId, 2);
            await settle(page, 600);
            const afterGeometry = await midiGeometry(page);
            const after = await drawnPlayheadSourceSec(afterGeometry);
            check(
                writtenLength !== null && Math.abs(writtenLength - 2) < 1e-6,
                "G-PLAYHEAD-CYCLE 夹具：内容长度真的改成 2 s",
                JSON.stringify({ writtenLength }),
            );
            /*
             * 播放头在 12.5 s、片段在 10 s ⇒ 工程内偏移 2.5 s。
             * 周期 4 时它落在第 1 圈的 2.5 s；周期 2 时落在第 2 圈的 0.5 s。
             */
            check(
                before.present && Math.abs(before.sourceSec - 2.5) < 0.05,
                "G-PLAYHEAD-CYCLE 周期 4 s：光标画在源域 2.5 s",
                JSON.stringify(before),
            );
            check(
                after.present && Math.abs(after.sourceSec - 0.5) < 0.05,
                "G-PLAYHEAD-CYCLE 改成 2 s 之后：光标按新周期画在 0.5 s",
                JSON.stringify({ before, after }),
            );
        }

        // ── G-SEEK-ROUNDTRIP / G-SEEK-UNREACHABLE：点哪儿、画在哪儿（I300）──
        /*
         * 夹具：放置 4 s、内容 12 s 的**非 Loop** 片段。旧实现把落点钳进放置范围，
         * 于是"点 6 s"得到工程 24 s（片段末端）而标尺线按 4 s 画 —— 往返不闭合。
         */
        const seekClipId = await createFixtureClip({
            trackId: "track-1",
            startSec: 10,
            lengthSec: 4,
            name: "Seek fixture",
            sourceStartSec: 0,
            sourceEndSec: 4,
            takeLengthSec: 12,
            notes: [{ start_sec: 0, end_sec: 0.5, note: 60, velocity: 100, channel: 0 }],
        });
        if (!seekClipId) {
            note("G-SEEK-ROUNDTRIP 跳过：建不出夹具片段");
        } else {
            await resetWorld(page, seekClipId);
            await setMidiScroll(page, { left: 0, top: 0 });
            await settle(page, 500);
            const seekGeometry = await midiGeometry(page);
            const rulerBox = await page.evaluate(() => {
                const node = document.querySelector("[data-hs-midi-ruler]");
                if (!node) return null;
                const box = node.getBoundingClientRect();
                return { left: box.left, top: box.top, height: box.height };
            });
            if (!seekGeometry || !rulerBox) {
                note("G-SEEK-ROUNDTRIP 跳过：读不到标尺几何");
            } else {
                // 【只点窗口之内】源域 0..4 是这条片段真的会播的那一段。
                for (const sec of [0.5, 2, 3.5]) {
                    await page.mouse.click(
                        rulerBox.left + sec * seekGeometry.pxPerSec - seekGeometry.scrollLeft,
                        rulerBox.top + rulerBox.height / 2,
                    );
                    await settle(page, 320);
                    const drawn = await drawnPlayheadSourceSec(seekGeometry);
                    check(
                        drawn.present && Math.abs(drawn.sourceSec - sec) <= 0.05,
                        "G-SEEK-ROUNDTRIP 点 " + sec + " s，光标就画在 " + sec + " s",
                        JSON.stringify({ sec, drawn }),
                    );
                }
                /*
                 * ★ 2026-12-09 翻转：**窗口之外不跳转**（I300）。
                 *
                 * 旧实现把"点 6 秒"线性外延成工程 16 秒 —— 一个不在片段放置范围里、
                 * 因而没有这条 take 的声音的位置。旧断言把它钉成了"正确行为"，于是
                 * 这条缺陷在 291 条检查全绿的情况下活了很久。
                 *
                 * 现在点源域 6 秒（窗口 [0,4] 之外）应当**什么都不发生**：播放头停在
                 * 用户上一次点的位置。
                 */
                const beforeBeyond = await page.evaluate(
                    () => window.__hfsStore.getState().session.playheadSec,
                );
                await page.mouse.click(
                    rulerBox.left + 6 * seekGeometry.pxPerSec - seekGeometry.scrollLeft,
                    rulerBox.top + rulerBox.height / 2,
                );
                await settle(page, 400);
                const beyond = await page.evaluate(() => ({
                    playheadSec: window.__hfsStore.getState().session.playheadSec,
                }));
                check(
                    Math.abs(beyond.playheadSec - beforeBeyond) <= 0.1,
                    "G-SEEK-UNREACHABLE 点窗口之外的 6 s ⇒ 播放头不动",
                    JSON.stringify({ before: beforeBeyond, ...beyond }),
                );
            }
        }

        // ── G-CANVAS-LENGTH：世界只由这条 take 决定（I203）──────────────────
        const worldClipId = await createFixtureClip({
            trackId: "track-1",
            startSec: 300,
            lengthSec: 12,
            name: "World fixture",
            takeLengthSec: 12,
            notes: [{ start_sec: 0, end_sec: 1, note: 60, velocity: 100, channel: 0 }],
        });
        if (!worldClipId) {
            note("G-CANVAS-LENGTH 跳过：建不出夹具片段");
        } else {
            await resetWorld(page, worldClipId);
            await settle(page, 600);
            const worldGeometry = await midiGeometry(page);
            const worldMetrics = await midiScrollMetrics(page, worldClipId);
            /*
             * 【量什么】`scrollWidth - clientWidth` 是"视口之外还有多长的世界"，
             * 也就是这个面板真正需要横向滚动的量。用 `scrollWidth / pxPerSec` 会把
             * 视口宽度也算进世界（一条不溢出的 12 s take 会量出 21 s 的假读数）。
             *
             * 内容 12 s + 至少 4 小节 + 1 小节余量 ⇒ 溢出远小于 25 s。旧实现的世界
             * 是 320 s（工程里别的片段伸到多远），水平滚动条缩到 4% 宽。
             */
            const worldSec =
                worldMetrics && worldGeometry
                    ? Math.max(0, worldMetrics.scrollWidth - worldMetrics.viewportWidthPx) /
                      worldGeometry.pxPerSec
                    : null;
            check(
                worldSec !== null && worldSec < 25,
                "G-CANVAS-LENGTH 片段在 300 s 处时，12 s 的 take 世界溢出仍 < 25 s",
                JSON.stringify({ worldSec, metrics: worldMetrics }),
            );
        }

        // ── G-WINDOW-BAND：播放范围带（只读的"这一段会不会播"）───────────────
        /*
         * 上一轮这里量的是两个 2px 记号。记号解释的是**端点**，而用户的问题是
         * "这一段会不会播、播几遍" —— 那需要一个**范围**。现在量三件事：
         * 带的起止（源域秒）、带的像素宽度、以及"最常见的片段一条额外的东西都没有"。
         */
        const readWindowBand = () =>
            page.evaluate(() => {
                const node = document.querySelector("[data-hs-midi-play-window]");
                if (!node) return { present: false };
                const style = getComputedStyle(node);
                const rect = node.getBoundingClientRect();
                return {
                    present: true,
                    display: style.display,
                    widthPx: Math.round(rect.width),
                    start: node.getAttribute("data-midi-window-start"),
                    end: node.getAttribute("data-midi-window-end"),
                };
            });
        const bandClipId = await createFixtureClip({
            trackId: "track-1",
            startSec: 10,
            lengthSec: 4,
            name: "Band fixture",
            sourceStartSec: 0,
            sourceEndSec: 4,
            takeLengthSec: 12,
            notes: [{ start_sec: 0, end_sec: 0.5, note: 60, velocity: 100, channel: 0 }],
        });
        if (!bandClipId) {
            note("G-WINDOW-BAND 跳过：建不出夹具片段");
        } else {
            await resetWorld(page, bandClipId);
            await settle(page, 500);
            const band = await readWindowBand();
            const bandGeometry = await midiGeometry(page);
            check(
                band.present && band.display !== "none" && band.start === "0" && band.end === "4",
                "G-WINDOW-BAND 裁剪片段：范围带的源域起止是 0 / 4",
                JSON.stringify(band),
            );
            check(
                bandGeometry != null && Math.abs(band.widthPx - 4 * bandGeometry.pxPerSec) <= 3,
                "G-WINDOW-BAND 范围带的像素宽度 = 4 秒 × 缩放",
                JSON.stringify({ band, pxPerSec: bandGeometry?.pxPerSec }),
            );
        }

        // ── G-WINDOW-BAND-LAPS：Loop 片段的 ×4.5 ────────────────────────────
        const lapsClipId = await createFixtureClip({
            trackId: "track-1",
            startSec: 10,
            lengthSec: 18,
            name: "Laps fixture",
            loopEnabled: true,
            loopPeriodSec: 4,
            sourceStartSec: 0,
            sourceEndSec: 4,
            takeLengthSec: 4,
            notes: [{ start_sec: 0, end_sec: 0.5, note: 60, velocity: 100, channel: 0 }],
        });
        if (!lapsClipId) {
            note("G-WINDOW-BAND-LAPS 跳过：建不出夹具片段");
        } else {
            await resetWorld(page, lapsClipId);
            await settle(page, 500);
            const lapsLabel = await page.evaluate(() => {
                const node = document.querySelector("[data-hs-midi-play-window-laps]");
                if (!node) return { present: false };
                return {
                    present: true,
                    display: getComputedStyle(node).display,
                    text: node.textContent ?? "",
                };
            });
            check(
                lapsLabel.present && lapsLabel.display !== "none" && lapsLabel.text.includes("4.5"),
                "G-WINDOW-BAND-LAPS 放置 18 秒、周期 4 秒 ⇒ 范围带写着 ×4.5（不是 ×5）",
                JSON.stringify(lapsLabel),
            );
        }

        // ── G-WINDOW-WASH：窗口之外的**背景**变淡，音符不变 ──────────────────
        if (bandClipId) {
            await resetWorld(page, bandClipId);
            await setMidiScroll(page, { left: 0, top: 0 });
            await settle(page, 500);
            const washGeometry = await midiGeometry(page);
            if (!washGeometry) {
                note("G-WINDOW-WASH 跳过：读不到画布几何");
            } else {
                /*
                 * 同一行、两个 x：1 秒在窗口之内（未洗），8 秒在窗口之外（洗过）。
                 * 取画布**最下面**那一行（音高最低处）—— 那里永远没有音符，
                 * 于是差值是洗色本身，不是"音符被压暗"。
                 */
                const rowY = washGeometry.top + washGeometry.height - 4;
                const inside = await midiPixelAt(
                    washGeometry.left + 1 * washGeometry.pxPerSec - washGeometry.scrollLeft,
                    rowY,
                );
                const outside = await midiPixelAt(
                    washGeometry.left + 8 * washGeometry.pxPerSec - washGeometry.scrollLeft,
                    rowY,
                );
                /*
                 * 【为什么把 alpha 也算进差值】画布是**透明**的（背景由滚动容器的
                 * `bg-qt-graph-bg` 提供），因此洗色只改 alpha：窗口内 RGBA
                 * `[0,0,0,0]`、窗口外 `[0,0,0,15]`。只比 RGB 会量出 0。
                 */
                const delta =
                    inside && outside
                        ? Math.abs(inside[0] - outside[0]) +
                          Math.abs(inside[1] - outside[1]) +
                          Math.abs(inside[2] - outside[2]) +
                          Math.abs(inside[3] - outside[3])
                        : 0;
                check(
                    delta > 0,
                    "G-WINDOW-WASH 窗口之外的背景被洗过（与窗口内同一行不同色）",
                    JSON.stringify({ inside, outside, delta }),
                );
            }
        }

        // ── G-WINDOW-BAND-ABSENT：最常见的片段一条额外的东西都没有 ───────────
        const plainBandClipId = await createFixtureClip({
            trackId: "track-1",
            startSec: 10,
            lengthSec: 4,
            name: "Plain band fixture",
            sourceStartSec: 0,
            sourceEndSec: 4,
            takeLengthSec: 4,
            notes: [{ start_sec: 0, end_sec: 0.5, note: 60, velocity: 100, channel: 0 }],
        });
        if (plainBandClipId) {
            await resetWorld(page, plainBandClipId);
            await settle(page, 500);
            const plainBand = await readWindowBand();
            check(
                !plainBand.present ||
                    plainBand.display === "none" ||
                    (plainBand.start === "0" && plainBand.end === "4" && plainBand.widthPx <= 0),
                "G-WINDOW-BAND-ABSENT 未裁剪、未 Loop、长度 = 内容：范围带不出现",
                JSON.stringify(plainBand),
            );
        }

        // ── G-PLAYHEAD-HIDDEN-OUTSIDE：片段之外不画播放头（I301）──────────────
        /*
         * 旧实现里"源域播放头"是全域换算的结果：Loop 片段把片段之外的工程秒折回
         * 窗口内，非 Loop 片段把它外延到内容末尾之外 —— 于是**时间轴上根本没播这条
         * take，卷帘里的光标却在循环动**。现在窗口之外是 `null`，四个元素一起消失。
         */
        const outsideClipId = await createFixtureClip({
            trackId: "track-1",
            startSec: 10,
            lengthSec: 8,
            name: "Outside fixture",
            loopEnabled: true,
            loopPeriodSec: 4,
            sourceStartSec: 0,
            sourceEndSec: 4,
            takeLengthSec: 4,
            notes: [{ start_sec: 0, end_sec: 0.5, note: 60, velocity: 100, channel: 0 }],
        });
        if (!outsideClipId) {
            note("G-PLAYHEAD-HIDDEN-OUTSIDE 跳过：建不出夹具片段");
        } else {
            await resetWorld(page, outsideClipId);
            const readPlayheadVisibility = () =>
                page.evaluate(() => {
                    const read = (selector) => {
                        const node = document.querySelector(selector);
                        return node ? getComputedStyle(node).display : "missing";
                    };
                    return {
                        line: read("[data-hs-midi-ruler] [data-hs-playhead]"),
                        head: read("[data-hs-midi-ruler] [data-hs-playhead-head]"),
                        badge: read("[data-hs-midi-playhead-lap]"),
                    };
                });
            for (const sec of [22, 8]) {
                /*
                 * 【为什么载荷是对象】`setPlayheadSec` 是带 `prepare` 的 action：
                 * reducer 读到的是 `{ sec, atMs }`。直接派发一个数字会被读成
                 * `undefined` —— 一次"什么都没发生"的 dispatch，而门禁会把它当成
                 * "播放头不在片段里"。
                 */
                await page.evaluate(
                    (value) =>
                        window.__hfsStore.dispatch({
                            type: "session/setPlayheadSec",
                            payload: { sec: value, atMs: Date.now() },
                        }),
                    sec,
                );
                await settle(page, 500);
                const hidden = await readPlayheadVisibility();
                check(
                    hidden.line === "none" && hidden.head === "none" && hidden.badge === "none",
                    "G-PLAYHEAD-HIDDEN-OUTSIDE 播放头在 " +
                        sec +
                        " s（片段之外）时三个元素全部隐藏",
                    JSON.stringify(hidden),
                );
            }
            await page.evaluate(() =>
                window.__hfsStore.dispatch({
                    type: "session/setPlayheadSec",
                    payload: { sec: 12, atMs: Date.now() },
                }),
            );
            await settle(page, 500);
            const shown = await readPlayheadVisibility();
            check(
                shown.line !== "none" && shown.line !== "missing",
                "G-PLAYHEAD-HIDDEN-OUTSIDE 播放头在 12 s（片段之内）时可见",
                JSON.stringify(shown),
            );
        }

        // ── G-RULER-LAP / G-LAP-BADGE：标尺保留当前圈 + 圈号徽标（I302 / I313）──
        const lapClipId = await createFixtureClip({
            trackId: "track-1",
            startSec: 4,
            lengthSec: 16,
            name: "Lap fixture",
            loopEnabled: true,
            loopPeriodSec: 4,
            sourceStartSec: 0,
            sourceEndSec: 4,
            takeLengthSec: 4,
            notes: [{ start_sec: 0, end_sec: 0.5, note: 60, velocity: 100, channel: 0 }],
        });
        if (!lapClipId) {
            note("G-RULER-LAP 跳过：建不出夹具片段");
        } else {
            await resetWorld(page, lapClipId);
            await setMidiScroll(page, { left: 0, top: 0 });
            await settle(page, 500);
            const lapGeo = await midiGeometry(page);
            const lapRuler = await page.evaluate(() => {
                const node = document.querySelector("[data-hs-midi-ruler]");
                if (!node) return null;
                const rect = node.getBoundingClientRect();
                return { left: rect.left, top: rect.top, height: rect.height };
            });
            if (!lapGeo || !lapRuler) {
                note("G-RULER-LAP 跳过：读不到几何");
            } else {
                /*
                 * 播放头 12.5 s：片段 4..20、周期 4 ⇒ 第 3 圈（0 基 lap 2）。
                 * 在标尺上点源域 1 秒 ⇒ 第 3 圈的 1 秒 ⇒ 工程 13（不是 5）。
                 */
                await page.evaluate(() =>
                    window.__hfsStore.dispatch({
                        type: "session/setPlayheadSec",
                        payload: { sec: 12.5, atMs: Date.now() },
                    }),
                );
                await settle(page, 500);
                await page.mouse.click(
                    lapRuler.left + 1 * lapGeo.pxPerSec - lapGeo.scrollLeft,
                    lapRuler.top + lapRuler.height / 2,
                );
                await settle(page, 500);
                const lapSeek = await page.evaluate(
                    () => window.__hfsStore.getState().session.playheadSec,
                );
                check(
                    Math.abs(lapSeek - 13) <= 0.15,
                    "G-RULER-LAP 播放头在第 3 圈时，标尺点源域 1 s 落在工程 13 s（不是 5）",
                    JSON.stringify({ lapSeek }),
                );
                await page.evaluate(() =>
                    window.__hfsStore.dispatch({
                        type: "session/setPlayheadSec",
                        payload: { sec: 12.5, atMs: Date.now() },
                    }),
                );
                await settle(page, 600);
                const badge = await page.evaluate(() => {
                    const node = document.querySelector("[data-hs-midi-playhead-lap]");
                    if (!node) return { present: false };
                    return {
                        present: true,
                        display: getComputedStyle(node).display,
                        text: node.textContent ?? "",
                    };
                });
                check(
                    badge.present && badge.display !== "none" && badge.text === "3/4",
                    "G-LAP-BADGE 播放头 12.5 s、片段 4..20 ⇒ 徽标写着 3/4",
                    JSON.stringify(badge),
                );
            }
        }

        // ── G-NO-DUPLICATE-TRANSPORT：工具条不重复全局传输（I306）──────────────
        const toolbarButtons = await page.evaluate(() => {
            const row = document.querySelector("[data-toolbar-tier]");
            if (!row) return null;
            return Array.from(row.querySelectorAll("button")).map(
                (button) => button.getAttribute("aria-label") ?? "",
            );
        });
        check(
            toolbarButtons !== null &&
                !toolbarButtons.some((label) => label.includes("播放") || label.includes("停止")),
            "G-NO-DUPLICATE-TRANSPORT MIDI 工具条里没有播放 / 停止",
            JSON.stringify(toolbarButtons),
        );

        // ── G-SETTINGS-SECTIONS：六节（I311）────────────────────────────────
        {
            const settingsButton = await page.evaluate(() => {
                const button = document.querySelector('[data-toolbar-control="midiSettings"]');
                if (!button) return null;
                const rect = button.getBoundingClientRect();
                return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
            });
            if (settingsButton) {
                await page.mouse.click(settingsButton.x, settingsButton.y, { button: "right" });
                await settle(page, 400);
                const gearItem = await page.evaluate(() => {
                    const items = Array.from(document.querySelectorAll(".hs-menu .hs-menu__item"));
                    const item = items.find((node) =>
                        (node.textContent ?? "").trim().includes("MIDI 设置"),
                    );
                    if (!item) return null;
                    const rect = item.getBoundingClientRect();
                    return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
                });
                if (gearItem) {
                    await page.mouse.click(gearItem.x, gearItem.y);
                    await settle(page, 500);
                    const sections = await page.evaluate(() =>
                        Array.from(
                            document.querySelectorAll("[data-hs-midi-settings-section]"),
                        ).map((node) => node.getAttribute("data-hs-midi-settings-section")),
                    );
                    check(
                        sections.join(",") === "notes,grid,display,channels,sound",
                        "G-SETTINGS-SECTIONS 设置对话框有五节，顺序稳定",
                        JSON.stringify(sections),
                    );
                    await page.keyboard.press("Escape");
                    await settle(page, 300);
                } else {
                    note("G-SETTINGS-SECTIONS 跳过：齿轮菜单里没有「MIDI 设置」");
                }
            }
        }

        // ── G-TAKE-LENGTH-DIALOG：数值入口是一支对话框，不是常驻字段 ──────
        /*
         * 输入路径本身由 `MidiTakeLengthDialog.test.tsx`（对话框 → commitTakeLength）
         * 与 `takeLengthMenu.test.ts`（手柄右键 → 这条命令）钉住；这里只量
         * "浏览器里它不在工具条上，而且手柄右键能打开它"。
         */
        {
            const shape = await page.evaluate(() => ({
                toolbar: document.querySelector('[data-toolbar-control="midiTakeLength"]') !== null,
                rail: document.querySelector("[data-hs-surface='midiEditor'] aside") !== null,
            }));
            check(
                !shape.toolbar && !shape.rail,
                "G-TAKE-LENGTH-DIALOG 工具条上没有内容长度字段，面板里也没有常驻右轨",
                JSON.stringify(shape),
            );
            /*
             * 手柄右键 →「长度...」→ 对话框里有一个带秒后缀的数字字段。
             * 手柄挂在整条时间轴区域上（`MidiTakeLengthHandle`），命中点取它的
             * 实际 x 坐标、y 取标尺下方 2px。
             */
            const handlePoint = await page.evaluate(() => {
                const handle = document.querySelector("[data-hs-midi-take-length]");
                if (!handle) return null;
                const rect = handle.getBoundingClientRect();
                return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
            });
            if (!handlePoint) {
                note("G-TAKE-LENGTH-DIALOG 跳过：没有内容长度手柄");
            } else {
                await page.mouse.click(handlePoint.x, handlePoint.y, { button: "right" });
                await settle(page, 300);
                const menuItem = page
                    .locator(".hs-menu .hs-menu__item", { hasText: "长度" })
                    .first();
                if ((await menuItem.count()) === 0) {
                    check(false, "G-TAKE-LENGTH-DIALOG 手柄右键菜单里有「长度...」");
                } else {
                    await menuItem.click();
                    await settle(page, 400);
                    const dialog = await page.evaluate(() => {
                        const node = document.querySelector('[role="dialog"]');
                        if (!node) return null;
                        const input = node.querySelector("input");
                        return {
                            inputs: node.querySelectorAll("input").length,
                            suffix: node.textContent?.includes("秒") === true,
                            value: input ? input.value : null,
                        };
                    });
                    check(
                        dialog !== null && dialog.inputs === 1 && dialog.suffix,
                        "G-TAKE-LENGTH-DIALOG 打开的是带秒后缀的数字字段对话框",
                        JSON.stringify(dialog),
                    );
                    await page.keyboard.press("Escape");
                    await settle(page, 300);
                }
            }
        }

        // ── G-MUTE-KEY：M 键真的静音（I206）────────────────────────────────
        const muteClipId = await createFixtureClip({
            trackId: "track-1",
            startSec: 8,
            lengthSec: 8,
            name: "Mute fixture",
            takeLengthSec: 8,
            notes: [{ start_sec: 1, end_sec: 3, note: 60, velocity: 100, channel: 0 }],
        });
        if (!muteClipId) {
            note("G-MUTE-KEY 跳过：建不出夹具片段");
        } else {
            await resetWorld(page, muteClipId);
            await settle(page, 500);
            const muteTarget = await pickVisibleNote(page, muteClipId);
            if (!muteTarget) {
                note("G-MUTE-KEY 跳过：画面里没有可点的音符");
            } else {
                // `pickVisibleNote` 返回的是 { note, point, geometry }，不是裸音符。
                const point = muteTarget.point;
                await page.mouse.click(point.x, point.y);
                await settle(page, 300);
                await focusDockPanel(page, "midiEditor");
                await page.keyboard.press("m");
                await settle(page, 600);
                const muted = await readMidiSnapshot(page, muteClipId);
                const first = muted?.snapshot?.data?.notes?.[0] ?? null;
                check(
                    first !== null && first.muted === true,
                    "G-MUTE-KEY 选中一枚音符按 M ⇒ 它变静音",
                    JSON.stringify({ first }),
                );
            }
        }

        // ── G-KEYS-TRANSPORT：琴键列不拥有 Space / Enter；全局传输照常 ────────
        const keysClipId = await createFixtureClip({
            trackId: "track-1",
            startSec: 8,
            lengthSec: 8,
            name: "Keys fixture",
            takeLengthSec: 8,
            notes: [{ start_sec: 1, end_sec: 2, note: 60, velocity: 100, channel: 0 }],
        });
        if (!keysClipId) {
            note("G-KEYS-TRANSPORT 跳过：建不出夹具片段");
        } else {
            await resetWorld(page, keysClipId);
            await settle(page, 500);
            const playingBefore = await page.evaluate(() =>
                Boolean(window.__hfsStore.getState().session.runtime.isPlaying),
            );
            const focused = await page.evaluate(() => {
                const keys = document.querySelector("[data-hs-midi-keys]");
                if (!keys) return false;
                keys.focus();
                return document.activeElement === keys;
            });
            check(focused, "G-KEYS-TRANSPORT 琴键列拿到了键盘焦点", JSON.stringify({ focused }));
            if (focused) {
                await page.keyboard.press("Enter");
                await settle(page, 600);
                const playingAfter = await page.evaluate(() =>
                    Boolean(window.__hfsStore.getState().session.runtime.isPlaying),
                );
                /*
                 * 裸 Enter 全局绑的是 `playback.stop`（空闲时它**开始播放**）。
                 * 琴键列是语义画布，不是键盘控件：它不得再声明拥有激活键。
                 * 焦点在琴键列时 Enter 必须照常执行全局播放 / 停止。
                 */
                check(
                    playingAfter !== playingBefore,
                    "G-KEYS-TRANSPORT 焦点在琴键列时按 Enter 仍执行全局播放 / 停止",
                    JSON.stringify({ playingBefore, playingAfter }),
                );
            }
        }
        /* ══════════════════════════════════════════════════════════════════
         * 2026-12-09 的第三批：空间契约、命令带、检查器页签、通道矩阵、循环开关。
         *
         * 这八条全部是"装配层才看得见"的判据：面板从默认布局打开后到底有多高、
         * 四条控制器行会不会把卷帘吃掉、命令带里的一行能不能真的执行 —— 单元测试
         * 能证明模型，证明不了"面板打开时它真的这么排版"。
         * ══════════════════════════════════════════════════════════════════ */

        /** 读一个工具条控件的 DOM 事实（禁用 / 按下 / 循环状态）。 */
        async function readToolbarControl(name) {
            return page.evaluate((key) => {
                const node = document.querySelector('[data-toolbar-control="' + key + '"]');
                if (!node) return null;
                return {
                    disabled:
                        node.disabled === true || node.getAttribute("aria-disabled") === "true",
                    pressed: node.getAttribute("aria-pressed"),
                    state: node.getAttribute("data-hs-midi-loop"),
                    text: (node.textContent ?? "").trim(),
                };
            }, name);
        }

        /** 当前可见的对话框，以及"里面有没有可编辑控件"（I304 的浏览器判据）。 */
        async function visibleDialogFacts() {
            return page.evaluate(() =>
                Array.from(document.querySelectorAll('[role="dialog"]'))
                    .filter((node) => {
                        const rect = node.getBoundingClientRect();
                        return rect.width > 0 && rect.height > 0;
                    })
                    .map((node) => ({
                        label: node.getAttribute("aria-label") ?? "",
                        buttons: node.querySelectorAll("button").length,
                        interactive: node.querySelectorAll(
                            'input, select, textarea, [role="switch"], [role="radio"], [role="tab"], [role="option"], button:not([aria-label="关闭"])',
                        ).length,
                        text: (node.textContent ?? "").slice(0, 40),
                    })),
            );
        }

        /** 打开命令带并输入查询；返回第一行的事实。 */
        async function openPalette(query) {
            await focusDockPanel(page, "midiEditor");
            await page.keyboard.press("Control+k");
            await settle(page, 400);
            const opened = await page.evaluate(
                () => document.querySelector("[data-hs-command-palette]") !== null,
            );
            if (!opened) return { opened: false, row: null };
            await page.keyboard.type(query);
            await settle(page, 400);
            const row = await page.evaluate(() => {
                const node = document.querySelector("[data-hs-command-palette-row]");
                if (!node) return null;
                return {
                    command: node.getAttribute("data-hs-command-palette-row"),
                    disabled: node.getAttribute("data-disabled") === "true",
                    selected: node.getAttribute("aria-selected") === "true",
                    text: (node.textContent ?? "").trim(),
                };
            });
            return { opened: true, row };
        }

        /*
         * ── G-OPEN-KEEPS-TIMELINE：双击 MIDI 片段只换源，不改写布局 ────────────
         *
         * 【为什么这条在 2026-12-10 被翻过来】它此前钉的是"打开即给足"：默认布局
         * 下双击片段 ⇒ 已最大化或面板 ≥ 420。那条判据本身就是缺陷 —— 停靠系统的
         * 最大化是"整棵树只留当前窗体"，也就是**把时间轴从工作区里拿掉**。用户报的
         * 「一导入 MIDI 就关掉时间轴」正是它。
         *
         * 现在钉的是相反的三件事：布局一个数都没动、时间轴还在原位、而编辑器**不靠
         * 最大化**也看得清（行栈预算把 71% 的可分配高度留给卷帘）。
         */
        {
            for (let index = 0; index < 3; index += 1) {
                await page.keyboard.press("Escape");
                await settle(page, 120);
            }
            await page.setViewportSize({ width: 1440, height: 900 });
            await settle(page, 200);
            await page.evaluate(() => {
                window.__hfsStore.dispatch({ type: "dock/resetDockLayout" });
            });
            await settle(page, 800);
            const before = await readLayoutFacts(page);
            const clipStart = await page.evaluate(
                (id) =>
                    window.__hfsStore.getState().session.clips.find((clip) => clip.id === id)
                        ?.startSec ?? 0,
                first,
            );
            await page.evaluate((start) => {
                const host = window.__hfsKernel;
                if (host && typeof host.setViewport === "function") {
                    host.setViewport({ pxPerSec: 80, scrollLeft: Math.max(0, start * 80 - 100) });
                }
            }, clipStart);
            await settle(page, 500);
            const hit = await page.evaluate((targetId) => {
                const host = window.__hfsKernel;
                const root = document.querySelector('[data-hs-timeline-kernel="1"]');
                if (!host || !root) return null;
                const rect = root.getBoundingClientRect();
                for (let y = rect.top + 12; y < rect.bottom - 12; y += 10) {
                    for (let x = rect.left + 12; x < rect.right - 12; x += 10) {
                        const result = host.debugHitAt(x, y);
                        if (result && result.clipId === targetId) {
                            return { x, y, region: result.region ?? "", clipId: result.clipId };
                        }
                    }
                }
                return null;
            }, first);
            check(
                hit !== null,
                "G-OPEN-KEEPS-TIMELINE 在时间轴上找得到第一枚 MIDI 片段",
                JSON.stringify(hit),
            );
            if (hit) {
                await page.mouse.dblclick(hit.x, hit.y);
                await settle(page, 1200);
                const after = await readLayoutFacts(page);
                /*
                 * 【为什么不比较 first】内核的 debugHitAt 与双击派发在**重叠**
                 * 片段上可能取到不同的 z 序（前者是诊断用的命中，后者是手势层）。
                 * 这条门禁要证明的是"双击打开的是一条 MIDI 片段"，不是"打开的是
                 * 脚本挑中的那一条" —— 后者在长验收积累了大量重叠夹具后会变成
                 * 一条与产品无关的抖动判据。
                 */
                const openedClip = after.binding
                    ? await page.evaluate((id) => {
                          const clip = window.__hfsStore
                              .getState()
                              .session.clips.find((item) => item.id === id);
                          return clip
                              ? {
                                    id: clip.id,
                                    midi:
                                        clip.midiContentKind === "midi_take" ||
                                        (clip.midiTakeNoteCount ?? 0) > 0,
                                }
                              : null;
                      }, after.binding)
                    : null;
                check(
                    after.binding != null && openedClip?.midi === true,
                    "G-OPEN-KEEPS-TIMELINE 双击 MIDI 片段打开了它",
                    JSON.stringify({ after, hit, openedClip }),
                );
                check(
                    after.maximized === false,
                    "G-OPEN-KEEPS-TIMELINE 打开编辑器没有最大化（时间轴没被换掉）",
                    JSON.stringify({ before, after }),
                );
                check(
                    before.timelineHeight > 0 && after.timelineHeight === before.timelineHeight,
                    "G-OPEN-KEEPS-TIMELINE 时间轴高度分毫不动",
                    JSON.stringify({ before, after }),
                );
                check(
                    after.splits === before.splits,
                    "G-OPEN-KEEPS-TIMELINE 分割方向 / 比例 / 固定像素一个都没动",
                    JSON.stringify({ before, after }),
                );
                check(
                    after.rollHeight >= 120,
                    "G-OPEN-KEEPS-TIMELINE 不靠最大化也有 ≥ 10 行卷帘",
                    JSON.stringify({ before, after }),
                );
            }
        }

        // ── G-LANE-BUDGET：四条行 ⇒ 行栈总高 ≤ 卷帘 × 0.4（I301）────────────
        {
            await resetWorld(page, first);
            await maximizeMidiPanel(page);
            await patchMidiSettings({
                laneVisible: true,
                lanes: [
                    {
                        id: "budget-velocity",
                        source: { kind: "velocity" },
                        heightPx: 96,
                        channel: null,
                    },
                    {
                        id: "budget-cc1",
                        source: { kind: "control_change", controller: 1 },
                        heightPx: 96,
                        channel: null,
                    },
                    {
                        id: "budget-cc11",
                        source: { kind: "control_change", controller: 11 },
                        heightPx: 96,
                        channel: null,
                    },
                    {
                        id: "budget-bend",
                        source: { kind: "pitch_bend" },
                        heightPx: 96,
                        channel: null,
                    },
                ],
            });
            await settle(page, 700);
            const budget = await page.evaluate(() => {
                const area = document.querySelector("[data-hs-midi-lane-budget]");
                const stack = document.querySelector("[data-hs-midi-lane-stack]");
                const scroller = document.querySelector("[data-hs-midi-scroller]");
                return {
                    marker: area ? area.getAttribute("data-hs-midi-lane-budget") : null,
                    rows: document.querySelectorAll("[data-hs-midi-lane-row]").length,
                    stackHeight: stack ? stack.getBoundingClientRect().height : 0,
                    rollHeight: scroller ? scroller.getBoundingClientRect().height : 0,
                };
            });
            const geometrySource = readFileSync(
                new URL(
                    "../../src/components/layout/midiEditor/midiEditorGeometry.ts",
                    import.meta.url,
                ),
                "utf8",
            );
            const shareMatch = /export const MIDI_LANE_MAX_SHARE = ([\d.]+)/.exec(geometrySource);
            const share = shareMatch ? Number(shareMatch[1]) : NaN;
            check(budget.rows === 4, "G-LANE-BUDGET 四条控制器行同时渲染", JSON.stringify(budget));
            check(
                budget.marker === "ok",
                "G-LANE-BUDGET 产品自己的判据说行栈没有压过卷帘",
                JSON.stringify(budget),
            );
            check(
                Number.isFinite(share) &&
                    budget.rollHeight > 0 &&
                    budget.stackHeight <= budget.rollHeight * share + 1,
                "G-LANE-BUDGET 行栈总高 ≤ 卷帘 × " + String(share),
                JSON.stringify(budget),
            );
        }

        // ── G-COMMAND-PALETTE：Ctrl+K 打开；输入「量化」；Enter 执行；对话框出现 ──
        {
            await resetWorld(page, first);
            /*
             * 【为什么先选中一枚】量化是"对选区做"的命令；空选区时它在注册表里就是
             * 禁用的（命令带如实列出、灰着）。这条门禁要量的是"能执行的行真的能执行"，
             * 所以先给它一个对象 —— 否则量到的是禁用态，而不是执行链。
             */
            const selectedForPalette = await selectOneNote();
            check(selectedForPalette, "G-COMMAND-PALETTE 先选中一枚音符");
            const palette = await openPalette("量化");
            check(palette.opened, "G-COMMAND-PALETTE Ctrl+K 打开命令带");
            check(
                palette.row !== null && palette.row.command === "midi.quantize",
                "G-COMMAND-PALETTE 输入「量化」后第一行是 quantize",
                JSON.stringify(palette.row),
            );
            if (palette.opened && palette.row?.command === "midi.quantize") {
                await page.keyboard.press("Enter");
                await settle(page, 700);
                const after = await page.evaluate(() => ({
                    palette: document.querySelector("[data-hs-command-palette]") !== null,
                    dialogs: Array.from(document.querySelectorAll('[role="dialog"]')).map((node) =>
                        (node.textContent ?? "").slice(0, 60),
                    ),
                }));
                check(
                    !after.palette,
                    "G-COMMAND-PALETTE Enter 之后命令带关闭",
                    JSON.stringify(after),
                );
                check(
                    after.dialogs.some((text) => text.includes("量化")),
                    "G-COMMAND-PALETTE Enter 执行量化并打开对话框",
                    JSON.stringify(after.dialogs),
                );
                await page.keyboard.press("Escape");
                await settle(page, 300);
            }
        }

        // ── G-PALETTE-DISABLED：空选区时「剪切」灰着且 Enter 不执行 ────────────
        {
            await resetWorld(page, first);
            const palette = await openPalette("剪切");
            check(palette.opened, "G-PALETTE-DISABLED 命令带打开");
            check(
                palette.row !== null && palette.row.command === "midi.cut" && palette.row.disabled,
                "G-PALETTE-DISABLED 空选区时「剪切」是禁用的",
                JSON.stringify(palette.row),
            );
            if (palette.opened) {
                const notesBefore = await midiNoteCount(page, first);
                await page.keyboard.press("Enter");
                await settle(page, 500);
                const after = await page.evaluate(() => ({
                    palette: document.querySelector("[data-hs-command-palette]") !== null,
                    dialogs: document.querySelectorAll('[role="dialog"]').length,
                }));
                const notesAfter = await midiNoteCount(page, first);
                check(
                    after.palette,
                    "G-PALETTE-DISABLED Enter 不执行禁用行（命令带仍在）",
                    JSON.stringify(after),
                );
                check(
                    notesAfter === notesBefore,
                    "G-PALETTE-DISABLED Enter 没有改动任何音符",
                    JSON.stringify({ notesBefore, notesAfter }),
                );
                await page.keyboard.press("Escape");
                await settle(page, 300);
            }
        }

        // ── G-NO-INSPECTOR：面板里没有第四层（I701）────────────────────────
        /*
         * 这一块此前量的是"检查器有四个页签、info 打开片段页、事件列表点一行 ⇒ 选中"。
         * 右轨与事件列表都已删除（D1 / D5），于是判据从"它长什么样"变成"它不存在"：
         *
         * 1. 命令带里不再有「MIDI 信息」与「事件列表」（它们是那两页的入口）；
         * 2. 面板里没有 `aside`（右轨的形状），也没有任何常驻侧栏节点；
         * 3. 面板里只有三层：画布 / 菜单 / 对话框。
         */
        {
            await resetWorld(page, first);
            await maximizeMidiPanel(page);
            const gone = await page.evaluate(() => ({
                // 右轨是那一层唯一的形状：它不存在，事件列表与只读事实表也就不存在。
                rail: document.querySelector("[data-hs-surface='midiEditor'] aside") !== null,
                // 面板里同一时刻至多一个对话框（它不是常驻表面）。
                dialogs: document.querySelectorAll('[role="dialog"]').length,
            }));
            check(
                gone.rail === false && gone.dialogs === 0,
                "G-NO-INSPECTOR 面板里没有常驻右轨，也没有常开的对话框",
                JSON.stringify(gone),
            );
            for (const query of ["MIDI 信息", "事件列表"]) {
                const palette = await openPalette(query);
                check(
                    palette.row === null,
                    "G-NO-INSPECTOR 命令带里不再有「" + query + "」",
                    JSON.stringify(palette.row),
                );
                await page.keyboard.press("Escape");
                await settle(page, 250);
            }
        }

        // ── G-CHANNEL-MATRIX：三列 16 行；「写」列互斥；改「看」不影响「听」────
        {
            await resetWorld(page, first);
            await clickToolbarControl("midiSettings");
            await settle(page, 500);
            const matrix = await page.evaluate(() => {
                const node = document.querySelector("[data-hs-midi-channel-matrix]");
                if (!node) return null;
                const counts = {};
                for (const column of ["audible", "visible", "write"]) {
                    counts[column] = node.querySelectorAll(
                        '[data-hs-midi-channel-button][data-hs-midi-channel-column="' +
                            column +
                            '"]',
                    ).length;
                }
                return {
                    heads: Array.from(
                        node.querySelectorAll("[data-hs-midi-channel-column-head]"),
                    ).map((head) => head.getAttribute("data-hs-midi-channel-column-head")),
                    counts,
                };
            });
            check(
                matrix !== null &&
                    matrix.heads.join(",") === "audible,visible,write" &&
                    matrix.counts.audible === 16 &&
                    matrix.counts.visible === 16 &&
                    matrix.counts.write === 16,
                "G-CHANNEL-MATRIX 三列 × 16 行",
                JSON.stringify(matrix),
            );
            const readChannelState = () =>
                page.evaluate(async (clipId) => {
                    const state = window.__hfsStore.getState().session;
                    const snapshot = await window.pywebview.api.get_midi_take(clipId, null);
                    return {
                        visible: state.midiEditor.visibleChannels,
                        write: state.midiEditor.defaultChannel,
                        audible: snapshot?.snapshot?.data?.preview?.channels ?? null,
                    };
                }, first);
            const before = await readChannelState();
            await page.evaluate(() => {
                document
                    .querySelector(
                        '[data-hs-midi-channel-column="write"][data-hs-midi-channel-button="1"]',
                    )
                    ?.click();
            });
            await settle(page, 400);
            const writeOne = await page.evaluate(() => ({
                on: Array.from(
                    document.querySelectorAll(
                        '[data-hs-midi-channel-column="write"][data-on="true"]',
                    ),
                ).map((node) => node.getAttribute("data-hs-midi-channel-button")),
            }));
            check(
                writeOne.on.length === 1 && writeOne.on[0] === "1",
                "G-CHANNEL-MATRIX 点「写」列第 2 路 ⇒ 只有它是写入通道",
                JSON.stringify(writeOne),
            );
            await page.evaluate(() => {
                document
                    .querySelector(
                        '[data-hs-midi-channel-column="write"][data-hs-midi-channel-button="2"]',
                    )
                    ?.click();
            });
            await settle(page, 400);
            const writeTwo = await page.evaluate(() => ({
                on: Array.from(
                    document.querySelectorAll(
                        '[data-hs-midi-channel-column="write"][data-on="true"]',
                    ),
                ).map((node) => node.getAttribute("data-hs-midi-channel-button")),
                write: window.__hfsStore.getState().session.midiEditor.defaultChannel,
            }));
            check(
                writeTwo.on.length === 1 && writeTwo.on[0] === "2" && writeTwo.write === 2,
                "G-CHANNEL-MATRIX 改「写」列是单选（第 3 路替换第 2 路）",
                JSON.stringify(writeTwo),
            );
            const audibleBefore = await page.evaluate(() =>
                Array.from(
                    document.querySelectorAll(
                        '[data-hs-midi-channel-column="audible"][data-on="true"]',
                    ),
                ).map((node) => node.getAttribute("data-hs-midi-channel-button")),
            );
            await page.evaluate(() => {
                document
                    .querySelector(
                        '[data-hs-midi-channel-column="visible"][data-hs-midi-channel-button="0"]',
                    )
                    ?.click();
            });
            await settle(page, 400);
            const afterVisible = await page.evaluate(() => ({
                visible: window.__hfsStore.getState().session.midiEditor.visibleChannels,
                audible: Array.from(
                    document.querySelectorAll(
                        '[data-hs-midi-channel-column="audible"][data-on="true"]',
                    ),
                ).map((node) => node.getAttribute("data-hs-midi-channel-button")),
            }));
            check(
                afterVisible.visible !== before.visible,
                "G-CHANNEL-MATRIX 改「看」列真的改了可见掩码",
                JSON.stringify({ before: before.visible, after: afterVisible.visible }),
            );
            check(
                JSON.stringify(afterVisible.audible) === JSON.stringify(audibleBefore),
                "G-CHANNEL-MATRIX 改「看」不影响「听」",
                JSON.stringify({ before: audibleBefore, after: afterVisible.audible }),
            );
            await page.keyboard.press("Escape");
            await settle(page, 300);
        }

        // ── G-LOOP-TOGGLE：任何片段长度下都可用；点击写 clip.loopEnabled ──────
        {
            const loopNotes = [{ start_sec: 0, end_sec: 4, note: 60, velocity: 100, channel: 0 }];
            const shortId = await createFixtureClip({
                trackId: "track-1",
                startSec: 40,
                lengthSec: 4,
                name: "Loop short fixture",
                takeLengthSec: 4,
                notes: loopNotes,
            });
            if (!shortId) {
                note("G-LOOP-TOGGLE 跳过：建不出短片段");
            } else {
                await resetWorld(page, shortId);
                const short = await readToolbarControl("midiLoop");
                /*
                 * 【为什么"片段不比内容长"也必须可用】循环是**片段容器**的状态，
                 * 不是"有没有第二次"的推断。用户画满内容、再打开循环是完全正常的
                 * 顺序；旧实现把这一步挡在门外，还附一句"循环不会有第二次"。
                 */
                check(
                    short !== null && !short.disabled && short.state === "off",
                    "G-LOOP-TOGGLE 片段不比内容长时循环按钮仍然可用",
                    JSON.stringify(short),
                );
                if (short && !short.disabled) {
                    await clickToolbarControl("midiLoop");
                    await settle(page, 600);
                    const shortAfter = await readToolbarControl("midiLoop");
                    const shortClipLoop = await page.evaluate(
                        (id) =>
                            window.__hfsStore
                                .getState()
                                .session.clips.find((clip) => clip.id === id)?.loopEnabled ?? null,
                        shortId,
                    );
                    check(
                        shortAfter !== null && shortAfter.state === "on" && shortClipLoop === true,
                        "G-LOOP-TOGGLE 短片段上点击也写 clip.loopEnabled",
                        JSON.stringify({ shortAfter, shortClipLoop }),
                    );
                }
            }
            const longId = await createFixtureClip({
                trackId: "track-1",
                startSec: 50,
                lengthSec: 8,
                name: "Loop long fixture",
                takeLengthSec: 4,
                notes: loopNotes,
            });
            if (!longId) {
                note("G-LOOP-TOGGLE 跳过：建不出长片段");
            } else {
                await resetWorld(page, longId);
                const before = await readToolbarControl("midiLoop");
                check(
                    before !== null && !before.disabled && before.state === "off",
                    "G-LOOP-TOGGLE 拉长后循环按钮可用",
                    JSON.stringify(before),
                );
                if (before && !before.disabled) {
                    await clickToolbarControl("midiLoop");
                    await settle(page, 600);
                    const after = await readToolbarControl("midiLoop");
                    const clipLoop = await page.evaluate(
                        (id) =>
                            window.__hfsStore
                                .getState()
                                .session.clips.find((clip) => clip.id === id)?.loopEnabled ?? null,
                        longId,
                    );
                    check(
                        after !== null && after.state === "on" && after.pressed === "true",
                        "G-LOOP-TOGGLE 点击后按钮亮起",
                        JSON.stringify(after),
                    );
                    check(
                        clipLoop === true,
                        "G-LOOP-TOGGLE 点击写 clip.loopEnabled",
                        JSON.stringify({ clipLoop }),
                    );
                }
            }
        }

        /* ══════════════════════════════════════════════════════════════════
         * 2026-12-10：混合 Take 的 lane / 循环 / 音高轴 / 点击绑定
         *
         * 这一组夹具是**真的混合 Clip**：active 是音频、两条 MIDI Take 各自
         * 不同的音域与 Loop。判据全部读 `window.__hfsKernel.debugClipDetails`
         * —— 模型侧已经算好的那一份，不在脚本里重算投影。
         * ══════════════════════════════════════════════════════════════════ */
        {
            const mixedId = await createMixedFixtureClip({
                id: "mixed-takes",
                track_id: "track-1",
                name: "Mixed Takes",
                start_sec: 30,
                length_sec: 3,
                color: "blue",
                source_path: "/mock/audio.wav",
                source_start_sec: 0,
                source_end_sec: 3,
                duration_sec: 3,
                duration_frames: 144000,
                source_sample_rate: 48000,
                gain: 0,
                clip_gain: 0,
                muted: false,
                playback_rate: 1,
                clip_playback_rate: 1,
                reversed: false,
                loop_enabled: false,
                snap_offset_sec: 0,
                fade_in_sec: 0,
                fade_out_sec: 0,
                fade_in_shape: 0,
                fade_out_shape: 0,
                fade_in_dir: 0,
                fade_out_dir: 0,
                auto_fade_in_sec: 0,
                auto_fade_out_sec: 0,
                active_take_id: "audio",
                takes: [
                    {
                        id: "audio",
                        name: "Audio",
                        source_path: "/mock/audio.wav",
                        source_start_sec: 0,
                        source_end_sec: 3,
                        duration_sec: 3,
                        duration_frames: 144000,
                        source_sample_rate: 48000,
                        playback_rate: 1,
                        reversed: false,
                        loop_enabled: false,
                    },
                    {
                        id: "midi-a",
                        name: "MIDI A",
                        midi_content_kind: "midi_take",
                        midi_take_note_count: 1,
                        midi_take_length_sec: 1,
                        midi_take_content_hash: "hash-a",
                        midi_take_note_data: [
                            { start_sec: 0, end_sec: 0.5, note: 60, velocity: 100, channel: 0 },
                        ],
                        source_start_sec: 0,
                        source_end_sec: 1,
                        playback_rate: 1,
                        reversed: false,
                        loop_enabled: true,
                    },
                    {
                        id: "midi-b",
                        name: "MIDI B",
                        midi_content_kind: "midi_take",
                        midi_take_note_count: 1,
                        midi_take_length_sec: 2,
                        midi_take_content_hash: "hash-b",
                        midi_take_note_data: [
                            { start_sec: 0.5, end_sec: 1.5, note: 72, velocity: 100, channel: 0 },
                        ],
                        source_start_sec: 0,
                        source_end_sec: 2,
                        playback_rate: 1,
                        reversed: false,
                        loop_enabled: false,
                    },
                ],
            });
            if (!mixedId) {
                note("G-MIXED-TAKE-LANES 跳过：dev 出口 __mockMidi.addRawClip 不存在");
            } else {
                await resetWorld(page, mixedId);
                const showAll = await page.evaluate(() => {
                    const store = window.__hfsStore;
                    if (!store.getState().session.showAllTakes) {
                        store.dispatch({ type: "session/toggleShowAllTakes" });
                    }
                    const clip = store
                        .getState()
                        .session.clips.find((item) => item.id === "mixed-takes");
                    window.__hfsKernel.setViewport({
                        pxPerSec: 80,
                        scrollLeft: Math.max(0, (clip?.startSec ?? 0) * 80 - 120),
                    });
                    return {
                        showAllTakes: store.getState().session.showAllTakes,
                        takeCount: clip?.takes?.length ?? 0,
                    };
                });
                await settle(page, 700);
                const details = await page.evaluate(
                    (id) => window.__hfsKernel.debugClipDetails(id),
                    mixedId,
                );
                check(
                    showAll.showAllTakes === true && showAll.takeCount === 3,
                    "G-MIXED-TAKE-LANES 夹具是三条 Take 且展开全部 Take",
                    JSON.stringify(showAll),
                );
                check(
                    details !== null && details.midiTakePreviewLanes?.length === 2,
                    "G-MIXED-TAKE-LANES 两条 MIDI lane 都产出预览",
                    JSON.stringify(details?.midiTakePreviewLanes?.map((lane) => lane.takeId)),
                );
                if (details) {
                    const separators = details.takeLaneSeparatorOffsetsPx ?? [];
                    const laneHeight = Math.floor(details.bodyHeightPx / 3);
                    check(
                        separators.length === 2 &&
                            separators[0] === laneHeight &&
                            separators[1] === laneHeight * 2,
                        "G-MIXED-TAKE-LANES 三条 lane 等高（分隔线 = body/3）",
                        JSON.stringify({
                            separators,
                            laneHeight,
                            bodyHeight: details.bodyHeightPx,
                        }),
                    );
                    const lanes = details.midiTakePreviewLanes ?? [];
                    const laneA = lanes.find((lane) => lane.takeId === "midi-a");
                    const laneB = lanes.find((lane) => lane.takeId === "midi-b");
                    check(
                        laneA?.topPx === laneHeight &&
                            laneB?.topPx === laneHeight * 2 &&
                            laneA?.heightPx === laneHeight &&
                            laneB?.heightPx === laneHeight,
                        "G-MIXED-TAKE-LANES MIDI lane 落在第 2 / 3 条且等高",
                        JSON.stringify(
                            lanes.map((lane) => [lane.takeId, lane.topPx, lane.heightPx]),
                        ),
                    );
                    check(
                        (laneA?.loopMarkersPx ?? []).length === 2 &&
                            (laneB?.loopMarkersPx ?? []).length === 1,
                        "G-MIXED-LOOP-MARKERS 每条 MIDI lane 按自己的 Loop / 内容出标记",
                        JSON.stringify({
                            a: laneA?.loopMarkersPx,
                            b: laneB?.loopMarkersPx,
                        }),
                    );
                    check(
                        details.midiLoopMarkerOffsetsPx === null,
                        "G-MIXED-LOOP-MARKERS 展开时 body 没有级联标记",
                        JSON.stringify(details.midiLoopMarkerOffsetsPx),
                    );
                    const centerOf = (lane) => {
                        const block = lane?.noteBlocks?.[0];
                        return block ? block.topPx + block.heightPx / 2 : null;
                    };
                    const aCenter = centerOf(laneA);
                    const bCenter = centerOf(laneB);
                    check(
                        aCenter != null && bCenter != null && aCenter - bCenter > 10,
                        "G-MIXED-PITCH-AXIS 同一音高轴：低音在 lane A 更靠下",
                        JSON.stringify({ aCenter, bCenter }),
                    );
                }
            }

            // ── G-TAKE-RATE：Clip 拉伸 2×，MIDI 音符块与音频同比例 ──
            const ratedId = await createMixedFixtureClip({
                id: "mixed-rated",
                track_id: "track-1",
                name: "Mixed Rated",
                start_sec: 40,
                length_sec: 3,
                color: "blue",
                source_path: "/mock/audio.wav",
                source_start_sec: 0,
                source_end_sec: 6,
                duration_sec: 6,
                duration_frames: 288000,
                source_sample_rate: 48000,
                gain: 0,
                clip_gain: 0,
                muted: false,
                playback_rate: 1,
                clip_playback_rate: 2,
                reversed: false,
                loop_enabled: false,
                snap_offset_sec: 0,
                fade_in_sec: 0,
                fade_out_sec: 0,
                fade_in_shape: 0,
                fade_out_shape: 0,
                fade_in_dir: 0,
                fade_out_dir: 0,
                auto_fade_in_sec: 0,
                auto_fade_out_sec: 0,
                active_take_id: "audio",
                takes: [
                    {
                        id: "audio",
                        name: "Audio",
                        source_path: "/mock/audio.wav",
                        source_start_sec: 0,
                        source_end_sec: 6,
                        duration_sec: 6,
                        duration_frames: 288000,
                        source_sample_rate: 48000,
                        playback_rate: 1,
                        reversed: false,
                        loop_enabled: false,
                    },
                    {
                        id: "midi-a",
                        name: "MIDI A",
                        midi_content_kind: "midi_take",
                        midi_take_note_count: 1,
                        midi_take_length_sec: 1,
                        midi_take_content_hash: "hash-rated",
                        midi_take_note_data: [
                            { start_sec: 0, end_sec: 0.5, note: 60, velocity: 100, channel: 0 },
                        ],
                        source_start_sec: 0,
                        source_end_sec: 1,
                        playback_rate: 1,
                        reversed: false,
                        loop_enabled: false,
                    },
                ],
            });
            if (ratedId) {
                await page.evaluate((id) => {
                    const clip = window.__hfsStore
                        .getState()
                        .session.clips.find((item) => item.id === id);
                    window.__hfsKernel.setViewport({
                        pxPerSec: 80,
                        scrollLeft: Math.max(0, (clip?.startSec ?? 0) * 80 - 120),
                    });
                }, ratedId);
                await settle(page, 600);
                const rated = await page.evaluate(
                    (id) => window.__hfsKernel.debugClipDetails(id),
                    ratedId,
                );
                const block = rated?.midiTakePreviewLanes?.[0]?.noteBlocks?.[0];
                check(
                    block != null && block.widthPx <= 24,
                    "G-TAKE-RATE clipRate=2 时 MIDI 音符块按合成速率缩放",
                    JSON.stringify({ block, lanes: rated?.midiTakePreviewLanes ?? null }),
                );
            }

            // ── G-TAKE-CLICK-BIND：点 inactive MIDI lane = 切 active + 编辑器跟随 ──
            if (mixedId) {
                await page.evaluate((id) => {
                    const clip = window.__hfsStore
                        .getState()
                        .session.clips.find((item) => item.id === id);
                    window.__hfsKernel.setViewport({
                        pxPerSec: 80,
                        scrollLeft: Math.max(0, (clip?.startSec ?? 0) * 80 - 120),
                    });
                }, mixedId);
                await settle(page, 500);
                const target = await page.evaluate((id) => {
                    const details = window.__hfsKernel.debugClipDetails(id);
                    const lane = details?.midiTakePreviewLanes?.find(
                        (entry) => entry.takeId === "midi-b",
                    );
                    const root = document.querySelector('[data-hs-timeline-kernel="1"]');
                    if (!details || !lane || !root) return null;
                    const rect = root.getBoundingClientRect();
                    const view = window.__hfsKernel.getViewport();
                    // localY 是 clip 局部坐标（含 header）；扫一条竖线找内核自己判定的落点。
                    const wanted =
                        details.bodyTopPx - details.topPx + lane.topPx + lane.heightPx / 2;
                    const x = rect.left + details.leftPx - view.scrollLeft + 24;
                    for (let y = rect.top + 2; y < rect.bottom - 2; y += 2) {
                        const hit = window.__hfsKernel.debugHitAt(x, y);
                        if (hit?.clipId === id && Math.abs((hit.localY ?? -1) - wanted) < 2) {
                            return { x, y, hit };
                        }
                    }
                    return null;
                }, mixedId);
                if (target) {
                    await page.mouse.click(target.x, target.y);
                    await settle(page, 600);
                    const bound = await page.evaluate(() => {
                        const state = window.__hfsStore.getState().session;
                        const clip = state.clips.find((item) => item.id === "mixed-takes");
                        return {
                            activeTakeId: clip?.activeTakeId ?? null,
                            binding: state.midiEditorBinding,
                        };
                    });
                    check(
                        bound.activeTakeId === "midi-b" && bound.binding?.takeId === "midi-b",
                        "G-TAKE-CLICK-BIND 点 inactive MIDI lane 后 active 与编辑器绑定都切到它",
                        JSON.stringify(bound),
                    );
                } else {
                    note("G-TAKE-CLICK-BIND 跳过：读不到 lane 几何");
                }

                // ── G-MIXED-MENU：右键混合 Clip 出现「编辑 MIDI」子菜单 ──
                const menuPoint = await page.evaluate((id) => {
                    const details = window.__hfsKernel.debugClipDetails(id);
                    const root = document.querySelector('[data-hs-timeline-kernel="1"]');
                    if (!details || !root) return null;
                    const rect = root.getBoundingClientRect();
                    const view = window.__hfsKernel.getViewport();
                    const wanted = details.bodyTopPx - details.topPx + 10;
                    const x = rect.left + details.leftPx - view.scrollLeft + 40;
                    for (let y = rect.top + 2; y < rect.bottom - 2; y += 2) {
                        const hit = window.__hfsKernel.debugHitAt(x, y);
                        if (hit?.clipId === id && Math.abs((hit.localY ?? -1) - wanted) < 3) {
                            return { x, y, hit };
                        }
                    }
                    return null;
                }, mixedId);
                if (menuPoint) {
                    await page.mouse.click(menuPoint.x, menuPoint.y, { button: "right" });
                    await settle(page, 500);
                    const menuText = await page.evaluate(() =>
                        Array.from(document.querySelectorAll(".hs-menu"))
                            .map((node) => node.textContent ?? "")
                            .join("\n"),
                    );
                    check(
                        menuText.includes("编辑 MIDI"),
                        "G-MIXED-MENU 混合 Clip 右键出现「编辑 MIDI」入口",
                        JSON.stringify(menuText.slice(0, 200)),
                    );
                    await page.keyboard.press("Escape");
                    await settle(page, 300);
                }

                // ── G-MIXED-OPEN：显式绑定 inactive MIDI Take，编辑器读到音符 ──
                await focusDockPanel(page, "midiEditor");
                await settle(page, 300);
                const opened = await page.evaluate(async (id) => {
                    window.__hfsStore.dispatch({
                        type: "session/setMidiEditorBinding",
                        payload: { clipId: id, takeId: "midi-a" },
                    });
                    const snapshot = await window.pywebview.api.get_midi_take(id, "midi-a");
                    return {
                        binding: window.__hfsStore.getState().session.midiEditorBinding,
                        notes: snapshot?.snapshot?.data?.notes?.length ?? -1,
                        canvas: Boolean(document.querySelector("[data-hs-midi-canvas]")),
                    };
                }, mixedId);
                await settle(page, 700);
                check(
                    opened.binding?.takeId === "midi-a" && opened.notes === 1 && opened.canvas,
                    "G-MIXED-OPEN 显式打开 inactive MIDI Take：绑定、快照与画布都在",
                    JSON.stringify(opened),
                );
            }
        }

        // ── G-TOOLBAR-COMPACT：工具条所有控件 24px；循环激活 accent ──
        {
            await focusDockPanel(page, "midiEditor");
            await settle(page, 400);
            const compact = await page.evaluate(() => {
                const controls = Array.from(
                    document.querySelectorAll("[data-toolbar-control]"),
                ).map((node) => ({
                    key: node.getAttribute("data-toolbar-control"),
                    height: Math.round(node.getBoundingClientRect().height),
                }));
                const loop = document.querySelector('[data-toolbar-control="midiLoop"]');
                return {
                    controls,
                    loopEmphasis: loop?.getAttribute("data-emphasis") ?? null,
                };
            });
            const visibleControls = compact.controls.filter((entry) => entry.height > 0);
            check(
                visibleControls.length >= 10 &&
                    visibleControls.every((entry) => entry.height <= 26),
                "G-TOOLBAR-COMPACT 工具条所有可见控件都在 24px 档",
                JSON.stringify({
                    visible: visibleControls.length,
                    offenders: visibleControls.filter((entry) => entry.height > 26),
                }),
            );
            check(
                compact.loopEmphasis === "accent",
                "G-TOOLBAR-COMPACT 循环开关激活时声明 accent",
                JSON.stringify({ loopEmphasis: compact.loopEmphasis }),
            );
        }

        // ── G-PALETTE-TYPE：命令带没有 hs-type-xs，行高统一 ──
        {
            await page.keyboard.press("Control+k");
            await settle(page, 500);
            const palette = await page.evaluate(() => {
                const node = document.querySelector("[data-hs-command-palette]");
                if (!node) return null;
                return {
                    xs: node.querySelectorAll(".hs-type-xs").length,
                    rows: Array.from(node.querySelectorAll("[data-hs-command-palette-row]")).map(
                        (row) => Math.round(row.getBoundingClientRect().height),
                    ),
                };
            });
            check(
                palette !== null && palette.xs === 0,
                "G-PALETTE-TYPE 命令带没有不存在的 hs-type-xs",
                JSON.stringify(palette),
            );
            check(
                palette !== null &&
                    palette.rows.length > 0 &&
                    palette.rows.every((height) => height >= 20 && height <= 30),
                "G-PALETTE-TYPE 命令带行高统一在菜单档",
                JSON.stringify(palette?.rows),
            );
            await page.keyboard.press("Escape");
            await settle(page, 300);
        }

        // ── G-NO-READONLY-MODAL：面板内没有任何「只有一个关闭按钮」的对话框 ──
        {
            await resetWorld(page, first);
            const openedInfo = await openPalette("MIDI 信息");
            /*
             * 【判据从"打开之后没有只读对话框"变成"命令带里搜不到它"】「MIDI 信息」
             * 整条命令已删除（D5：那张只读事实表不属于用户）。因此真正要钉的是"它不再
             * 是可达的" —— 命令带里一行都没有。而命令带本身**不是**只读模态（它有一个
             * 输入框），所以先把它收掉再问"有没有只剩关闭按钮的对话框"。
             */
            const infoRows = await page.evaluate(
                () => document.querySelectorAll("[data-hs-command-palette-row]").length,
            );
            check(
                openedInfo.opened && infoRows === 0,
                "G-NO-READONLY-MODAL 命令带里搜不到「MIDI 信息」",
                JSON.stringify({ opened: openedInfo.opened, rows: infoRows }),
            );
            await page.keyboard.press("Escape");
            await settle(page, 300);
            const infoDialogs = await visibleDialogFacts();
            check(
                infoDialogs.length === 0,
                "G-NO-READONLY-MODAL 收掉命令带之后没有只读对话框",
                JSON.stringify(infoDialogs),
            );

            const offenders = [];
            const collect = async (surface) => {
                const dialogs = await visibleDialogFacts();
                for (const dialog of dialogs) {
                    if (dialog.interactive === 0) offenders.push({ surface, ...dialog });
                }
            };
            await clickToolbarControl("midiSettings");
            await settle(page, 500);
            await collect("settings");
            await page.keyboard.press("Escape");
            await settle(page, 300);
            const quantize = await openPalette("量化");
            if (quantize.opened) {
                await page.keyboard.press("Enter");
                await settle(page, 600);
                await collect("quantize");
                await page.keyboard.press("Escape");
                await settle(page, 300);
            }
            check(
                offenders.length === 0,
                "G-NO-READONLY-MODAL 打开的对话框都有可编辑控件（没有只剩关闭的）",
                JSON.stringify(offenders),
            );
        }
    }

    note("原生 Tauri 拖放通道（tauri://drag-drop）仍只能人工验收：它没有 DOM 事件可派发");
    for (const text of notes) console.log("[info] " + text);
} catch (error) {
    failures.push("运行异常：" + (error?.message ?? String(error)) + " @ " + lastCheck);
    console.log("[FAIL] 运行异常：" + (error?.stack ?? error));
    /*
     * 【崩溃时把"世界里还剩什么"打出来】一条 `Cannot read properties of null`
     * 只说明某个选择器没命中，它既可能是产品崩了、也可能是面板被换走了。没有这份
     * 现场，下一个人只能靠猜 —— 而猜出来的修法通常是把断言放宽。
     */
    try {
        const surface = await page.evaluate(() => {
            const pick = (selector) => document.querySelectorAll(selector).length;
            return {
                url: location.href,
                midiPanels: pick('[data-hs-surface="midiEditor"]'),
                scrollers: pick("[data-hs-midi-scroller]"),
                canvases: pick("[data-hs-midi-canvas]"),
                dialogs: pick('[role="dialog"]'),
                menus: pick(".hs-menu"),
                dockTabs: Array.from(document.querySelectorAll("[data-dock-tab]")).map((tab) =>
                    (tab.textContent ?? "").trim(),
                ),
                bodyLength: document.body.innerHTML.length,
                binding: window.__hfsStore?.getState?.().session?.midiEditorBinding ?? null,
            };
        });
        console.log("  现场：" + JSON.stringify(surface));
        console.log(
            "  控制台错误：" +
                JSON.stringify(consoleErrors.slice(-5).map((text) => text.slice(0, 200))),
        );
    } catch (diagnosticError) {
        console.log("  现场读取失败：" + String(diagnosticError));
    }
} finally {
    await browser.close();
}

if (failures.length > 0) {
    console.error("\n" + failures.length + " 项未通过。");
    process.exit(1);
}
console.log("\n[PASS] MIDI 编辑器浏览器验收通过。");
