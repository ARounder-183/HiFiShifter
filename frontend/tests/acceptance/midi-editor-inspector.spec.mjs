#!/usr/bin/env node
/**
 * 检查器（MIDI 编辑器右轨）的**表面验收** —— 计划 I636 / D.4。
 *
 * # 为什么单独一份脚本
 *
 * `midi-editor.spec.mjs` 是一个 400 秒的长进程：它量的是编辑行为（拖音符、框选、
 * 撤销），每一步都在改世界。而这一份量的是**一块固定的界面**：默认可见性、字段
 * 个数、开关可点、名字里没有内部身份、开合与画布宽度的关系。它不需要任何编辑，
 * 因此可以在 20 秒内跑完，也可以被单独钉在某一次 UI 改动上。
 *
 * # 怎么跑
 *
 *   cd frontend
 *   npm run dev -- --host 127.0.0.1 --port 5199 --strictPort   # 另一个终端
 *   node tests/acceptance/midi-editor-inspector.spec.mjs
 *
 * 用仓库已有的 `playwright-core` 驱动本机 Edge（不下载浏览器）。
 */
import { existsSync, readFileSync } from "node:fs";
import { chromium } from "playwright-core";

const BASE = process.env.HFS_ACCEPTANCE_URL ?? "http://127.0.0.1:5199";
const failures = [];

function check(ok, name, detail) {
    const line = detail ? `${name}  (${detail})` : name;
    if (ok) console.log("[PASS] " + line);
    else {
        failures.push(line);
        console.log("[FAIL] " + line);
    }
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/** 等 React 提交完（两帧）再等一小段 IPC 回读时间。 */
async function settle(page, ms = 350) {
    await page
        .evaluate(
            () =>
                new Promise((resolve) =>
                    requestAnimationFrame(() => requestAnimationFrame(() => resolve(null))),
                ),
        )
        .catch(() => undefined);
    await sleep(ms);
}

async function hideDevChrome(page) {
    for (let attempt = 0; attempt < 3; attempt += 1) {
        try {
            await page.addStyleTag({
                content: "[data-hs-perf-panel] { display: none !important; }",
            });
            return;
        } catch {
            await sleep(150);
        }
    }
}

/** 打开 MIDI 编辑器（与 `openMidiEditor` 逐字相同的三步）。 */
async function openEditor(page, clipId) {
    await page.evaluate((id) => {
        const store = window.__hfsStore;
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
    }, clipId);
    await settle(page, 900);
}

/** 内部身份的形状：GUID、`ara-item-`、`host-item-`。任何一个出现在界面上都是缺陷。 */
const INTERNAL_ID = /\{?[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-|ara-item-|host-item-/;

const executablePath =
    process.env.HFS_BROWSER ??
    [
        "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
        "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
    ].find((candidate) => existsSync(candidate));

const browser = await chromium.launch({ executablePath, headless: true });
try {
    const page = await browser.newPage({ viewport: { width: 880, height: 600 } });
    const consoleErrors = [];
    page.on("console", (message) => {
        if (message.type() === "error") consoleErrors.push(message.text());
    });
    page.on("pageerror", (error) => consoleErrors.push("pageerror: " + error.message));

    /*
     * 【为什么要在 document-start 注入】Vite 的 HMR 客户端在首屏可能整页替换一次
     * 文档，addStyleTag 注入的那条样式会随之消失 —— 之后右下角的 dev 性能面板
     * 就会盖住面板头部的控件，Playwright 报的是「点不到」，看起来像产品不响应。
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
    await settle(page, 1500);
    check(consoleErrors.length === 0, "启动无控制台错误", consoleErrors.slice(0, 3).join(" | "));

    const clipId = await page.evaluate(() => {
        const clips = window.__hfsStore.getState().session.clips;
        return clips.find((clip) => clip.midiNoteCount != null)?.id ?? null;
    });
    check(clipId != null, "mock 里有 MIDI 片段", String(clipId));
    if (clipId == null) throw new Error("no midi clip in the mock timeline");

    await openEditor(page, clipId);
    await hideDevChrome(page);
    /*
     * 【状态栏基线】"成功不发言"要量的是**这段交互有没有新增一句话**，而不是
     * "状态栏永远是空的" —— 启动期假后端自己会写一条（例如 `Runtime updated`），
     * 那不是这次交互说的。取基线再比，判据才落在这一次开合上。
     */
    const statusBefore = await page.evaluate(
        () => window.__hfsStore.getState().session.status ?? "",
    );

    // ── 880×600：检查器默认可见 ────────────────────────────────────────────
    const openAtNarrow = await page.evaluate(() => ({
        inspector: Boolean(document.querySelector("[data-hs-midi-inspector]")),
        toggle: Boolean(document.querySelector("[data-hs-midi-inspector-toggle]")),
    }));
    check(
        openAtNarrow.inspector && openAtNarrow.toggle,
        "G-INSPECTOR-SURFACE 880×600 下检查器默认可见",
        JSON.stringify(openAtNarrow),
    );

    // ── 片段页：只有一个内容长度字段 ──────────────────────────────────────
    await page.locator('[data-hs-midi-inspector] [data-hs-midi-inspector-tab="clip"]').click();
    await settle(page, 300);
    const clipPage = await page.evaluate(() => {
        const panel = document.querySelector("[data-hs-midi-inspector]");
        const lengthHosts = panel ? panel.querySelectorAll("[data-hs-midi-inspector-length]") : [];
        return {
            lengthHosts: lengthHosts.length,
            lengthInputs: Array.from(lengthHosts).reduce(
                (total, host) => total + host.querySelectorAll("input").length,
                0,
            ),
            text: panel?.textContent ?? "",
        };
    });
    check(
        clipPage.lengthHosts === 1 && clipPage.lengthInputs === 1,
        "G-INSPECTOR-SURFACE 片段页只有一个内容长度字段",
        JSON.stringify({ hosts: clipPage.lengthHosts, inputs: clipPage.lengthInputs }),
    );
    /*
     * 【反向门禁】被删掉的那条"内容长度"只读行不许回来：它的文案键已经不在词典里，
     * 因此这里同时钉住"词典里没有这个键"与"界面上没有第二处长度"。
     */
    const zhCN = readFileSync(new URL("../../src/i18n/zh-CN.ts", import.meta.url), "utf8");
    check(
        !zhCN.includes("midi_info_content_length"),
        "G-INSPECTOR-SURFACE 词典里没有第二条内容长度文案",
    );

    // ── 来源页：关闭态开关仍然可点 ────────────────────────────────────────
    await page.locator('[data-hs-midi-inspector] [data-hs-midi-inspector-tab="source"]').click();
    await settle(page, 300);
    const sourcePage = await page.evaluate(() => {
        const panel = document.querySelector("[data-hs-midi-pitch-source-panel]");
        const toggle = panel?.querySelector('button[role="switch"]') ?? null;
        return {
            panel: Boolean(panel),
            toggle: Boolean(toggle),
            disabled: toggle?.disabled ?? null,
            hint: Boolean(document.querySelector("[data-hs-midi-inspector-source-off]")),
        };
    });
    check(
        sourcePage.panel && sourcePage.toggle && sourcePage.disabled === false,
        "G-INSPECTOR-SURFACE 来源关闭时开关仍然可点",
        JSON.stringify(sourcePage),
    );
    check(
        sourcePage.hint,
        "G-INSPECTOR-SURFACE 关闭态给的是「打开开关后规则才生效」的说明",
        JSON.stringify(sourcePage),
    );

    // ── 面包屑与目标菜单：不含内部身份 ────────────────────────────────────
    const breadcrumb = await page.evaluate(() => {
        const host = document.querySelector(
            '[data-hs-midi-toolbar-controls] [data-toolbar-control="midiTarget"]',
        );
        return host?.textContent ?? "";
    });
    check(
        breadcrumb.trim().length > 0 && !INTERNAL_ID.test(breadcrumb),
        "G-INSPECTOR-SURFACE 目标面包屑不含内部身份",
        JSON.stringify(breadcrumb),
    );

    await page
        .locator('[data-hs-midi-toolbar-controls] [data-toolbar-control="midiTarget"] button')
        .first()
        .click();
    await settle(page, 400);
    const targetMenu = await page.evaluate(() => {
        const menus = Array.from(document.querySelectorAll('[role="menu"]'));
        return menus.map((menu) => menu.textContent ?? "").join(" | ");
    });
    check(
        targetMenu.trim().length > 0 && !INTERNAL_ID.test(targetMenu),
        "G-INSPECTOR-SURFACE 目标菜单不含内部身份",
        JSON.stringify(targetMenu.slice(0, 200)),
    );
    /*
     * 【为什么点背板而不是按 Esc】锚定菜单的背板是一层全屏 div：它盖住整个界面，
     * 因此菜单开着的时候任何一次点击都会落在它身上。Esc 是"用户按下的键"，而这个
     * 菜单的关闭协议就是"点背板"（与右键菜单同一条）。点背板才是真实路径。
     */
    // 真鼠标点一下背板（它监听的是 pointerdown，`element.click()` 不触发那条路径）。
    await page.mouse.click(4, 4);
    await settle(page, 350);
    const menuClosed = await page.evaluate(
        () => document.querySelector("[data-hs-menu-backdrop]") === null,
    );
    check(menuClosed, "G-INSPECTOR-SURFACE 目标菜单可以关掉（背板不残留）");

    // ── 关掉检查器：画布拿到整宽；再打开恢复 ──────────────────────────────
    const measure = async () =>
        page.evaluate(() => {
            const scroller = document.querySelector("[data-hs-midi-scroller]");
            const inspector = document.querySelector("[data-hs-midi-inspector]");
            return {
                width: scroller ? Math.round(scroller.getBoundingClientRect().width) : 0,
                inspector: inspector ? Math.round(inspector.getBoundingClientRect().width) : 0,
            };
        });
    const withInspector = await measure();
    await page.locator("[data-hs-midi-inspector-toggle]").click();
    await settle(page, 450);
    const withoutInspector = await measure();
    await page.locator("[data-hs-midi-inspector-toggle]").click();
    await settle(page, 450);
    const reopened = await measure();
    check(
        withInspector.inspector > 0 && withoutInspector.inspector === 0,
        "G-INSPECTOR-SURFACE 开关真的收起检查器",
        JSON.stringify({ withInspector, withoutInspector }),
    );
    check(
        withoutInspector.width > withInspector.width,
        "G-INSPECTOR-SURFACE 收起后画布拿到整宽",
        JSON.stringify({ withInspector, withoutInspector }),
    );
    check(
        Math.abs(reopened.width - withInspector.width) <= 1 && reopened.inspector > 0,
        "G-INSPECTOR-SURFACE 再打开恢复原宽",
        JSON.stringify({ withInspector, reopened }),
    );

    // ── 成功不发言 ────────────────────────────────────────────────────────
    const quiet = await page.evaluate(() => {
        const status = window.__hfsStore.getState().session.status ?? "";
        const live = Array.from(document.querySelectorAll('[role="status"]'))
            .map((node) => node.textContent ?? "")
            .join(" ");
        return { status, live };
    });
    check(
        quiet.status === statusBefore && quiet.live.trim() === "",
        "G-INSPECTOR-SURFACE 打开 / 开合检查器都不发言",
        JSON.stringify({ before: statusBefore, ...quiet }),
    );

    check(consoleErrors.length === 0, "整场无控制台错误", consoleErrors.slice(0, 3).join(" | "));
} finally {
    await browser.close();
}

if (failures.length > 0) {
    console.error(`\n${failures.length} 条失败：`);
    for (const failure of failures) console.error("  - " + failure);
    process.exit(1);
}
console.log("\n检查器表面验收全部通过。");
