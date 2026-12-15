#!/usr/bin/env node
/**
 * 对话框窄/矮窗口布局矩阵（WP-2.6）。
 *
 * # 怎么跑
 *
 *   cd frontend
 *   npm run dev -- --host 127.0.0.1 --port 5199 --strictPort   # 另一个终端
 *   node tests/acceptance/dialog-layout.spec.mjs
 *
 * 用仓库已有的 `playwright-core` 驱动本机已装的 Edge/Chrome。
 *
 * # 判据
 *
 * 对审计表里最险的 5 个窗口（Vibrato / Keybindings / RenderCache / Recording / Export）
 * 在 360×640 / 480×720 / 640×800 / 800×1024 四档视口下打开并断言：
 *   1. `document.documentElement.scrollWidth <= window.innerWidth`（页面无横向溢出）；
 *   2. 对话框矩形完全在视口内；
 *   3. 对话框内每个可见按钮的 `getBoundingClientRect()` 都在对话框矩形内。
 * 截图写到 `$HFS_DIALOG_SHOTS`（缺省为系统临时目录）供人工对比。
 *
 * 退出码 1 = 有失败。
 */
import { existsSync, mkdirSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { chromium } from "playwright-core";

const BASE = process.env.HFS_ACCEPTANCE_URL ?? "http://127.0.0.1:5199";
const SHOTS = process.env.HFS_DIALOG_SHOTS ?? join(tmpdir(), "hfs-dialog-layout-shots");

const VIEWPORTS = [
    { width: 360, height: 640 },
    { width: 480, height: 720 },
    { width: 640, height: 800 },
    { width: 800, height: 1024 },
];

/** 每个窗口的打开路径：顶层菜单名 + 菜单项文案（都取自 zh-CN 词典）。 */
const DIALOGS = [
    { name: "vibrato", menu: "选项", item: "颤音预设管理..." },
    { name: "keybindings", menu: "选项", item: "快捷键设置..." },
    { name: "render-cache", menu: "选项", item: "渲染缓存管理..." },
    { name: "recording", menu: "文件", item: "录音..." },
    { name: "export", menu: "文件", item: "导出音频..." },
];

const failures = [];

function check(ok, name, detail) {
    const line = detail ? `${name}  (${detail})` : name;
    if (ok) console.log("[PASS] " + line);
    else {
        failures.push(line);
        console.log("[FAIL] " + line);
    }
}

const executablePath =
    process.env.HFS_BROWSER ??
    [
        "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
        "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
    ].find((candidate) => existsSync(candidate));

const probe = await fetch(BASE).catch(() => null);
if (!probe) {
    console.error(`[FAIL] dev server not reachable at ${BASE} — start it first (see file header)`);
    process.exit(2);
}

mkdirSync(SHOTS, { recursive: true });
const browser = await chromium.launch({ executablePath, headless: true });
try {
    for (const viewport of VIEWPORTS) {
        const page = await browser.newPage({ viewport });
        const pageErrors = [];
        page.on("pageerror", (error) => pageErrors.push(error.message));
        // `?mock=1` 下右下角常驻一块 PERF (dev) 浮层（fixed、z-index 9999）：
        // 360 宽时它正好盖住「快捷键设置...」菜单项，点击会被它拦截。与
        // midi-editor.spec.mjs 同一处置：initScript 在每次文档加载前注入隐藏样式。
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
        await page.waitForFunction(() => Boolean(window.__hfsStore), null, { timeout: 30_000 });
        await page.waitForTimeout(600);

        for (const dialog of DIALOGS) {
            const label = `${viewport.width}x${viewport.height} ${dialog.name}`;
            try {
                await page
                    .getByRole("button", { name: dialog.menu, exact: true })
                    .click({ timeout: 5000 });
                await page.getByRole("menuitem", { name: dialog.item }).click({ timeout: 5000 });
                await page.waitForSelector('[role="dialog"]', { state: "visible", timeout: 15000 });
                await page.waitForTimeout(400);

                const metrics = await page.evaluate(() => {
                    const dialog = document.querySelector('[role="dialog"]');
                    if (!dialog) return null;
                    const dialogRect = dialog.getBoundingClientRect();

                    /*
                     * 滚动区内的按钮（预设列表 / 快捷键列表…）本来就会延伸到可视区之外，
                     * 它们由滚动容器裁切，不属于「被对话框裁掉」。只对**不在滚动区里**的
                     * 按钮要求矩形落在对话框矩形内；滚动区内的按钮要求横向不被容器裁掉。
                     */
                    const scrollAncestorOf = (el) => {
                        let node = el.parentElement;
                        while (node && node !== dialog) {
                            const style = getComputedStyle(node);
                            if (
                                (style.overflowY === "auto" || style.overflowY === "scroll") &&
                                node.scrollHeight > node.clientHeight + 1
                            ) {
                                return node;
                            }
                            node = node.parentElement;
                        }
                        return null;
                    };

                    const buttons = Array.from(dialog.querySelectorAll("button")).filter((el) => {
                        const style = getComputedStyle(el);
                        const rect = el.getBoundingClientRect();
                        return (
                            style.visibility !== "hidden" &&
                            style.display !== "none" &&
                            rect.width > 0 &&
                            rect.height > 0
                        );
                    });
                    const outside = [];
                    const clippedHorizontally = [];
                    let scrollButtons = 0;
                    for (const el of buttons) {
                        const rect = el.getBoundingClientRect();
                        const scroll = scrollAncestorOf(el);
                        if (scroll) {
                            scrollButtons += 1;
                            const bounds = scroll.getBoundingClientRect();
                            if (rect.left < bounds.left - 1 || rect.right > bounds.right + 1) {
                                const text = (el.textContent || el.getAttribute("aria-label") || "")
                                    .trim()
                                    .slice(0, 24);
                                clippedHorizontally.push(
                                    `${text} [${Math.round(rect.left)},${Math.round(rect.right)}] vs [${Math.round(bounds.left)},${Math.round(bounds.right)}]`,
                                );
                            }
                            continue;
                        }
                        if (
                            rect.left < dialogRect.left - 1 ||
                            rect.right > dialogRect.right + 1 ||
                            rect.top < dialogRect.top - 1 ||
                            rect.bottom > dialogRect.bottom + 1
                        ) {
                            const text = (el.textContent || el.getAttribute("aria-label") || "")
                                .trim()
                                .slice(0, 24);
                            outside.push(
                                `${text} [${Math.round(rect.left)},${Math.round(rect.top)},${Math.round(rect.right)},${Math.round(rect.bottom)}]`,
                            );
                        }
                    }
                    return {
                        scrollWidth: document.documentElement.scrollWidth,
                        innerWidth: window.innerWidth,
                        innerHeight: window.innerHeight,
                        dialog: {
                            left: dialogRect.left,
                            top: dialogRect.top,
                            right: dialogRect.right,
                            bottom: dialogRect.bottom,
                            width: dialogRect.width,
                            height: dialogRect.height,
                        },
                        buttonCount: buttons.length,
                        scrollButtons,
                        outside,
                        clippedHorizontally,
                    };
                });

                check(metrics !== null, `${label} 对话框可见`);
                if (metrics) {
                    const d = metrics.dialog;
                    check(
                        metrics.scrollWidth <= metrics.innerWidth,
                        `${label} 页面无横向溢出`,
                        `scrollWidth=${metrics.scrollWidth} innerWidth=${metrics.innerWidth}`,
                    );
                    check(
                        d.left >= -1 &&
                            d.top >= -1 &&
                            d.right <= metrics.innerWidth + 1 &&
                            d.bottom <= metrics.innerHeight + 1,
                        `${label} 对话框在视口内`,
                        `${Math.round(d.width)}x${Math.round(d.height)} at (${Math.round(d.left)},${Math.round(d.top)})`,
                    );
                    check(
                        metrics.outside.length === 0,
                        `${label} 非滚动区按钮都在对话框内`,
                        metrics.outside.slice(0, 5).join(" | "),
                    );
                    check(
                        metrics.clippedHorizontally.length === 0,
                        `${label} 滚动区按钮不被横向裁切`,
                        metrics.clippedHorizontally.slice(0, 5).join(" | "),
                    );
                    check(
                        metrics.buttonCount > 0,
                        `${label} 对话框有可点按钮`,
                        `count=${metrics.buttonCount}`,
                    );
                }

                await page.screenshot({
                    path: join(SHOTS, `${viewport.width}x${viewport.height}-${dialog.name}.png`),
                });
                await page.keyboard.press("Escape");
                await page.waitForSelector('[role="dialog"]', { state: "detached", timeout: 5000 });
                // 退出动画结束后再开下一个（否则残留的 overlay 会拦截下一次点击）。
                await page.waitForTimeout(300);
            } catch (error) {
                check(false, `${label} 打开/关闭`, String(error).split("\n")[0]);
                await page.keyboard.press("Escape").catch(() => undefined);
                await page.waitForTimeout(200);
            }
        }

        check(
            pageErrors.length === 0,
            `${viewport.width}x${viewport.height} 无页面错误`,
            pageErrors.slice(0, 2).join(" | "),
        );
        await page.close();
    }
} finally {
    await browser.close();
}

if (failures.length > 0) {
    console.error(`\n${failures.length} check(s) failed:`);
    for (const failure of failures) console.error(" - " + failure);
    process.exit(1);
}
console.log(`\ndialog layout matrix: all checks passed. screenshots -> ${SHOTS}`);
