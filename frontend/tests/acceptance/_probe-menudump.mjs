#!/usr/bin/env node
import { existsSync } from "node:fs";
import { chromium } from "playwright-core";
const BASE = "http://127.0.0.1:5199";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const executablePath =
    process.env.HFS_BROWSER ??
    ["C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
     "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe"].find((c) => existsSync(c));
const browser = await chromium.launch({ executablePath, headless: true });
try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
    await page.goto(BASE + "/?mock=1", { waitUntil: "load", timeout: 60000 });
    await page.waitForFunction(() => Boolean(window.__hfsStore), null, { timeout: 30000 });
    await page.waitForTimeout(1500);
    const clipId = await page.evaluate(() => {
        const s = window.__hfsStore.getState().session;
        return s.clips.find((c) => c.midiNoteCount != null)?.id ?? null;
    });
    await page.evaluate((id) => {
        const store = window.__hfsStore;
        store.dispatch({ type: "session/setMidiEditorBinding", payload: { clipId: id, takeId: null } });
        store.dispatch({ type: "dock/openPanel", payload: { panelId: "midiEditor", placement: { side: "center", tabWith: "paramEditor" } } });
        const formId = store.getState().dock.activeFormId;
        if (formId) store.dispatch({ type: "dock/focusForm", payload: formId });
    }, clipId);
    await sleep(1200);
    const canvas = await page.evaluate(() => {
        const el = document.querySelector("[data-hs-midi-canvas]");
        const r = el.getBoundingClientRect();
        return { x: r.left + r.width * 0.7, y: r.top + r.height * 0.85 };
    });
    await page.mouse.click(canvas.x, canvas.y, { button: "right" });
    await sleep(600);
    const dump = await page.evaluate(() => {
        const menus = Array.from(document.querySelectorAll('[role="menu"]'));
        return menus.map((m) => ({
            cls: m.className,
            children: Array.from(m.querySelectorAll("*")).slice(0, 40).map((n) => ({
                tag: n.tagName,
                role: n.getAttribute("role"),
                key: n.getAttribute("data-menu-key"),
                text: (n.textContent ?? "").slice(0, 20),
            })),
        }));
    });
    console.log(JSON.stringify(dump, null, 1));
} finally {
    await browser.close();
}
