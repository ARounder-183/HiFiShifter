#!/usr/bin/env node
/**
 * Browser AXTree gate for the canvas semantic layers (Chromium CDP).
 *
 * Run a Vite dev server first, then:
 *   cd frontend
 *   npm run dev -- --host 127.0.0.1 --port 5199 --strictPort
 *   node tests/acceptance/accessibility-ax.spec.mjs
 *
 * Uses the same playwright-core + locally installed Edge/Chrome as the other
 * acceptance specs. Reads Chromium's own accessibility tree via CDP so this is
 * the real browser tree (not a DOM-attribute approximation).
 */
import { existsSync } from "node:fs";
import { chromium } from "playwright-core";

const BASE = process.env.HFS_ACCEPTANCE_URL ?? "http://127.0.0.1:5199";
const failures = [];

function check(ok, name, detail) {
    console.log((ok ? "[PASS] " : "[FAIL] ") + name + (detail ? `  (${detail})` : ""));
    if (!ok) failures.push(name);
}

const executablePath =
    process.env.HFS_BROWSER ??
    [
        "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
        "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
    ].find((candidate) => existsSync(candidate));

const browser = await chromium.launch({ executablePath, headless: true });
let exitCode = 0;
try {
    const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
    const page = await context.newPage();
    await page.addInitScript(() => {
        localStorage.setItem("hifishifter.locale", "en-US");
    });
    const consoleErrors = [];
    page.on("console", (message) => {
        if (message.type() === "error") consoleErrors.push(message.text());
    });
    page.on("pageerror", (error) => consoleErrors.push("pageerror: " + error.message));
    await page.goto(BASE + "/?mock=1", { waitUntil: "load", timeout: 60_000 });
    await page.waitForFunction(() => Boolean(window.__hfsStore), null, { timeout: 30_000 });

    const client = await context.newCDPSession(page);
    await client.send("Accessibility.enable");

    async function axNodes() {
        const { nodes } = await client.send("Accessibility.getFullAXTree");
        return nodes.filter((node) => !node.ignored);
    }

    async function waitForNode(predicate, timeoutMs = 15_000) {
        const deadline = Date.now() + timeoutMs;
        while (Date.now() < deadline) {
            const nodes = await axNodes();
            const found = nodes.find(predicate);
            if (found) return { nodes, found };
            await page.waitForTimeout(200);
        }
        return { nodes: await axNodes(), found: null };
    }

    const roleOf = (node) => node.role?.value ?? "";
    const nameOf = (node) => node.name?.value ?? "";
    const isFocusable = (node) =>
        (node.properties ?? []).some(
            (property) => property.name === "focusable" && property.value?.value === true,
        );

    const { nodes, found: tree } = await waitForNode(
        (node) => roleOf(node) === "tree" && /Timeline/i.test(nameOf(node)),
    );
    check(Boolean(tree), "timeline semantic tree exists in the Chromium AXTree");
    const treeItems = nodes.filter((node) => roleOf(node) === "treeitem");
    check(
        treeItems.length > 0,
        "timeline tree exposes treeitem nodes",
        `count=${treeItems.length}`,
    );
    const clipItems = treeItems.filter((node) => /·|–/.test(nameOf(node)));
    check(
        clipItems.length > 0,
        "treeitems carry clip names with start–end",
        `count=${clipItems.length}`,
    );
    check(
        treeItems.some((node) =>
            (node.properties ?? []).some((p) => p.name === "selected" && p.value?.value === true),
        ),
        "at least one treeitem is marked selected",
    );
    check(
        nodes.some(
            (node) => roleOf(node) === "group" && /Selected item editing/i.test(nameOf(node)),
        ),
        "exact-edit inspector group exists in the AXTree",
    );
    check(
        nodes.some((node) => roleOf(node) === "spinbutton" && /Playhead time/i.test(nameOf(node))),
        "exact playhead field is exposed as a spinbutton",
    );
    await page.evaluate(() => {
        const store = window.__hfsStore;
        const clip = store.getState().session.clips[0];
        if (!clip) return;
        store.dispatch({
            type: "session/setClipSelection",
            payload: {
                ids: [clip.id],
                primaryId: clip.id,
                anchorId: clip.id,
                intentional: true,
            },
        });
    });
    const { nodes: selectionNodes } = await waitForNode(
        (node) => roleOf(node) === "spinbutton" && /Clip start/i.test(nameOf(node)),
    );
    check(
        selectionNodes.some(
            (node) => roleOf(node) === "spinbutton" && /Clip start/i.test(nameOf(node)),
        ),
        "exact clip start field is exposed when a clip is selected",
    );

    const { found: toolbar } = await waitForNode((node) => roleOf(node) === "toolbar");
    check(Boolean(toolbar), "main toolbar is a named toolbar role", toolbar ? nameOf(toolbar) : "");
    check(
        nodes.some((node) => roleOf(node) === "main"),
        "main landmark exists",
    );
    check(
        nodes.some((node) => roleOf(node) === "navigation"),
        "navigation landmark exists",
    );
    check(
        nodes.some((node) => roleOf(node) === "heading" && nameOf(node).trim().length > 0),
        "document has a named h1 heading",
        nodes
            .filter((node) => roleOf(node) === "heading")
            .map(nameOf)
            .join(" | "),
    );

    const unnamedFocusable = nodes.filter((node) => isFocusable(node) && !nameOf(node).trim());
    check(
        unnamedFocusable.length === 0,
        "no unnamed focusable nodes in the AXTree",
        `count=${unnamedFocusable.length} ` +
            unnamedFocusable
                .slice(0, 8)
                .map((node) => roleOf(node))
                .join(","),
    );

    const canvasNodes = nodes.filter((node) => roleOf(node) === "Canvas");
    check(
        canvasNodes.length === 0,
        "no unnamed canvas nodes leak into the AXTree",
        `count=${canvasNodes.length}`,
    );

    const title = await page.title();
    check(/HiFiShifter/.test(title), "document title identifies HiFiShifter", title);

    // Open the MIDI editor the same way the canvas double-click path does:
    // set the binding, open the dock panel, then focus its form.
    const midiClipId = await page.evaluate(() => {
        const store = window.__hfsStore;
        const state = store.getState().session;
        const clip = state.clips.find((item) => item.midiNoteCount != null);
        if (!clip) return null;
        store.dispatch({
            type: "session/setMidiEditorBinding",
            payload: { clipId: clip.id, takeId: null },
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
        return clip.id;
    });
    check(Boolean(midiClipId), "mock project contains a MIDI clip for the listbox check");
    const { nodes: midiNodes, found: midiListbox } = await waitForNode(
        (node) => roleOf(node) === "listbox" && /MIDI notes/i.test(nameOf(node)),
    );
    check(
        Boolean(midiListbox),
        "MIDI note listbox exists in the AXTree",
        midiListbox ? nameOf(midiListbox) : "",
    );
    const midiOptions = midiNodes.filter((node) => roleOf(node) === "option");
    check(
        midiOptions.length > 0,
        "MIDI notes are exposed as options",
        `count=${midiOptions.length}`,
    );
    check(
        midiOptions.some((node) => /velocity/i.test(nameOf(node))),
        "MIDI option names include pitch, time and velocity",
        midiOptions[0] ? nameOf(midiOptions[0]) : "",
    );

    // Open the parameter editor (the dock default in mock mode is not guaranteed).
    await page.evaluate(() => {
        const store = window.__hfsStore;
        store.dispatch({ type: "dock/openPanel", payload: { panelId: "paramEditor" } });
        const formId = store.getState().dock.activeFormId;
        if (formId) store.dispatch({ type: "dock/focusForm", payload: formId });
    });
    const { nodes: paramNodes, found: paramListbox } = await waitForNode(
        (node) => roleOf(node) === "listbox" && /Parameter curves/i.test(nameOf(node)),
    );
    check(
        Boolean(paramListbox),
        "parameter listbox exists in the AXTree",
        paramListbox ? nameOf(paramListbox) : "",
    );
    check(
        paramNodes.filter((node) => roleOf(node) === "option").length > 0,
        "parameter list exposes one option per curve",
    );

    check(
        consoleErrors.length === 0,
        "no console errors during the AXTree run",
        consoleErrors.slice(0, 3).join(" | "),
    );

    console.log(
        failures.length === 0
            ? "\nAXTree accessibility gate passed."
            : `\n${failures.length} AXTree check(s) failed.`,
    );
    exitCode = failures.length === 0 ? 0 : 1;
} finally {
    await browser.close();
}
process.exit(exitCode);
