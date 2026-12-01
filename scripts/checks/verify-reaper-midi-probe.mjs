#!/usr/bin/env node
/**
 * REAPER MIDI 探针的**日志断言器**。
 *
 * # 它解决什么问题
 *
 * 探针（docs/probes/reaper-midi-probe.lua）只在 REAPER 里手动跑一次，产出一份
 * reaper-midi-probe.log。此前"跑完了没有、过没过"全靠人眼读 —— 于是"探针全绿"
 * 是一个无法验证的说法。本脚本把判据变成退出码：0 = 全绿，1 = 有失败。
 *
 * # 判据
 *
 * 1. 探针日志以 `== 全部通过 ==` 收尾，且 `[FAIL]` 计数为 0；
 * 2. 插件日志头包含当前构建的 git 描述（--expect-build）—— 这是"宿主加载了哪个
 *    构建"的唯一权威，构建不对时后面的结论一律无效；
 * 3. P0.6–P0.9 的标记都出现；
 * 4. 本次会话里没有 `No audio reached the renderer for 10 s`；
 * 5. 出现 `midi_write = true` 与 `midi_create = false`。
 *
 * # 用法
 *
 *   node scripts/checks/verify-reaper-midi-probe.mjs --expect-build 49465864a
 *   node scripts/checks/verify-reaper-midi-probe.mjs --probe <path> --plugin <path>
 */

import { readFileSync, existsSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

function parseArgs(argv) {
    const out = { expectBuild: "", probe: "", plugin: "" };
    for (let index = 0; index < argv.length; index += 1) {
        const key = argv[index];
        const value = argv[index + 1] ?? "";
        if (key === "--expect-build") out.expectBuild = value;
        else if (key === "--probe") out.probe = value;
        else if (key === "--plugin") out.plugin = value;
    }
    return out;
}

function defaultLogDir() {
    if (process.platform === "win32") {
        // 【为什么要兜底】本脚本也会在 env 被清空的环境里跑（CI / 沙箱）：那时
        // `LOCALAPPDATA` 为空，而日志其实就在 `%USERPROFILE%\AppData\Local`。
        const local = process.env.LOCALAPPDATA || join(homedir(), "AppData", "Local");
        return join(local, "HiFiShifter", "logs");
    }
    return join(homedir(), ".local", "share", "HiFiShifter", "logs");
}

const args = parseArgs(process.argv.slice(2));
const repoRoot = fileURLToPath(new URL("../..", import.meta.url));
const probePath = args.probe || join(repoRoot, "docs", "probes", "reaper-midi-probe.log");
const pluginPath = args.plugin || join(defaultLogDir(), "plugin-vst3-reaper.log");

const failures = [];
const notes = [];

function fail(message) {
    failures.push(message);
}

function readIfPresent(path, what) {
    if (!existsSync(path)) {
        fail("找不到" + what + "：" + path);
        return null;
    }
    return readFileSync(path, "utf8");
}

const probe = readIfPresent(probePath, "探针日志");
const plugin = readIfPresent(pluginPath, "插件日志");

if (probe) {
    const failCount = (probe.match(/\[FAIL\]/g) ?? []).length;
    if (failCount > 0) fail("探针有 " + failCount + " 条 [FAIL]");
    if (!probe.includes("== 全部通过 ==")) fail("探针没有以 `== 全部通过 ==` 收尾");
    // 【为什么把 P24 也列进来】它是"空 take 到底读不读得到"的唯一证据；缺了它，
    // "删光音符后插件不更新"只能靠猜是哪一条路。P25–P27 需要人工观察，不在此列。
    for (const marker of ["P0.6", "P0.7", "P0.8", "P0.9", "P24"]) {
        if (!probe.includes(marker)) fail("探针日志缺少 " + marker + " 段落");
    }
}

if (plugin) {
    const headers = [...plugin.matchAll(/^====.*log started at .*$/gm)].map((match) => match[0]);
    const header = headers.at(-1) ?? "";
    if (!header) {
        fail("插件日志里没有 session 文件头（无法判断加载了哪个构建）");
    } else if (args.expectBuild && !header.includes(args.expectBuild)) {
        fail("插件日志头不含期望构建 " + args.expectBuild + "：" + header.trim());
    } else {
        notes.push("build: " + header.trim());
    }

    const sessionStart = plugin.lastIndexOf("log started at");
    const sessionText = sessionStart >= 0 ? plugin.slice(sessionStart) : plugin;
    if (sessionText.includes("No audio reached the renderer for 10 s")) {
        fail("本次会话里出现了 `No audio reached the renderer for 10 s`（预期静音被当成错误）");
    }
    if (!/midi_hash/.test(sessionText)) {
        notes.push("提示：日志里没有 midi_hash 读数（探针 P0.8 需要它）");
    }
}

if (plugin && probe) {
    const combined = probe + "\n" + plugin;
    if (!/midi_write\s*=\s*true/.test(combined))
        fail("缺少 `midi_write = true`（take FX 上应可写）");
    if (!/midi_create\s*=\s*false/.test(combined))
        fail("缺少 `midi_create = false`（不应新建 take）");
}

for (const note of notes) console.log("[info] " + note);
if (failures.length > 0) {
    for (const failure of failures) console.error("[FAIL] " + failure);
    console.error("\n" + failures.length + " 项未通过。");
    process.exit(1);
}
console.log("[PASS] REAPER MIDI 探针日志全部判据通过。");
