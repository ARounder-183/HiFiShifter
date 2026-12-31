#!/usr/bin/env node
/**
 * REAPER MIDI 探针的**日志断言器**。
 *
 * # 它解决什么问题
 *
 * 探针只在 REAPER 里手动跑一次，产出一份日志。此前"跑完了没有、过没过"全靠人眼读 ——
 * 于是"探针全绿"是一个无法验证的说法。本脚本把判据变成退出码：0 = 全绿，1 = 有失败。
 *
 * # 三种模式
 *
 * | 模式 | 读什么 | 断言什么 |
 * |---|---|---|
 * | 默认（`--probe` / `--plugin`） | `reaper-midi-probe.lua` 的日志 | P0.6–P0.9 + P24 段落、构建头、无静音误报 |
 * | `--roundtrip` | `reaper-midi-roundtrip.lua` 的日志 | 空 take / 0 字节写回 / mute flags / SysEx·Meta 往返 / 哈希稳定 |
 * | `--nonara` | `reaper-host-midi-nonara.lua` 的日志 + 交接 JSON | 宿主侧准备 + **插件侧**（经 CDP）：clip 在、清空为 0、来源打开 |
 *
 * 【为什么非 ARA 那一半必须走 CDP】"时间线里有没有这条 clip"是**插件**的 JS 状态，
 * ReaScript 看不见它。交接 JSON 把宿主身份交过来，CDP 再按同一个身份去问插件 ——
 * 两边对上才叫"这条 item 真的被插件看见了"。
 *
 * # 用法
 *
 *   node scripts/checks/verify-reaper-midi-probe.mjs --expect-build 49465864a
 *   node scripts/checks/verify-reaper-midi-probe.mjs --roundtrip docs/probes/reaper-midi-roundtrip.log
 *   node scripts/checks/verify-reaper-midi-probe.mjs --nonara docs/probes/reaper-host-midi-nonara.log
 */

import { readFileSync, existsSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

function parseArgs(argv) {
    const out = {
        expectBuild: "",
        probe: "",
        plugin: "",
        roundtrip: "",
        nonara: "",
        handoff: "",
        cdp: process.env.HFS_CDP_URL ?? "http://127.0.0.1:9222",
    };
    for (let index = 0; index < argv.length; index += 1) {
        const key = argv[index];
        const value = argv[index + 1] ?? "";
        if (key === "--expect-build") out.expectBuild = value;
        else if (key === "--probe") out.probe = value;
        else if (key === "--plugin") out.plugin = value;
        else if (key === "--roundtrip") out.roundtrip = value;
        else if (key === "--nonara") out.nonara = value;
        else if (key === "--handoff") out.handoff = value;
        else if (key === "--cdp") out.cdp = value;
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

/** 一份探针日志的通用判据：0 条 [FAIL]、且以指定收尾句结束。 */
function assertProbeLog(text, marker, ending) {
    const failCount = (text.match(/\[FAIL\]/g) ?? []).length;
    if (failCount > 0) fail(marker + " 探针有 " + failCount + " 条 [FAIL]");
    if (!text.includes(ending)) fail(marker + " 探针没有以 `" + ending + "` 收尾");
}

// ── 默认模式：宿主 MIDI 写回（P0.x） ──────────────────────────────────────
if (!args.roundtrip && !args.nonara) {
    const probe = readIfPresent(probePath, "探针日志");
    const plugin = readIfPresent(pluginPath, "插件日志");

    if (probe) {
        assertProbeLog(probe, "P0", "== 全部通过 ==");
        // 【为什么把 P24 也列进来】它是"空 take 到底读不读得到"的唯一证据；缺了它，
        // "删光音符后插件不更新"只能靠猜是哪一条路。P25–P27 需要人工观察，不在此列。
        for (const marker of ["P0.6", "P0.7", "P0.8", "P0.9", "P24"]) {
            if (!probe.includes(marker)) fail("探针日志缺少 " + marker + " 段落");
        }
    }

    if (plugin) {
        const headers = [...plugin.matchAll(/^====.*log started at .*$/gm)].map(
            (match) => match[0],
        );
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
}

// ── 事件表往返（I606 / I643） ────────────────────────────────────────────
if (args.roundtrip) {
    const roundtrip = readIfPresent(args.roundtrip, "事件表探针日志");
    if (roundtrip) {
        assertProbeLog(roundtrip, "R", "== 全部通过 ==");
        /*
         * 【为什么逐段点名】六段各自回答一个**独立**的宿主事实：空是值、0 字节可写、
         * mute 是 flags、SysEx/Meta 无损、哈希稳定、tick 不缩放。少任何一段，
         * 就意味着那条假设这一次没被验证 —— 而"没验证"不等于"成立"。
         */
        for (const marker of ["R1", "R2", "R3", "R4", "R5", "R6"]) {
            if (!roundtrip.includes(marker)) fail("事件表探针缺少 " + marker + " 段落");
        }
        if (!/R3 .*flags == 2/.test(roundtrip)) fail("R3 没有报出 mute 的 flags == 2");
        if (!/R1 .*TakeIsMIDI 为 true/.test(roundtrip)) fail("R1 没有报出空 take 的 TakeIsMIDI");
    }
}

// ── 非 ARA（I625 / I643） ───────────────────────────────────────────────
if (args.nonara) {
    const prep = readIfPresent(args.nonara, "非 ARA 探针日志");
    if (prep) {
        assertProbeLog(prep, "N", "== 准备完成 ==");
        for (const marker of ["N0", "N1", "N2"]) {
            if (!prep.includes(marker)) fail("非 ARA 探针缺少 " + marker + " 段落");
        }
    }

    const handoffPath = args.handoff || join(repoRoot, "docs", "probes", "hfs-nonara-probe.json");
    const handoffText = readIfPresent(handoffPath, "非 ARA 交接文件");
    let handoff = null;
    if (handoffText) {
        try {
            handoff = JSON.parse(handoffText);
        } catch (error) {
            fail("交接文件不是合法 JSON：" + String(error));
        }
    }
    if (handoff) {
        for (const field of ["item_guid", "track_guid"]) {
            if (typeof handoff[field] !== "string" || handoff[field] === "")
                fail("交接文件缺少 " + field);
        }
    }

    if (handoff) await verifyNonAraPluginSide(handoff);
}

/**
 * 通过 CDP 问插件三个问题。
 *
 * 【为什么是这三个】它们正好覆盖"非 ARA 到底通没通"：
 * 1. 时间线里有没有这条 clip（工作区枚举到了宿主 item）；
 * 2. 清空全部音符之后 `midi_take_note_count` 是不是 0 **且没有报错**（空是值，不是失败）；
 * 3. 打开音高来源之后 `pitch_source.enabled` 是不是 true（写回链路通）。
 */
async function verifyNonAraPluginSide(handoff) {
    let session;
    try {
        session = await openCdpSession(args.cdp);
    } catch (error) {
        fail("连不上插件的 WebView（" + args.cdp + "）：" + String(error));
        return;
    }
    try {
        const state = await session.evaluate("window.pywebview.api.get_timeline_state()");
        const clips = Array.isArray(state?.clips) ? state.clips : [];
        const clip = clips.find((entry) => entry.midi_take_note_count != null) ?? null;
        if (!clip) {
            fail("非 ARA：get_timeline_state 里没有宿主 MIDI clip");
            return;
        }
        notes.push("non-ARA clip: " + clip.id + " notes=" + clip.midi_take_note_count);
        if (clip.midi_take_note_count !== handoff.note_count)
            fail(
                "非 ARA：clip 的音符数 " +
                    clip.midi_take_note_count +
                    " != 交接的 " +
                    handoff.note_count,
            );

        const snapshot = await session.evaluate(
            "window.pywebview.api.get_midi_take(" + JSON.stringify(clip.id) + ", null)",
        );
        const takeId = snapshot?.snapshot?.takeId ?? null;
        const hash = snapshot?.snapshot?.contentHash ?? null;
        if (!takeId || !hash) {
            fail("非 ARA：get_midi_take 没有返回快照（takeId / contentHash 缺失）");
            return;
        }

        const cleared = await session.evaluate(
            "window.pywebview.api.edit_midi_take(" +
                JSON.stringify(clip.id) +
                ", " +
                JSON.stringify(takeId) +
                ", { expectedHash: " +
                JSON.stringify(hash) +
                ', ops: [{ type: "replace_notes", notes: [] }] })',
        );
        if (cleared?.ok !== true) {
            fail("非 ARA：清空全部音符被拒绝（" + JSON.stringify(cleared?.error ?? cleared) + "）");
        } else {
            const afterClear = await session.evaluate("window.pywebview.api.get_timeline_state()");
            const clearedClip =
                (afterClear?.clips ?? []).find((entry) => entry.id === clip.id) ?? null;
            if (clearedClip?.midi_take_note_count !== 0)
                fail(
                    "非 ARA：清空之后 note_count 应为 0，实际 " +
                        String(clearedClip?.midi_take_note_count),
                );
            else notes.push("non-ARA cleared: note_count=0");
        }

        const source = await session.evaluate(
            "window.pywebview.api.set_midi_pitch_source(" +
                JSON.stringify(clip.id) +
                ', null, { pitchSource: { enabled: true, options: { channels: 65535, flatten: "highest", fillGaps: true } } })',
        );
        if (source?.ok !== true) {
            fail("非 ARA：打开音高来源被拒绝（" + JSON.stringify(source?.error ?? source) + "）");
        } else {
            const afterSource = await session.evaluate(
                "window.pywebview.api.get_midi_take(" + JSON.stringify(clip.id) + ", null)",
            );
            if (afterSource?.snapshot?.pitch_source?.enabled !== true)
                fail("非 ARA：音高来源没有真的打开（pitch_source.enabled != true）");
            else notes.push("non-ARA pitch source: enabled=true");
        }
    } finally {
        session.close();
    }
}

/** 极简 CDP 客户端：列 target、连第一个 page、`Runtime.evaluate` 取值。 */
async function openCdpSession(baseUrl) {
    const listResponse = await fetch(baseUrl.replace(/\/$/, "") + "/json/list");
    if (!listResponse.ok) throw new Error("HTTP " + listResponse.status);
    const targets = await listResponse.json();
    const page = targets.find((target) => target.type === "page" && target.webSocketDebuggerUrl);
    if (!page) throw new Error("没有可调试的 page target");
    const socket = new WebSocket(page.webSocketDebuggerUrl);
    await new Promise((resolve, reject) => {
        socket.addEventListener("open", () => resolve(null), { once: true });
        socket.addEventListener("error", (event) => reject(new Error(String(event))), {
            once: true,
        });
    });
    let nextId = 1;
    const pending = new Map();
    socket.addEventListener("message", (event) => {
        let payload;
        try {
            payload = JSON.parse(event.data);
        } catch {
            return;
        }
        const entry = pending.get(payload.id);
        if (!entry) return;
        pending.delete(payload.id);
        if (payload.error) entry.reject(new Error(JSON.stringify(payload.error)));
        else entry.resolve(payload.result);
    });
    const call = (method, params) =>
        new Promise((resolve, reject) => {
            const id = nextId++;
            pending.set(id, { resolve, reject });
            socket.send(JSON.stringify({ id, method, params }));
        });
    return {
        async evaluate(expression) {
            const result = await call("Runtime.evaluate", {
                expression,
                awaitPromise: true,
                returnByValue: true,
            });
            if (result.exceptionDetails) {
                throw new Error(JSON.stringify(result.exceptionDetails));
            }
            return result.result?.value ?? null;
        },
        close() {
            socket.close();
        },
    };
}

for (const note of notes) console.log("[info] " + note);
if (failures.length > 0) {
    for (const failure of failures) console.error("[FAIL] " + failure);
    console.error("\n" + failures.length + " 项未通过。");
    process.exit(1);
}
console.log("[PASS] REAPER MIDI 探针日志全部判据通过。");
