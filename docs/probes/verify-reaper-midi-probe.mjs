#!/usr/bin/env node
/**
 * 校验 reaper-midi-probe.lua 的日志：P28 / P29 必须全部 PASS。
 *
 * 【为什么单独一个脚本】探针本身必须在 REAPER 里跑（需要宿主 API），但"日志里
 * 该出现哪几条判据"是纯文本契约 —— 放进 CI 或本地一条命令就能复查，不必靠人眼
 * 在几十行 [PASS]/[FAIL] 里找。
 *
 * 用法：
 *   node docs/probes/verify-reaper-midi-probe.mjs [日志路径]
 * 默认读同目录的 reaper-midi-probe.log。
 */
import { readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const logPath = resolve(process.argv[2] ?? join(here, "reaper-midi-probe.log"));

/** P28/P29 必须出现的 PASS 行（子串匹配，避免被行首时间戳影响）。 */
const REQUIRED = [
    "P28 插入 CC1=64 成功",
    "P28 插入弯音 0 成功",
    "P28 MIDI_GetAllEvts 可读",
    "P28 CC1=64 的字节是 B0 01 40",
    "P28 弯音中心的字节是 E0 00 40",
    "P28 原样写回成功",
    "P28 原样写回后 hash 不变",
    "P29 写入含 SysEx 的事件流成功",
    "P29 SysEx 事件确实落在 take 里",
];

let text;
try {
    text = readFileSync(logPath, "utf8");
} catch (error) {
    console.error(`读不到探针日志：${logPath}\n${String(error)}`);
    process.exit(2);
}

const lines = text.split(/\r?\n/);
const passes = lines.filter((line) => line.includes("[PASS]"));
const failures = lines.filter((line) => line.includes("[FAIL]"));

const missing = REQUIRED.filter((needle) => !passes.some((line) => line.includes(needle)));

if (failures.length > 0) {
    console.error("探针里有 FAIL：");
    for (const line of failures) console.error("  " + line.trim());
}
if (missing.length > 0) {
    console.error("缺少这些 PASS 判据：");
    for (const needle of missing) console.error("  " + needle);
}
if (failures.length > 0 || missing.length > 0) process.exit(1);

console.log(`P28 / P29 全部通过（${REQUIRED.length} 条判据，日志：${logPath}）`);
