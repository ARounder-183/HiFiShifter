import { test } from "vitest";

import { buildTauriArgs } from "./invoke";

test("services/invoke.test.ts scripted checks", async () => {
    /**
     * invoke 位置参数 → Tauri 命名参数映射的回归测试。
     *
     * 背景：set_clip_state 曾因映射表漏加 snapOffsetSec 导致后续参数整体
     * 左移一位 —— 吸附偏移值被写进 fadeInSec（松手瞬间 Clip"变成淡入"）。
     * 本测试锁定：每个位置的键名与值一一对应，新增参数必须同步映射表。
     */

    function assertEqual(actual: unknown, expected: unknown, label: string): void {
        const a = JSON.stringify(actual);
        const e = JSON.stringify(expected);
        if (a !== e) {
            throw new Error(`${label}: expected ${e}, received ${a}`);
        }
    }

    // 按后端 set_clip_state 参数顺序构造一份全量位置参数，
    // 每个位置的值都编码自己的名字，任何错位都会立刻暴露。
    const positional = [
        "clip-1", // clipId
        "name-v", // name
        1.5, // startSec
        2.5, // lengthSec
        1.25, // takeGain
        true, // muted
        0.25, // sourceStartSec
        3.25, // sourceEndSec
        1.5, // playbackRate
        1.25, // clipPlaybackRate
        true, // reversed
        true, // loopEnabled
        0.75, // snapOffsetSec
        0.1, // fadeInSec
        0.2, // fadeOutSec
        3, // fadeInShape
        4, // fadeOutShape
        -0.25, // fadeInDir
        0.5, // fadeOutDir
        0.3, // autoFadeInSec
        0.4, // autoFadeOutSec
        "#112233", // color
        { enabled: true, targetF1Hz: 800, targetF2Hz: 1400, strength: 0.5 }, // formantMorph
        false, // checkpoint
        0.15, // fadeInS
        -0.35, // fadeOutS
    ];

    const mapped = buildTauriArgs("set_clip_state", positional);
    if (!mapped || "__unwired" in mapped) throw new Error("set_clip_state mapping missing");

    const expectedKeys = [
        "clipId",
        "name",
        "startSec",
        "lengthSec",
        "takeGain",
        "muted",
        "sourceStartSec",
        "sourceEndSec",
        "playbackRate",
        "clipPlaybackRate",
        "reversed",
        "loopEnabled",
        "snapOffsetSec",
        "fadeInSec",
        "fadeOutSec",
        "fadeInShape",
        "fadeOutShape",
        "fadeInDir",
        "fadeOutDir",
        "autoFadeInSec",
        "autoFadeOutSec",
        "color",
        "formantMorph",
        "checkpoint",
        "fadeInS",
        "fadeOutS",
    ];
    assertEqual(Object.keys(mapped), expectedKeys, "set_clip_state key order");

    // 关键断言：snapOffset 与淡入淡出互不串位。
    assertEqual(mapped.snapOffsetSec, 0.75, "snapOffsetSec value");
    // Take 级增益在第 5 位：位置或键名任一错位，take 层就会被写成 item 层。
    assertEqual(mapped.takeGain, 1.25, "takeGain value");
    assertEqual(mapped.fadeInSec, 0.1, "fadeInSec value");
    assertEqual(mapped.fadeOutSec, 0.2, "fadeOutSec value");
    assertEqual(mapped.checkpoint, false, "checkpoint value");
    // S 轴是新增的两个尾参：位置最靠后，绝不能与 checkpoint / color 串位。
    assertEqual(mapped.fadeInS, 0.15, "fadeInS value");
    assertEqual(mapped.fadeOutS, -0.35, "fadeOutS value");

    // get_param_frames 的 binary 参数曾漏映射：前端默认请求二进制，但 Tauri
    // 后端实际收到 false，返回 JSON；API 层又按二进制协议解码，破坏取数约定。
    // withSentinel（第 7 个位置参数 → 后端 with_sentinel）是同一类漏映射：
    // 漏掉后 edit_sentinel"未画帧"位图永远拿不到，未画帧被物化成显式电平。
    assertEqual(
        buildTauriArgs("get_param_frames", ["track-1", "volume", 100, 200, 2, true]),
        {
            trackId: "track-1",
            param: "volume",
            startFrame: 100,
            frameCount: 200,
            stride: 2,
            binary: true,
        },
        "get_param_frames binary mapping",
    );
    assertEqual(
        buildTauriArgs("get_param_frames", ["track-1", "volume", 100, 200, 2, true, true]),
        {
            trackId: "track-1",
            param: "volume",
            startFrame: 100,
            frameCount: 200,
            stride: 2,
            binary: true,
            withSentinel: true,
        },
        "get_param_frames withSentinel mapping",
    );
    // 未传时不得凭空造出 undefined 字段（老后端 / 老调用方保持旧行为）。
    assertEqual(
        Object.keys(
            buildTauriArgs("get_param_frames", ["track-1", "volume", 100, 200, 2, true]) ?? {},
        ),
        ["trackId", "param", "startFrame", "frameCount", "stride", "binary"],
        "get_param_frames withSentinel omitted",
    );

    // Take 相关命令映射：这些命令曾经漏映射，导致前端乐观更新生效但后端调用
    // 抛 "method not wired yet"，任何后续权威时间轴刷新都会回滚 Take 切换。
    assertEqual(
        buildTauriArgs("set_clip_active_take", ["clip-1", "take-2", true]),
        { clipId: "clip-1", takeId: "take-2", checkpoint: true },
        "set_clip_active_take mapping",
    );
    assertEqual(
        buildTauriArgs("cycle_clip_takes", [["clip-1"], -1, false]),
        { clipIds: ["clip-1"], direction: -1, checkpoint: false },
        "cycle_clip_takes mapping",
    );
    assertEqual(
        buildTauriArgs("duplicate_clip_take", ["clip-1", "take-2", false]),
        { clipId: "clip-1", takeId: "take-2", checkpoint: false },
        "duplicate_clip_take mapping",
    );
    assertEqual(
        buildTauriArgs("remove_clip_take", ["clip-1", "take-2", false]),
        { clipId: "clip-1", takeId: "take-2", checkpoint: false },
        "remove_clip_take mapping",
    );
    assertEqual(
        buildTauriArgs("rename_clip_take", ["clip-1", "take-2", "Lead", false]),
        { clipId: "clip-1", takeId: "take-2", name: "Lead", checkpoint: false },
        "rename_clip_take mapping",
    );
    assertEqual(
        buildTauriArgs("set_clip_take_reversed", ["clip-1", "take-2", true, false]),
        { clipId: "clip-1", takeId: "take-2", reversed: true, checkpoint: false },
        "set_clip_take_reversed mapping",
    );
    assertEqual(
        buildTauriArgs("add_clip_take_from_media", ["clip-1", "C:/a.wav", "Take B", false]),
        { clipId: "clip-1", sourcePath: "C:/a.wav", name: "Take B", checkpoint: false },
        "add_clip_take_from_media mapping",
    );
    assertEqual(
        buildTauriArgs("pack_clips_into_takes", [["clip-1", "clip-2"], true]),
        { clipIds: ["clip-1", "clip-2"], checkpoint: true },
        "pack_clips_into_takes mapping",
    );
    assertEqual(
        buildTauriArgs("explode_clip_takes", ["clip-1", true]),
        { clipId: "clip-1", checkpoint: true },
        "explode_clip_takes mapping",
    );
    assertEqual(
        buildTauriArgs("import_media_files_as_takes", [["a.wav", "b.wav"], "track-1", 2.5]),
        { paths: ["a.wav", "b.wav"], trackId: "track-1", startSec: 2.5 },
        "import_media_files_as_takes mapping",
    );
    assertEqual(
        buildTauriArgs("export_diagnostics", ["C:/out/diagnostics.zip"]),
        { outputPath: "C:/out/diagnostics.zip" },
        "export_diagnostics mapping",
    );
    assertEqual(
        buildTauriArgs("log_frontend_error", ["Invoke failed: x", "stack..."]),
        { message: "Invoke failed: x", detail: "stack..." },
        "log_frontend_error mapping",
    );
    assertEqual(
        buildTauriArgs("log_frontend_error", ["Invoke failed: x"]),
        { message: "Invoke failed: x", detail: null },
        "log_frontend_error mapping (no detail)",
    );
    assertEqual(
        buildTauriArgs("voicebank_scan", ["E:/bank"]),
        { directory: "E:/bank" },
        "voicebank_scan mapping",
    );
    assertEqual(
        buildTauriArgs("voicebank_save", ["E:/bank", "line01", { schema_version: 1 }, "lib-rev-3"]),
        {
            directory: "E:/bank",
            phraseId: "line01",
            document: { schema_version: 1 },
            expectedLibraryRevision: "lib-rev-3",
        },
        "voicebank_save mapping",
    );

    assertEqual(
        buildTauriArgs("set_mcp_preferences", [{ tokenEnabled: true, preferredPort: null }]),
        { tokenEnabled: true, preferredPort: 0 },
        "set_mcp_preferences patch mapping (null port clears with the 0 sentinel)",
    );
    assertEqual(
        buildTauriArgs("set_mcp_preferences", [{ startOnLaunch: true }]),
        { startOnLaunch: true },
        "set_mcp_preferences patch mapping (omitted fields stay omitted)",
    );
    assertEqual(
        buildTauriArgs("set_mcp_permissions", [{ editProject: true }]),
        { editProject: true },
        "set_mcp_permissions patch mapping",
    );
});
