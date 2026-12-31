// 插件共享粘贴按最终目标授权：换轨不禁参数粘贴，但仍禁止宿主片段写操作。
// @vitest-environment jsdom
import { afterEach, expect, test } from "vitest";
import {
    historyBackend,
    hostKind,
    pluginAllowsAction,
    pluginAllowsEditChannel,
    isHostGeometryReadOnly,
    canEditHostClips,
    canImportHostAudio,
    canCreateHostTracks,
    canGroupPluginTracks,
    canImportMidiToPitch,
    canImportMidiAsClip,
    canEditHostFadeAxes,
    canEditFadeLength,
    canEditFadeShape,
    canEditFadeCurvature,
    canEditFadeS,
    canSelectHostFadeShape,
    canEditTempoMapTempo,
    canImportMidiTempoMap,
    capability,
    canRewriteParamLinesLocally,
    canExportAudio,
    canExportDataFiles,
    hostFadeAxes,
    dawControlledReason,
    clipOrigin,
    trackOrigin,
    canEditClipOrigin,
    canSplitClipOrigin,
    localTimelineCapabilities,
    midiTarget,
    canCreateLocalMidi,
    selectionHasMixedOrigins,
    canEditTrackOrigin,
} from "./hostCapabilities";
import { araOnlyCaps, writableHostCaps } from "./pluginBootstrapFixtures";
import { resolveActionByFocus, resolvePasteRoute } from "../features/keybindings/focusRouting";
import { DEFAULT_KEYBINDINGS } from "../features/keybindings/defaultKeybindings";

afterEach(() => {
    delete window.__HFS_PLUGIN_BOOTSTRAP__;
});

test("private track grouping needs its own capability and never opens host track creation", () => {
    window.__HFS_PLUGIN_BOOTSTRAP__ = {
        version: 1,
        viewId: "groups",
        hostCapabilities: araOnlyCaps(),
    };
    expect(canGroupPluginTracks()).toBe(false);
    window.__HFS_PLUGIN_BOOTSTRAP__.trackGrouping = true;
    expect(canGroupPluginTracks()).toBe(true);
    expect(pluginAllowsAction("track.add", "trackHeader")).toBe(false);
});

test("Ctrl+V after a host track switch reaches parameter paste before channel authorization", () => {
    window.__HFS_PLUGIN_BOOTSTRAP__ = { version: 1, viewId: "paste" };
    for (const surface of ["pianoRoll", "trackHeader", "timeline", null] as const) {
        const action = resolveActionByFocus(
            new KeyboardEvent("keydown", { key: "v", ctrlKey: true }),
            DEFAULT_KEYBINDINGS,
            surface,
            "select",
        );
        expect(action).not.toBeNull();
        expect(pluginAllowsAction(action!, surface)).toBe(true);
        expect(pluginAllowsEditChannel(resolvePasteRoute("param", surface))).toBe(true);
        expect(pluginAllowsEditChannel(resolvePasteRoute("clips", surface))).toBe(false);
    }
});

test("standalone clipboard routes stay allowed; unrelated plugin geometry shortcuts stay blocked", () => {
    expect(pluginAllowsEditChannel("hifi:timelineEditOp")).toBe(true);
    expect(pluginAllowsEditChannel(null)).toBe(false);
    window.__HFS_PLUGIN_BOOTSTRAP__ = { version: 1, viewId: "paste" };
    expect(pluginAllowsAction("clip.delete", "timeline")).toBe(false);
    expect(pluginAllowsAction("track.add", "pianoRoll")).toBe(false);
    expect(pluginAllowsEditChannel("hifi:timelineEditOp")).toBe(false);
});

test("geometry editing requires explicit native write capability and standalone stays editable", () => {
    expect(isHostGeometryReadOnly()).toBe(false);
    window.__HFS_PLUGIN_BOOTSTRAP__ = {
        version: 1,
        viewId: "host-geometry",
        hostCapabilities: araOnlyCaps(),
    };
    expect(isHostGeometryReadOnly()).toBe(true);
    expect(canEditHostClips()).toBe(false);
    // 拖拽要求"可写片段 **且** 有宿主撤销栈"两项同时成立。
    window.__HFS_PLUGIN_BOOTSTRAP__.hostCapabilities!.clipWrite = true;
    expect(canEditHostClips()).toBe(false);
    window.__HFS_PLUGIN_BOOTSTRAP__.hostCapabilities!.undoStack = true;
    expect(isHostGeometryReadOnly()).toBe(false);
    expect(canEditHostClips()).toBe(true);
});
test("native audio import opens only its media action, not project file/device commands", () => {
    window.__HFS_PLUGIN_BOOTSTRAP__ = {
        version: 1,
        viewId: "media",
        hostCapabilities: araOnlyCaps(),
    };
    expect(canImportHostAudio()).toBe(false);
    expect(pluginAllowsAction("project.importMedia", "timeline")).toBe(false);
    window.__HFS_PLUGIN_BOOTSTRAP__.hostCapabilities!.mediaImport = true;
    expect(canImportHostAudio()).toBe(true);
    expect(pluginAllowsAction("project.importMedia", "timeline")).toBe(true);
    expect(pluginAllowsAction("project.open", "timeline")).toBe(false);
    expect(pluginAllowsAction("project.new", "timeline")).toBe(false);
});

/**
 * 宿主建轨是一条**独立**能力，且只放行它自己那个动作名。
 *
 * 【为什么必须与导入分开】导入音频会顺带建轨，所以导入蕴含建轨；反过来不成立。
 * 合成一个标志会让"添加轨道"随"能不能导入音频"一起开关 —— 而原生侧门槛不同。
 */
test("host track creation is its own capability and does not open the rest of the track menu", () => {
    window.__HFS_PLUGIN_BOOTSTRAP__ = {
        version: 1,
        viewId: "tracks",
        hostCapabilities: araOnlyCaps({ mediaImport: true }),
    };
    expect(canCreateHostTracks()).toBe(false);
    expect(pluginAllowsAction("track.createHost", "trackHeader")).toBe(false);
    window.__HFS_PLUGIN_BOOTSTRAP__.hostCapabilities!.trackCreate = true;
    expect(canCreateHostTracks()).toBe(true);
    expect(pluginAllowsAction("track.createHost", "trackHeader")).toBe(true);
    // 其余 track.* 动作仍被拦下：建轨不等于能重排/删除宿主轨道。
    for (const action of ["track.add", "track.remove", "track.duplicate", "track.move"])
        expect(pluginAllowsAction(action, "trackHeader")).toBe(false);
});

test("native split opens only split action and its timeline channel", () => {
    window.__HFS_PLUGIN_BOOTSTRAP__ = {
        version: 1,
        viewId: "split",
        hostCapabilities: writableHostCaps(),
    };
    expect(pluginAllowsAction("clip.split", "timeline")).toBe(false);
    window.__HFS_PLUGIN_BOOTSTRAP__.hostCapabilities!.split = true;
    expect(pluginAllowsAction("clip.split", "timeline")).toBe(true);
    expect(pluginAllowsEditChannel("hifi:timelineEditOp", "split")).toBe(true);
    for (const op of ["delete", "cut", "paste", "glue", undefined])
        expect(pluginAllowsEditChannel("hifi:timelineEditOp", op)).toBe(false);
    expect(pluginAllowsAction("clip.delete", "timeline")).toBe(false);
});

test("native clipboard opens copy/cut/paste/delete only with its own host capability", () => {
    window.__HFS_PLUGIN_BOOTSTRAP__ = {
        version: 1,
        viewId: "clipboard",
        hostCapabilities: writableHostCaps(),
    };
    for (const op of ["copy", "cut", "paste", "pasteTracks", "delete"])
        expect(pluginAllowsEditChannel("hifi:timelineEditOp", op)).toBe(false);
    window.__HFS_PLUGIN_BOOTSTRAP__.hostCapabilities!.itemClipboard = true;
    for (const op of ["copy", "cut", "paste", "pasteTracks", "delete"])
        expect(pluginAllowsEditChannel("hifi:timelineEditOp", op)).toBe(true);
    expect(pluginAllowsAction("clip.delete", "timeline")).toBe(true);
    expect(pluginAllowsAction("edit.pasteTracks", "timeline")).toBe(true);
    expect(pluginAllowsAction("clip.copy", "timeline")).toBe(true);
    expect(pluginAllowsAction("clip.cut", "timeline")).toBe(true);
    for (const op of ["glue", "cycleTake"])
        expect(pluginAllowsEditChannel("hifi:timelineEditOp", op)).toBe(false);
    expect(pluginAllowsAction("clip.group", "timeline")).toBe(true);
    expect(pluginAllowsAction("clip.ungroup", "timeline")).toBe(true);
});

test("MIDI import reaches the pitch curve in the plugin but never builds a local clip", () => {
    // 独立 App：两条路都在。
    expect(canImportMidiToPitch()).toBe(true);
    expect(canImportMidiAsClip()).toBe(true);
    expect(pluginAllowsAction("project.importMidi", "timeline")).toBe(true);
    // 插件：曲线是插件自己的权威（与参数编辑器同一份数据），片段归宿主 ——
    // 本地片段会在下一次宿主同步时消失，所以那一档必须关掉。
    window.__HFS_PLUGIN_BOOTSTRAP__ = { version: 1, viewId: "midi" };
    expect(canImportMidiToPitch()).toBe(true);
    expect(canImportMidiAsClip()).toBe(false);
    // 菜单项与快捷键必须走同一条判据，否则会出现"菜单能用、快捷键按了没反应"。
    expect(pluginAllowsAction("project.importMidi", "timeline")).toBe(true);
});

/**
 * 淡化轴能力分三档：版本读不出（`null`）→ 整块只读；旧轴 → 形状与曲率都写；
 * 新轴（≥7.81）→ 曲率与 S 直接写，形状预设由 Rust 侧翻成 `(curvature, S)` 一对分量。
 *
 * 【为什么新轴也放行预设】映射是实测的（`timeline/hostFadeAxes.ts`），七个预设各自对应一组确定坐标。此前这里只放行
 * `legacy`，那条"映射尚未校准"的理由已经随实测消失。
 */
test("fade shape editing follows the host axis generation instead of one blanket mode", () => {
    window.__HFS_PLUGIN_BOOTSTRAP__ = {
        version: 1,
        viewId: "fade",
        hostCapabilities: writableHostCaps(),
    };
    expect(hostFadeAxes()).toBeNull();
    expect(canEditHostFadeAxes()).toBe(false);
    expect(canSelectHostFadeShape()).toBe(false);

    for (const axes of ["legacy", "continuous"] as const) {
        window.__HFS_PLUGIN_BOOTSTRAP__.fadeAxes = axes;
        expect(canEditHostFadeAxes()).toBe(true);
        expect(canSelectHostFadeShape()).toBe(true);
    }

    // 几何不可写时，轴语义再清楚也不能开闸 —— 走的是同一条 host_edit 路径。
    window.__HFS_PLUGIN_BOOTSTRAP__.hostCapabilities!.clipWrite = false;
    expect(canEditHostFadeAxes()).toBe(false);

    // 独立 App 用自己的曲率轴，没有宿主版本这个概念。
    delete window.__HFS_PLUGIN_BOOTSTRAP__;
    expect(hostFadeAxes()).toBeNull();
    expect(canSelectHostFadeShape()).toBe(true);
});

/**
 * 撤销历史的**判别式**：宿主栈（`host`）的记录里 `label` 是宿主自己的可读字符串，
 * 本地栈（`local`）的 `label` 是 op key。缺了它，「操作记录」只能无差别加
 * `history_op_` 前缀，于是 `Move items` 被渲染成 `history_op_Move items`。
 */
test("history backend discriminates host labels from local op keys", () => {
    window.__HFS_PLUGIN_BOOTSTRAP__ = { version: 1, viewId: "history", historyBackend: "host" };
    expect(historyBackend()).toBe("host");

    window.__HFS_PLUGIN_BOOTSTRAP__.historyBackend = "local";
    expect(historyBackend()).toBe("local");

    // 缺省（独立 App / 旧后端）按 local：旧后端发的是 op key。
    delete window.__HFS_PLUGIN_BOOTSTRAP__;
    expect(historyBackend()).toBe("local");
});

/**
 * 后端身份判别式：只有宿主给出原生扩展时才报 `"reaper"`，其余一律 `"ara_only"`。
 *
 * 【为什么缺省是 `ara_only`】ARA-only 后端上片段几何只读；把缺省值取成"可写"会让
 * 前端在旧后端上给出必然失败的写入口。保守缺省与后端 `HostCapabilities::ara_only` 一致。
 */
test("host kind defaults to ara_only and only reports reaper for a native adapter", () => {
    window.__HFS_PLUGIN_BOOTSTRAP__ = { version: 1, viewId: "kind", hostKind: "reaper" };
    expect(hostKind()).toBe("reaper");

    window.__HFS_PLUGIN_BOOTSTRAP__.hostKind = "ara_only";
    expect(hostKind()).toBe("ara_only");

    delete window.__HFS_PLUGIN_BOOTSTRAP__;
    expect(hostKind()).toBe("ara_only");
});

/**
 * 淡变能力**按轴**拆开，而不是一个 `fadeShapeReadOnly` 布尔把四件事一起关掉。
 *
 * 【为什么长度必须与形状分开】长度落在 `D_FADE*LEN` / `*_AUTO`，与宿主轴版本无关。
 * 此前用一个布尔门住全部淡变编辑，于是宿主版本读不出来时用户**连长度都调不了** ——
 * 而那本来是能做的。
 *
 * 【为什么 S 轴只有新轴有】`D_FADE*DIR2_NEW` 是 REAPER ≥7.81 才有的键；legacy 宿主
 * 写它会被后端 `validate_fade_axes` 拒绝。
 */
test("fade capabilities split by axis: length always writable, S only on 7.81+", () => {
    window.__HFS_PLUGIN_BOOTSTRAP__ = {
        version: 1,
        viewId: "fade-split",
        hostCapabilities: writableHostCaps(),
    };
    // 轴版本读不出来：长度仍可写，形状/曲率/S 不可写。
    expect(hostFadeAxes()).toBeNull();
    expect(canEditFadeLength()).toBe(true);
    expect(canEditFadeShape()).toBe(false);
    expect(canEditFadeCurvature()).toBe(false);
    expect(canEditFadeS()).toBe(false);

    // legacy：形状与曲率可写，S 不可写。
    window.__HFS_PLUGIN_BOOTSTRAP__.fadeAxes = "legacy";
    expect(canEditFadeLength()).toBe(true);
    expect(canEditFadeShape()).toBe(true);
    expect(canEditFadeCurvature()).toBe(true);
    expect(canEditFadeS()).toBe(false);

    // continuous：三样都可写。
    window.__HFS_PLUGIN_BOOTSTRAP__.fadeAxes = "continuous";
    expect(canEditFadeShape()).toBe(true);
    expect(canEditFadeCurvature()).toBe(true);
    expect(canEditFadeS()).toBe(true);

    // 几何不可写时，长度也一起关掉（同一条 host_edit 路径）。
    window.__HFS_PLUGIN_BOOTSTRAP__.hostCapabilities!.clipWrite = false;
    expect(canEditFadeLength()).toBe(false);
    expect(canEditFadeShape()).toBe(false);

    // 独立 App：自己的形状轴，全部可写。
    delete window.__HFS_PLUGIN_BOOTSTRAP__;
    expect(canEditFadeLength()).toBe(true);
    expect(canEditFadeShape()).toBe(true);
    expect(canEditFadeCurvature()).toBe(true);
    expect(canEditFadeS()).toBe(true);
});

/**
 * 速度权威是**运行时读数**：只有完整的宿主 tempo map 才让 BPM / 拍号只读。
 *
 * 【为什么】单点 BPM 标量只是种子 —— 宿主没有 tempo map（Capture / 无 musical
 * context 的 ARA）时 BPM / 拍号归插件自管，必须可编辑。
 */
test("tempo authority decides BPM editing: host map read-only, plugin-owned editable", () => {
    window.__HFS_PLUGIN_BOOTSTRAP__ = {
        version: 1,
        viewId: "tempo",
        hostCapabilities: writableHostCaps(),
        tempoAuthority: "host_map",
    };
    expect(canEditTempoMapTempo()).toBe(false);
    // 与淡化轴能力正交：宿主轴再清楚也不放行 BPM/拍号。
    window.__HFS_PLUGIN_BOOTSTRAP__.fadeAxes = "legacy";
    expect(canEditHostFadeAxes()).toBe(true);
    expect(canEditTempoMapTempo()).toBe(false);
    expect(capability("tempo.bpm")).toEqual({
        allowed: false,
        reason: "cap_reason_host_tempo_map",
    });

    // 宿主没有完整 tempo map ⇒ 插件自管，可编辑。
    window.__HFS_PLUGIN_BOOTSTRAP__.tempoAuthority = "plugin";
    expect(canEditTempoMapTempo()).toBe(true);
    expect(capability("tempo.bpm")).toEqual({ allowed: true, reason: null });

    // 缺省（旧后端没有该字段）按 plugin 处理 —— 不能因为读不到就锁死用户。
    delete window.__HFS_PLUGIN_BOOTSTRAP__.tempoAuthority;
    expect(canEditTempoMapTempo()).toBe(true);

    delete window.__HFS_PLUGIN_BOOTSTRAP__;
    expect(canEditTempoMapTempo()).toBe(true);
});

/**
 * 「从 MIDI 导入速度映射」的落点按权威分档：
 * - 独立 App / 插件自管：可（写 EditState / CaptureEdits）；
 * - 宿主有 map 且无写口（ARA-only）：禁用并给 `cap_reason_host_tempo_map`；
 * - 宿主有 map 且有写口（REAPER 的 SetTempoTimeSigMarker）：可。
 */
test("MIDI tempo map import follows tempo authority and the host write capability", () => {
    expect(canImportMidiTempoMap()).toBe(true);
    expect(capability("tempo.importMap")).toEqual({ allowed: true, reason: null });

    window.__HFS_PLUGIN_BOOTSTRAP__ = {
        version: 1,
        viewId: "tempo-import",
        hostCapabilities: writableHostCaps(),
    };
    // 插件自管（没有 host map）。
    expect(canImportMidiTempoMap()).toBe(true);

    window.__HFS_PLUGIN_BOOTSTRAP__.tempoAuthority = "host_map";
    window.__HFS_PLUGIN_BOOTSTRAP__.hostCapabilities!.tempoMapWrite = false;
    expect(canImportMidiTempoMap()).toBe(false);
    expect(capability("tempo.importMap")).toEqual({
        allowed: false,
        reason: "cap_reason_host_tempo_map",
    });

    window.__HFS_PLUGIN_BOOTSTRAP__.hostCapabilities!.tempoMapWrite = true;
    expect(canImportMidiTempoMap()).toBe(true);
    expect(capability("tempo.importMap")).toEqual({ allowed: true, reason: null });
});

test("dawControlledReason follows the current locale instead of freezing at module load", () => {
    const stored = localStorage.getItem("hifishifter.locale");
    try {
        localStorage.setItem("hifishifter.locale", "en-US");
        const en = dawControlledReason();
        localStorage.setItem("hifishifter.locale", "zh-CN");
        const zh = dawControlledReason();
        // 查不到键时 translateOutsideReact 原样返回键名 —— 那种静默失败必须被拦下。
        expect(en).not.toBe("plugin_daw_controlled_reason");
        expect(zh).not.toBe("plugin_daw_controlled_reason");
        expect(zh).not.toBe(en);
    } finally {
        if (stored === null) localStorage.removeItem("hifishifter.locale");
        else localStorage.setItem("hifishifter.locale", stored);
    }
});

test("export stays available in the plugin and its shortcut is not swallowed", () => {
    window.__HFS_PLUGIN_BOOTSTRAP__ = {
        version: 1,
        viewId: "export",
        hostCapabilities: araOnlyCaps(),
    };
    // 导出只读授权 PCM + 写用户选定的文件，不碰宿主写接口 —— 插件里成立。
    expect(canExportAudio()).toBe(true);
    expect(canExportDataFiles()).toBe(true);
    // 【为什么这条最要紧】此前 `project.*` 被前缀规则整段拒绝，于是菜单能点、
    // `Ctrl+E` 按了没反应 —— 正是本仓禁止的静默失效。
    expect(pluginAllowsAction("project.export", null)).toBe(true);
    // 其它 `project.*` 仍然拒绝：工程文件由宿主独占。
    expect(pluginAllowsAction("project.save", null)).toBe(false);
    expect(pluginAllowsAction("project.new", null)).toBe(false);
});

test("pure parameter edit actions are not swallowed in the plugin", () => {
    window.__HFS_PLUGIN_BOOTSTRAP__ = {
        version: 1,
        viewId: "edits",
        hostCapabilities: araOnlyCaps(),
    };
    // 这些只改插件自己持有的曲线（`set_param_frames` 一族），不写宿主几何。
    for (const action of [
        "edit.initialize",
        "edit.setPitch",
        "edit.transposeCents",
        "edit.average",
        "edit.smooth",
        "edit.addVibrato",
        "edit.quantize",
        "edit.meanQuantize",
    ]) {
        expect(pluginAllowsAction(action, null), action).toBe(true);
    }
    // 宿主 item 级的编辑仍然拒绝（它们要写回片段几何）。
    expect(pluginAllowsAction("edit.pasteTracks", null)).toBe(false);
});

test("a backend that reports no export capability gates the export action off", () => {
    window.__HFS_PLUGIN_BOOTSTRAP__ = {
        version: 1,
        viewId: "no-export",
        hostCapabilities: araOnlyCaps({ exportAudio: false, exportData: false }),
    };
    expect(canExportAudio()).toBe(false);
    expect(canExportDataFiles()).toBe(false);
    expect(pluginAllowsAction("project.export", null)).toBe(false);
});

test("parameter lines are only remapped locally outside ARA plugin mode", () => {
    expect(canRewriteParamLinesLocally()).toBe(true);
    window.__HFS_PLUGIN_BOOTSTRAP__ = {
        version: 1,
        viewId: "no-local-stretch",
        hostCapabilities: araOnlyCaps(),
    };
    expect(canRewriteParamLinesLocally()).toBe(false);
});

test("capture origin defaults are local and host item edits stay closed", () => {
    window.__HFS_PLUGIN_BOOTSTRAP__ = {
        version: 1,
        viewId: "capture-origins",
        hostKind: "capture",
        timelineMode: "capture",
        midiTarget: "local_clip",
        hostCapabilities: araOnlyCaps(),
        localTimeline: {
            clipEdit: true,
            clipSplit: true,
            clipClipboard: true,
            midiClips: true,
            trackCreate: true,
            trackEdit: true,
            history: true,
            paramLinesFollowLocalEdits: true,
        },
    };
    expect(midiTarget()).toBe("local_clip");
    expect(clipOrigin({})).toBe("local_audio");
    expect(trackOrigin({})).toBe("local");
    expect(canEditClipOrigin("local_audio")).toBe(true);
    expect(canEditClipOrigin("host_audio")).toBe(false);
    expect(canSplitClipOrigin("local_audio")).toBe(true);
    expect(canEditTrackOrigin("local")).toBe(true);
    expect(canEditTrackOrigin("host")).toBe(false);
    expect(localTimelineCapabilities().clipEdit).toBe(true);
    expect(selectionHasMixedOrigins(["local_audio", "host_audio"])).toBe(true);
});

test("ARA-only offers local MIDI but keeps host audio read-only", () => {
    window.__HFS_PLUGIN_BOOTSTRAP__ = {
        version: 1,
        viewId: "ara-only-origins",
        hostKind: "ara_only",
        timelineMode: "ara",
        midiTarget: "local_clip",
        hostCapabilities: araOnlyCaps(),
        localTimeline: {
            clipEdit: true,
            clipSplit: true,
            clipClipboard: true,
            midiClips: true,
            trackCreate: true,
            trackEdit: true,
            history: true,
            paramLinesFollowLocalEdits: true,
        },
    };
    expect(midiTarget()).toBe("local_clip");
    expect(canCreateLocalMidi()).toBe(true);
    expect(canImportMidiAsClip()).toBe(true);
    expect(clipOrigin({})).toBe("host_audio");
    expect(trackOrigin({})).toBe("host");
    expect(canEditClipOrigin("host_audio")).toBe(false);
    expect(canEditClipOrigin("local_midi")).toBe(true);
});

test("ARA with native host keeps host_item as default while local MIDI stays available", () => {
    window.__HFS_PLUGIN_BOOTSTRAP__ = {
        version: 1,
        viewId: "ara-reaper-origins",
        hostKind: "reaper",
        timelineMode: "ara",
        midiTarget: "host_item",
        hostMidiWorkspace: true,
        hostCapabilities: writableHostCaps(),
        localTimeline: {
            clipEdit: true,
            clipSplit: true,
            clipClipboard: true,
            midiClips: true,
            trackCreate: true,
            trackEdit: true,
            history: true,
            paramLinesFollowLocalEdits: true,
        },
    };
    expect(midiTarget()).toBe("host_item");
    expect(canCreateLocalMidi()).toBe(true);
    expect(canEditClipOrigin("host_audio")).toBe(true);
    expect(clipOrigin({ origin: "host_midi" })).toBe("host_midi");
    expect(clipOrigin({ origin: "local_midi" })).toBe("local_midi");
    expect(trackOrigin({ trackOrigin: "local" })).toBe("local");
});
