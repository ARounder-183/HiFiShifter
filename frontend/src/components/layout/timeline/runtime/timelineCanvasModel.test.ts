import { expect, test } from "vitest";

import { buildSparseClipRenderModel } from "./timelineCanvasModel.js";
import { createTimelineAxis } from "../../renderKernel/timelineAxis.js";

test("short clip stays in the foreground without changing clip geometry", () => {
    const base = {
        trackId: "track",
        sourcePath: "/mock.wav",
        gain: 1,
        playbackRate: 1,
        muted: false,
        fadeInSec: 0,
        fadeOutSec: 0,
        fadeInShape: 1,
        fadeOutShape: 1,
        fadeInDir: 0,
        fadeOutDir: 0,
    };
    const clips = [
        { ...base, id: "short", name: "Short", startSec: 1, lengthSec: 2 },
        { ...base, id: "long", name: "Long", startSec: 2, lengthSec: 10 },
    ];
    const model = buildSparseClipRenderModel({
        visibleTracks: [{ id: "track" }],
        startTrackIndex: 0,
        visibleTrackClipsById: { track: clips },
        axis: createTimelineAxis({ pxPerSec: 100, viewportWidthPx: 1400 }),
        rowHeight: 96,
        selectedClipId: "short",
        multiSelectedClipIds: [],
        renamingClipId: null,
    });
    expect(model.drawClips.map((item) => item.id)).toEqual(["long", "short"]);
    expect(model.drawClips[1]).toMatchObject({
        leftPx: 100,
        widthPx: 200,
        topPx: 0,
        heightPx: 94,
        headerHeightPx: 18,
        trailingHeaderOverlapPx: 100,
        selected: true,
        hasOverlap: true,
    });
    expect(model.drawClips[0]).toMatchObject({
        leftPx: 200,
        widthPx: 1000,
        topPx: 0,
        heightPx: 94,
        hasOverlap: true,
    });
    expect(clips.map((item) => item.id)).toEqual(["short", "long"]);
});

test("components/layout/timeline/runtime/timelineCanvasModel.test.ts scripted checks", async () => {
    function assertEqual(actual: unknown, expected: unknown, label: string): void {
        const actualJson = JSON.stringify(actual);
        const expectedJson = JSON.stringify(expected);
        if (actualJson !== expectedJson) {
            throw new Error(`${label}: expected ${expectedJson}, received ${actualJson}`);
        }
    }

    const model = buildSparseClipRenderModel({
        visibleTracks: [
            { id: "track-a", color: "#ff7a00" },
            { id: "track-b", color: "#00a3ff" },
        ],
        startTrackIndex: 0,
        visibleTrackClipsById: {
            "track-a": [
                {
                    id: "clip-a",
                    trackId: "track-a",
                    name: "Verse",
                    startSec: 2,
                    lengthSec: 3,
                    gain: 1,
                    playbackRate: 1.25,
                    muted: false,
                    fadeInSec: 0.25,
                    fadeOutSec: 0.5,
                    fadeInShape: 5,
                    fadeInDir: 0,
                    fadeOutShape: 5,
                    fadeOutDir: 0,
                },
                {
                    id: "clip-b",
                    trackId: "track-a",
                    name: "Fill",
                    startSec: 8,
                    lengthSec: 1,
                    gain: 0.5,
                    playbackRate: 0.8,
                    muted: true,
                    fadeInSec: 0,
                    fadeOutSec: 0,
                    fadeInShape: 0,
                    fadeInDir: 0,
                    fadeOutShape: 0,
                    fadeOutDir: 0,
                },
            ],
            "track-b": [
                {
                    id: "clip-c",
                    trackId: "track-b",
                    name: "Hook",
                    startSec: 4,
                    lengthSec: 2,
                    gain: 1,
                    playbackRate: 2,
                    muted: false,
                    fadeInSec: 0,
                    fadeOutSec: 0,
                    fadeInShape: 5,
                    fadeInDir: 0.25,
                    fadeOutShape: 2,
                    fadeOutDir: -0.25,
                },
            ],
        },
        axis: createTimelineAxis({ pxPerSec: 100, viewportWidthPx: 1000 }),
        rowHeight: 48,
        selectedClipId: "clip-b",
        multiSelectedClipIds: ["clip-c", "clip-b"],
        renamingClipId: "clip-a",
    });

    assertEqual(
        model.drawClips.map((clip) => ({
            id: clip.id,
            leftPx: clip.leftPx,
            topPx: clip.topPx,
            widthPx: clip.widthPx,
            fadeInPx: clip.fadeInPx,
            fadeOutPx: clip.fadeOutPx,
            trackColor: clip.trackColor,
            playbackRate: clip.playbackRate,
            selected: clip.selected,
            muted: clip.muted,
            isRenaming: clip.isRenaming,
        })),
        [
            {
                id: "clip-a",
                leftPx: 200,
                topPx: 0,
                widthPx: 300,
                fadeInPx: 25,
                fadeOutPx: 50,
                trackColor: "#ff7a00",
                playbackRate: 1.25,
                selected: false,
                muted: false,
                isRenaming: true,
            },
            {
                id: "clip-b",
                leftPx: 800,
                topPx: 0,
                widthPx: 100,
                fadeInPx: 0,
                fadeOutPx: 0,
                trackColor: "#ff7a00",
                playbackRate: 0.8,
                selected: true,
                muted: true,
                isRenaming: false,
            },
            {
                id: "clip-c",
                leftPx: 400,
                topPx: 48,
                widthPx: 200,
                fadeInPx: 0,
                fadeOutPx: 0,
                trackColor: "#00a3ff",
                playbackRate: 2,
                selected: true,
                muted: false,
                isRenaming: false,
            },
        ],
        "canvas keeps drawing overlay clips so visuals stay unified",
    );

    assertEqual(
        model.overlayClipIdsByTrackId,
        {
            "track-a": ["clip-a", "clip-b"],
            "track-b": ["clip-c"],
        },
        "sparse overlay ids",
    );

    {
        const overlapModel = buildSparseClipRenderModel({
            visibleTracks: [{ id: "track-a", color: "#ff7a00" }],
            startTrackIndex: 0,
            visibleTrackClipsById: {
                "track-a": [
                    {
                        id: "earlier",
                        trackId: "track-a",
                        name: "Earlier",
                        startSec: 1,
                        lengthSec: 4,
                        gain: 1,
                        playbackRate: 1,
                        muted: false,
                        fadeInSec: 0,
                        fadeOutSec: 0,
                        fadeInShape: 0,
                        fadeInDir: 0,
                        fadeOutShape: 0,
                        fadeOutDir: 0,
                    },
                    {
                        id: "later",
                        trackId: "track-a",
                        name: "Later",
                        startSec: 3,
                        lengthSec: 4,
                        gain: 1,
                        playbackRate: 1,
                        muted: false,
                        fadeInSec: 0,
                        fadeOutSec: 0,
                        fadeInShape: 0,
                        fadeInDir: 0,
                        fadeOutShape: 0,
                        fadeOutDir: 0,
                    },
                ],
            },
            axis: createTimelineAxis({ pxPerSec: 100, viewportWidthPx: 1000 }),
            rowHeight: 48,
            selectedClipId: null,
            multiSelectedClipIds: [],
            renamingClipId: null,
        });
        const byId = new Map(overlapModel.drawClips.map((clip) => [clip.id, clip]));
        assertEqual(byId.get("earlier")?.coveredUntilPx ?? 0, 0, "earlier clip is not covered");
        assertEqual(
            byId.get("earlier")?.trailingHeaderOverlapPx,
            200,
            "earlier clip tail header is covered by the later clip",
        );
        // earlier = [100,500)，later = [300,700)：later 的前 200px 被压住，
        // header 必须从这里开始裁剪，不能按紧邻前序的等权混合段另算一份。
        assertEqual(byId.get("later")?.coveredUntilPx, 200, "later clip header covered width");
        assertEqual(
            byId.get("later")?.trailingHeaderOverlapPx ?? 0,
            0,
            "later clip header retains its leading overlap",
        );
    }
});

test("components/layout/timeline/runtime/timelineCanvasModel.test.ts 重叠检测：排序扫描 ≡ 全对比较", async () => {
    function assertEqual(actual: unknown, expected: unknown, label: string): void {
        const actualJson = JSON.stringify(actual);
        const expectedJson = JSON.stringify(expected);
        if (actualJson !== expectedJson) {
            throw new Error(`${label}: expected ${expectedJson}, received ${actualJson}`);
        }
    }

    /** 确定性伪随机（基准与回归必须可复现，禁用 Math.random）。 */
    function createRng(seed: number): () => number {
        let state = seed >>> 0;
        return () => {
            state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
            return state / 0x1_0000_0000;
        };
    }

    type TestClip = {
        id: string;
        trackId: string;
        name: string;
        startSec: number;
        lengthSec: number;
        gain: number;
        playbackRate: number;
        muted: boolean;
        fadeInSec: number;
        fadeOutSec: number;
        fadeInShape: number;
        fadeInDir: number;
        fadeOutShape: number;
        fadeOutDir: number;
    };

    function makeClip(id: string, trackId: string, startSec: number, lengthSec: number): TestClip {
        return {
            id,
            trackId,
            name: id,
            startSec,
            lengthSec,
            gain: 1,
            playbackRate: 1,
            muted: false,
            fadeInSec: 0,
            fadeOutSec: 0,
            fadeInShape: 0,
            fadeInDir: 0,
            fadeOutShape: 0,
            fadeOutDir: 0,
        };
    }

    /** 参照实现：原 O(n²) 全对比较，作为正确性基准。 */
    function bruteForceOverlapIds(clips: TestClip[]): string[] {
        const ids = new Set<string>();
        for (let i = 0; i < clips.length; i += 1) {
            const a = clips[i];
            for (let j = i + 1; j < clips.length; j += 1) {
                const b = clips[j];
                const aStart = a.startSec;
                const aEnd = aStart + a.lengthSec;
                const bStart = b.startSec;
                const bEnd = bStart + b.lengthSec;
                if (Math.min(aEnd, bEnd) > Math.max(aStart, bStart) + 1e-9) {
                    ids.add(a.id);
                    ids.add(b.id);
                }
            }
        }
        return [...ids].sort();
    }

    // 三种排布各测多组：
    // 1) 随机散布（大量重叠，含长 clip 跨多个短 clip 的退化情形）；
    // 2) 首尾相接（DAW 最常见排布，重叠对数 = 0，验证 break 不误判）；
    // 3) 完全重合（极端重叠）。
    const layouts: Array<{
        label: string;
        build: (rng: () => number, count: number) => TestClip[];
    }> = [
        {
            label: "random",
            build: (rng, count) =>
                Array.from({ length: count }, (_unused, index) =>
                    makeClip(
                        `c${index}`,
                        "t",
                        Math.round(rng() * 400) / 4,
                        Math.round(rng() * 200) / 4 + 0.25,
                    ),
                ),
        },
        {
            label: "back-to-back",
            build: (_rng, count) =>
                Array.from({ length: count }, (_unused, index) =>
                    makeClip(`c${index}`, "t", index * 3, 3),
                ),
        },
        {
            label: "identical",
            build: (_rng, count) =>
                Array.from({ length: count }, (_unused, index) =>
                    makeClip(`c${index}`, "t", 10, 5),
                ),
        },
    ];

    const axis = createTimelineAxis({ pxPerSec: 100, viewportWidthPx: 1000 });
    for (const layout of layouts) {
        for (let seed = 1; seed <= 40; seed += 1) {
            const clips = layout.build(createRng(seed), 24);
            const model = buildSparseClipRenderModel({
                visibleTracks: [{ id: "t" }],
                startTrackIndex: 0,
                visibleTrackClipsById: { t: clips },
                axis,
                rowHeight: 48,
                // 全部清空：让 overlay 集合只反映重叠检测，不掺入选中等其它来源。
                selectedClipId: null,
                multiSelectedClipIds: [],
                renamingClipId: null,
            });
            assertEqual(
                [...(model.overlayClipIdsByTrackId.t ?? [])].sort(),
                bruteForceOverlapIds(clips),
                `overlap ids · ${layout.label} · seed=${seed}`,
            );
        }
    }
});

/*
 * 展开全部 Take：MIDI Take 与音频 Take 平级，各自占一条 lane。
 * 音频 lane 由波形面铺波形；MIDI lane 由本模型给出音符预览，且**不能**再在
 * 整个 body 上重复画一份（否则两条 lane 的音符会叠成重影）。
 */
test("★ 展开全部 Take 时 MIDI Take 在各自 lane 内画预览", () => {
    const clip = {
        id: "mix",
        trackId: "track",
        name: "Mix",
        startSec: 0,
        lengthSec: 1,
        gain: 1,
        clipPlaybackRate: 1,
        playbackRate: 1,
        muted: false,
        fadeInSec: 0,
        fadeOutSec: 0,
        fadeInShape: 0,
        fadeOutShape: 0,
        fadeInDir: 0,
        fadeOutDir: 0,
        loopEnabled: false,
        sourceStartSec: 0,
        sourceEndSec: 1,
        takes: [
            {
                id: "audio",
                name: "Audio",
                sourcePath: "/a.wav",
                sourceStartSec: 0,
                sourceEndSec: 1,
                playbackRate: 1,
                reversed: false,
                loopEnabled: false,
            },
            {
                id: "midi-a",
                name: "MIDI A",
                midiContentKind: "midi_take" as const,
                midiTakeNoteCount: 1,
                midiTakeLengthSec: 1,
                midiTakeNoteData: [{ startSec: 0, endSec: 0.5, note: 60 }],
                sourceStartSec: 0,
                sourceEndSec: 1,
                playbackRate: 1,
                reversed: false,
                loopEnabled: false,
            },
            {
                id: "midi-b",
                name: "MIDI B",
                midiContentKind: "midi_take" as const,
                midiTakeNoteCount: 1,
                midiTakeLengthSec: 1,
                midiTakeNoteData: [{ startSec: 0.2, endSec: 0.7, note: 64 }],
                sourceStartSec: 0,
                sourceEndSec: 1,
                playbackRate: 1,
                reversed: false,
                loopEnabled: false,
            },
        ],
        activeTakeId: "midi-a",
    };
    const model = buildSparseClipRenderModel({
        visibleTracks: [{ id: "track" }],
        startTrackIndex: 0,
        visibleTrackClipsById: { track: [clip] },
        axis: createTimelineAxis({ pxPerSec: 100, viewportWidthPx: 600 }),
        rowHeight: 96,
        selectedClipId: null,
        multiSelectedClipIds: [],
        renamingClipId: null,
        showAllTakes: true,
    });
    const drawClip = model.drawClips[0]!;
    expect(drawClip.midiNotePreviewPx).toBeUndefined();
    expect(drawClip.takeLaneSeparatorOffsetsPx).toEqual([25, 50]);
    const lanes = drawClip.midiTakePreviewLanes;
    expect(lanes?.map((lane) => [lane.topPx, lane.inactive])).toEqual([
        [25, false],
        [50, true],
    ]);
    for (const lane of lanes ?? []) {
        const preview = lane.notePreview;
        expect(preview?.mode).toBe("blocks");
        if (preview?.mode !== "blocks") continue;
        expect(preview.blocks).toHaveLength(1);
        expect(preview.blocks[0]!.topPx).toBeGreaterThanOrEqual(0);
        expect(preview.blocks[0]!.topPx + preview.blocks[0]!.heightPx).toBeLessThanOrEqual(
            lane.heightPx + 1e-6,
        );
    }
});

test("MIDI Take loop renders one note block per cycle", () => {
    const clip = {
        id: "midi",
        trackId: "track",
        name: "MIDI",
        startSec: 0,
        lengthSec: 3,
        gain: 1,
        playbackRate: 1,
        muted: false,
        fadeInSec: 0,
        fadeOutSec: 0,
        fadeInShape: 0,
        fadeOutShape: 0,
        fadeInDir: 0,
        fadeOutDir: 0,
        midiContentKind: "midi_take" as const,
        midiTakeNoteCount: 1,
        midiTakeLengthSec: 1,
        midiTakeNoteData: [{ startSec: 0, endSec: 0.5, note: 60 }],
        loopEnabled: true,
        sourceStartSec: 0,
        sourceEndSec: 1,
    };
    const model = buildSparseClipRenderModel({
        visibleTracks: [{ id: "track" }],
        startTrackIndex: 0,
        visibleTrackClipsById: { track: [clip] },
        axis: createTimelineAxis({ pxPerSec: 100, viewportWidthPx: 600 }),
        rowHeight: 96,
        selectedClipId: null,
        multiSelectedClipIds: [],
        renamingClipId: null,
    });
    expect(model.drawClips[0]?.contentKind).toBe("midi_take");
    expect(model.drawClips[0]?.previewIdentityKind).toBe("midiNotes");
    const preview = model.drawClips[0]?.midiNotePreviewPx;
    expect(preview?.mode).toBe("blocks");
    if (preview?.mode !== "blocks") return;
    expect(preview.blocks).toHaveLength(3);
    expect(preview.blocks.map((block) => block.leftPx)).toEqual([0, 100, 200]);
});

/*
 * 浏览器夹具的形状（G-MONITOR / G-COLOR）：一条 9 秒、从 40 秒开始、源窗口
 * 0..4 的 MIDI take，8 枚音符。它必须是 blocks —— 时间轴预览的职责就是
 * "这里有哪些音符"，密度带只在挤不下的时候才接管。
 */
test("MIDI take 在浏览器夹具的形状下产出音符块（不是空）", () => {
    const clip = {
        id: "midi",
        trackId: "track",
        name: "MIDI",
        startSec: 40,
        lengthSec: 9,
        gain: 1,
        playbackRate: 1,
        muted: false,
        fadeInSec: 0,
        fadeOutSec: 0,
        fadeInShape: 0,
        fadeOutShape: 0,
        fadeInDir: 0,
        fadeOutDir: 0,
        midiContentKind: "midi_take" as const,
        midiTakeNoteCount: 8,
        midiTakeLengthSec: 4,
        midiTakeNoteData: Array.from({ length: 8 }, (_, index) => ({
            startSec: index * 0.5,
            endSec: index * 0.5 + 0.4,
            note: 60 + index,
            channel: index,
            velocity: 100,
            muted: false,
        })),
        loopEnabled: false,
        sourceStartSec: 0,
        sourceEndSec: 4,
    };
    const model = buildSparseClipRenderModel({
        visibleTracks: [{ id: "track" }],
        startTrackIndex: 0,
        visibleTrackClipsById: { track: [clip] },
        /*
         * 【为什么带 scrollLeft】预览的横向分辨率由**可见范围**决定（一列 = 一个
         * 物理像素）。片段从 40 秒开始，在 80 px/s 下就是 3200px —— 视口不滚到
         * 那里的话它根本不在屏幕上，预览因此为空（这是正确行为，不是丢内容）。
         */
        axis: createTimelineAxis({ pxPerSec: 80, viewportWidthPx: 1200, scrollLeftPx: 3200 }),
        rowHeight: 96,
        selectedClipId: null,
        multiSelectedClipIds: [],
        renamingClipId: null,
    });
    const preview = model.drawClips[0]?.midiNotePreviewPx;
    expect(preview?.mode).toBe("blocks");
    if (preview?.mode !== "blocks") return;
    expect(preview.blocks).toHaveLength(8);
    expect(preview.blocks[0]!.leftPx).toBeCloseTo(0, 6);
});

/*
 * ── I-P4：同一条片段只允许一条纵向标尺 ────────────────────────────────────
 *
 * 报告 9 的 C-4：`buildMidiPitchCurvePx` 用**绝对 0..127** 映射，而
 * `buildMidiNotePreviewPx` 用**片段音域**归一化。同一条片段在"是音高来源"与
 * "不是"之间切换时内容会上下跳，而且折线的位置与钢琴键、参数编辑器的参考线都
 * 对不上。
 *
 * 修法之后两者走同一个音高格栅（`resolvePitchLattice`），因此折线的点与音符块的
 * **块心重合到一个物理像素以内** —— 这条断言就是"同一片段只有一条标尺"的判据。
 */
test("★ 音高折线与音符块共用同一条纵向标尺（身份切换不位移）", () => {
    const notes = [
        { startSec: 0, endSec: 1, note: 60, channel: 0, velocity: 100, muted: false },
        { startSec: 1, endSec: 2, note: 60, channel: 0, velocity: 100, muted: false },
    ];
    const base = {
        id: "scale-parity",
        trackId: "track",
        name: "MIDI",
        startSec: 0,
        lengthSec: 2,
        gain: 1,
        playbackRate: 1,
        muted: false,
        fadeInSec: 0,
        fadeOutSec: 0,
        fadeInShape: 0,
        fadeOutShape: 0,
        fadeInDir: 0,
        fadeOutDir: 0,
        midiContentKind: "midi_take" as const,
        midiTakeNoteCount: 2,
        midiTakeLengthSec: 2,
        midiTakeNoteData: notes,
        loopEnabled: false,
        sourceStartSec: 0,
        sourceEndSec: 2,
    };
    const build = (overrides: Record<string, unknown>) =>
        buildSparseClipRenderModel({
            visibleTracks: [{ id: "track" }],
            startTrackIndex: 0,
            visibleTrackClipsById: { track: [{ ...base, ...overrides }] },
            axis: createTimelineAxis({ pxPerSec: 100, viewportWidthPx: 600 }),
            rowHeight: 96,
            selectedClipId: null,
            multiSelectedClipIds: [],
            renamingClipId: null,
        }).drawClips[0]!;

    // ① 普通 MIDI take：画音符块。
    const noteClip = build({});
    const preview = noteClip.midiNotePreviewPx;
    if (preview?.mode !== "blocks") throw new Error("expected blocks");
    const blockCenter = preview.blocks[0]!.topPx + preview.blocks[0]!.heightPx / 2;

    // ② 同一条片段当音高来源：画折线。
    const sourceClip = build({ midiPitchSource: { enabled: true, fillGaps: true } });
    expect(sourceClip.previewIdentityKind).toBe("midiPitchSource");
    const curve = sourceClip.midiPitchCurvePx;
    expect(curve, "身份是音高来源时必须画折线").toBeTruthy();
    expect(curve!.length).toBeGreaterThan(1);

    /*
     * 折线的每一个落笔点都落在块心上：同一条标尺，没有第二套映射。
     *
     * 【为什么是 ±1 物理像素而不是精确相等】块心是**离散行**的几何（落在设备像素
     * 上），折线是**连续音高**的几何（不能被量化，否则曲线会变成台阶）。两者
     * 相差的只有行格栅的取整误差，上界 1 个物理像素。
     */
    const tolerance = 1 / (createTimelineAxis({ pxPerSec: 100 }).dpr || 1) + 1e-6;
    for (const point of curve!) {
        if (Number.isNaN(point.y)) continue;
        expect(Math.abs(point.y - blockCenter)).toBeLessThanOrEqual(tolerance);
    }
});

/**
 * 混合 Take：**一条 lane 一份预览**（I405 / I406 / I408）。
 *
 * 这组用例钉的是"同一排 lane"的四个量必须同源：
 * 1. 所有 lane 等高（最后一条不再被拉高）；
 * 2. 音频 lane 与 MIDI lane 的消费窗口同一个投影（clipRate × takeRate）；
 * 3. 每条 MIDI lane 有自己的循环节标记，body 上没有；
 * 4. 同一 Clip 的多条 MIDI lane 共享一根音高轴。
 */
function mixedClip(overrides: Record<string, unknown> = {}) {
    return {
        id: "mix",
        trackId: "track",
        name: "Mix",
        startSec: 0,
        lengthSec: 3,
        gain: 1,
        clipPlaybackRate: 1,
        playbackRate: 1,
        muted: false,
        fadeInSec: 0,
        fadeOutSec: 0,
        fadeInShape: 0,
        fadeOutShape: 0,
        fadeInDir: 0,
        fadeOutDir: 0,
        loopEnabled: false,
        sourceStartSec: 0,
        sourceEndSec: 3,
        activeTakeId: "audio",
        takes: [
            {
                id: "audio",
                name: "Audio",
                sourcePath: "/a.wav",
                sourceStartSec: 0,
                sourceEndSec: 3,
                playbackRate: 1,
                reversed: false,
                loopEnabled: false,
            },
            {
                id: "midi-a",
                name: "MIDI A",
                midiContentKind: "midi_take" as const,
                midiTakeNoteCount: 1,
                midiTakeLengthSec: 1,
                midiTakeNoteData: [{ startSec: 0, endSec: 0.5, note: 60 }],
                sourceStartSec: 0,
                sourceEndSec: 1,
                playbackRate: 1,
                reversed: false,
                loopEnabled: true,
            },
            {
                id: "midi-b",
                name: "MIDI B",
                midiContentKind: "midi_take" as const,
                midiTakeNoteCount: 1,
                midiTakeLengthSec: 3,
                midiTakeNoteData: [{ startSec: 0.5, endSec: 1.5, note: 72 }],
                sourceStartSec: 0,
                sourceEndSec: 3,
                playbackRate: 1,
                reversed: false,
                loopEnabled: false,
            },
        ],
        ...overrides,
    };
}

function renderMixed(clip: unknown, rowHeight = 96, showAllTakes = true) {
    const model = buildSparseClipRenderModel({
        visibleTracks: [{ id: "track" }],
        startTrackIndex: 0,
        visibleTrackClipsById: { track: [clip as never] },
        axis: createTimelineAxis({ pxPerSec: 100, viewportWidthPx: 600 }),
        rowHeight,
        selectedClipId: null,
        multiSelectedClipIds: [],
        renamingClipId: null,
        showAllTakes,
    });
    return model.drawClips[0]!;
}

test("★ 混合 Take：所有 lane 等高，音频与 MIDI 的 lane 边界一致", () => {
    const drawClip = renderMixed(mixedClip());
    const bodyHeightPx = drawClip.heightPx - drawClip.headerHeightPx;
    const lanes = drawClip.midiTakePreviewLanes ?? [];
    expect(lanes).toHaveLength(2);
    const laneHeight = Math.floor(bodyHeightPx / 3);
    expect(lanes.map((lane) => lane.heightPx)).toEqual([laneHeight, laneHeight]);
    expect(lanes.map((lane) => lane.topPx)).toEqual([laneHeight, laneHeight * 2]);
    // 分界线 = 每条 lane 的顶边（不含 0）。
    expect(drawClip.takeLaneSeparatorOffsetsPx).toEqual([laneHeight, laneHeight * 2]);
});

test("★ 混合 Take：MIDI lane 有自己的循环节标记，body 上没有", () => {
    const drawClip = renderMixed(mixedClip());
    // 展开时 body 级标记必须被抑制（否则三角横跨全部 lane）。
    expect(drawClip.midiLoopMarkerOffsetsPx).toBeUndefined();
    const lanes = drawClip.midiTakePreviewLanes ?? [];
    const byId = new Map(lanes.map((lane) => [lane.takeId, lane]));
    // MIDI A：内容 1 s、clip 3 s、Loop ⇒ 两个回绕点（1 s / 2 s）。
    expect(byId.get("midi-a")?.loopMarkersPx).toHaveLength(2);
    // MIDI B：非 Loop，内容 3 s ⇒ 没有落在 clip 内部的边界。
    expect(byId.get("midi-b")?.loopMarkersPx).toBeUndefined();
});

test("★ 混合 Take：MIDI lane 的速率是 clipRate × takeRate", () => {
    const drawClip = renderMixed(
        mixedClip({
            clipPlaybackRate: 2,
            takes: [
                {
                    id: "audio",
                    name: "Audio",
                    sourcePath: "/a.wav",
                    sourceStartSec: 0,
                    sourceEndSec: 3,
                    playbackRate: 1,
                    reversed: false,
                    loopEnabled: false,
                },
                {
                    id: "midi-a",
                    name: "MIDI A",
                    midiContentKind: "midi_take" as const,
                    midiTakeNoteCount: 1,
                    midiTakeLengthSec: 1,
                    midiTakeNoteData: [{ startSec: 0, endSec: 0.5, note: 60 }],
                    sourceStartSec: 0,
                    sourceEndSec: 1,
                    playbackRate: 1,
                    reversed: false,
                    loopEnabled: false,
                },
                {
                    id: "midi-b",
                    name: "MIDI B",
                    midiContentKind: "midi_take" as const,
                    midiTakeNoteCount: 1,
                    midiTakeLengthSec: 3,
                    midiTakeNoteData: [{ startSec: 0.5, endSec: 1.5, note: 72 }],
                    sourceStartSec: 0,
                    sourceEndSec: 3,
                    playbackRate: 1,
                    reversed: false,
                    loopEnabled: false,
                },
            ],
        }),
    );
    const lane = (drawClip.midiTakePreviewLanes ?? []).find((entry) => entry.takeId === "midi-a");
    const preview = lane?.notePreview;
    expect(preview?.mode).toBe("blocks");
    if (preview?.mode !== "blocks") return;
    /*
     * 0.5 s 的音符在 2× 下占 0.25 s ⇒ 25 px。漏乘 clipRate 时是 50 px ——
     * 那正是"Clip 拉伸后 MIDI 预览与音频波形横向比例不一致"。
     */
    // 列量化会吃掉不到 1px；关键是与"漏乘 clipRate"的 50px 相差一倍。
    expect(preview.blocks[0]!.widthPx).toBeGreaterThan(23);
    expect(preview.blocks[0]!.widthPx).toBeLessThan(27);
});

test("★ 混合 Take：两条 MIDI lane 共享一根音高轴", () => {
    const drawClip = renderMixed(
        mixedClip({
            takes: [
                {
                    id: "audio",
                    name: "Audio",
                    sourcePath: "/a.wav",
                    sourceStartSec: 0,
                    sourceEndSec: 3,
                    playbackRate: 1,
                    reversed: false,
                    loopEnabled: false,
                },
                {
                    id: "midi-a",
                    name: "MIDI A",
                    midiContentKind: "midi_take" as const,
                    midiTakeNoteCount: 1,
                    midiTakeLengthSec: 3,
                    midiTakeNoteData: [{ startSec: 0, endSec: 0.5, note: 60 }],
                    sourceStartSec: 0,
                    sourceEndSec: 3,
                    playbackRate: 1,
                    reversed: false,
                    loopEnabled: false,
                },
                {
                    id: "midi-b",
                    name: "MIDI B",
                    midiContentKind: "midi_take" as const,
                    midiTakeNoteCount: 2,
                    midiTakeLengthSec: 3,
                    midiTakeNoteData: [
                        { startSec: 0.5, endSec: 1, note: 60 },
                        { startSec: 1.5, endSec: 2, note: 72 },
                    ],
                    sourceStartSec: 0,
                    sourceEndSec: 3,
                    playbackRate: 1,
                    reversed: false,
                    loopEnabled: false,
                },
            ],
        }),
    );
    const lanes = drawClip.midiTakePreviewLanes ?? [];
    const blockTop = (takeId: string, pitchIndex: number): number => {
        const preview = lanes.find((lane) => lane.takeId === takeId)?.notePreview;
        if (preview?.mode !== "blocks") throw new Error("expected blocks");
        const block = preview.blocks[pitchIndex];
        if (!block) throw new Error("missing block");
        return block.topPx;
    };
    // 同一个音高（60）在两条 lane 上必须落在同一个 lane 局部 y。
    expect(blockTop("midi-a", 0)).toBeCloseTo(blockTop("midi-b", 0), 6);
    // 而 72 必须明显高于 60（共享轴里音高差看得见）。
    expect(blockTop("midi-b", 1)).toBeLessThan(blockTop("midi-b", 0));
});

test("★ 未展开时，body 预览也用同一根共享音高轴（展开前后不跳）", () => {
    /*
     * 这条用例要 active 是 MIDI，**且扁平投影同步**（生产里
     * `applyActiveTakeToFlat` 会保证这一点）：未展开时 body 画的是扁平音符。
     */
    const activeMidi = {
        activeTakeId: "midi-a",
        midiContentKind: "midi_take" as const,
        midiTakeNoteCount: 1,
        midiTakeLengthSec: 3,
        midiTakeNoteData: [{ startSec: 0, endSec: 0.5, note: 60 }],
        sourceStartSec: 0,
        sourceEndSec: 3,
    };
    const expanded = renderMixed(mixedClip(activeMidi), 96, true);
    const collapsed = renderMixed(mixedClip(activeMidi), 96, false);
    const lane = (expanded.midiTakePreviewLanes ?? []).find((entry) => entry.takeId === "midi-a");
    const body = collapsed.midiNotePreviewPx;
    expect(lane?.notePreview?.mode).toBe("blocks");
    expect(body?.mode).toBe("blocks");
    if (lane?.notePreview?.mode !== "blocks" || body?.mode !== "blocks") return;
    /*
     * 共享轴的**可观察后果**：note 60 是并集音域 {59..73} 的**最低音**，因此它
     * 必须落在下半部（ratio > 0.7）。若未展开时退回"这条 Take 自己的音域"
     * （只有 60 ⇒ 归一化到 {54..66}），它会落在正中央（ratio ≈ 0.5）。
     */
    const bodyHeightPx = collapsed.heightPx - collapsed.headerHeightPx;
    const bodyRatio = (body.blocks[0]!.topPx + body.blocks[0]!.heightPx / 2) / bodyHeightPx;
    expect(bodyRatio).toBeGreaterThan(0.7);
    // 展开时 lane 内同样在下半部 —— 展开前后没有换轴。
    const laneRatio =
        (lane.notePreview.blocks[0]!.topPx + lane.notePreview.blocks[0]!.heightPx / 2) /
        lane.heightPx;
    expect(laneRatio).toBeGreaterThan(0.7);
});
