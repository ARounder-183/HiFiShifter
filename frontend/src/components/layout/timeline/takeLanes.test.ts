import { test } from "vitest";

import type { ClipInfo, ClipTakeInfo } from "../../../features/session/sessionTypes";
import type { WaveformSceneClip } from "../../../waveform/sceneBuilder";
import {
    clipToSceneClip,
    expandClipToTakeSceneClips,
    resolveTakeLaneLayouts,
} from "./takeLanes.ts";

test("timeline/takeLanes.test.ts scripted checks", async () => {
    function assertEqual(actual: unknown, expected: unknown, label: string): void {
        const actualJson = JSON.stringify(actual);
        const expectedJson = JSON.stringify(expected);
        if (actualJson !== expectedJson) {
            throw new Error(`${label}: expected ${expectedJson}, received ${actualJson}`);
        }
    }

    function requireExpanded(
        value: WaveformSceneClip[] | null,
        label: string,
    ): WaveformSceneClip[] {
        if (value == null) throw new Error(`${label}: expected expanded lanes, received null`);
        return value;
    }

    function take(overrides: Partial<ClipTakeInfo> = {}): ClipTakeInfo {
        return {
            id: "take",
            name: "Take",
            gain: 1,
            sourceStartSec: 0,
            sourceEndSec: 10,
            playbackRate: 1,
            reversed: false,
            loopEnabled: false,
            channelMode: 0,
            ...overrides,
        };
    }

    function clip(overrides: Partial<ClipInfo> = {}): ClipInfo {
        return {
            id: "clip",
            trackId: "track",
            name: "Clip",
            startSec: 0,
            lengthSec: 5,
            color: "blue",
            gain: 1,
            muted: false,
            sourceStartSec: 0,
            sourceEndSec: 10,
            playbackRate: 1,
            reversed: false,
            loopEnabled: false,
            channelMode: 0,
            snapOffsetSec: 0,
            fadeInSec: 0,
            fadeOutSec: 0,
            fadeInShape: 0,
            fadeOutShape: 0,
            fadeInDir: 0,
            fadeOutDir: 0,
            ...overrides,
        };
    }

    const twoTakes = [
        take({ id: "t1", name: "A", sourcePath: "/a.wav" }),
        take({ id: "t2", name: "B", sourcePath: "/b.wav", sourceStartSec: 2 }),
    ];

    assertEqual(
        expandClipToTakeSceneClips(clip({ takes: twoTakes, activeTakeId: "t1" }), false, 40),
        null,
        "disabled option yields no lanes",
    );
    assertEqual(
        expandClipToTakeSceneClips(clip({ takes: [twoTakes[0]], activeTakeId: "t1" }), true, 40),
        null,
        "single audio take yields no lanes",
    );
    assertEqual(
        expandClipToTakeSceneClips(clip({ takes: twoTakes, activeTakeId: "t1" }), true, 27),
        null,
        "insufficient body height yields no lanes",
    );

    const expanded = requireExpanded(
        expandClipToTakeSceneClips(clip({ takes: twoTakes, activeTakeId: "t1" }), true, 40),
        "two-take clip",
    );
    assertEqual(
        expanded.map((entry) => entry.id),
        ["clip::take::t1", "clip::take::t2"],
        "expanded scene clips use take-scoped ids",
    );
    assertEqual(
        expanded.map((entry) => [entry.laneTopPx, entry.laneHeightPx]),
        [
            [0, 20],
            [20, 20],
        ],
        "lane bands tile the clip body",
    );
    assertEqual(
        expanded.map((entry) => entry.inactive),
        [false, true],
        "non-active takes are flagged inactive",
    );
    assertEqual(
        expanded.map((entry) => entry.sourcePath),
        ["/a.wav", "/b.wav"],
        "each lane renders its own take source",
    );

    const remainder = requireExpanded(
        expandClipToTakeSceneClips(
            clip({
                takes: [
                    take({ id: "t1", sourcePath: "/a.wav" }),
                    take({ id: "t2", sourcePath: "/b.wav" }),
                    take({ id: "t3", sourcePath: "/c.wav" }),
                ],
                activeTakeId: "t1",
            }),
            true,
            50,
        ),
        "three-take clip",
    );
    /*
     * **等高**（I406）：50px / 3 条 = 16px 一条，余下的 2px 留在 body 底部。
     * 旧实现把最后一条拉高到 18px —— 那会让同一音高在不同 lane 落在不同 y。
     */
    assertEqual(
        remainder.map((entry) => [entry.laneTopPx, entry.laneHeightPx]),
        [
            [0, 16],
            [16, 16],
            [32, 16],
        ],
        "all lanes are the same height; the remainder stays at the bottom",
    );

    const slipped = requireExpanded(
        expandClipToTakeSceneClips(
            clip({
                takes: twoTakes,
                activeTakeId: "t1",
                sourceStartSec: 3,
                sourceEndSec: 13,
            }),
            true,
            40,
        ),
        "slipped clip",
    );
    assertEqual(
        [slipped[0].sourceStartSec, slipped[0].sourceEndSec],
        [3, 13],
        "the active lane consumes the clip-level slip projection",
    );
    assertEqual(
        [slipped[1].sourceStartSec, slipped[1].sourceEndSec],
        [2, 10],
        "inactive lanes keep their own take windows",
    );

    const stretched = requireExpanded(
        expandClipToTakeSceneClips(
            clip({
                takes: [
                    take({ id: "t1", sourcePath: "/a.wav", playbackRate: 1.5 }),
                    take({ id: "t2", sourcePath: "/b.wav", playbackRate: 4 }),
                ],
                activeTakeId: "t1",
                clipPlaybackRate: 2,
            }),
            true,
            40,
        ),
        "stretched clip",
    );
    assertEqual(
        stretched.map((entry) => entry.playbackRate),
        [3, 8],
        "lane playback rates compose clip and take rates",
    );

    const clipped = requireExpanded(
        expandClipToTakeSceneClips(
            clip({
                takes: [
                    take({ id: "t1", sourcePath: "/a.wav", playbackRate: 9 }),
                    take({ id: "t2", sourcePath: "/b.wav", playbackRate: 0.01 }),
                ],
                activeTakeId: "t1",
                clipPlaybackRate: 5,
            }),
            true,
            40,
        ),
        "clamped clip",
    );
    assertEqual(
        clipped.map((entry) => entry.playbackRate),
        [10, 1],
        "lane playback rates clamp to the sane range",
    );

    const midiActive = requireExpanded(
        expandClipToTakeSceneClips(
            clip({
                takes: [
                    take({
                        id: "midi",
                        name: "MIDI take",
                        // 音符内容才是"这是 MIDI take"的判据（`takeLanes.isAudioTake`）。
                        midiNoteData: [
                            { startSec: 0, endSec: 1, note: 60, velocity: 100, channel: 0 },
                        ],
                    }),
                    take({ id: "t2", sourcePath: "/b.wav" }),
                    take({ id: "t3", sourcePath: "/c.wav" }),
                ],
                activeTakeId: "midi",
            }),
            true,
            45,
        ),
        "midi-active clip",
    );
    assertEqual(
        midiActive.map((entry) => [entry.sourcePath, entry.inactive]),
        [
            ["/b.wav", true],
            ["/c.wav", true],
        ],
        "audio takes still expand when the active take is MIDI",
    );

    const faded = requireExpanded(
        expandClipToTakeSceneClips(
            clip({ takes: twoTakes, activeTakeId: "t1", fadeInSec: 0.5, muted: true }),
            true,
            40,
        ),
        "faded clip",
    );
    assertEqual(
        faded.map((entry) => [entry.fadeInSec, entry.muted, entry.lengthSec]),
        [
            [0.5, true, 5],
            [0.5, true, 5],
        ],
        "clip-level fades, mute and length carry over to every lane",
    );

    // 插件占位：宿主枚举出的 take **不带** sourcePath（PCM 只能经 ARA 授权取得），
    // 但它们仍是音频 take —— lane 必须展开，否则用户看不到"这个 item 有几个 take"。
    assertEqual(
        resolveTakeLaneLayouts(
            clip({
                takes: [take({ id: "h1" }), take({ id: "h2" }), take({ id: "h3" })],
                activeTakeId: "h2",
            }),
            true,
            45,
        )?.map((lane) => [lane.takeId, lane.inactive]),
        [
            ["h1", true],
            ["h2", false],
            ["h3", true],
        ],
        "host takes without a source path still get lanes",
    );

    // MIDI Take 与音频 Take 平级：即使一条音频都没有，lane 布局也必须列出全部
    // MIDI Take（音符预览由时间轴画布细节层绘制，不经过波形面）。
    assertEqual(
        resolveTakeLaneLayouts(
            clip({
                takes: [
                    take({ id: "m1", midiContentKind: "midi_take", midiTakeNoteCount: 1 }),
                    take({ id: "m2", midiContentKind: "midi_take", midiTakeNoteCount: 1 }),
                ],
                activeTakeId: "m1",
            }),
            true,
            40,
        )?.map((lane) => [lane.takeId, lane.inactive]),
        [
            ["m1", false],
            ["m2", true],
        ],
        "MIDI-only clips still get take lanes",
    );
});

test("waveform amplitudes include the item layer and every take's own gain", () => {
    const base = (overrides: Partial<ClipInfo>): ClipInfo =>
        ({
            id: "c",
            trackId: "t",
            name: "c",
            startSec: 0,
            lengthSec: 1,
            color: "blue",
            gain: 1,
            clip_gain: 1,
            muted: false,
            sourceStartSec: 0,
            sourceEndSec: 1,
            playbackRate: 1,
            reversed: false,
            loopEnabled: false,
            channelMode: 0,
            snapOffsetSec: 0,
            fadeInSec: 0,
            fadeOutSec: 0,
            fadeInShape: 0,
            fadeOutShape: 0,
            fadeInDir: 0,
            fadeOutDir: 0,
            ...overrides,
        }) as ClipInfo;
    const takes = [
        {
            id: "a",
            name: "A",
            gain: 0.5,
            sourcePath: "/a.wav",
            sourceStartSec: 0,
            sourceEndSec: 1,
            playbackRate: 1,
            reversed: false,
            loopEnabled: false,
            channelMode: 0,
        },
        {
            id: "b",
            name: "B",
            gain: -0.25,
            sourcePath: "/b.wav",
            sourceStartSec: 0,
            sourceEndSec: 1,
            playbackRate: 1,
            reversed: false,
            loopEnabled: false,
            channelMode: 0,
        },
    ] as ClipTakeInfo[];
    const clip = base({ gain: -0.5, clip_gain: 2, takes, activeTakeId: "a", sourcePath: "/a.wav" });
    const single = clipToSceneClip(clip);
    if (single?.amplitudeGain !== 1) throw new Error("single lane must be |2 × -0.5| = 1");
    const expanded = expandClipToTakeSceneClips(clip, true, 40);
    const amplitudes = expanded?.map((entry) => entry.amplitudeGain);
    if (JSON.stringify(amplitudes) !== JSON.stringify([1, 0.5])) {
        throw new Error(
            "multi lanes must be |item × each take|, got " + JSON.stringify(amplitudes),
        );
    }
});
