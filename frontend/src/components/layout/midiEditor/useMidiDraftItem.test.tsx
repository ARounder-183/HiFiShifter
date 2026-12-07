// @vitest-environment jsdom
/**
 * 草稿片段的**物化**契约。
 *
 * 这四条都不是"能不能建出来"，而是"什么时候建、建几次、失败之后会怎样"：
 *
 * 1. 已经有片段 ⇒ 一次 IPC 都不发；
 * 2. 草稿 ⇒ 建片段 + 绑定 + **等快照落地**（乐观层要求提交那一刻快照已存在）；
 * 3. 连续两次快速绘制 ⇒ 只建一个（在途 promise 复用）；
 * 4. 建不出来 ⇒ 返回 null 且**不提交**（草稿保留，用户可以再试）。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { MidiTakeSnapshot } from "../../../features/midiEditor/types";
import type { MidiTakeTarget } from "./midiItemTarget";
import { resolveMidiDraftWindow } from "../../../features/midiEditor/itemWindow";
import { useMidiDraftItem, type MidiDraftItemApi } from "./useMidiDraftItem";
import { midiSessionBindingKey, readMidiSession } from "./midiEditorSessionCache";

const params = vi.hoisted(() => ({
    createMidiClip: vi.fn(),
    createMidiItem: vi.fn(),
}));
const host = vi.hoisted(() => ({ mode: "standalone" as "standalone" | "plugin" }));

vi.mock("../../../services/api/params", () => ({ paramsApi: params }));
vi.mock("../../../services/hostCapabilities", () => ({
    hostMode: () => host.mode,
}));

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const DRAFT: MidiTakeTarget = {
    kind: "draft",
    trackId: "track-1",
    itemWindow: resolveMidiDraftWindow(8),
    role: "midi_take",
    writable: true,
};

const ITEM: MidiTakeTarget = {
    kind: "take",
    clipId: "clip-existing",
    takeId: null,
    trackId: "track-1",
    startSec: 0,
    itemWindow: resolveMidiDraftWindow(8),
    role: "midi_take",
    writable: true,
};

let host_: HTMLDivElement;
let root: Root;
let api: MidiDraftItemApi | null = null;

beforeEach(() => {
    params.createMidiClip.mockReset();
    params.createMidiItem.mockReset();
    host.mode = "standalone";
    host_ = document.createElement("div");
    document.body.append(host_);
    root = createRoot(host_);
    api = null;
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
});

function Harness(props: {
    target: MidiTakeTarget;
    readSnapshot: () => MidiTakeSnapshot | null;
    bind: (clipId: string) => void;
    readViewport?: () => {
        pxPerSec: number;
        rowHeightPx: number;
        scrollLeftPx: number;
        scrollTopPx: number;
    } | null;
}) {
    const value = useMidiDraftItem({
        itemTarget: props.target,
        readDraftStartSec: () => 4,
        draftLengthSec: 8,
        readSnapshot: props.readSnapshot,
        readViewport: props.readViewport ?? (() => null),
        bind: props.bind,
        nextName: () => "MIDI 1",
        dispatch: (() => ({
            unwrap: async () => ({ clips: [] }),
        })) as never,
    });
    api = value;
    return null;
}

async function mount(props: Parameters<typeof Harness>[0]): Promise<MidiDraftItemApi> {
    await act(async () => {
        root.render(<Harness {...props} />);
    });
    if (!api) throw new Error("harness did not mount");
    return api;
}

/** 让轮询真的走一轮（`waitForSnapshot` 用 setTimeout）。 */
async function settle(ms = 64): Promise<void> {
    await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, ms));
    });
}

describe("useMidiDraftItem.ensureItem", () => {
    it("已经有片段：直接返回它的 id，一次 IPC 都不发", async () => {
        const value = await mount({ target: ITEM, readSnapshot: () => null, bind: () => {} });
        await expect(value.ensureItem()).resolves.toBe("clip-existing");
        expect(params.createMidiClip).not.toHaveBeenCalled();
        expect(params.createMidiItem).not.toHaveBeenCalled();
    });

    it("草稿：建片段 → 绑定 → 等快照落地 → 返回新 id", async () => {
        params.createMidiClip.mockResolvedValue({ ok: true, created_clip_ids: ["clip-new"] });
        let snapshot: MidiTakeSnapshot | null = null;
        let bound: string | null = null;
        const value = await mount({
            target: DRAFT,
            readSnapshot: () => snapshot,
            bind: (clipId) => {
                bound = clipId;
                // 模拟"绑定生效之后会话把快照读回来了"。
                snapshot = { clipId } as MidiTakeSnapshot;
            },
        });
        await expect(value.ensureItem()).resolves.toBe("clip-new");
        expect(params.createMidiClip).toHaveBeenCalledWith("track-1", 4, 8, "MIDI 1", false);
        expect(bound).toBe("clip-new");
    });

    it("物化把当前视口种给新绑定（交接不重置滚动 / 缩放）", async () => {
        params.createMidiClip.mockResolvedValue({ ok: true, created_clip_ids: ["clip-seeded"] });
        let snapshot: MidiTakeSnapshot | null = null;
        const value = await mount({
            target: DRAFT,
            readSnapshot: () => snapshot,
            bind: (clipId) => {
                snapshot = { clipId } as MidiTakeSnapshot;
            },
            readViewport: () => ({
                pxPerSec: 96,
                rowHeightPx: 11,
                scrollLeftPx: 480,
                scrollTopPx: 96,
            }),
        });
        await expect(value.ensureItem()).resolves.toBe("clip-seeded");
        // 新绑定在**绑定那一刻**就已经有视口缓存 ⇒ 会话层不会再中置音高。
        expect(readMidiSession(midiSessionBindingKey("clip-seeded", null))?.viewport).toEqual({
            pxPerSec: 96,
            rowHeightPx: 11,
            scrollLeftPx: 480,
            scrollTopPx: 96,
        });
    });

    it("草稿但宿主不允许写：返回 null，不发 IPC", async () => {
        const value = await mount({
            target: { ...DRAFT, writable: false },
            readSnapshot: () => null,
            bind: () => {},
        });
        await expect(value.ensureItem()).resolves.toBeNull();
        expect(params.createMidiClip).not.toHaveBeenCalled();
    });

    it("并发两次绘制只建一个片段", async () => {
        params.createMidiClip.mockResolvedValue({ ok: true, created_clip_ids: ["clip-new"] });
        let snapshot: MidiTakeSnapshot | null = null;
        const value = await mount({
            target: DRAFT,
            readSnapshot: () => snapshot,
            bind: (clipId) => {
                snapshot = { clipId } as MidiTakeSnapshot;
            },
        });
        const [a, b] = await Promise.all([value.ensureItem(), value.ensureItem()]);
        expect(a).toBe("clip-new");
        expect(b).toBe("clip-new");
        expect(params.createMidiClip).toHaveBeenCalledTimes(1);
    });

    it("后端拒绝：返回 null（不提交），草稿保留", async () => {
        params.createMidiClip.mockResolvedValue({ ok: false, error: "nope" });
        const value = await mount({ target: DRAFT, readSnapshot: () => null, bind: () => {} });
        await expect(value.ensureItem()).resolves.toBeNull();
    });

    it("插件模式 createMidiItem 被拒：返回 null，不去按名字误绑旧片段", async () => {
        host.mode = "plugin";
        params.createMidiItem.mockResolvedValue({ ok: false, error: "create_failed" });
        let bound = false;
        const value = await mount({
            target: DRAFT,
            readSnapshot: () => null,
            bind: () => {
                bound = true;
            },
        });
        await expect(value.ensureItem()).resolves.toBeNull();
        expect(params.createMidiItem).toHaveBeenCalledTimes(1);
        expect(bound).toBe(false);
    });

    it("绑定之后快照一直没到：超时返回 null，而不是拿旧快照去提交", async () => {
        params.createMidiClip.mockResolvedValue({ ok: true, created_clip_ids: ["clip-new"] });
        const value = await mount({
            target: DRAFT,
            readSnapshot: () => null,
            bind: () => {},
        });
        // 超时 2s；这里用假定时器把它推完，避免真的等两秒。
        vi.useFakeTimers();
        const pending = value.ensureItem();
        await vi.advanceTimersByTimeAsync(2400);
        await expect(pending).resolves.toBeNull();
        vi.useRealTimers();
        await settle(0);
    });

    it("插件模式走宿主 item（`createMidiItem`）", async () => {
        host.mode = "plugin";
        params.createMidiItem.mockResolvedValue({ ok: true });
        let snapshot: MidiTakeSnapshot | null = null;
        const value = await mount({
            target: DRAFT,
            readSnapshot: () => snapshot,
            bind: (clipId) => {
                snapshot = { clipId } as MidiTakeSnapshot;
            },
        });
        // dispatch 的假 timeline 里没有匹配的 clip ⇒ 建不出来，返回 null。
        await expect(value.ensureItem()).resolves.toBeNull();
        expect(params.createMidiItem).toHaveBeenCalledWith("track-1", 4, 8, "MIDI 1", false);
    });
});
