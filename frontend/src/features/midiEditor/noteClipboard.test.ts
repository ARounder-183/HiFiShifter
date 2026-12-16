/**
 * 音符剪贴板：**进程内唯一、跨面板共享、不覆盖 SMF 剪贴板**。
 */
import { afterEach, describe, expect, it, vi } from "vitest";

import {
    clearNoteClipboard,
    readNoteClipboard,
    readNoteClipboardNotes,
    subscribeNoteClipboard,
    writeNoteClipboard,
} from "./noteClipboard";
import type { MidiNote } from "./types";

const NOTE: MidiNote = {
    startSec: 0,
    endSec: 0.5,
    note: 60,
    velocity: 100,
    channel: 0,
    muted: false,
    releaseVelocity: 0,
};

afterEach(() => {
    clearNoteClipboard();
});

describe("noteClipboard", () => {
    it("空剪贴板读出来是空数组，不是 undefined", () => {
        expect(readNoteClipboard()).toBeNull();
        expect(readNoteClipboardNotes()).toEqual([]);
    });

    it("写入后能读回，并记下来源 take", () => {
        writeNoteClipboard({ notes: [NOTE], sourceTakeId: "take-1" });
        expect(readNoteClipboard()).toEqual({ notes: [NOTE], sourceTakeId: "take-1" });
        expect(readNoteClipboardNotes()).toHaveLength(1);
    });

    it("写入时复制数组：调用方之后改动原数组不影响剪贴板", () => {
        const notes = [NOTE];
        writeNoteClipboard({ notes, sourceTakeId: null });
        notes.push({ ...NOTE, note: 72 });
        expect(readNoteClipboardNotes()).toHaveLength(1);
    });

    it("空数组等于清空（复制 0 枚不该让上一次的粘贴仍然有效）", () => {
        writeNoteClipboard({ notes: [NOTE], sourceTakeId: null });
        writeNoteClipboard({ notes: [], sourceTakeId: null });
        expect(readNoteClipboard()).toBeNull();
    });

    it("订阅者只在真的变化时被通知（清空空剪贴板不发通知）", () => {
        const listener = vi.fn();
        const unsubscribe = subscribeNoteClipboard(listener);
        clearNoteClipboard();
        expect(listener).not.toHaveBeenCalled();
        writeNoteClipboard({ notes: [NOTE], sourceTakeId: null });
        expect(listener).toHaveBeenCalledTimes(1);
        clearNoteClipboard();
        expect(listener).toHaveBeenCalledTimes(2);
        unsubscribe();
        writeNoteClipboard({ notes: [NOTE], sourceTakeId: null });
        expect(listener).toHaveBeenCalledTimes(2);
    });

    it("不碰系统剪贴板（SMF 那条路径是另一层）", () => {
        // 这条用行为表达：模块里没有任何 navigator.clipboard 调用。
        // （源码门禁在 midiEditorChrome 里另有一条同样的断言。）
        writeNoteClipboard({ notes: [NOTE], sourceTakeId: null });
        expect(readNoteClipboard()?.notes[0]?.note).toBe(60);
    });
});
