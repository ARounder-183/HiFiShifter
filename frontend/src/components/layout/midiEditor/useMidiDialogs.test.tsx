// @vitest-environment jsdom
/**
 * 对话框联合的**绑定纪律**（F-11 / F-17）。
 *
 * 【为什么这组测试值得存在】菜单早就"绑定一变就收起"（`useMidiEditorMenu`），
 * 对话框没有 —— 于是"打开量化对话框 → 用快捷键切到另一个片段 → 点确定"会把参数
 * 写到**另一个片段**上。同一个缺陷，上一轮只修了一半。
 *
 * 第二条同样隐蔽：`openWith` 曾经把**带载荷**的对话框写进记忆表，于是下次从
 * "按通道"入口打开音高参考提取，界面里却是上一次的"选中音符"作用域。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it } from "vitest";

import type { MidiDialogsApi } from "./midiDialogs";
import { useMidiDialogs } from "./useMidiDialogs";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let host: HTMLDivElement;
let root: Root;
let api: MidiDialogsApi | null = null;

function Probe({ bindingKey }: { bindingKey: string }) {
    api = useMidiDialogs(bindingKey);
    return null;
}

async function mount(bindingKey: string) {
    await act(async () => {
        root.render(<Probe bindingKey={bindingKey} />);
    });
}

beforeEach(() => {
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
    api = null;
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
});

it("换绑定就关闭当前对话框", async () => {
    await mount("clip-a|take-1");
    await act(async () => api!.open("quantize"));
    expect(api!.current.kind).toBe("quantize");

    await mount("clip-b|take-2");
    expect(api!.current.kind).toBe("none");
});

it("openWith 不写记忆：下一次 open 拿到的是默认载荷", async () => {
    await mount("clip-a|take-1");
    await act(async () => api!.openWith({ kind: "pitchReferenceExtract", scope: "channels" }));
    expect(api!.current).toEqual({ kind: "pitchReferenceExtract", scope: "channels" });

    await act(async () => api!.close());
    await act(async () => api!.open("pitchReferenceExtract"));
    expect(api!.current).toEqual({ kind: "pitchReferenceExtract", scope: "selection" });
});

it("patch 写记忆：再次打开回到用户调过的值", async () => {
    await mount("clip-a|take-1");
    await act(async () => api!.open("transpose"));
    await act(async () => api!.patch({ kind: "transpose", semitones: 7 }));
    await act(async () => api!.close());
    await act(async () => api!.open("transpose"));
    expect(api!.current).toEqual({ kind: "transpose", semitones: 7 });
});

it("同一时刻只有一个对话框：打开另一个会替换当前那一个", async () => {
    await mount("clip-a|take-1");
    await act(async () => api!.open("quantize"));
    await act(async () => api!.open("humanize"));
    expect(api!.current.kind).toBe("humanize");
});
