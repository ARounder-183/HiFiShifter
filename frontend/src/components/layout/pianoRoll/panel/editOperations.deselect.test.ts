import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { RefObject } from "react";

import type { SessionState } from "../../../../features/session/sessionSlice";
import type { TimelineResult } from "../../../../types/api";
import { webApi } from "../../../../services/webviewApi";
import type { ParamSelection } from "../paramSelection";
import { resetParamUndoGroupStateForTests } from "../withParamUndoGroup";
import { runEditOp } from "./editOperations";

/*
 * 命令入口（runEditOp）现在先开一个宿主撤销组再执行命令体。这里把两条命令打成
 * 即时返回：本文件测的是 deselect 的工具模式守卫，不测撤销点；不打桩的话 jsdom
 * 会走 invoke 的兜底等待，用例白白慢一秒半。
 */
beforeEach(() => {
    resetParamUndoGroupStateForTests();
    // `begin_undo_group` 的载荷是 `TimelineResult`（它顺手回一份时间线）。这两个
    // 用例只关心"开组发生过"，所以给一个空载荷 —— 写成 `{ ok: true }` 是错的类型，
    // 而它只在 `tsc -b`（带上测试文件的那份 tsconfig）里才会被看见。
    vi.spyOn(webApi, "beginUndoGroup").mockResolvedValue({} as TimelineResult);
    vi.spyOn(webApi, "endUndoGroup").mockResolvedValue({ ok: true });
});

afterEach(() => {
    vi.restoreAllMocks();
});

/** 只构造 `deselect` 分支触达的字段，其余以类型断言豁免。 */
function deselectDeps(toolMode: string, selection: ParamSelection | null) {
    const selectionRef = { current: selection } as RefObject<ParamSelection | null>;
    const setSelectionUi = vi.fn();
    const invalidate = vi.fn();
    const deps = {
        rootTrackId: "root-1",
        s: { toolMode } as unknown as SessionState,
        selectionRef,
        setSelectionUi,
        invalidate,
    } as unknown as Parameters<typeof runEditOp>[0];
    return { deps, selectionRef, setSelectionUi, invalidate };
}

describe("runEditOp — deselect 的工具模式守卫", () => {
    // 回归：usePianoRollEditCommands 的 handleEditOp 依赖数组曾漏掉 s.toolMode，
    // 切回 select 工具后闭包里仍是旧值，Ctrl+D/菜单 deselect 静默无操作。
    // 这里钉住 runEditOp 侧的消费契约：守卫读的是**当下**的 toolMode。
    it("绘制工具下 deselect 是空操作", async () => {
        const { deps, selectionRef, setSelectionUi, invalidate } = deselectDeps("draw", [
            { startFrame: 10, frameCount: 10 },
        ]);
        await runEditOp(deps, "deselect");
        expect(selectionRef.current).toEqual([{ startFrame: 10, frameCount: 10 }]);
        expect(setSelectionUi).not.toHaveBeenCalled();
        expect(invalidate).not.toHaveBeenCalled();
    });

    it("选择工具下 deselect 清空选区", async () => {
        const { deps, selectionRef, setSelectionUi, invalidate } = deselectDeps("select", [
            { startFrame: 10, frameCount: 10 },
        ]);
        await runEditOp(deps, "deselect");
        expect(selectionRef.current).toBeNull();
        expect(setSelectionUi).toHaveBeenCalledWith(null);
        expect(invalidate).toHaveBeenCalled();
    });
});
