// @vitest-environment jsdom
/*
 * handleEditOp 的闭包必须拿到**当下**的 toolMode。
 *
 * 【为什么必须有这条】回归（de6851c5）：handleEditOp 的依赖数组曾漏掉 `s.toolMode`
 * —— 工具切换后 useCallback 的闭包仍持有旧的 `s` 对象，`editOperations` 的 deselect
 * 守卫（`if (s.toolMode !== "select") return`）读到的是闭包里的旧值，表现为
 * "切回 select 工具后 Ctrl+D / 菜单 deselect 静默无操作"。
 *
 * 与 `editOperations.deselect.test.ts` 的分工：那份钉的是 `runEditOp` 消费**当下**
 * 值的契约（守卫本身没问题）；这份钉的是把**当下**值送进闭包的那根线 ——
 * 没有它，把 deps 里的 `s.toolMode` 再删掉一次，测试依然全绿。
 */
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import type { SessionState } from "../../../../features/session/sessionSlice";
import type { TimelineResult } from "../../../../types/api";
import { webApi } from "../../../../services/webviewApi";
import type { ParamSelection } from "../paramSelection";
import { resetParamUndoGroupStateForTests } from "../withParamUndoGroup";
import { usePianoRollEditCommands } from "./usePianoRollEditCommands";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

/*
 * 命令入口（handleEditOp → runEditOp）现在会先开一个宿主撤销组再执行命令体，
 * 所以命令体落在**下一个微任务**里。这里把两条命令打成即时返回，否则 jsdom 下
 * 会走 invoke 的 pywebview 兜底等待（1.5 s），断言先于命令体执行。
 */
beforeEach(() => {
    // 模块级的开合计数跨用例存活：这里复位，否则前一个用例没收干净的层会让
    // 后一个用例"看起来没开组"。
    resetParamUndoGroupStateForTests();
    // `begin_undo_group` 的载荷是 `TimelineResult`（它顺手回一份时间线）。这两个
    // 用例只关心"开组发生过"，所以给一个空载荷 —— 写成 `{ ok: true }` 是错的类型，
    // 而它只在 `tsc -b`（带上测试文件的那份 tsconfig）里才会被看见。
    vi.spyOn(webApi, "beginUndoGroup").mockResolvedValue({} as TimelineResult);
    vi.spyOn(webApi, "endUndoGroup").mockResolvedValue({ ok: true });
});

const mounted: Array<() => Promise<void>> = [];
afterEach(async () => {
    while (mounted.length) await mounted.pop()?.();
    vi.restoreAllMocks();
});

/** 让「开组 → 命令体」这条微任务链跑完（宏任务冲刷，不依赖 act 的微任务次数）。 */
async function flushEditOp(): Promise<void> {
    await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 0));
    });
}

/** deselect 分支与挂载 effect 只触达这几个字段；其余入参以类型断言豁免。 */
interface HarnessInputs {
    rootTrackId: string;
    selectionRef: { current: ParamSelection | null };
    setSelectionUi: (selection: ParamSelection | null) => void;
    invalidate: () => void;
    clipboardRef: { current: unknown };
    paramBlockToolActive?: boolean;
    paramBlockSelectAllRanges?: () => ParamSelection | null;
}

function Harness({
    toolMode,
    inputs,
    handleEditActionRef,
}: {
    toolMode: string;
    inputs: HarnessInputs;
    handleEditActionRef: { current: (op: string) => void };
}) {
    usePianoRollEditCommands({
        ...inputs,
        paramBlockToolActive: inputs.paramBlockToolActive ?? false,
        s: { toolMode } as unknown as SessionState,
        handleEditActionRef,
        openVibratoDialog: () => {},
    } as unknown as Parameters<typeof usePianoRollEditCommands>[0]);
    return null;
}

test("工具切回 select 后，deselect 读到的是当下的工具模式", async () => {
    const setSelectionUi = vi.fn();
    const invalidate = vi.fn();
    const selectionRef: { current: ParamSelection | null } = {
        current: [{ startFrame: 10, frameCount: 10 }],
    };
    // 生产派发路径正是这枚 ref：hook 在渲染期把它刷成最新的 handleEditOp（见文件头）。
    // 不用 useRef：它不在组件里，RefObject 形状的可变对象就是 hook 需要的全部。
    const handleEditActionRef: { current: (op: string) => void } = { current: () => {} };
    const inputs: HarnessInputs = {
        rootTrackId: "root-1",
        selectionRef,
        setSelectionUi,
        invalidate,
        // 挂载时的剪贴板对齐 effect 会写它（读到 null 即空载荷，无需后端）。
        clipboardRef: { current: null },
    };

    const host = document.createElement("div");
    document.body.append(host);
    const root = createRoot(host);
    const render = (toolMode: string) =>
        act(async () => {
            root.render(
                <Harness
                    toolMode={toolMode}
                    inputs={inputs}
                    handleEditActionRef={handleEditActionRef}
                />,
            );
        });
    mounted.push(async () => {
        await act(async () => root.unmount());
        host.remove();
    });

    await render("draw");
    // 工具切换：闭包必须跟着刷新（deps 数组含 s.toolMode；漏掉它则此处仍是 draw）。
    await render("select");
    await act(async () => {
        handleEditActionRef.current("deselect");
    });
    await flushEditOp();

    expect(selectionRef.current).toBeNull();
    expect(setSelectionUi).toHaveBeenCalledWith(null);
    expect(invalidate).toHaveBeenCalled();
    // 一次菜单命令 = 一个宿主撤销组：入口必须开组并在命令体之后收组。
    // 标签按 op 分档（见 editOperations 的 paramUndoLabelForOp），deselect 走默认档。
    expect(webApi.beginUndoGroup).toHaveBeenCalledWith("param_curve");
    expect(webApi.endUndoGroup).toHaveBeenCalledTimes(1);
});

test("block 子模式全选调用块覆盖区间，而不是整条曲线", async () => {
    const setSelectionUi = vi.fn();
    const invalidate = vi.fn();
    const selectionRef: { current: ParamSelection | null } = { current: null };
    const handleEditActionRef: { current: (op: string) => void } = { current: () => {} };
    const ranges = [{ startFrame: 12, frameCount: 24 }];
    const inputs: HarnessInputs = {
        rootTrackId: "root-1",
        selectionRef,
        setSelectionUi,
        invalidate,
        clipboardRef: { current: null },
        paramBlockToolActive: true,
        paramBlockSelectAllRanges: () => ranges,
    };

    const host = document.createElement("div");
    document.body.append(host);
    const root = createRoot(host);
    mounted.push(async () => {
        await act(async () => root.unmount());
        host.remove();
    });

    await act(async () => {
        root.render(
            <Harness toolMode="select" inputs={inputs} handleEditActionRef={handleEditActionRef} />,
        );
    });
    await act(async () => {
        handleEditActionRef.current("selectAll");
    });
    await flushEditOp();

    expect(selectionRef.current).toEqual(ranges);
    expect(setSelectionUi).toHaveBeenCalledWith(ranges);
    expect(invalidate).toHaveBeenCalled();
});
