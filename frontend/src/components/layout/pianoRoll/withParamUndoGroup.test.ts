/**
 * withParamUndoGroup 的契约。
 *
 * 它守的是"一次用户动作 = 一个宿主撤销块"这件事的三条性质：**失败语义**（撤销
 * 是增强而不是前置条件，收组失败不能被静默吞掉）、**嵌套语义**（内层不再各自
 * 开组，否则内层收组会把外层的 `suppress_history` 清掉，一次手势在插件撤销
 * 栈里被切成几段）、以及**不插微任务跳**（命令体必须同步启动，写入队列的串行
 * 保证依赖调用顺序）。
 */
import { beforeEach, describe, expect, it, vi } from "vitest";

const mocks = vi.hoisted(() => ({
    beginUndoGroup: vi.fn((_label?: string) => Promise.resolve({ ok: true })),
    endUndoGroup: vi.fn(() => Promise.resolve({ ok: true })),
    frontendLog: vi.fn(),
}));

vi.mock("../../../services/webviewApi", () => ({
    webApi: {
        beginUndoGroup: mocks.beginUndoGroup,
        endUndoGroup: mocks.endUndoGroup,
    },
}));

vi.mock("../../../services/frontendLog", () => ({
    frontendLog: mocks.frontendLog,
}));

import {
    beginParamUndoGroup,
    endParamUndoGroup,
    resetParamUndoGroupStateForTests,
    withParamUndoGroup,
} from "./withParamUndoGroup";

beforeEach(() => {
    resetParamUndoGroupStateForTests();
    mocks.beginUndoGroup.mockReset();
    mocks.beginUndoGroup.mockImplementation((_label?: string) => Promise.resolve({ ok: true }));
    mocks.endUndoGroup.mockReset();
    mocks.endUndoGroup.mockImplementation(() => Promise.resolve({ ok: true }));
    mocks.frontendLog.mockReset();
});

describe("withParamUndoGroup", () => {
    it("正常路径：开组 → 执行 → 收组，并返回 body 的结果", async () => {
        const order: string[] = [];
        mocks.beginUndoGroup.mockImplementation(async () => {
            order.push("begin");
            return { ok: true };
        });
        mocks.endUndoGroup.mockImplementation(async () => {
            order.push("end");
            return { ok: true };
        });

        const result = await withParamUndoGroup("param_erase", async () => {
            order.push("body");
            return 42;
        });

        expect(result).toBe(42);
        expect(order).toEqual(["begin", "body", "end"]);
        expect(mocks.frontendLog).not.toHaveBeenCalled();
    });

    it("命令体不等开组回执就启动（写入队列的调用顺序因此不变）", async () => {
        let releaseBegin!: () => void;
        mocks.beginUndoGroup.mockImplementation(
            () =>
                new Promise((resolve) => {
                    releaseBegin = () => resolve({ ok: true });
                }),
        );

        const order: string[] = [];
        const body = vi.fn(async () => {
            order.push("body");
        });
        const pending = withParamUndoGroup("param_block", body);

        // 开组还没回执，命令体已经跑完 —— 这正是"不插微任务跳"的证据。
        expect(order).toEqual(["body"]);
        expect(mocks.beginUndoGroup).toHaveBeenCalledTimes(1);

        releaseBegin();
        await pending;
        expect(mocks.endUndoGroup).toHaveBeenCalledTimes(1);
    });

    it("label 透传给 beginUndoGroup", async () => {
        await withParamUndoGroup("param_block", async () => undefined);
        expect(mocks.beginUndoGroup).toHaveBeenCalledWith("param_block");
    });

    it("body 抛错：仍然收组，且原始错误原样上抛", async () => {
        const boom = new Error("write rejected");
        await expect(
            withParamUndoGroup("param_paste", async () => {
                throw boom;
            }),
        ).rejects.toBe(boom);
        expect(mocks.endUndoGroup).toHaveBeenCalledTimes(1);
    });

    it("body 抛错且收组也抛错：上抛的是 body 的错误", async () => {
        const boom = new Error("write rejected");
        mocks.endUndoGroup.mockImplementation(() => Promise.reject(new Error("end failed")));
        await expect(
            withParamUndoGroup("param_paste", async () => {
                throw boom;
            }),
        ).rejects.toBe(boom);
    });

    it("begin 抛错（桌面 / 非宿主形态）：业务照常执行，收组照发且是幂等的", async () => {
        mocks.beginUndoGroup.mockImplementation(() => Promise.reject(new Error("no such command")));

        const result = await withParamUndoGroup("param_smooth", async () => "written");

        expect(result).toBe("written");
        // 【为什么仍然发 end】失败的 begin 可能只是"开了一半"（IPC 超时 / 后端开块后
        // 报错）。不发 end 那块就永久开着，之后所有编辑并进同一个撤销点。后端对
        // 不存在的手势键什么都不做，所以收组是幂等的。
        expect(mocks.endUndoGroup).toHaveBeenCalledTimes(1);
        // 只记一次 debug：撤销是增强，缺这条命令不是错误。
        expect(mocks.frontendLog).toHaveBeenCalledTimes(1);
        expect(mocks.frontendLog.mock.calls[0][0]).toBe("debug");
    });

    it("body 成功但收组失败：错误上抛（组没关上不能静默）", async () => {
        const endError = new Error("end failed");
        mocks.endUndoGroup.mockImplementation(() => Promise.reject(endError));

        await expect(withParamUndoGroup("param_erase", async () => "ok")).rejects.toBe(endError);
    });

    it("收组失败之后下一次动作仍然能正常开合（计数没被卡住）", async () => {
        mocks.endUndoGroup.mockImplementationOnce(() => Promise.reject(new Error("end failed")));
        await expect(withParamUndoGroup("param_erase", async () => "ok")).rejects.toThrow(
            "end failed",
        );

        mocks.beginUndoGroup.mockClear();
        mocks.endUndoGroup.mockClear();
        await expect(withParamUndoGroup("param_curve", async () => "again")).resolves.toBe("again");
        expect(mocks.beginUndoGroup).toHaveBeenCalledTimes(1);
        expect(mocks.endUndoGroup).toHaveBeenCalledTimes(1);
    });
});

describe("嵌套的撤销组", () => {
    it("内层不再开组：一次用户动作只有一个宿主块", async () => {
        const order: string[] = [];
        mocks.beginUndoGroup.mockImplementation(async () => {
            order.push("begin");
            return { ok: true };
        });
        mocks.endUndoGroup.mockImplementation(async () => {
            order.push("end");
            return { ok: true };
        });

        await withParamUndoGroup("param_curve", async () => {
            order.push("outer");
            await withParamUndoGroup("param_block", async () => {
                order.push("inner");
            });
            order.push("after-inner");
        });

        expect(order).toEqual(["begin", "outer", "inner", "after-inner", "end"]);
        expect(mocks.beginUndoGroup).toHaveBeenCalledTimes(1);
        // 最外层的名字留在宿主撤销栈里，内层不覆盖它。
        expect(mocks.beginUndoGroup).toHaveBeenCalledWith("param_curve");
        expect(mocks.endUndoGroup).toHaveBeenCalledTimes(1);
    });

    it("手势式开合（begin/end 分两次调用）同样参与计数", async () => {
        await beginParamUndoGroup("param_curve");
        // 手势进行中再跑一条命令：被折叠，不产生新的宿主块。
        await withParamUndoGroup("param_block", async () => undefined);
        expect(mocks.beginUndoGroup).toHaveBeenCalledTimes(1);
        expect(mocks.endUndoGroup).not.toHaveBeenCalled();

        await endParamUndoGroup();
        expect(mocks.endUndoGroup).toHaveBeenCalledTimes(1);
    });

    it("内层 begin 返回 false 也不会让外层的组提前关闭", async () => {
        // 这条用例钉住"配对"这件事：即使某次 begin 返回 false，对应的 end 也只能
        // 把层数减回去，不能顺手把外层的组关掉。
        await beginParamUndoGroup("param_curve");
        const inner = await beginParamUndoGroup("param_block");
        expect(inner).toBe(false);
        await endParamUndoGroup();
        expect(mocks.endUndoGroup).not.toHaveBeenCalled();
        await endParamUndoGroup();
        expect(mocks.endUndoGroup).toHaveBeenCalledTimes(1);
    });

    it("多余的 end 不会把组关两次", async () => {
        await beginParamUndoGroup("param_curve");
        await endParamUndoGroup();
        await endParamUndoGroup();
        expect(mocks.endUndoGroup).toHaveBeenCalledTimes(1);
    });
});
