/**
 * withParamUndoGroup 的契约。
 *
 * 它守的是"一次用户动作 = 一个宿主撤销块"的性质：失败语义（撤销是增强而不是
 * 前置条件，收组失败不能被静默吞掉）、串行语义（上一笔 end 回执完成之前下一笔
 * 既不发 begin 也不启动 body —— 不能把并发手势当嵌套合并）、显式嵌套（传父
 * lease 才共享宿主块），以及空闲时不插微任务跳（命令体同步启动）。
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
    withParamUndoGroupAwaitBegin,
} from "./withParamUndoGroup";

const flush = () => new Promise<void>((resolve) => setTimeout(resolve, 0));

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

    it("空闲时命令体不等开组回执就启动（写入队列的调用顺序因此不变）", async () => {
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

    it("awaitBegin 版本等开组回执后才执行 body（精确输入只留一个撤销步）", async () => {
        let releaseBegin!: () => void;
        mocks.beginUndoGroup.mockImplementation(
            () =>
                new Promise((resolve) => {
                    releaseBegin = () => resolve({ ok: true });
                }),
        );
        const body = vi.fn(async () => "written");
        const pending = withParamUndoGroupAwaitBegin("param_curve", body);

        await flush();
        expect(body).not.toHaveBeenCalled();

        releaseBegin();
        await expect(pending).resolves.toBe("written");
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
        // 报错）。不发 end 那块就永久开着，之后所有编辑并进同一个撤销点。
        expect(mocks.endUndoGroup).toHaveBeenCalledTimes(1);
        // 只记一次 debug：撤销是增强，缺这条命令不是错误。
        expect(mocks.frontendLog).toHaveBeenCalledTimes(1);
        expect(mocks.frontendLog.mock.calls[0][0]).toBe("debug");
    });

    it("begin 因另一层组开着失败：业务照常，但不得发 end 关掉别人的组", async () => {
        mocks.beginUndoGroup.mockImplementation(() =>
            Promise.reject(new Error("nested gesture group while one is open")),
        );

        const result = await withParamUndoGroup("param_curve", async () => "written");

        expect(result).toBe("written");
        expect(mocks.endUndoGroup).not.toHaveBeenCalled();
    });

    it("body 成功但收组失败：错误上抛（组没关上不能静默）", async () => {
        const endError = new Error("end failed");
        mocks.endUndoGroup.mockImplementation(() => Promise.reject(endError));

        await expect(withParamUndoGroup("param_erase", async () => "ok")).rejects.toBe(endError);
    });

    it("收组失败之后下一次动作仍然能正常开合（队列没被卡住）", async () => {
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

describe("并发手势串行（不能把两笔独立手势当嵌套合并）", () => {
    it("上一笔没结束时，下一笔不发 begin、不启动 body", async () => {
        const order: string[] = [];
        let releaseBody!: () => void;
        let releaseEnd!: () => void;
        mocks.beginUndoGroup.mockImplementation(async (label?: string) => {
            order.push(`begin:${label}`);
            return { ok: true };
        });
        mocks.endUndoGroup.mockImplementationOnce(
            () =>
                new Promise((resolve) => {
                    order.push("end:first");
                    releaseEnd = () => resolve({ ok: true });
                }),
        );
        mocks.endUndoGroup.mockImplementation(async () => {
            order.push("end:later");
            return { ok: true };
        });

        const first = withParamUndoGroup("param_curve", async () => {
            order.push("body:first");
            await new Promise<void>((resolve) => {
                releaseBody = resolve;
            });
            order.push("body:first:done");
        });
        const second = withParamUndoGroup("param_block", async () => {
            order.push("body:second");
            return "second";
        });

        // 第二笔已经在排队：既没有发 begin，也没有跑 body。
        expect(order).toEqual(["begin:param_curve", "body:first"]);
        expect(mocks.beginUndoGroup).toHaveBeenCalledTimes(1);

        releaseBody();
        await flush();
        expect(order).toEqual(["begin:param_curve", "body:first", "body:first:done", "end:first"]);
        // 第一笔的 end 回执还没回来：第二笔仍然不能开始。
        expect(mocks.beginUndoGroup).toHaveBeenCalledTimes(1);
        expect(order).not.toContain("body:second");

        releaseEnd();
        await expect(second).resolves.toBe("second");
        expect(order).toEqual([
            "begin:param_curve",
            "body:first",
            "body:first:done",
            "end:first",
            "begin:param_block",
            "body:second",
            "end:later",
        ]);
        await first;
    });

    it("两笔同时发起：第二笔等第一笔 end 回执后才发 begin", async () => {
        const order: string[] = [];
        let releaseEnd!: () => void;
        mocks.beginUndoGroup.mockImplementation(async (label?: string) => {
            order.push(`begin:${label}`);
            return { ok: true };
        });
        mocks.endUndoGroup.mockImplementationOnce(
            () =>
                new Promise((resolve) => {
                    order.push("end:first");
                    releaseEnd = () => resolve({ ok: true });
                }),
        );
        mocks.endUndoGroup.mockImplementation(async () => {
            order.push("end:second");
            return { ok: true };
        });

        const first = withParamUndoGroup("param_curve", async () => {
            order.push("body:first");
        });
        const second = withParamUndoGroup("param_block", async () => {
            order.push("body:second");
        });
        await flush();
        expect(order).toEqual(["begin:param_curve", "body:first", "end:first"]);
        expect(mocks.beginUndoGroup).toHaveBeenCalledTimes(1);
        releaseEnd();
        await Promise.all([first, second]);
        expect(order).toEqual([
            "begin:param_curve",
            "body:first",
            "end:first",
            "begin:param_block",
            "body:second",
            "end:second",
        ]);
    });

    it("上一笔还在等待写入时开始下一笔：两笔各自一个宿主块", async () => {
        const order: string[] = [];
        mocks.beginUndoGroup.mockImplementation(async (label?: string) => {
            order.push(`begin:${label}`);
            return { ok: true };
        });
        mocks.endUndoGroup.mockImplementation(async () => {
            order.push("end");
            return { ok: true };
        });

        const first = withParamUndoGroup("param_curve", async () => {
            await flush();
            order.push("write:first");
        });
        const second = withParamUndoGroup("param_curve", async () => {
            order.push("write:second");
        });
        await Promise.all([first, second]);

        expect(mocks.beginUndoGroup).toHaveBeenCalledTimes(2);
        expect(mocks.endUndoGroup).toHaveBeenCalledTimes(2);
        expect(order).toEqual([
            "begin:param_curve",
            "write:first",
            "end",
            "begin:param_curve",
            "write:second",
            "end",
        ]);
    });
});

describe("显式 lease 与嵌套", () => {
    it("begin/end 按 lease 配对；重复 end 是 no-op", async () => {
        const lease = beginParamUndoGroup("param_curve");
        expect(lease.owner).toBe(true);
        await expect(lease.opened).resolves.toBe(true);
        await endParamUndoGroup(lease);
        await endParamUndoGroup(lease);
        expect(mocks.beginUndoGroup).toHaveBeenCalledTimes(1);
        expect(mocks.endUndoGroup).toHaveBeenCalledTimes(1);
    });

    it("排队中的 lease 先给 queued，再给 opened；写入必须等 queued", async () => {
        const first = beginParamUndoGroup("param_curve");
        const second = beginParamUndoGroup("param_block");
        expect(second.queued).not.toBeNull();
        expect(mocks.beginUndoGroup).toHaveBeenCalledTimes(1);

        let secondStarted = false;
        void second.queued?.then(() => {
            secondStarted = true;
        });
        await flush();
        expect(secondStarted).toBe(false);

        await endParamUndoGroup(first);
        await second.queued;
        expect(secondStarted).toBe(true);
        expect(mocks.beginUndoGroup).toHaveBeenCalledTimes(2);
        await expect(second.opened).resolves.toBe(true);
        await endParamUndoGroup(second);
        expect(mocks.endUndoGroup).toHaveBeenCalledTimes(2);
    });

    it("显式传 parentLease：内层共享父块，不发任何 IPC", async () => {
        const order: string[] = [];
        mocks.beginUndoGroup.mockImplementation(async () => {
            order.push("begin");
            return { ok: true };
        });
        mocks.endUndoGroup.mockImplementation(async () => {
            order.push("end");
            return { ok: true };
        });

        const parent = beginParamUndoGroup("param_curve");
        const nested = beginParamUndoGroup("param_block", parent);
        expect(nested.owner).toBe(false);
        await withParamUndoGroup(
            "param_block",
            async () => {
                order.push("inner");
            },
            parent,
        );
        await endParamUndoGroup(nested);
        await endParamUndoGroup(parent);

        expect(order).toEqual(["begin", "inner", "end"]);
        expect(mocks.beginUndoGroup).toHaveBeenCalledTimes(1);
        expect(mocks.endUndoGroup).toHaveBeenCalledTimes(1);
    });

    it("多余的 end 不会把组关两次", async () => {
        const lease = beginParamUndoGroup("param_curve");
        await endParamUndoGroup(lease);
        await endParamUndoGroup(lease);
        expect(mocks.endUndoGroup).toHaveBeenCalledTimes(1);
    });
});
