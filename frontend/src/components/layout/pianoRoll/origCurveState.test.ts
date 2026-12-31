import { describe, expect, it } from "vitest";

import { resolveOrigState } from "./origCurveState";

describe("resolveOrigState", () => {
    it("后端给了三态就以它为准", () => {
        expect(resolveOrigState({ origState: "absent" })).toBe("absent");
        expect(resolveOrigState({ origState: "stale" })).toBe("stale");
        expect(resolveOrigState({ origState: "ready" })).toBe("ready");
    });

    it("三态是结论，压过'正在重组装'这个过程读数", () => {
        // 全量命中时组装仍在飞（analysisPending=true），但手上这条就是当前布局的。
        expect(resolveOrigState({ origState: "ready", analysisPending: true })).toBe("ready");
    });

    it("旧后端没有三态时退回布尔口径", () => {
        expect(resolveOrigState({ analysisPending: true })).toBe("stale");
        expect(resolveOrigState({ analysisPending: false })).toBe("ready");
        expect(resolveOrigState({})).toBe("ready");
    });
});
