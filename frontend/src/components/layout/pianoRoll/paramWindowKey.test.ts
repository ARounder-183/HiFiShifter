// 参数窗口身份：窗口 + **参数版本**。
//
// 【为什么这条合同必须单独钉住】原线（`orig`）是按当前 clip 布局组装出来的，
// 所以"窗口逐字相同"不等于"数组还是对的"。旧键只有窗口，于是拉伸一个 item 之后
// `paramCoversVisible` 仍为真、不取数，虚线停在旧数组上 —— 用户看到的是"必须再画
// 一笔才恢复"（症状一）。
import { expect, test } from "vitest";
import {
    paramWindowEpoch,
    paramWindowKey,
    paramWindowScope,
    shouldAcceptParamPayload,
} from "./paramRefreshPolicy";
import { paramScopeParamId, paramWindowScope as parseParamWindowScope } from "./paramWindowKey";

const window = {
    trackId: "root",
    param: "pitch",
    startFrame: 0,
    frameCount: 100,
    stride: 1,
} as const;

test("同一个窗口与同一个版本 ⇒ 同一个身份（不重取）", () => {
    const a = paramWindowKey({ ...window, paramsEpoch: 7 });
    const b = paramWindowKey({ ...window, paramsEpoch: 7 });
    expect(a).toBe(b);
    expect(paramWindowEpoch(a)).toBe(7);
});

test("同一个窗口、新版本 ⇒ 身份变了（必须重取）", () => {
    const before = paramWindowKey({ ...window, paramsEpoch: 7 });
    const after = paramWindowKey({ ...window, paramsEpoch: 8 });
    expect(after).not.toBe(before);
    expect(paramWindowEpoch(after)).toBe(8);
});

test("版本是键的尾字段，scope 前缀不含它", () => {
    const key = paramWindowKey({ ...window, paramsEpoch: 12 });
    expect(key.startsWith(paramWindowScope("root", "pitch"))).toBe(true);
    // 另一条轨 / 另一个参数不是同一 scope。
    expect(key.startsWith(paramWindowScope("other", "pitch"))).toBe(false);
    expect(key.startsWith(paramWindowScope("root", "dyn"))).toBe(false);
});

test("旧格式的键读不出版本（按保守方向处理）", () => {
    expect(paramWindowEpoch("v2|root|pitch|0|100|1")).toBe(null);
    expect(paramWindowEpoch("")).toBe(null);
});

test("**新版本**的空回包是权威的：必须清掉旧窗口的曲线", () => {
    // 拉伸之后：窗口一样，参数版本前进。旧数组描述的已经是旧布局。
    const previousKey = paramWindowKey({ ...window, paramsEpoch: 7 });
    const requestedKey = paramWindowKey({ ...window, paramsEpoch: 8 });
    expect(
        shouldAcceptParamPayload({
            hasValues: false,
            requestedKey,
            previousKey,
            previousHasValues: true,
        }),
    ).toBe(true);
});

test("同一版本的空回包仍然保留可见曲线（暂时还没算完）", () => {
    const key = paramWindowKey({ ...window, paramsEpoch: 7 });
    expect(
        shouldAcceptParamPayload({
            hasValues: false,
            requestedKey: key,
            previousKey: key,
            previousHasValues: true,
        }),
    ).toBe(false);
});

test("v3 窗口键的作用域稳定，且能取回参数 id（live 覆盖按参数归属判定的前提）", () => {
    const a = paramWindowKey({ ...window, paramsEpoch: 7 });
    const b = paramWindowKey({ ...window, startFrame: 40, paramsEpoch: 8 });
    expect(parseParamWindowScope(a)).toBe("v3|root|pitch");
    expect(parseParamWindowScope(a)).toBe(parseParamWindowScope(b));
    expect(paramScopeParamId(parseParamWindowScope(a))).toBe("pitch");
});

test("旧 v2 窗口键仍按同一套规则解析", () => {
    expect(parseParamWindowScope("v2|root|volume|0|100|1")).toBe("v2|root|volume");
    expect(paramScopeParamId("v2|root|volume")).toBe("volume");
});
