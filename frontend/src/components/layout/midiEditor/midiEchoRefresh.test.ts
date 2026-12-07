/**
 * 回声不重读（I117）。
 *
 * 【这条缺陷的代价】每一次 MIDI 写回成功后，store 里的 `midiTakeContentHash` 都会
 * 变成"我们刚写进去的那一份"，于是"内容变了 ⇒ 重读"的判据成立。结果是一次编辑要付
 * **三次 IPC、两次 applySnapshot、一次全量时间线反序列化** —— 而用户只是拖了一下
 * 一根力度柱。
 *
 * 判据因此必须落在"**我看到的内容 ≠ 工程里的内容**"，而不是"工程里的内容变过"。
 * 这个纯函数就是那条判据的全部。
 */
import { describe, expect, it } from "vitest";

import { shouldRereadTake } from "./useMidiTakeRefresh";

describe("什么时候该重读 take", () => {
    it("store 哈希 == 屏幕上这一份 ⇒ 不读（那就是我们自己写的那一份）", () => {
        expect(shouldRereadTake({ storeHash: "h1", snapshotHash: "h1" })).toBe(false);
    });

    it("store 哈希 ≠ 屏幕上这一份 ⇒ 读（宿主真的改了内容）", () => {
        expect(shouldRereadTake({ storeHash: "h2", snapshotHash: "h1" })).toBe(true);
    });

    it("屏幕上还没有内容 ⇒ 读（不知道就不猜）", () => {
        expect(shouldRereadTake({ storeHash: "h1", snapshotHash: null })).toBe(true);
    });

    it("宿主不给哈希 ⇒ 读（插件老版本只能退回'每次变都读'）", () => {
        expect(shouldRereadTake({ storeHash: undefined, snapshotHash: "h1" })).toBe(true);
        expect(shouldRereadTake({ storeHash: "", snapshotHash: "h1" })).toBe(true);
    });
});
