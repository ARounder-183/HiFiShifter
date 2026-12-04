/**
 * 轨道可听性的前端镜像（N-03）。
 *
 * 五条用例对应五种"只看 track.muted 会算错"的形态：父链静音、独奏压过静音、
 * 任意独奏让其余轨道静音、独奏的祖先让整棵子树出声、坏数据成环不挂死。
 */
import { describe, expect, it } from "vitest";

import { computeTrackAudibility } from "./trackAudibility";

function track(
    id: string,
    overrides: Partial<{ parentId: string | null; muted: boolean; solo: boolean }> = {},
) {
    return { id, parentId: null, muted: false, solo: false, ...overrides };
}

describe("computeTrackAudibility", () => {
    it("没有静音也没有独奏：全部可听", () => {
        const table = computeTrackAudibility([track("a"), track("b")]);
        expect(table.get("a")).toEqual({ audible: true, muted: false, soloed: false });
        expect(table.get("b")).toEqual({ audible: true, muted: false, soloed: false });
    });

    it("父链静音：子轨道一起静音", () => {
        const table = computeTrackAudibility([
            track("folder", { muted: true }),
            track("child", { parentId: "folder" }),
        ]);
        expect(table.get("child")).toEqual({ audible: false, muted: true, soloed: false });
    });

    it("独奏压过静音：自己既静音又独奏时仍然出声", () => {
        const table = computeTrackAudibility([track("a", { muted: true, solo: true })]);
        expect(table.get("a")).toEqual({ audible: true, muted: false, soloed: true });
    });

    it("任意独奏让其余轨道静音，但独奏者整棵子树出声", () => {
        const table = computeTrackAudibility([
            track("lead", { solo: true }),
            track("pad"),
            track("pad-child", { parentId: "pad" }),
            track("lead-child", { parentId: "lead" }),
        ]);
        expect(table.get("lead")!.audible).toBe(true);
        expect(table.get("lead-child")!.audible).toBe(true);
        expect(table.get("pad")!.audible).toBe(false);
        expect(table.get("pad-child")!.audible).toBe(false);
    });

    it("父链成环：不挂死，结论仍然有限", () => {
        const table = computeTrackAudibility([
            track("a", { parentId: "b" }),
            track("b", { parentId: "a" }),
        ]);
        expect(table.size).toBe(2);
        expect(typeof table.get("a")!.audible).toBe("boolean");
    });
});
