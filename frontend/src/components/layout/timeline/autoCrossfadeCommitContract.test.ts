/*
 * ★ 门禁：自动交叉淡化的目标值必须与几何**同一次提交**落盘。
 *
 * ## 防的是什么
 *
 * 旧实现把 auto fade 写回放在几何提交 `await persist` 之后，作为第二条
 * `checkpoint:false` 命令。它「属于这一步」的唯一凭据是下一次打点拍下的 snapshot
 * —— 只要下一步先到，快照就拍到「几何新、auto 旧」，撤销退回第 1 步的淡入长度。
 *
 * 修法是把目标 patch 并进同一次 `set_clips_state_bulk` / `move_clips` 的载荷。
 * 这条门禁钉住：三个内核提交点里不得再出现第二条 auto fade 写回。
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

const HOOKS = [
    "useTimelineKernelTrim.ts",
    "useTimelineKernelSeekDrag.ts",
    "useTimelineKernelGainCrossfade.ts",
] as const;

/** 去掉块注释与行注释：注释里引用的符号名不得计入文本事实。 */
function codeOf(name: string): string {
    const source = readFileSync(
        join("src", "components", "layout", "timeline", "hooks", name),
        "utf8",
    );
    return source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

describe("自动交叉淡化提交门禁", () => {
    it.each(HOOKS)("%s 不再发第二条 auto fade 写回", (name) => {
        const code = codeOf(name);
        expect(code, "applyAutoCrossfade 是旧路径").not.toContain("applyAutoCrossfade(");
        expect(code, "applyDetachedAutoCrossfadeClears 是旧路径").not.toContain(
            "applyDetachedAutoCrossfadeClears(",
        );
        expect(code, "persistAutoFadeUpdates 只能用于没有几何提交的批量路径").not.toContain(
            "persistAutoFadeUpdates(",
        );
    });

    it.each(HOOKS)("%s 用 computeAutoCrossfadePatch 把目标值并入同一次提交", (name) => {
        expect(codeOf(name)).toContain("computeAutoCrossfadePatch(");
    });
});
