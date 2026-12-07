/**
 * ★ 门禁：**相对力度**与**一次成型**（§5，I105–I118）。
 *
 * 这一组防的不是"某个函数算错了"，而是"**旧实现又被写回来了**"。每一条都对着一个
 * 具体的、用户报告过的现象：
 *
 * | 门禁 | 防的是 |
 * |---|---|
 * | `G-VELOCITY-RELATIVE` | 力度拖拽又变回"把指针高度当目标值"（柱子一按下就跳） |
 * | `G-VELOCITY-NO-RELATIVE-FLAG` | 又把"相对"做成一个可选布尔（于是默认是覆盖） |
 * | `G-VELOCITY-READOUT-DELTA` | 读数又只报指针高度，不报音符的新力度与净位移 |
 * | `G-MATERIALIZE-ONE-COMMAND` | 物化又被拆成"建片段 + 写音符"两条命令 |
 * | `G-MATERIALIZE-NO-RELOAD` | 物化又去拉全量时间线 / 轮询快照 / 按名字猜片段 |
 * | `G-MATERIALIZE-KEY-EXACT` | 视口又种在 `clipId|` 上（于是"不中置"永远命中不了） |
 * | `G-ECHO-NOT-REFRESH` | 自己写的那一份又被当成"宿主改了内容" |
 * | `G-WRITE-REPLY-SCOPED` | 写回回包又带一份全量时间线 |
 * | `G-LANE-NO-TOP` | 行栈里又出现第二套纵向坐标系 |
 * | `G-LANE-READONLY-CURSOR` | 只读行又给出 `ns-resize` 的承诺 |
 * | `G-DELTA-ONE-IMPLEMENTATION` | 增量写法又长出第二份 |
 */
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

const MIDI_DIR = join("src", "components", "layout", "midiEditor");
const SHARED_DIR = join("src", "components", "layout", "shared");
const TIMELINE_DIR = join("src", "components", "layout", "timeline");
const RUST_COMMANDS = join("..", "backend", "src-tauri", "src", "commands");

function read(path: string): string {
    return readFileSync(path, "utf8");
}

/** 剥掉注释后的源码（头注里经常正在解释旧实现长什么样）。 */
/**
 * 注释的两个形状。
 *
 * 【为什么是 RegExp 而不是字面量】门禁文件本身也走同一条 prettier / lint 管线，
 * 而"注释里再写一个注释"是最容易被格式化器改坏的地方。把两条规则写成常量之后，
 * 语义只有一处，读的人也一眼看得出它删的是什么。
 */
const BLOCK_COMMENT_RE = new RegExp("/\\*[\\s\\S]*?\\*/", "g");
const LINE_COMMENT_RE = new RegExp("//.*$", "gm");

function strip(text: string): string {
    return text.replace(BLOCK_COMMENT_RE, "").replace(LINE_COMMENT_RE, "");
}

function midi(name: string): string {
    return read(join(MIDI_DIR, name));
}

function midiCode(name: string): string {
    return strip(midi(name));
}

function rust(name: string): string {
    return strip(read(join(RUST_COMMANDS, name)));
}

/**
 * 两个标记之间的源码（起点含、终点不含）。
 *
 * 【为什么必须给终点】门禁要问"这一条命令里还有没有全量载荷"。截到文件末尾就等于
 * 把**别的**命令也算进来 —— 一条正确的命令会被邻居判红，而"修法"变成"别在这个
 * 文件里写那个词"，与不变量毫无关系。
 */
function between(source: string, startMarker: string, endMarker: string): string {
    const start = source.indexOf(startMarker);
    expect(start, "找不到 " + startMarker).toBeGreaterThanOrEqual(0);
    const end = source.indexOf(endMarker, start + startMarker.length);
    expect(end, "找不到 " + endMarker + "（" + startMarker + " 之后）").toBeGreaterThan(start);
    return source.slice(start, end);
}

describe("门禁：相对力度", () => {
    it("G-VELOCITY-RELATIVE：力度拖拽按**增量**，不按指针高度", () => {
        const code = midiCode("midiLaneGestureTable.ts");
        // 力度那一支不许再出现"把 y 当成值"的换算。
        const velocityMove = between(code, "function velocityMove(", "function velocityRampMove(");
        expect(velocityMove).not.toContain("velocityValueAtY(");
        expect(velocityMove).toContain("velocityDeltaAtY(");
        // 增量必须从**按下点**量起（不是上一帧，也不是某个锚点）。
        expect(velocityMove).toContain("gesture.startY");
        expect(velocityMove).toContain("gesture.lastY");
    });

    it("G-VELOCITY-NO-RELATIVE-FLAG：planVelocity 收的是**编辑**，不是一个 relative 布尔", () => {
        const code = midiCode("midiEditorState.ts");
        const plan = between(
            code,
            "export function planVelocity(",
            "export function addErasedIndex(",
        );
        expect(plan).toContain("edit: VelocityEdit");
        expect(plan).not.toContain("relative:");
        // 联合只有两支：位移 / 赋值。多一支就意味着"两种语义由一个开关切换"回来了。
        expect(code).toContain('{ readonly kind: "delta"; readonly delta: number }');
        expect(code).toContain('{ readonly kind: "absolute"; readonly value: number }');
    });

    it("G-VELOCITY-READOUT-DELTA：读数走共享增量原语，模板不变", () => {
        const code = midiCode("midiLaneGestureTable.ts");
        const velocityMove = between(code, "function velocityMove(", "function velocityRampMove(");
        expect(velocityMove).toContain("withDeltaText(");
        expect(velocityMove).toContain("formatSignedIntDelta(");
        // 模板本身不改：读数还是 "{lane} {value}"，增量由 withDeltaText 追加。
        const zh = read(join("src", "i18n", "zh-CN.ts"));
        expect(zh).toContain('midi_velocity_value: "{lane} {value}"');
    });

    it("G-DELTA-ONE-IMPLEMENTATION：withDeltaText 只有一份实现", () => {
        const shared = strip(read(join(SHARED_DIR, "deltaText.ts")));
        expect(shared).toContain("export function withDeltaText(");
        // 另外两处必须是 **import**，不是自己的实现。
        for (const file of [
            join(TIMELINE_DIR, "fadeTooltipText.ts"),
            join(MIDI_DIR, "midiLaneGestureTable.ts"),
        ]) {
            const code = strip(read(file));
            expect(code, file + " 自己又写了一份 withDelta").not.toContain(
                "function withDeltaText(",
            );
            expect(code, file + " 没有引用共享实现").toContain("withDeltaText");
        }
    });
});

describe("门禁：一次成型", () => {
    it("G-MATERIALIZE-ONE-COMMAND：草稿分支只有一条写命令", () => {
        const code = midiCode("useMidiTakeSession.ts");
        const draftWrite = between(code, "const draftWrite =", "const draftChainRef");
        // 草稿态**不得**走"已经有 take"的那条路。
        expect(draftWrite).toContain("materialize(");
        expect(draftWrite).not.toContain("ensureItem");
        // 内容随创建命令一起走（一次命令 = 一条撤销）。
        expect(code).toContain("init: MidiTakeInit");
        expect(code).toContain("readDraftCreation");
        // 旧的"先建后写"钩子已经并入会话层。
        expect(() => midi("useMidiDraftItem.ts")).toThrow();
    });

    it("G-MATERIALIZE-NO-RELOAD：物化不拉全量时间线、不轮询快照、不按名字猜", () => {
        const code = midiCode("useMidiTakeSession.ts");
        const materialize = between(code, "const materialize =", "const adoptCreated =");
        expect(materialize.length).toBeGreaterThan(0);
        expect(materialize).not.toContain("fetchTimeline");
        expect(materialize).not.toContain("waitForSnapshot");
        expect(materialize).not.toContain("clip.name ===");
        // 插件路径按回包给的 id 精确读，不猜。
        expect(materialize).toContain("imported_clip_id");
        expect(code).not.toContain("waitForSnapshot");
    });

    it("G-MATERIALIZE-KEY-EXACT：会话缓存键必须带 takeId", () => {
        const code = midiCode("useMidiTakeSession.ts");
        const adopt = between(code, "const adoptCreated =", "const draftWrite =");
        expect(adopt).toContain("midiSessionBindingKey(created.clipId, created.takeId)");
        // 用 null 顶替 takeId 的那个写法**必须**绝迹（它曾经是唯一的写法）。
        expect(code).not.toContain("midiSessionBindingKey(created.clipId, null)");
        // 快照必须写到"它属于哪条 take"的键上。
        expect(code).toContain("sessionKey");
    });

    it("G-WRITE-REPLY-SCOPED：写回回包只描述被写的那一条", () => {
        const code = rust("midi.rs");
        const edit = between(
            code,
            "pub(super) fn edit_midi_take(",
            "pub(super) fn create_midi_clip(",
        );
        expect(edit).toContain("timeline_payload_scoped");
        // 全量载荷不许再出现在这条命令里。
        expect(edit).not.toContain("state.timeline_payload(&tl)");
        // 创建命令同样只回作用域载荷 + 快照。
        const create = between(
            code,
            "pub(super) fn create_midi_clip(",
            "pub(super) fn replace_midi_take(",
        );
        expect(create).toContain("timeline_payload_scoped");
        expect(create).toContain("midi_take_snapshot");
    });
});

describe("门禁：回声与行栈", () => {
    it("G-ECHO-NOT-REFRESH：自己写的那一份到达时不重读", () => {
        const code = midiCode("useMidiTakeRefresh.ts");
        expect(code).toContain("shouldRereadTake");
        expect(code).toContain("snapshotHash");
        expect(code).toContain("storeHash");
    });

    it("G-LANE-NO-TOP：行栈里没有第二套纵向坐标系", () => {
        // 只看**产品**源文件：门禁自己（以及任何测试）当然会写出那个词。
        const files = readdirSync(MIDI_DIR).filter(
            (entry) => /\.tsx?$/.test(entry) && !/\.test\./.test(entry),
        );
        expect(files.length).toBeGreaterThan(10);
        for (const name of files) {
            const code = strip(read(join(MIDI_DIR, name)));
            expect(code, name + " 又出现了 laneTop").not.toContain("laneTop");
        }
    });

    it("G-LANE-READONLY-CURSOR：悬停光标与画布读同一条只读判据", () => {
        const code = midiCode("useMidiEditorLaneGestures.ts");
        const hover = between(code, "const onLanePointerMove =", "const onLanePointerLeave =");
        expect(hover.length).toBeGreaterThan(0);
        expect(hover).toContain("laneReadonlyFor(spec)");
        /*
         * 悬停光标是**这一下会发生什么**的承诺，三种状态各一个符号：
         * - 只读 ⇒ default（不承诺任何动作）；
         * - 悬停在点上 ⇒ move（拖动会移动它）；
         * - 悬停在空白 ⇒ crosshair（拖动会开始画）。
         *
         * 【为什么 `grabbing` 只能出现在"拖动中"那一支】它是"我正在搬它"，
         * 空闲时给出它就是承诺一个已经发生的动作。
         */
        expect(hover).toContain('readonly ? "default" : hit ? "move" : "crosshair"');
        const dragBranch = between(
            hover,
            "if (active) {",
            "const readonly = laneReadonlyFor(spec);",
        );
        expect(dragBranch).toContain('"grabbing"');
        expect(dragBranch).toContain('"ns-resize"');
        // 空闲分支（"拖动中"之外）不得出现 grabbing。
        const idleBranch = hover.slice(hover.indexOf("const readonly = laneReadonlyFor(spec);"));
        expect(idleBranch).not.toContain('"grabbing"');
        // 两个绘图区都要接 readOnly。
        expect(midi("MidiVelocityLane.tsx")).toContain("readOnly");
        expect(midi("MidiLaneRow.tsx")).toContain("laneReadonlyFor(spec)");
    });
});
