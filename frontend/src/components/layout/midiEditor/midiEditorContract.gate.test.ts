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

/*
 * ★ 2026-12-18：**文档宽 / 手势范围 / 控制器行语法 / 滚轮 / 内容长度**。
 *
 * 这一组防的是本轮修掉的五个用户可见缺陷被重新写回来：
 *
 * | 门禁 | 防的是 |
 * |---|---|
 * | G-SCROLLBAR-DOC-WIDTH | 滚动条又去读"可滚上限"（每次拖拽总长度都在变） |
 * | G-EXTEND-NO-SHRINK | 扩展又直接写 lengthSec（把文档改短） |
 * | G-EXTEND-GATED | 每个手势都去推可滚上限（纯纵向手势也抖） |
 * | G-LANE-WHEEL | 控制器行又没有滚轮监听（矩阵里的死表面） |
 * | G-LANE-CLICK-NO-CREATE | 空白按下又立刻造点（单击会写事件） |
 * | G-LANE-ERASE-CLICK | Alt+单击又不提交删除 |
 * | G-LANE-DOUBLE-CLICK | 双击空白又什么都不做（先建后删） |
 * | G-LANE-NO-NOTE-COMMANDS | 控制器行菜单里又出现音符命令 |
 * | G-LANE-CHANNEL-CONCRETE | 控制器行又可以"全部通道"（写入通道是隐藏默认值） |
 * | G-EXPRESSION-CONTENT-END | 内容长度又只看音符（8 秒的 CC 永远不播） |
 * | G-WHEEL-ANCHOR | 缩放锚点又直接用 clientX/Y（画面往用户没指的地方跑） |
 * | G-LANE-POINT-SIZE | 控制器点又退回 1 物理像素 |
 * | G-LANE-KEYBOARD | 控制器行又没有键盘路径 |
 */
describe("门禁：文档宽 / 手势范围 / 控制器行 / 滚轮 / 内容长度", () => {
    it("G-SCROLLBAR-DOC-WIDTH：水平滚动条只画**文档**", () => {
        const code = midiCode("midiScrollbar.ts");
        expect(code).toContain("view.documentWidthPx");
        // 内容尺寸与上限都不得读"可滚上限"：手势期间它比文档更远。
        expect(code).not.toContain("view.contentWidthPx");
    });

    it("G-EXTEND-NO-SHRINK：扩展只推远可滚上限，绝不改文档长度", () => {
        const code = midiCode("useMidiViewportState.ts");
        const extend = between(
            code,
            "const extendContentTo = React.useCallback(",
            "const releaseContentExtension = React.useCallback(",
        );
        // 必须和**文档**比，否则指针在 2 秒处就把 30 秒的文档改成 4 秒。
        expect(extend).toContain("lengthSecRef.current");
        expect(extend).toContain("setGestureScrollExtentSec(");
        // 不许再写 lengthSec —— 那正是"拖一下文档就变短"的那一行。
        expect(extend).not.toContain("setLengthSec(");
    });

    it("G-EXTEND-GATED：只有会产生更远内容的手势才推可滚上限", () => {
        for (const name of ["useMidiEditorGestures.ts", "useMidiEditorLaneGestures.ts"]) {
            const code = midiCode(name);
            const call = code.indexOf("extendContentTo(");
            expect(call, name + " 没有调用 extendContentTo").toBeGreaterThanOrEqual(0);
            // 调用点前面必须是一条 midiGestureExtendsTime 判据。
            expect(code.slice(Math.max(0, call - 400), call), name).toContain(
                "midiGestureExtendsTime(",
            );
        }
    });

    it("G-LANE-WHEEL：行栈自己挂滚轮（它在滚动容器之外）", () => {
        const code = midiCode("MidiLaneStack.tsx");
        expect(code).toContain("useNonPassiveWheel");
        expect(code).toContain('handleSurfaceWheel("controllerLane"');
    });

    it("G-LANE-CLICK-NO-CREATE：空白按下**不**写草稿", () => {
        const code = midiCode("useMidiEditorLaneGestures.ts");
        const down = between(code, "const onLanePointerDown =", "const onLanePointerMove =");
        // 空白分支：清空点选择 + 起一个"还没决定"的手势。
        expect(down).toContain("clearLanePointSelection()");
        expect(down).toContain('"expression-empty"');
        // 按下这一刻不许有任何写入原语。
        expect(down).not.toContain("applyStroke(");
    });

    it("G-LANE-ERASE-CLICK：Alt+单击点必须提交删除", () => {
        const down = between(
            midiCode("useMidiEditorLaneGestures.ts"),
            "const onLanePointerDown =",
            "const onLanePointerMove =",
        );
        // 按下就写"删掉后的结果"（不是原表）。
        expect(down).toContain("removePoints({ events, indices: [hit.index] })");
        const table = midiCode("midiLaneGestureTable.ts");
        const release = between(
            table,
            "function releaseExpression(",
            "const MIDI_LANE_GESTURE_TABLE",
        );
        // 判据是"草稿变了"，不是"草稿是不是同一个引用"——后者对 removePoints 的新数组成立。
        expect(release).toContain("draft === gesture.baseEvents");
        expect(release).toContain("afterExpression: draft");
    });

    it("G-LANE-DOUBLE-CLICK：双击空白插入一个点，双击点删除它", () => {
        const code = midiCode("useMidiEditorLaneGestures.ts");
        const dbl = between(code, "const onLaneDoubleClick =", "const onLaneContextMenu =");
        // 两条分支都在：命中 ⇒ 删除；空白 ⇒ 插入。
        expect(dbl).toContain("removePoints({");
        expect(dbl).toContain("applyStroke({");
        // 插入必须在命中分支 return 之后仍然可达（不是"没命中就返回"）。
        const insert = dbl.indexOf("applyStroke({");
        const remove = dbl.indexOf("removePoints({");
        expect(insert).toBeGreaterThan(remove);
    });

    it("G-LANE-NO-NOTE-COMMANDS：控制器行菜单里没有音符命令", () => {
        const specs = midiCode("midiCommandSpecs.ts");
        for (const command of ["laneSelectAllNotes", "laneSelectChannelNotes"]) {
            const entry = between(specs, command + ": {", "},");
            expect(entry, command + " 又出现在控制器行").not.toContain('"laneExprEmpty"');
        }
    });

    it("G-LANE-CHANNEL-CONCRETE：控制器行的通道永远是具体值", () => {
        const lanes = strip(read(join("src", "features", "midiEditor", "lanes.ts")));
        expect(lanes).toContain("function concreteChannel(");
        expect(lanes).toContain("midiLaneWritesEvents(source)");
        // createMidiLane / normalize / add / update 都必须走它。
        expect(lanes.match(/concreteChannel\(/g)?.length ?? 0).toBeGreaterThanOrEqual(4);
    });

    it("G-EXPRESSION-CONTENT-END：内容长度包含控制器事件", () => {
        const length = strip(read(join("src", "features", "midiEditor", "takeLength.ts")));
        const resolve = between(
            length,
            "export function resolveTakeLength(",
            "export function isTakeLengthAtContent(",
        );
        expect(resolve).toContain("contentEndSec({");
        expect(resolve).not.toContain("noteContentEndSec(");
        // 画布范围同源。
        const extent = strip(read(join("src", "features", "midiEditor", "takeExtent.ts")));
        expect(extent).toContain("expressionContentEndSec(");
        // 内核同一份规则。
        const kernel = strip(
            read(join("..", "backend", "hifishifter-kernel", "src", "midi_take.rs")),
        );
        expect(kernel).toContain("last_expression");
        expect(kernel).toContain("MIDI_TAKE_MAX_SEC");
    });

    it("G-WHEEL-ANCHOR：缩放锚点按**表面**解析", () => {
        const code = midiCode("useMidiViewportState.ts");
        expect(code).toContain("resolveMidiWheelAnchor(");
        // 缩放必须用解析出来的锚点，而不是裸的 clientX / clientY。
        expect(code).toContain("zoomVerticalBy(factor, anchor.clientY)");
        expect(code).toContain("zoomBy(factor, anchor.clientX)");
        expect(code).not.toContain("zoomBy(factor, event.clientX)");
        expect(code).not.toContain("zoomVerticalBy(factor, event.clientY)");
    });

    it("G-LANE-POINT-SIZE：控制器点至少 3 CSS px，且经共享方块原语落笔", () => {
        const code = midiCode("MidiExpressionLane.tsx");
        expect(code).toContain("MIDI_EXPRESSION_POINT_PX = 3");
        expect(code).toContain("MIDI_EXPRESSION_POINT_HALO_PX");
        expect(code).toContain("centeredSquare(");
        // 旧的 1 物理像素点不能再出现。
        expect(code).not.toContain("deviceSpan(point.x, 1");
    });

    it("G-LANE-KEYBOARD：控制器行是可聚焦、可编辑的表面", () => {
        const lane = midiCode("MidiExpressionLane.tsx");
        expect(lane).toContain("tabIndex={readOnly ? -1 : 0}");
        expect(lane).toContain("onKeyDown={readOnly ? undefined : onKeyDown}");
        expect(lane).toContain('role="application"');
        const gestures = midiCode("useMidiEditorLaneGestures.ts");
        const keydown = between(gestures, "const onLaneKeyDown =", "return {");
        for (const key of [
            '"Delete"',
            '"Backspace"',
            '"ArrowLeft"',
            '"ArrowRight"',
            '"ArrowUp"',
            '"ArrowDown"',
            '"Home"',
            '"End"',
            '"Enter"',
            '"Escape"',
        ]) {
            expect(keydown, "键表缺少 " + key).toContain(key);
        }
        // 接住的键必须拦住冒泡，否则全局 nudge / delete 会先抢走。
        expect(keydown).toContain("event.stopPropagation()");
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
