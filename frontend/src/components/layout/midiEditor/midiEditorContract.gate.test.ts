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
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

import { enUS } from "../../../i18n/en-US";
import { messages } from "../../../i18n/messages";
import { MIDI_EDIT_COMMANDS, midiCommandSpec } from "./midiCommandSpecs";
import { buildMidiMenu, type MidiMenuInput, type MidiMenuTreeSurface } from "./midiMenuModel";
import { MIDI_OVERFLOW_CONTROL_KEYS } from "./midiOverflowMenu";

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

/**
 * 控制器行的六个事件处理器（指针 / 菜单与键盘两份）。
 *
 * 【为什么门禁看一组文件】处理器按"要不要碰手势草稿"拆成两份之后，"某个分支住在
 * 哪一份"是随时可以变的实现细节；门禁要问的是"这条语义还在处理器里吗"。
 */
function laneHandlerCode(): string {
    return (
        midiCode("useMidiLanePointerHandlers.ts") + "\n" + midiCode("useMidiLaneMenuHandlers.ts")
    );
}

/** 命令注册表的全部源文件（装配点 + `midiCommands/` 的八个主题文件）。 */
function commandRegistryCode(): string {
    const dir = join(MIDI_DIR, "midiCommands");
    return [
        midiCode("midiCommandSpecs.ts"),
        ...readdirSync(dir)
            .filter((name) => name.endsWith(".ts"))
            .sort()
            .map((name) => strip(read(join(dir, name)))),
    ].join("\n");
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
        const code = midiCode("midiLaneMenu.ts");
        // 力度那一支不许再出现"把 y 当成值"的换算。
        const velocityMove = between(code, "function velocityMove(", "function velocityRampMove(");
        expect(velocityMove).not.toContain("velocityValueAtY(");
        expect(velocityMove).toContain("velocityDeltaAtY(");
        // 增量必须从**按下点**量起（不是上一帧，也不是某个锚点）。
        expect(velocityMove).toContain("gesture.startY");
        expect(velocityMove).toContain("gesture.lastY");
    });

    it("G-VELOCITY-NO-RELATIVE-FLAG：planVelocity 收的是**编辑**，不是一个 relative 布尔", () => {
        const code = midiCode("midiNotePlans.ts");
        // `planVelocity` 是这一份文件的最后一条计划器，因此截到文件末尾。
        const plan = code.slice(code.indexOf("export function planVelocity("));
        expect(plan).toContain("edit: VelocityEdit");
        expect(plan).not.toContain("relative:");
        // 联合只有两支：位移 / 赋值。多一支就意味着"两种语义由一个开关切换"回来了。
        expect(code).toContain('{ readonly kind: "delta"; readonly delta: number }');
        expect(code).toContain('{ readonly kind: "absolute"; readonly value: number }');
    });

    it("G-VELOCITY-READOUT-DELTA：读数走共享增量原语，模板不变", () => {
        const code = midiCode("midiLaneMenu.ts");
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
            join(MIDI_DIR, "midiLaneMenu.ts"),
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
        // 扩展逻辑住在 `useMidiContentExtension`（视口事务与它没有共享状态）。
        const code = midiCode("useMidiContentExtension.ts");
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
        const code = laneHandlerCode();
        const down = between(code, "const onLanePointerDown =", "const onLanePointerMove =");
        // 空白分支：清空点选择 + 起一个"还没决定"的手势。
        expect(down).toContain("clearLanePointSelection()");
        expect(down).toContain('"expression-empty"');
        // 按下这一刻不许有任何写入原语。
        expect(down).not.toContain("applyStroke(");
    });

    it("G-LANE-ERASE-CLICK：Alt+单击点必须提交删除", () => {
        const down = between(
            laneHandlerCode(),
            "const onLanePointerDown =",
            "const onLanePointerMove =",
        );
        // 按下就写"删掉后的结果"（不是原表）。
        expect(down).toContain("removePoints({ events, indices: [hit.index] })");
        const table = midiCode("midiLaneModel.ts");
        const release = table.slice(table.indexOf("export function releaseExpression("));
        // 判据是"草稿变了"，不是"草稿是不是同一个引用"——后者对 removePoints 的新数组成立。
        expect(release).toContain("draft === gesture.baseEvents");
        expect(release).toContain("afterExpression: draft");
    });

    it("G-LANE-DOUBLE-CLICK：双击空白插入一个点，双击点删除它", () => {
        const code = laneHandlerCode();
        const dbl = between(code, "const onLaneDoubleClick =", "const onLaneContextMenu =");
        // 两条分支都在：命中 ⇒ 删除；空白 ⇒ 插入。
        expect(dbl).toContain("removePoints({");
        expect(dbl).toContain("applyStroke({");
        // 插入必须在命中分支 return 之后仍然可达（不是"没命中就返回"）。
        const insert = dbl.indexOf("applyStroke({");
        const remove = dbl.indexOf("removePoints({");
        expect(insert).toBeGreaterThan(remove);
    });

    it("G-LANE-NO-NOTE-COMMANDS：音符命令只出现在**力度行**，不进控制器行", () => {
        /*
         * 【判据从"没有音符命令"改成"音符命令只出现在力度行"】力度行空白处的下一步
         * 永远是"改整条通道"，那里摆全选 / 反选是合理的（它们现在复用音符菜单的
         * 那两条，不再是两份副本）。控制器行的空白处只回答"在这里插一个点 / 清空
         * 这条曲线"—— 音符命令出现在那里是**答非所问**。
         */
        const specs = commandRegistryCode();
        /*
         * 【2026-12-09：判据从"有没有副本"改成"作用域在哪"】力度行的通用动词
         * 现在与音符菜单**是同一条命令**（作用域由 `laneMenuRef` 决定），因此这里
         * 钉的是"它们声明了力度行表面、且没有声明控制器行表面"。
         */
        for (const command of ["selectAll", "invertSelection", "selectChannel"]) {
            const entry = between(specs, command + ": {", "},");
            expect(entry, command + " 出现在控制器行").not.toContain('"laneExprEmpty"');
            expect(entry, command + " 没有力度行入口").toContain('"laneVelocityEmpty"');
        }
        // 逐字同义的副本已删除（留着它们就等于同一件事有两条命令）。
        for (const dead of [
            "laneSelectAllNotes",
            "laneInvertNotes",
            "laneSelectNotes",
            "laneDeleteNotes",
            "laneMuteNotes",
            "laneSelectChannelNotes",
            "laneVelocityUp",
            "laneVelocityDown",
            "laneSetVelocity",
        ]) {
            expect(specs, dead + " 又回来了").not.toContain(dead + ": {");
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
        // 滚轮矩阵的翻译住在 `useMidiWheelHandlers`（与视口事务分开）。
        const code = midiCode("useMidiWheelHandlers.ts");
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
        const gestures = laneHandlerCode();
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
        const code = laneHandlerCode();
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
        expect(midi("MidiLaneStack.tsx")).toContain("laneReadonlyFor(spec)");
    });
});

/* ═══════════════════════════════════════════════════════════════════════
 * 门禁：表面 / 命令 / 行栈（本轮修复的那一组）
 *
 * 【为什么集中在一个 describe 里】它们防的是同一类事故：**同一个概念长出了
 * 第二个真值**（第二张手写菜单、第二个对话框挂载点、第二份"这条命令在哪儿"
 * 的清单）。每一条都对着一个用户报告过的现象，判据是**结构事实**
 * （import / 调用 / 形状），不是"源码里提到过某个词"。
 *
 * 【每一条都自带扫描下界】正则失效时它会红，而不是静默变绿 —— 本仓库已经有过
 * "永远不可能失败的门禁"（见 designSystemGates.test.ts 的自述）。
 * ═══════════════════════════════════════════════════════════════════════ */

const MIDI_DIR_FOR_GATES = join("src", "components", "layout", "midiEditor");
const ACCEPTANCE_SPEC = join("tests", "acceptance", "midi-editor.spec.mjs");

/** MIDI 目录里的产品源文件（测试与门禁自身不算）。 */
function midiProductFiles(): string[] {
    return readdirSync(MIDI_DIR_FOR_GATES)
        .filter((name) => /\.(ts|tsx)$/.test(name) && !/\.test\./.test(name))
        .sort();
}

/** 递归收集 `src/` 下全部 TS 源文件（不含测试）。 */
function walkSources(dir: string, out: string[] = []): string[] {
    for (const entry of readdirSync(dir)) {
        const full = join(dir, entry);
        if (statSync(full).isDirectory()) {
            if (entry !== "node_modules") walkSources(full, out);
        } else if (/\.tsx?$/.test(entry) && !/\.test\./.test(entry)) {
            out.push(full);
        }
    }
    return out;
}

/** 最乐观的菜单状态（所有能力都开、有选区、剪贴板非空、播放头在片段内）。 */
function readyMenuInput(): MidiMenuInput {
    return {
        surface: "note",
        canWrite: true,
        caps: {
            canWrite: true,
            canCopyMidi: true,
            canExportMidi: true,
            canOpenHostEditor: true,
            canChangePitchSource: true,
            canMuteOthers: true,
            canAttachPitchReference: true,
            canBakePitchSource: true,
        },
        selectionCount: 2,
        noteCount: 8,
        clipboardCount: 3,
        playheadInClip: true,
        selectionMixed: { pitch: false, channel: false, velocity: false, muted: false },
        single: { pitch: 60, startSec: 1, lengthSec: 0.5, velocity: 100, channel: 0, muted: false },
        common: { channel: 0, muted: false },
        pitchSource: false,
        // 循环是片段容器的状态，恒可用（I513）。
        loopEnabled: false,
        pitchSourceOptions: null,
        selectionChannels: [0],
        view: { ghostNotes: true, showMidiLayer: true },
        midiSnapEnabled: true,
        midiGrid: "1/16",
        laneValue: null,
        laneBend: false,
        /*
         * 琴键菜单的三条命令在**没有命中音高**时整项消失（I8）。这里给一个音高，
         * 否则 G-KEYS-SURFACE / G-COMMAND-DISPATCHED 会把"按设计消失"当成"没家"。
         */
        pointerPitch: 60,
        pointerNoteChannel: 0,
        pointer: { sec: 1, pitch: 60 },
        shortcuts: {},
        onCommand: () => undefined,
        t: (key) => String(enUS[key] ?? key),
        tVars: (key, vars) => String(enUS[key] ?? key) + JSON.stringify(vars),
    };
}

/** 一棵菜单树里出现的全部命令名（含子项；值域子项不是命令，被词表过滤掉）。 */
function treeCommands(surface: MidiMenuTreeSurface): string[] {
    const items = buildMidiMenu({ ...readyMenuInput(), surface });
    const out: string[] = [];
    const known = new Set<string>(MIDI_EDIT_COMMANDS as readonly string[]);
    const walk = (list: typeof items): void => {
        for (const item of list) {
            // 变体的渲染 key 是 `command:variant`；命令身份仍取冒号前那一段。
            const key = item.key.split(":")[0]!;
            if (known.has(key)) out.push(key);
            if (item.items) walk(item.items);
        }
    };
    walk(items);
    return out;
}

describe("门禁：弹出面（I120 / I122）", () => {
    it("G-POPUP-REGISTERED：MIDI 目录里只有一个上下文菜单入口，且它登记了层", () => {
        const files = midiProductFiles();
        // 扫描下界：MIDI 目录至少 40 个产品文件，否则这条门禁没在扫东西。
        expect(files.length).toBeGreaterThan(40);
        /*
         * 【判据为什么是"谁 import 了 AppContextMenu"】上下文菜单是**视口级弹出面**，
         * 而"它有没有登记到 midiLayerStack"无法从源码里逐处判断 —— 但可以让它
         * **只可能**由一个文件产出：那一个文件登记一次，全目录就都登记了。
         * 新开一处内联 AppContextMenu 会立刻红，而正确修法（走 MidiContextMenu）
         * 自动带上登记。
         */
        const owners = files.filter((name) => midiCode(name).includes("AppContextMenu"));
        expect(owners, "上下文菜单只能由 MidiContextMenu.tsx 产出").toEqual([
            "MidiContextMenu.tsx",
        ]);
        expect(midiCode("MidiContextMenu.tsx")).toContain("pushMidiLayer");
    });

    it("G-MENU-PORTAL：上下文菜单渲染到 menuPortalContainer()，不留在布局盒里", () => {
        const code = midiCode("MidiContextMenu.tsx");
        /*
         * 【为什么必须 portal】留在调用方的布局盒里，它会继承祖先的
         * `pointer-events: none` —— 菜单看得见、点不到，而 DOM 上一切正常。
         * P0-1（内容长度菜单三条命令从上线起没生效过一次）就是这一条。
         */
        expect(code).toContain("menuPortalContainer()");
        expect(code).toContain("createPortal");
        /*
         * 锚定弹出面（AppAnchoredMenu）是**另一支原语**：它自己处理 Esc 与点击外部
         * （见 ui/Menu.tsx），不经过这里。因此本门禁只约束上下文菜单这一支，并要求
         * 整个面板**只有一处** `createPortal` —— 多出来的那一处就是"又一个视口级
         * 弹出面"，而它没有经过 `menuPortalContainer()` 的样式与层序。
         */
        const portals = midiProductFiles().filter((name) =>
            midiCode(name).includes("createPortal"),
        );
        /*
         * MIDI 面板只留自己的右键菜单一个 portal。应用级命令带挂在窗口壳，
         * 已不归 MIDI 面板所有 —— 把它留在 MIDI 目录反而会让 6 个 MIDI 面板
         * 各挂一份命令带。
         */
        expect(portals, "面板里只允许右键菜单这一处 portal").toEqual(["MidiContextMenu.tsx"]);
    });
});

describe("门禁：Esc 只有一个出口且真的消费按键", () => {
    it("G-ESC-CONSUMES：三条分支都走同一个 consume()，且它同时 preventDefault + stopPropagation", () => {
        const code = midiCode("midiEscape.ts");
        const consumeDef = between(code, "function consume(", "export function handleMidiEscape(");
        expect(consumeDef).toContain("preventDefault()");
        expect(consumeDef).toContain("stopPropagation()");
        /*
         * 全文件只有这一处 `preventDefault` / `stopPropagation`：多出来的那一处
         * 就是"另一条分支自己拦了一下"，而它必然漏掉另一半。
         */
        expect(code.match(/preventDefault\(\)/g)?.length).toBe(1);
        expect(code.match(/stopPropagation\(\)/g)?.length).toBe(1);
        // 三条分支（手势 / 层栈 / 选区）都必须调它。
        const handler = code.slice(code.indexOf("export function handleMidiEscape("));
        expect(handler.match(/consume\(event\)/g)?.length).toBe(3);
    });
});

describe("门禁：对话框唯一挂载点", () => {
    it("G-ONE-DIALOG：<AppDialog / <AppConfirmDialog 只出现在挂载点与 *Dialog.tsx 里", () => {
        const files = midiProductFiles();
        // 扫描下界：MIDI 目录至少有 40 个产品文件，否则这条门禁没在扫东西。
        expect(files.length).toBeGreaterThan(40);
        const offenders: string[] = [];
        let hits = 0;
        for (const name of files) {
            const code = midiCode(name);
            const count =
                (code.match(/<AppDialog/g)?.length ?? 0) +
                (code.match(/<AppConfirmDialog/g)?.length ?? 0);
            if (count === 0) continue;
            hits += count;
            // 复数形态（`MidiTransformDialogs.tsx`）同样是"对话框自己的文件"。
            const allowed = name === "MidiDialogHost.tsx" || /Dialogs?\.tsx$/.test(name);
            if (!allowed) offenders.push(name + " (" + count + ")");
        }
        expect(hits, "一个 <AppDialog 都没扫到：正则失效了").toBeGreaterThan(0);
        expect(offenders, "对话框只能挂在 MidiDialogHost 或自己的 *Dialog.tsx 里").toEqual([]);
    });
});

describe("门禁：命令有家、有派发", () => {
    it("G-COMMAND-DISPATCHED：每条命令要么在某个表面的树里，要么写 excludedReason", () => {
        const surfaces: readonly MidiMenuTreeSurface[] = [
            "note",
            "empty",
            "keys",
            "laneVelocityBar",
            "laneVelocityEmpty",
            "laneExprPoint",
            "laneExprEmpty",
        ];
        const laidOut = new Set<string>();
        for (const surface of surfaces)
            for (const command of treeCommands(surface)) laidOut.add(command);
        expect(laidOut.size, "一棵树都没摆出命令：判据失效了").toBeGreaterThan(20);
        const orphans: string[] = [];
        for (const command of MIDI_EDIT_COMMANDS) {
            if (laidOut.has(command)) continue;
            const spec = midiCommandSpec(command);
            /*
             * 工具条溢出菜单不是菜单树（它是控件白名单，见 midiOverflowMenu），
             * 因此那两条命令只要声明了 toolbarOverflow 就算有家。
             */
            if (spec.surfaces.includes("toolbarOverflow")) continue;
            /*
             * 控件菜单（源选择器 / 行栈 / 通道 / 设置按钮的右键）也不是菜单树 ——
             * 它们由各自的手写构建器产出，成员仍来自注册表（见 `midiCommands/widgets`
             * 与 G-HANDWRITTEN-MENU-ACTIONS）。
             */
            if (spec.surfaces.includes("handwrittenMenu")) continue;
            if (spec.excludedReason && spec.excludedReason.trim().length > 0) continue;
            orphans.push(command);
        }
        expect(orphans, "这些命令既没摆出来，也没写 excludedReason").toEqual([]);
    });

    it("G-COMMAND-HOME：声明的每一个菜单表面都必须真的把它摆出来", () => {
        /*
         * 【为什么与 G-COMMAND-DISPATCHED 分开】那条量的是**并集**（"至少有一个
         * 表面摆出它"）。而 P1-4 的形态恰恰是并集看不出来的：`copyMidiToClipboard`
         * 声明 `emptyMenu`，排版表里却没有 clip 组的槽位 —— 它在 note 菜单里
         * 有家，于是并集检查全绿，用户在空白处右键却永远看不到它。
         */
        const surfaces = [
            "note",
            "empty",
            "keys",
            "laneVelocityBar",
            "laneVelocityEmpty",
            "laneExprPoint",
            "laneExprEmpty",
        ] as const;
        const laidOut = new Map<string, Set<string>>();
        for (const surface of surfaces) {
            laidOut.set(surface, new Set(treeCommands(surface)));
        }
        /** 命令表面名 → 菜单树表面名（`noteMenu` → `note`）。 */
        const treeOf = (surface: string): string => surface.replace(/Menu$/, "");
        const orphans: string[] = [];
        let checked = 0;
        for (const command of MIDI_EDIT_COMMANDS) {
            const spec = midiCommandSpec(command);
            for (const declared of spec.surfaces) {
                // 溢出菜单是**控件白名单**，不是菜单树（见 midiOverflowMenu）。
                if (declared === "toolbarOverflow") continue;
                const set = laidOut.get(treeOf(declared));
                if (!set) continue;
                checked += 1;
                if (!set.has(command)) orphans.push(command + " → " + declared);
            }
        }
        // 扫描下界：整张注册表的表面声明有几十处，正则 / 映射失效时不许静默变绿。
        expect(checked, "一处表面声明都没扫到：判据失效了").toBeGreaterThan(50);
        expect(orphans, "声明了表面却没有被排版表摆出来").toEqual([]);
    });
});

describe("门禁：琴键菜单是注册表表面", () => {
    it("G-KEYS-SURFACE：MidiEditorKeys 不含手写条目数组，菜单经注册表构建", () => {
        const code = midiCode("MidiEditorKeys.tsx");
        expect(code).not.toContain("items={[");
        // 菜单项由外部（`useMidiEditorMenu` 的 `midiKeysMenu`）给。
        expect(code).toContain("keysMenu");
        expect(midiCode("useMidiEditorMenu.ts")).toContain('surface: "keys"');
        // 注册表里是两条琴键命令；`zoomPitch` 用变体摆出两个落点，因此树里仍是三项。
        const declared = MIDI_EDIT_COMMANDS.filter((command) =>
            midiCommandSpec(command).surfaces.includes("keysMenu"),
        );
        expect(declared.length).toBe(2);
        for (const command of declared) expect(treeCommands("keys")).toContain(command);
        expect(treeCommands("keys")).toHaveLength(3);
    });
});

describe("门禁：两条行栈是同一等公民", () => {
    it("G-LANE-KEYBOARD-BOTH：力度行与控制器行都有同一套键盘契约", () => {
        for (const name of ["MidiVelocityLane.tsx", "MidiExpressionLane.tsx"]) {
            const code = midiCode(name);
            for (const attr of ['role="application"', "tabIndex", "aria-label", "onKeyDown"]) {
                expect(code, name + " 缺少 " + attr).toContain(attr);
            }
            // 只读时不许占 Tab 序（"看不见的东西占了焦点"与"看得见却不能用"是两种缺陷）。
            expect(code, name + " 的 tabIndex 没有按只读分流").toContain("readOnly ? -1 : 0");
        }
    });
});

describe("门禁：一个开关一个入口", () => {
    it("G-SWITCH-ONE-ENTRY：齿轮菜单自己不写任何设置字段", () => {
        /*
         * 条目表住在 `midiSettingsMenuModel.ts`（纯函数），组件只把结果交给
         * `AppAnchoredMenu`。门禁要问的是"条目表里有没有第二条写入口"，因此两份
         * 一起扫 —— 拆到哪里都不该改变答案。
         */
        const code = midiCode("MidiSettingsMenu.tsx") + midiCode("midiSettingsMenuModel.ts");
        expect(code).not.toContain("patchMidiSettings");
        expect(code).not.toContain("setMidiEditorSettings");
        // 菜单只发两条命令：打开设置 / 恢复默认（都经对话框联合）。
        const items = code.match(/key: "/g)?.length ?? 0;
        expect(items, "齿轮菜单的条目数变了：先确认它还是只开对话框的形态").toBe(2);
        expect(code).toContain('"settings"');
        expect(code).toContain('"reset"');
        /*
         * 两项都必须是**命令**（打开设置 / 恢复默认），不是直接写字段、也不是
         * 内联 `openDialog`（I309：手写菜单只摆命令）。命令自己开对话框，因此
         * "这两项做什么"只有注册表一处说得清。
         */
        expect(code.match(/runCommand\("openSettings"\)/g)?.length).toBe(1);
        expect(code.match(/runCommand\("resetSettings"\)/g)?.length).toBe(1);
        expect(code).not.toContain("openDialog(");
    });
});

describe("门禁：「⋯」只收控件", () => {
    it("G-OVERFLOW-CONTROLS-ONLY：白名单与命令集合不相交", () => {
        const keys = new Set<string>(MIDI_OVERFLOW_CONTROL_KEYS as readonly string[]);
        expect(keys.size, "白名单是空的：判据失效了").toBeGreaterThan(8);
        const overlap = MIDI_EDIT_COMMANDS.filter((command) => keys.has(command));
        expect(overlap, "命令又被塞进「⋯」里了").toEqual([]);
        // 工具条自己不许再手写溢出条目（那是上一版的写法）。
        expect(midiCode("MidiEditorToolbar.tsx")).toContain("buildMidiOverflowMenu");
    });
});

describe("门禁：空白双击真的新建一枚音符", () => {
    it("G-EMPTY-DOUBLE-CLICK：空白分支调用 createNoteAtPoint，且带写入守卫", () => {
        const code = midiCode("useMidiEditorCanvasHandlers.ts");
        const handler = between(
            code,
            "const onCanvasDoubleClick = React.useCallback(",
            "const onCanvasContextMenu",
        );
        expect(handler).toContain("createNoteAtPoint(");
        // 命中音符的那一支是删除；空白那一支才是新建 —— 两者不许写反。
        const blank = handler.slice(handler.indexOf("if (hit)"));
        expect(blank).toContain("createNoteAtPoint(");
        expect(blank).toContain("if (!canWrite) return;");
        // 回调体不能是空的（"空操作回来"是这条门禁防的现象）。
        expect(handler.replace(/\s/g, "").length).toBeGreaterThan(200);
    });
});

describe("门禁：撤销步有名字", () => {
    it("G-UNDO-LABEL：midi.rs 的 checkpoint 不再直接写 HistoryOp::EditMidi", () => {
        const code = rust("midi.rs");
        expect(code, "又有人把种类丢了").not.toContain("HistoryOp::EditMidi;");
        expect(code).not.toContain("HistoryOp::EditMidi)");
        /*
         * 扫描下界：MIDI 编辑相关的 checkpoint 至少五处（本轮改的那五处）。
         * 不写死 `toBe(5)` —— 这个文件里还有其它 MIDI 命令的 checkpoint，
         * 把它们也算进来会让这条门禁在**无关的改动**上变红。
         */
        const checkpoints = code.match(/checkpoint_timeline\(/g)?.length ?? 0;
        expect(checkpoints, "一处 checkpoint 都没扫到：正则失效了").toBeGreaterThanOrEqual(5);
        expect(code).toContain("history_op_for(");
    });

    it("G-UNDO-LABEL：前端每次提交都带 step", () => {
        expect(midiCode("useMidiTakeSession.ts")).toContain(
            "step: deriveStep(edit.ops, edit.step)",
        );
    });
});

describe("门禁：设置字段名 = 消费者 = 能存下来", () => {
    /** 内核的 `MidiEditorSettings` 在哪个文件里（门禁的第二个语言侧）。 */
    const KERNEL_CONFIG = join("..", "backend", "hifishifter-kernel", "src", "config.rs");

    /**
     * 前端字段表：从 `settings.ts` 的 `interface` 里解析。
     *
     * 【为什么不读 `DEFAULT_MIDI_EDITOR_SETTINGS`】那是一个**值**：它要求每个字段
     * 都能在运行期被构造出来。门禁要问的是"类型里有几个字段"，而类型是编译期的
     * 事实 —— 读值会把"这个字段还没有默认值"变成一次测试崩溃，而不是一条判据。
     */
    function frontendMidiFields(): string[] {
        const text = strip(read(join("src", "features", "midiEditor", "settings.ts")));
        const start = text.indexOf("export interface MidiEditorSettings {");
        expect(start, "找不到 MidiEditorSettings 接口").toBeGreaterThan(-1);
        const body = text.slice(start, text.indexOf("\n}", start));
        return [...body.matchAll(/^\s{4}([a-zA-Z][\w]*)\??:/gm)].map((hit) => hit[1]!);
    }

    /** 后端字段表：从 `config.rs` 的 `pub struct MidiEditorSettings` 里解析（snake_case）。 */
    function backendMidiFields(): string[] {
        const text = strip(read(KERNEL_CONFIG));
        const start = text.indexOf("pub struct MidiEditorSettings {");
        expect(start, "找不到后端的 MidiEditorSettings 结构体").toBeGreaterThan(-1);
        const body = text.slice(start, text.indexOf("\n}", start));
        return [...body.matchAll(/^\s{4}pub ([a-z][a-z0-9_]*):/gm)].map((hit) => hit[1]!);
    }

    /** camelCase → snake_case（与 serde 的 `rename_all` 同一规则）。 */
    function toSnake(name: string): string {
        return name.replace(/([a-z0-9])([A-Z])/g, "$1_$2").toLowerCase();
    }

    /*
     * ★ 这一条修的是**下一次**。
     *
     * 上一版只问"字段有没有被产品代码读过"—— 于是 24 个字段全部通过，而其中
     * 15 个在保存时被后端静默丢弃。两个语言各有一份字段表，唯一的共同判据就是
     * "名字集合的包含关系"。
     *
     * 【为什么要扫下界】正则失效时两边都会变成空数组，`every` 于是恒真 ——
     * 那就是一条永远绿的门禁。
     */
    it("G-SETTINGS-PERSISTED：前端每个 MIDI 设置字段后端都能存（I204）", () => {
        const frontend = frontendMidiFields();
        const backend = backendMidiFields();
        expect(frontend.length, "前端字段表解析失败").toBeGreaterThanOrEqual(23);
        expect(backend.length, "后端字段表解析失败").toBeGreaterThanOrEqual(23);
        const missing = frontend.filter((name) => !backend.includes(toSnake(name)));
        expect(missing, "后端缺字段（保存时会被静默丢弃）").toEqual([]);
        /*
         * 兜底也必须还在：`flatten` 是"前端明天加字段"的唯一保证。
         * 删掉它，本轮的修复就只是把同一个缺陷推迟到下一次加字段。
         */
        expect(backend, "后端没有 unknown 字段兜底").toContain("extra");
    });

    /*
     * ★ 这一条修的是**旧判据**。
     *
     * 旧判据是 `corpus.includes(field)` —— 注释、interface 声明、归一化函数
     * 自己都能命中。它既发现不了"字段存在但没人读"，也发现不了 §0.5 那种
     * "前端读得到、后端存不下"。现在要求的是**属性读取**：`.fieldName`。
     */
    it("G-SETTINGS-CONSUMED：每个字段都有产物属性读取（I205）", () => {
        const fields = frontendMidiFields();
        expect(fields.length, "字段表是空的：判据失效了").toBeGreaterThanOrEqual(23);
        const corpus = walkSources(join("src"))
            .filter((path) => !path.endsWith(join("features", "midiEditor", "settings.ts")))
            .map((path) => strip(read(path)))
            .join("\n");
        expect(corpus.length).toBeGreaterThan(100_000);
        const dead = fields.filter((field) => !new RegExp("\\.\\s*" + field + "\\b").test(corpus));
        expect(dead, "这些设置字段没有任何产品代码在读").toEqual([]);
    });
});

describe("门禁：验收脚本自己不会骗人", () => {
    it("G-ACCEPTANCE-GREEN：脚本以失败数决定退出码（红不会被吞掉）", () => {
        const spec = read(ACCEPTANCE_SPEC);
        expect(spec).toContain("process.exit(1)");
        // 退出码必须由 failures 决定，而不是由"跑完了"决定。
        expect(spec).toMatch(/if \(failures\.length > 0\) \{[\s\S]{0,400}process\.exit\(1\)/);
        expect(spec, "失败清单必须真的被打印").toContain("项未通过");
    });

    it("G-ACCEPTANCE-NO-LITERAL：面板名从词典读，不在脚本里写死", () => {
        const spec = read(ACCEPTANCE_SPEC);
        const zh = messages["zh-CN"] as unknown as Record<string, string>;
        expect(String(zh.panel_midi_editor ?? ""), "词典里没有 panel_midi_editor").not.toBe("");
        /*
         * 判据是**结构**而不是"整份文件不许出现这个词"：文件头的注释当然可以
         * 提到「MIDI 编辑器」（它就是在讲这个面板）。要防的是**期望值**被写死。
         */
        expect(spec, "面板名必须从 zh-CN.ts 读").toContain("zh-CN.ts");
        expect(spec, "B2 必须比对词典值").toContain('zhCN("panel_midi_editor")');
        // 反面：不许把标签文本直接写进 check 的期望值里。
        expect(spec).not.toMatch(/check\(\s*midiTabs\[0\]\s*===\s*"/);
    });

    it("G-ACCEPTANCE-NO-DEAD-SELECTOR：脚本里的每个 [data-hs-*] 都在产品代码里存在", () => {
        const spec = read(ACCEPTANCE_SPEC);
        const selectors = new Set<string>();
        for (const match of spec.matchAll(/\[data-hs-[a-z0-9-]+/g))
            selectors.add(match[0].slice(1));
        expect(selectors.size, "一个选择器都没扫到：正则失效了").toBeGreaterThan(10);
        const corpus = walkSources(join("src"))
            .map((path) => read(path))
            .join("\n");
        const dead = [...selectors].filter((selector) => {
            const attr = selector.replace(/^\[/, "").split("=")[0]!;
            return !corpus.includes(attr);
        });
        expect(dead, "这些选择器在产品代码里不存在（改名之后静默跳过）").toEqual([]);
    });
});

/*
 * ★ 2026-12-08 的第三组：**说得比做得多**（I206 / I211）。
 *
 * 三条缺陷的共同形状是"代码声称支持、实际不支持"：命令表里有键位但派发不到、
 * 设置项能勾但恒为 null、注释说 Enter 发声而全局分发器先把它吃掉。它们比缺功能
 * 更糟 —— 用户会反复尝试同一个动作，而界面上没有任何东西解释为什么。
 */
describe("门禁：声称与行为一致（I206 / I211）", () => {
    /*
     * 派发端（App.tsx）切掉 `midiEditor.` 前缀之后用后缀查命令名。后缀与命令名
     * 不一致的那一条会被**静默丢弃**：菜单仍然显示快捷键，按下去毫无反应。
     *
     * 【为什么这条门禁不能省】它 92 条里只有 1 条错，而单测只覆盖"已经对的那 91 条"
     * —— 每一条命令自己的测试都调它的 `run`，从不经过字符串派发。
     */
    it("G-ACTIONID-MATCH：actionId 后缀 = 命令名（I206）", () => {
        const checked = MIDI_EDIT_COMMANDS.filter(
            (command) => midiCommandSpec(command).actionId != null,
        );
        expect(checked.length, "一条 actionId 都没扫到：判据失效了").toBeGreaterThanOrEqual(25);
        const offenders = checked
            .filter((command) => {
                const id = midiCommandSpec(command).actionId!;
                return id.replace(/^midiEditor\./, "") !== command;
            })
            .map((command) => command + " → " + midiCommandSpec(command).actionId);
        expect(offenders, "actionId 后缀与命令名不一致（按键会被静默丢弃）").toEqual([]);
        // 派发端确实按后缀查表 —— 否则上面那条断言守的是一个不存在的约定。
        expect(read(join("src", "App.tsx"))).toContain('actionId.slice("midiEditor.".length)');
    });

    it("G-A11Y-KEYMAP：无障碍语义层不拥有任何按键（I211 重设计）", () => {
        const code = strip(read(join("src", "features", "keybindings", "useKeybindings.ts")));
        // 语义投影层必须被排除在"复合控件拥有方向键"和"弹出表面"之外。
        expect(code).toContain("A11Y_PROJECTION_SELECTOR");
        expect(code).toContain("el.closest(A11Y_PROJECTION_SELECTOR)");
        expect(code).toContain("surface.closest(A11Y_PROJECTION_SELECTOR)");
        // 旧机制（表面声明拥有激活键）不得回来：DAW 的 Space / Enter 永远是传输。
        expect(code).not.toContain("ACTIVATION_OWNER_SELECTOR");
        expect(code).not.toContain("data-hs-owns-activation");
        const keys = midiCode("MidiEditorKeys.tsx");
        expect(keys).not.toContain("data-hs-owns-activation");
        expect(keys).not.toMatch(/event\.key === "Enter" \|\| event\.key === " "/);
    });

    it("G-SNAP-PLAYHEAD：吸附到播放头真的接上了", () => {
        // 装饰器在 `midiGestureSnap.ts`（手势表与时间伸缩共用同一份）。
        const code = midiCode("midiGestureState.ts");
        expect(code).toContain("playheadSourceSec: ctx.readPlayheadSourceSec()");
        // 恒 null 是那条缺陷的形状：勾上设置项也永远没有候选点。
        expect(code).not.toContain("playheadSourceSec: null");
        // 读取器必须由调用方给（手势层没有播放头）。
        expect(midiCode("midiGestureTable.ts")).toContain(
            "readonly readPlayheadSourceSec: () => number | null;",
        );
    });
});

describe("门禁：三层表面（画布 / 命令面 / 对话框）", () => {
    it("G-NO-INSPECTOR：检查器（右轨）整条不存在", () => {
        const files = midiProductFiles();
        expect(files.length).toBeGreaterThan(40);
        /*
         * 【为什么按字符串扫】检查器不是"某一行写错了"，而是一整块表面。它回归时不会
         * 让任何一条行为测试变红 —— 它只是**多出**一个面板。唯一可靠的判据是"那些
         * 名字一个都不在了"：DOM 钩子、状态位、组件名、模型文件。
         */
        const banned = [
            "data-hs-midi-inspector",
            "openInspector",
            "inspectorOpen",
            "inspectorTab",
            "MidiNoteInspectorRail",
            "MidiClipInfoPanel",
            "MidiEventListPanel",
            "MidiTakeLengthField",
            "MidiPitchSourcePanel",
        ];
        const offenders: string[] = [];
        for (const name of files) {
            /*
             * 【为什么扫剥掉注释的源码】那两个名字必须能从**代码**里消失（字段、钩子、
             * DOM 属性）；而头注里写着"这里曾经是检查器的四个字段"恰恰是要保留的
             * 历史 —— 下一轮想加回来的人应当先读到为什么删。
             */
            const code = midiCode(name);
            for (const token of banned) {
                if (code.includes(token)) offenders.push(name + " → " + token);
            }
        }
        expect(offenders, "检查器的痕迹还在（见计划 D1 / I701）").toEqual([]);
    });

    it("G-NO-MORE-BOX：「更多」容器整条不存在", () => {
        const code = midiCode("midiMenuModel.ts");
        /*
         * 【判据是子菜单种类，不是文案】`more` 曾经是一个 `MidiSubmenuKind`，模型按它把
         * 排不下的项重新装箱。文案换成「其他」不会让这个回归消失，因此扫的是种类名与
         * 装箱分支本身。
         */
        expect(code).not.toContain('"more"');
        expect(midiCode("midiCommandSpecs.ts")).not.toContain('"more"');
        expect(midiCode("midiMenuLayout.ts")).not.toContain("more:");
        // 一级项不再被截断成"前 N 条 + 更多"：排版表直接给出全部槽位。
        expect(midiCode("midiMenuLayout.ts")).not.toContain("MIDI_MORE_MIN_MEMBERS");
    });

    it("G-REFERENCE-BANNER：横幅只在参考态出现，且两个按钮都接上", () => {
        const code = midiCode("MidiEditorArea.tsx");
        // 条件渲染：`reference.enabled ? <div> : null`（横幅是状态出口，不是一个常驻面板）。
        expect(code).toContain("{reference.enabled ? (");
        expect(code).toContain("<MidiReferenceBanner");
        // 「规则...」与「关闭参考」都必须真的发命令，而不是占位按钮。
        expect(code).toContain('runMenuCommand("pitchSourceRules")');
        expect(code).toContain('runMenuCommand("pitchSourceEnabled")');
        // 「取自「X」」那一段从**绑定的 Take** 读出处，不再读 Clip 的 active 扁平投影。
        expect(code).toContain("resolveMidiClipPitchReferenceSourceName");
        const target = strip(read(join("src", "features", "midiEditor", "pitchSourceTarget.ts")));
        expect(target).toContain("?.midiPitchReference?.sourceName");
    });
});

describe("门禁：宿主 MIDI 真话", () => {
    it("G-HOST-MIDI-NO-NULL-QUERY：读事件表只给真实缓冲区", () => {
        const source = read(
            join("..", "backend", "hifishifter-plugin", "src", "host", "reaper", "midi.rs"),
        );
        /*
         * 【为什么是"同一行"】REAPER 7.85 的插件上下文里 `MIDI_GetAllEvts(take, NULL, &size)`
         * 恒返回 false（真机实证）。它唯一合法的用法是 `apply_event_table` 写回时的空指针，
         * 而那是**另一个**函数。同一行同时出现 `get_all` 与 `null_mut()` 就只能是那次
         * 尺寸查询又被写回来了。
         */
        const offenders = source
            .split(/\r?\n/)
            .map((line, index) => ({ line, index: index + 1 }))
            .filter(({ line }) => line.includes("get_all") && line.includes("null_mut()"))
            .map(({ line, index }) => index + ": " + line.trim());
        expect(offenders, "`MIDI_GetAllEvts(take, NULL, …)` 又回来了").toEqual([]);
        // 扫描下界：函数名在，否则上面那条断言扫的是空文件。
        expect(source).toContain("fn read_all_events(");
        expect(source).toContain("INITIAL_EVENT_TABLE_BYTES");
    });
});
