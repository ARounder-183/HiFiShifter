/**
 * 参数曲线写入的「一次用户动作 = 一个宿主撤销块」包装。
 *
 * 【为什么需要】宿主（REAPER）的撤销点由插件显式开合：`begin_undo_group` /
 * `end_undo_group` 是一对**深度计数**，块只在第一条真实写入时打开，最外层
 * 收组且所有在途写入回执之后才真正关闭。不显式包一层时，撤销点只能由
 * `checkpoint` + 150 ms 空闲窗口间接推断 —— 一次菜单命令可能被拆成几步，
 * 也可能被并进相邻的无关编辑里。
 *
 * 【空动作天然没有撤销记录】块在第一次写入时才开，所以"开组 → 什么都没写 →
 * 收组"不会在宿主里留下任何撤销点。因此调用方可以放心地把整条命令包起来，
 * 不必先判断这次操作到底会不会写曲线。
 *
 * 【开组不等待】`begin` 只**发出** IPC，不 await 它的回执。命令体因此保持
 * 同步启动 —— 这与"写入必须按调用顺序排队"直接相关：参数块的写入队列是按
 * 调用顺序串行的，若开组在这里插一个微任务跳，后发的命令会先读到基准，冲突
 * 重试与串行化保证一起失效。通道本身保序（同一条通道先发的消息先到），所以
 * "先发开组、后发写入"已经足够；回执留到收组时一起等。
 *
 * 【嵌套只认最外层】一次用户动作里常常套着更小的"这也算一步"：笔画提交的内部
 * 还会落一次参数块编辑集、命令体里还会补一次"清中心"。后端的组是深度计数，
 * 嵌套本身不会提前关块，但**每次 `begin_undo_group` 都会在插件自己的历史上
 * 打一个检查点并把 `suppress_history` 置真**，而内层 `end_undo_group` 又会
 * 把它清回假 —— 于是外层剩下的写入各自变成一步，一次手势在插件撤销栈里被切
 * 成好几段。所以本模块在**前端**就把嵌套折叠掉：只有最外层真的走 IPC，内层
 * 纯透传。
 *
 * 【失败语义】撤销是**增强**，不是前置条件：
 * - `begin_undo_group` 失败（桌面 / 非宿主形态没有这条命令）只记一条 debug
 *   日志，业务照常执行；
 * - `body` 抛错时仍要收组，且原始错误**原样**上抛（不能被收组的错误盖掉）；
 * - 收组自身失败时，若 body 已成功则如实上抛 —— 深度计数停在未归零的状态，
 *   后续编辑会被并进同一个块，这件事不能静默。
 */
import { frontendLog } from "../../../services/frontendLog";
import { webApi } from "../../../services/webviewApi";

/**
 * 已请求的层数（含"被折叠掉的嵌套层"与"宿主没有这条命令的层"）。
 *
 * 【为什么连没开成的层也计数】开合必须**严格成对**：只按"真正开了几层"计数，
 * 一次失败的 `begin` 之后 `end` 就会误判成"没有外层"，从而提前关掉外层还
 * 在用的组。
 */
let depth = 0;

/** 最外层那次开组的回执（收组时要先等它落地，保证 `begin` 早于 `end`）。 */
let beginSettled: Promise<boolean> | null = null;

/**
 * 开一层宿主撤销组。
 *
 * **必须与恰好一次 {@link endParamUndoGroup} 配对**（包括返回 false 的情况）。
 *
 * @param label 宿主撤销历史里显示的操作名（后端会做 ASCII 化）。
 * @returns 是否真的向宿主开了组；嵌套层与非宿主形态解析为 false。
 */
export function beginParamUndoGroup(label: string): Promise<boolean> {
    depth += 1;
    // 嵌套：最外层已经开过组，这一层什么都不做（见文件头的「嵌套只认最外层」）。
    if (depth > 1) return Promise.resolve(false);
    const settled = webApi.beginUndoGroup(label).then(
        () => true,
        (error: unknown) => {
            // 非宿主形态没有这条命令：只记一次，业务继续（撤销是增强，不是前置条件）。
            frontendLog(
                "debug",
                "begin_undo_group unavailable; running without a host undo group",
                {
                    label,
                    error,
                },
            );
            return false;
        },
    );
    beginSettled = settled;
    return settled;
}

/**
 * 收一层宿主撤销组。
 *
 * 只在**最外层**真的走 IPC；收组失败时先把自己这层记的账清干净再上抛，
 * 否则一次失败会把后续所有开合都错位。
 */
export async function endParamUndoGroup(): Promise<void> {
    depth = Math.max(0, depth - 1);
    // 还有外层没结束：这一层是嵌套，宿主侧什么都没开。
    if (depth > 0) return;
    const settled = beginSettled;
    beginSettled = null;
    if (settled === null) return;
    const opened = await settled;
    if (!opened) {
        // 【开组失败也要收】此前这里直接返回，理由是"没开成就不用收"。可失败的
        // `beginUndoGroup` 可能是**已经开了一半**（IPC 超时、后端开块后报错），
        // 那块就永久开着：之后所有编辑并进同一个撤销点，Ctrl+Z 一次撤销一堆。
        // 收组是幂等的（后端对手势表里不存在的键什么都不做），所以无条件发。
        try {
            await webApi.endUndoGroup();
        } catch (error) {
            frontendLog("debug", "end_undo_group after a failed begin", { error });
        }
        return;
    }
    await webApi.endUndoGroup();
}

/**
 * 在宿主撤销组内执行 `body`。
 *
 * @param label 宿主撤销历史里显示的操作名（后端会做 ASCII 化）。
 * @param body 一次用户动作的全部写入；抛出的错误原样向上传播。
 */
export async function withParamUndoGroup<T>(label: string, body: () => Promise<T>): Promise<T> {
    void beginParamUndoGroup(label);

    let result: T;
    try {
        result = await body();
    } catch (error) {
        try {
            await endParamUndoGroup();
        } catch {
            // 收组失败不能盖掉 body 的错误：那才是用户要看到的那一条。
        }
        throw error;
    }

    // body 成功：收组失败必须上抛（组没关上，后续编辑会被并进同一个块）。
    await endParamUndoGroup();
    return result;
}

/** 仅供测试：把模块级的开合计数复位（避免用例之间互相污染）。 */
export function resetParamUndoGroupStateForTests(): void {
    depth = 0;
    beginSettled = null;
}
