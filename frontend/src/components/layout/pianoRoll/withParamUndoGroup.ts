/**
 * 参数曲线写入的「一次用户动作 = 一个宿主撤销块」包装。
 *
 * 【为什么需要】宿主（REAPER）的撤销点由插件显式开合：`begin_undo_group` /
 * `end_undo_group` 是一对**按视图**的手势组，块只在第一条真实写入时打开，
 * 最外层收组且所有在途写入回执之后才真正关闭。不显式包一层时，撤销点只能由
 * `checkpoint` + 150 ms 空闲窗口间接推断 —— 一次菜单命令可能被拆成几步，
 * 也可能被并进相邻的无关编辑里。
 *
 * 【空动作天然没有撤销记录】块在第一次写入时才开，所以"开组 → 什么都没写 →
 * 收组"不会在宿主里留下任何撤销点。因此调用方可以放心地把整条命令包起来，
 * 不必先判断这次操作到底会不会写曲线。
 *
 * 【并发手势必须串行，不能共用一个计数器】旧实现用模块级的 `depth` /
 * `beginSettled` 把嵌套与并发混为一谈：上一笔 `commitStroke` 还在等 IPC 时，
 * 下一笔 pointerup 已经走进 `beginParamUndoGroup`，`depth` 变成 2 ⇒ 第二笔
 * 什么都不发，后端 `suppress_history` 还是上一笔的 true ⇒ 两笔独立手势被并成
 * 一个撤销点（甚至第二笔没有检查点）。现在：
 *   * 每笔顶层手势有独立的 lease（token），结束按 lease 归还，不靠全局计数；
 *   * 顶层手势按 promise 队列串行：上一笔 `end_undo_group` 回执完成之前，
 *     下一笔既不发 begin、也不启动 body；
 *   * 真正的嵌套由调用方显式传 `parentLease`（`withParamUndoGroup(label, body,
 *     parentLease)`）：内层共享父手势的宿主块，不发任何 IPC。
 *
 * 【开组不等待（空闲时）】没有在途手势时，`beginUndoGroup` 在返回 lease 之前
 * 就发出，body 同步启动 —— 写入队列的调用顺序因此不变。只有确实排在上一笔
 * 后面时，body 才必须等 `lease.queued` 解析。
 *
 * 【失败语义】撤销是**增强**，不是前置条件：
 * - `begin_undo_group` 失败（桌面 / 非宿主形态没有这条命令）只记一条 debug
 *   日志，业务照常执行；
 * - `body` 抛错时仍要收组，且原始错误**原样**上抛（不能被收组的错误盖掉）；
 * - 收组自身失败时，若 body 已成功则如实上抛 —— 组没关上不能静默。
 */
import { frontendLog } from "../../../services/frontendLog";
import { webApi } from "../../../services/webviewApi";

/** 一笔参数手势的租约。只有最外层（`owner`）真正对应一个宿主撤销块。 */
export interface ParamUndoLease {
    /** 本次手势的唯一 token（诊断 / 防止重复收组）。 */
    readonly token: number;
    /** 宿主撤销历史里显示的操作名。 */
    readonly label: string;
    /** 最外层为 true；显式嵌套共享父 lease 时为 false。 */
    readonly owner: boolean;
    /** 宿主是否真的开了组（false = 非宿主形态 / begin 失败）。 */
    readonly opened: Promise<boolean>;
    /** `null` = 开组请求已在返回前发出；否则等它 resolve 后才发出。 */
    readonly queued: Promise<void> | null;
    /** 收组完成（内层立即 resolve）。 */
    readonly closed: Promise<void>;
}

interface InternalLease extends ParamUndoLease {
    ended: boolean;
    /** 开组失败的原因（用于区分"没有这条命令"与"另一层组正开着"）。 */
    failure?: string;
    release: () => void;
}

/** 顶层手势的串行队列尾：resolve 表示那一笔的 `end_undo_group` 回执已完成。 */
let tail: Promise<void> = Promise.resolve();
/** 还没收完的顶层手势数。0 = 空闲，新手势可以同步发 begin 并同步启动 body。 */
let pending = 0;
let nextToken = 1;

/**
 * 开一层宿主撤销组。
 *
 * **必须与恰好一次 {@link endParamUndoGroup} 配对**（包括 begin 失败的情况）。
 * 有在途手势时返回的 lease 会排队：`lease.queued` 解析之前不得发起写入。
 *
 * @param label 宿主撤销历史里显示的操作名（后端会做 ASCII 化）。
 * @param parentLease 显式嵌套：共享父手势的宿主块，不产生新的 IPC。
 */
export function beginParamUndoGroup(label: string, parentLease?: ParamUndoLease): ParamUndoLease {
    if (parentLease) {
        const nested: InternalLease = {
            token: nextToken++,
            label,
            owner: false,
            opened: parentLease.opened,
            queued: null,
            closed: Promise.resolve(),
            ended: true,
            release: () => {},
        };
        return nested;
    }
    const token = nextToken++;
    let internalLease: InternalLease | null = null;
    let resolveOpened!: (opened: boolean) => void;
    const opened = new Promise<boolean>((resolve) => {
        resolveOpened = resolve;
    });
    let releaseClosed!: () => void;
    const closed = new Promise<void>((resolve) => {
        releaseClosed = resolve;
    });
    const send = () => {
        let request: Promise<unknown>;
        try {
            request = webApi.beginUndoGroup(label);
        } catch (error) {
            request = Promise.reject(error);
        }
        request.then(
            () => resolveOpened(true),
            (error: unknown) => {
                const message = error instanceof Error ? error.message : String(error);
                if (internalLease !== null) internalLease.failure = message;
                // 非宿主形态没有这条命令：只记一次，业务继续（撤销是增强，不是前置条件）。
                frontendLog(
                    "debug",
                    "begin_undo_group unavailable; running without a host undo group",
                    { label, error },
                );
                resolveOpened(false);
            },
        );
    };
    let queued: Promise<void> | null = null;
    if (pending === 0) {
        // 空闲：同步发出，body 可以立刻启动（不插微任务跳）。
        send();
    } else {
        const previous = tail;
        let resolveQueued!: () => void;
        queued = new Promise<void>((resolve) => {
            resolveQueued = resolve;
        });
        void previous.then(() => {
            send();
            resolveQueued();
        });
    }
    pending += 1;
    tail = closed;
    const lease: InternalLease = {
        token,
        label,
        owner: true,
        opened,
        queued,
        closed,
        ended: false,
        release: () => {
            pending = Math.max(0, pending - 1);
            releaseClosed();
        },
    };
    internalLease = lease;
    return lease;
}

/**
 * 收一层宿主撤销组（按 lease 归还，重复调用是 no-op）。
 *
 * 只在**最外层**真的走 IPC；收组失败时先把自己这层的账清干净再上抛，
 * 否则一次失败会把后续所有开合都错位。
 */
export async function endParamUndoGroup(lease: ParamUndoLease): Promise<void> {
    if (!lease.owner) return;
    const internal = lease as InternalLease;
    if (internal.ended) return;
    internal.ended = true;
    try {
        const opened = await lease.opened;
        if (!opened) {
            /*
             * 【另一层组正开着时绝不能发 end】后端对重复 begin 报
             * "nested gesture group while one is open"。那不是"开了一半"——
             * 是我们没有自己的组；此时发 end 会把别人的组提前关掉。
             */
            if (internal.failure?.includes("nested gesture group while one is open")) {
                return;
            }
            // 【开组失败也要收】失败的 begin 可能是**已经开了一半**（IPC 超时、
            // 后端开块后报错），那块就永久开着。收组是幂等的，所以无条件发。
            try {
                await webApi.endUndoGroup();
            } catch (error) {
                frontendLog("debug", "end_undo_group after a failed begin", { error });
            }
            return;
        }
        await webApi.endUndoGroup();
    } finally {
        // 即使 end 失败，也必须让队列前进（否则后续手势永久排队）。
        internal.release();
    }
}

/**
 * 在宿主撤销组内执行 `body`。
 *
 * @param label 宿主撤销历史里显示的操作名（后端会做 ASCII 化）。
 * @param body 一次用户动作的全部写入；抛出的错误原样向上传播。
 * @param parentLease 显式嵌套：共享父手势的宿主块，不新开组、不排队。
 */
export function withParamUndoGroup<T>(
    label: string,
    body: () => Promise<T>,
    parentLease?: ParamUndoLease,
): Promise<T> {
    if (parentLease) {
        // 嵌套：与外层共享同一个宿主块（外层负责 begin/end）。
        return body();
    }
    const lease = beginParamUndoGroup(label);
    const execute = (): Promise<T> => {
        let result: Promise<T>;
        try {
            result = Promise.resolve(body());
        } catch (error) {
            result = Promise.reject(error);
        }
        return result.then(
            (value) => endParamUndoGroup(lease).then(() => value),
            (error) =>
                endParamUndoGroup(lease).then(
                    () => {
                        throw error;
                    },
                    () => {
                        throw error;
                    },
                ),
        );
    };
    // 排队中：等上一笔 end 回执 + 本笔 begin 发出后再启动 body；空闲时同步启动。
    return lease.queued ? lease.queued.then(execute) : execute();
}

/**
 * 等 `begin_undo_group` 回执后再执行 body 的版本。
 *
 * 一次性精确输入（例如无障碍数值框的 Enter）不是连续的指针手势：begin 与
 * `set_param_frames` 在同一个 JS 任务里连发时，App 的 IPC 派发可能让写入先于
 * 开组到达，于是同一次编辑留下两条 param_curve 撤销点。这里显式等开组回执
 * 后再写，保证一次提交只产生一个撤销步。指针手势仍走 {@link withParamUndoGroup}
 * 的同步启动路径（避免给拖动增加延迟）。
 */
export async function withParamUndoGroupAwaitBegin<T>(
    label: string,
    body: () => Promise<T>,
): Promise<T> {
    const lease = beginParamUndoGroup(label);
    await lease.opened;
    let result: T;
    try {
        result = await body();
    } catch (error) {
        try {
            await endParamUndoGroup(lease);
        } catch {
            // 保留 body 的原始错误（同 withParamUndoGroup 的失败语义）。
        }
        throw error;
    }
    await endParamUndoGroup(lease);
    return result;
}

/** 仅供测试：把队列与 token 复位（避免用例之间互相污染）。 */
export function resetParamUndoGroupStateForTests(): void {
    tail = Promise.resolve();
    pending = 0;
    nextToken = 1;
}
