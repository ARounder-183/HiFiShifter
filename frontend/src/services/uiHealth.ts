/**
 * 「界面线程卡住过」的读数 —— **必须让用户看见**。
 *
 * # 为什么这条读数必须有界面
 *
 * 现场有一次 37 秒的装配卡死（`ui.hang.forensic stage=pianoroll.assemble
 * elapsedMs=36998 recovered=false`），而用户看到的是**纯卡死**：窗口不响应、没有任何
 * 提示、也没有"等一下就好"的暗示。日志里什么都有，屏幕上什么都没有 —— 于是用户唯一
 * 的判断是"插件坏了"，而真正发生的事是"它在算一件很大的事"。
 *
 * # 两个来源
 *
 * * `stall` —— 本进程内的主线程阻塞（`uiStallWatchdog` 的漂移读数）；
 * * `hang` —— **上一次进程**被卡死到被杀（`ui.hang.forensic` 的 `recovered=false`）。
 *   它由开机取证从 IndexedDB 读出来，是"拖一下就没了"唯一能开口说话的方式。
 *
 * # 为什么是一个模块级 store 而不是 Redux 分片
 *
 * 生产者（探针、看门狗）与消费者（一条横幅）之间没有别的共享状态，而探针**不能**
 * 依赖 React 上下文（它在纯函数与事件回调里）。一个可订阅的格子是这两者之间最短的桥。
 */
export interface UiBlockReport {
    /** `stall` = 本进程内的一次阻塞；`hang` = 上一次进程没能活到恢复。 */
    readonly kind: "stall" | "hang";
    /** 当时主线程所在的阶段（`markUiAction` 的标签 / 信标的阶段名）。 */
    readonly stage: string;
    /** 阻塞了多久（毫秒）。 */
    readonly elapsedMs: number;
    /** 判定时刻（`Date.now()`，可与后端日志对齐）。 */
    readonly at: number;
}

let current: UiBlockReport | null = null;
const listeners = new Set<() => void>();

function notify(): void {
    for (const listener of listeners) {
        try {
            listener();
        } catch {
            // 一个订阅者抛错不得让别的订阅者收不到。
        }
    }
}

/**
 * 记一条"界面线程卡过"。
 *
 * 【为什么后来的覆盖先前的】同一屏只能放一条横幅；后发生的阻塞是用户**刚刚**感受到
 * 的那一次，比上一次更值得说。而更早的那一次已经进了日志。
 */
export function reportUiBlock(report: UiBlockReport): void {
    if (!Number.isFinite(report.elapsedMs) || report.elapsedMs <= 0) return;
    current = { ...report };
    notify();
}

/** 用户点了"知道了"：清掉，不再打扰。 */
export function dismissUiBlock(): void {
    if (current === null) return;
    current = null;
    notify();
}

export function getUiBlockReport(): UiBlockReport | null {
    return current;
}

export function subscribeUiBlockReport(listener: () => void): () => void {
    listeners.add(listener);
    return () => {
        listeners.delete(listener);
    };
}

/**
 * 把毫秒折成秒。
 *
 * 【为什么向上取整】1.2 秒的卡顿说成"1 秒"会显得比体感轻；宁可多说一句"2 秒"。
 * 【为什么放在这里而不是组件里】组件文件只导出组件（`react-refresh` 的约束），
 * 而这条换算是**纯函数**，本来就属于读数这一层。
 */
export function blockSeconds(elapsedMs: number): number {
    return Math.max(1, Math.ceil(elapsedMs / 1000));
}

/** 仅测试用：清掉当前读数（避免用例之间互相影响）。 */
export function resetUiBlockReportForTests(): void {
    current = null;
    listeners.clear();
}
