/**
 * 面板级提示的**全局通道**。
 *
 * # 它解决什么
 *
 * 面板内部偶尔要说一句话："内容已在别处改变，已重新载入"、"没有音符可导出"。
 * 这些结论此前住在各自的**面板状态条**里（MIDI 面板左下角那条），后果有三：
 *
 * 1. 与应用底部状态栏重复 —— 同一句话在两个地方各说一次，删一处就有一处失声；
 * 2. 长期占着画布的一角（面板只有 220px 高时，那一角就是一条音符）；
 * 3. 每个面板都要自己实现"2.4 秒后清空"，于是时序各不相同。
 *
 * 现在只有一条通道：面板调用 `notify`，应用底部状态栏（桌面与移动各一处）
 * 用同一个 `AppPanelNoticeChip` 显示。它是**外部 store**，因此提示变化只重渲染
 * 那一枚 chip，不会带动整棵应用树（与 `appStatusProgressBus` 同一条理由）。
 *
 * # 为什么 tone 只有三档
 *
 * 提示位只承载"用户需要读一句话才能决定下一步"的三类结论：做成（success）、
 * 没做成但可继续（warning）、失败（danger）。更多档位只会让用户开始忽略颜色。
 *
 * # 成功动作不发言（风格指南 §3.7）
 *
 * `success` 这一档留给**后台做完了某件事**（导入完成、缓存清理完成），不用于
 * "你刚按了 Ctrl+C"。复制、粘贴、删除这类动作的结果用户**看得见** —— 把回执
 * 写进状态栏，等于把一个"需要读一句话才能决定下一步"的位置用成了操作日志。
 */
import type { AppStatusTone } from "../ui";

export interface AppPanelNotice {
    readonly text: string;
    readonly tone: AppStatusTone;
    /** 悬停补充（"下一步怎么做"）。空串 = 没有。 */
    readonly detail: string;
    /** 单调递增的序号：同一句话连续两次也要能被看见（重新计时）。 */
    readonly revision: number;
}

const EMPTY: AppPanelNotice = { text: "", tone: "success", detail: "", revision: 0 };

let current: AppPanelNotice = EMPTY;
let revision = 0;
let hideTimer: ReturnType<typeof setTimeout> | null = null;
const listeners = new Set<() => void>();

function emit(next: AppPanelNotice): void {
    current = next;
    for (const listener of listeners) listener();
}

/**
 * 写一条面板提示。
 *
 * @param text 一句话（会被状态栏 `truncate`，因此不要在这里写长句）。
 * @param options.tone 语义色；默认 success。
 * @param options.holdMs 自动清空的毫秒数；`0` = 不自动清空（错误用）。
 * @param options.detail 悬停补充。
 */
export function notifyPanel(
    text: string,
    options: { tone?: AppStatusTone; holdMs?: number; detail?: string } = {},
): void {
    if (!text) return;
    const { tone = "success", holdMs = 4000, detail = "" } = options;
    revision += 1;
    if (hideTimer != null) {
        clearTimeout(hideTimer);
        hideTimer = null;
    }
    emit({ text, tone, detail, revision });
    if (holdMs > 0) {
        hideTimer = setTimeout(() => {
            hideTimer = null;
            emit({ ...current, text: "", detail: "" });
        }, holdMs);
    }
}

/** 清空提示（成功动作之后覆盖旧错误时用）。 */
export function clearPanelNotice(): void {
    if (hideTimer != null) {
        clearTimeout(hideTimer);
        hideTimer = null;
    }
    if (current.text === "" && current.detail === "") return;
    emit({ ...current, text: "", detail: "" });
}

export const appNoticeBus = {
    subscribe(listener: () => void): () => void {
        listeners.add(listener);
        return () => {
            listeners.delete(listener);
        };
    },
    getSnapshot(): AppPanelNotice {
        return current;
    },
};
