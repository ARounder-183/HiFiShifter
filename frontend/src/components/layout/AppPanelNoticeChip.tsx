/**
 * 应用底部状态栏里的**面板提示片**。
 *
 * 面板不再有自己的状态条（见 `utils/appNoticeBus`）：它们只往总线上写一句话，
 * 这一枚 chip 负责显示。它订阅外部 store，因此提示变化只重渲染这一枚 chip。
 */
import { useSyncExternalStore } from "react";

import { AppStatusChip } from "../../ui";
import { appNoticeBus } from "../../utils/appNoticeBus";

export function AppPanelNoticeChip() {
    const notice = useSyncExternalStore(
        appNoticeBus.subscribe,
        appNoticeBus.getSnapshot,
        appNoticeBus.getSnapshot,
    );
    if (!notice.text) return null;
    return (
        <AppStatusChip tone={notice.tone} tooltip={notice.detail || undefined}>
            {notice.text}
        </AppStatusChip>
    );
}
