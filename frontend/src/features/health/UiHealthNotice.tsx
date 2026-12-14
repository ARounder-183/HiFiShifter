/**
 * 「界面线程卡住过」的横幅。
 *
 * 【为什么必须有它】这条读数此前**只存在于日志里**：一次 37 秒的装配卡死，用户看到的
 * 是纯卡死 —— 窗口不响应、没有任何说明。有了这条横幅，"插件坏了"与"它在算一件很大的
 * 事"第一次在屏幕上分得开。
 *
 * 【为什么只有一条】界面线程的阻塞只有"刚刚"与"上一次启动"两种，它们对用户说的是
 * 同一件事：这一屏刚才不能动。两条并排只会互相削弱。
 */
import { Flex } from "@radix-ui/themes";
import { useSyncExternalStore } from "react";

import { useI18n } from "../../i18n/I18nProvider";
import {
    blockSeconds,
    dismissUiBlock,
    getUiBlockReport,
    subscribeUiBlockReport,
    type UiBlockReport,
} from "../../services/uiHealth";

function useUiBlockReport(): UiBlockReport | null {
    return useSyncExternalStore(subscribeUiBlockReport, getUiBlockReport, getUiBlockReport);
}

export function UiHealthNotice() {
    const report = useUiBlockReport();
    const { t, tVars, plural } = useI18n();
    if (report === null) return null;
    const seconds = blockSeconds(report.elapsedMs);
    const title = report.kind === "hang" ? t("ui_health_hang_title") : t("ui_health_stall_title");
    const body =
        report.kind === "hang"
            ? tVars("ui_health_hang_body", { stage: report.stage })
            : plural("ui_health_stall_body", seconds);
    return (
        <Flex
            role="status"
            direction="row"
            align="center"
            justify="between"
            gap="3"
            className="bg-qt-window border-b border-qt-border px-qt-4 py-qt-2 select-none"
        >
            <Flex direction="column" gap="1">
                <span className="hs-type-label font-bold">{title}</span>
                <span className="hs-type-caption" style={{ color: "var(--qt-text-muted)" }}>
                    {body}
                </span>
            </Flex>
            <button
                type="button"
                className="hs-type-caption px-qt-2 py-qt-1 border border-qt-border rounded"
                onClick={dismissUiBlock}
            >
                {t("ui_health_dismiss")}
            </button>
        </Flex>
    );
}
