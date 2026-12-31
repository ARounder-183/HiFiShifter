/**
 * 关于对话框
 *
 * 展示项目简介、版本号与构建 Commit，并提供前往 GitHub 仓库的入口。
 *
 * 数据来源（get_about_info，构建期由各 crate 的 build.rs 烘进二进制）：
 * - commit：非 git 构建（源码 zip 等）为 null → 改为展示一句"这份构建不含 Commit"
 *   （见下方 showCommit 分支的说明：整行消失会让用户无从判断"是没构建进去还是加载失败"）；
 * - repoUrl：remote.origin.url 归一化后的 GitHub 链接，上游不是 GitHub 或
 *   非 git 构建为 null → 回退到 FALLBACK_REPO_URL。
 *
 * 【为什么 commit 缺失时仍然要占一行】「关于」是用户报 bug 时唯一会截图的地方。
 * 整行不渲染等于把"这份构建没有身份信息"这个事实藏起来 —— 而它恰恰是开发者
 * 第一眼要看的：同一句"有问题"在 git 构建与非 git 构建里，排查起点完全不同。
 *
 * 【为什么插件形态要换一套表现】插件跑在宿主进程里，WebView2 会取消任何指向
 * 外部域的导航（`editor/webview.rs` 的 `NavigationStarting`），也没有任何打开
 * URL 的原生通道。于是 `openExternal` 在插件里**静默什么都不做** —— 一个点了没
 * 反应的按钮比一个被明确替换掉的按钮更糟。插件里改成"复制链接"：数据本来就有
 * （`get_about_info` 与独立 App 逐字段同形），用户拿得到就够用了。
 */

import { useEffect, useState } from "react";
import { Flex } from "@radix-ui/themes";
import { coreApi } from "../../services/api/core";
import { useI18n } from "../../i18n/I18nProvider";
import { isPluginMode } from "../../services/hostCapabilities";
import { copyTextToClipboard } from "../../utils/copyText";
import { AppDialog } from "../../ui/Dialog";
import { AppForm } from "../../ui/Field";

/** 上游不是 GitHub 或读取失败时的回退仓库链接。 */
const FALLBACK_REPO_URL = "https://github.com/ARounder-183/HiFiShifter";

/**
 * 随发行物分发的第三方组件与其许可（专名与许可证号，不翻译）。
 *
 * 与根 `LICENSE` 的 Third-Party Notices 逐项同步 —— 那里是**权威**完整清单
 * （含版权、URL 与非商业权重的详细条款）；这里只做「关于」里的逐行速览。
 * 新增/移除发行物里的第三方组件时，必须同时更新这两处。
 */
const THIRD_PARTY_COMPONENTS: readonly (readonly [string, string])[] = [
    ["Signalsmith Stretch", "MIT"],
    ["vslib (VocalShifter)", "Freeware (individual-developed freeware)"],
    ["WORLD", "Modified BSD (3-clause)"],
    ["SoundTouch (SoundTouchDLL)", "LGPL-2.1 (dynamic link)"],
    ["OpenVPI derived code", "MIT"],
    ["vocal-remover / HNSEP", "MIT"],
    ["FCPE", "MIT"],
    ["GAME (models & derived code)", "MIT / CC BY-NC-SA 4.0 (non-commercial)"],
    ["DiffSinger Community Vocoder (NSF-HiFiGAN weights)", "CC BY-NC-SA 4.0 (non-commercial)"],
    ["rusty_mp3", "Apache-2.0"],
    ["rusty_flac", "Apache-2.0"],
    ["id3", "MIT"],
    ["Fraunhofer FDK AAC Codec Library", "Fraunhofer FDK AAC License (patent notice)"],
    ["libopus (bundled)", "BSD-3-Clause"],
    ["ARA SDK", "Apache-2.0"],
    ["VST3 SDK (3.8.0)", "MIT"],
    ["ONNX Runtime", "MIT"],
    ["Microsoft DirectML", "MIT"],
    ["CLAP headers (1.1.9)", "MIT"],
];

interface AboutDialogProps {
    open: boolean;
    onOpenChange: (open: boolean) => void;
}

interface AboutInfo {
    version: string;
    commit?: string | null;
    commitShort?: string | null;
    dirty?: boolean;
    repoUrl?: string | null;
}

export function AboutDialog({ open, onOpenChange }: AboutDialogProps) {
    const { tf } = useI18n();
    const [info, setInfo] = useState<AboutInfo | null>(null);
    /** 刚复制过哪一项 —— 用于按钮上的"已复制"回执（2 秒后复原）。 */
    const [copied, setCopied] = useState<"repo" | "commit" | null>(null);

    useEffect(() => {
        if (!open) return;
        let cancelled = false;
        coreApi
            .getAboutInfo()
            .then((result) => {
                if (!cancelled) setInfo(result);
            })
            .catch(() => {
                if (!cancelled) setInfo(null);
            });
        return () => {
            cancelled = true;
        };
    }, [open]);

    const repoUrl = info?.repoUrl || FALLBACK_REPO_URL;
    const commitShort = info?.commitShort ?? null;
    const showCommit = Boolean(info?.commit && commitShort);
    const commitUrl = `${repoUrl}/tree/${info?.commit}`;
    const pluginMode = isPluginMode();

    async function openExternal(url: string) {
        if (isPluginMode()) return;
        try {
            const { openUrl } = await import("@tauri-apps/plugin-opener");
            await openUrl(url);
        } catch {
            // 打开失败不打断对话框。
        }
    }

    /** 复制并给一次回执；失败静默（复制不成功不该让对话框报错）。 */
    async function copy(url: string, which: "repo" | "commit") {
        if (await copyTextToClipboard(url)) {
            setCopied(which);
            window.setTimeout(() => setCopied(null), 2000);
        }
    }

    return (
        <AppDialog
            open={open}
            onOpenChange={onOpenChange}
            title={tf("menu_about")}
            description={tf("about_intro")}
            size="md"
            actions={[
                pluginMode
                    ? {
                          id: "copy-repo",
                          label:
                              copied === "repo" ? tf("about_copied") : tf("about_copy_repo_link"),
                          align: "start",
                          tooltip: repoUrl,
                          onClick: () => void copy(repoUrl, "repo"),
                      }
                    : {
                          id: "open-repo",
                          label: tf("about_open_repo"),
                          align: "start",
                          // 悬停显示完整仓库地址（原按钮带 data-tooltip={repoUrl}）
                          tooltip: repoUrl,
                          // 异步包装：打开仓库不关闭对话框，避免页脚表单重新提交触发默认动作。
                          onClick: () => openExternal(repoUrl),
                      },
                { id: "close", label: tf("close"), onClick: () => onOpenChange(false) },
            ]}
        >
            <AppForm>
                <Flex direction="column" gap="2">
                    <Flex align="center" gap="2" wrap="wrap">
                        <span className="hs-type-muted">{tf("about_version")}</span>
                        <span className="hs-type-body font-medium">{info?.version ?? "…"}</span>
                        {info?.dirty ? (
                            <span
                                className="hs-type-caption"
                                style={{ color: "var(--qt-warning-text)" }}
                            >
                                {tf("about_dirty")}
                            </span>
                        ) : null}
                    </Flex>
                    {showCommit ? (
                        <Flex align="center" gap="2" wrap="wrap">
                            <span className="hs-type-muted">{tf("about_commit")}</span>
                            {pluginMode ? (
                                <>
                                    {/*
                                     * 插件里 commit 是**可选中的文本**：全站默认
                                     * `user-select: none`，没有这个属性用户连
                                     * 短哈希都选不中，更别说抄给开发者。
                                     */}
                                    <span
                                        data-hs-selectable="true"
                                        data-tooltip={commitUrl}
                                        className="hs-type-body font-medium"
                                    >
                                        {commitShort}
                                    </span>
                                    <button
                                        type="button"
                                        onClick={() => void copy(commitUrl, "commit")}
                                        data-tooltip={commitUrl}
                                        className="text-qt-xs text-qt-accent underline underline-offset-2 hover:text-qt-text"
                                    >
                                        {copied === "commit"
                                            ? tf("about_copied")
                                            : tf("about_copy_commit_link")}
                                    </button>
                                </>
                            ) : (
                                /* 独立 App：点击跳转到该 commit 的源码快照；tooltip 展示完整
                                   链接——按自然边界拆两行，避免 320px 气泡内在连字符处断行、
                                   哈希溢出（pre-line 保留换行）。 */
                                <button
                                    type="button"
                                    onClick={() => void openExternal(commitUrl)}
                                    data-tooltip={`${repoUrl}\n/tree/${info?.commit}`}
                                    className="text-qt-xs text-qt-accent underline underline-offset-2 hover:text-qt-text"
                                >
                                    {commitShort}
                                </button>
                            )}
                        </Flex>
                    ) : info !== null ? (
                        /*
                         * 没有 commit（非 git 构建）：**仍然占一行**，只是换成说明。
                         *
                         * 【为什么判据是 `info !== null` 而不是直接 else】`info` 在拉取
                         * 完成前是 null。若在这里直接渲染"不含 Commit"，打开对话框的头
                         * 一帧会闪一句错误结论，随后被真实值替换 —— 那比不显示更糟。
                         */
                        <Flex align="center" gap="2" wrap="wrap">
                            <span className="hs-type-muted">{tf("about_commit")}</span>
                            <span className="hs-type-caption">
                                {tf("about_commit_unavailable")}
                            </span>
                        </Flex>
                    ) : null}
                    {/*
                     * 第三方许可：组件名与许可证号是专名/编号，不进 i18n；标题与
                     * 说明走词典（五语目录）。权威清单是发行物内的 LICENSE，
                     * 各许可全文与声明在其旁边的 licenses 目录（licenses/README.md
                     * 说明哪份文件对应哪个组件）。
                     */}
                    <Flex direction="column" gap="1">
                        <span className="hs-type-muted">{tf("about_third_party_title")}</span>
                        {/*
                         * 一行一项："组件 — 许可"。此前把全部条目拼成一个 ` · `
                         * 分隔的长段落，视觉上糊成一团、也没法逐项扫读；列表本身
                         * 可整体选中，方便用户整段复制给第三方许可审查。
                         *
                         * 19 项完整铺开会把「关于」撑成整屏高，用户为了看版本/commit
                         * 和关闭按钮被迫滚一大段。这里给列表一个固定上限高度
                         * （约 8 行）并允许内部竖直滚动：对话框其余部分保持紧凑，
                         * 完整清单依然逐项可读、可复制。
                         *
                         * 每个 <li> 仍允许折行（不能用 whitespace-nowrap）：长条目
                         * 在 520px 的 md 对话框里会超过内容宽，nowrap 会把正文撑出
                         * 横向滚动条。max-h 与 overflow-y-auto 必须同时存在，
                         * 否则高度限制只会裁掉内容。
                         */}
                        <ul
                            className="hs-type-caption hs-scroll-gutter m-0 max-h-40 min-w-0 list-none overflow-y-auto p-0"
                            data-hs-selectable="true"
                            data-testid="about-third-party-list"
                        >
                            {THIRD_PARTY_COMPONENTS.map(([name, license]) => (
                                <li key={name} className="break-words">
                                    {name} — {license}
                                </li>
                            ))}
                        </ul>
                    </Flex>
                </Flex>
            </AppForm>
        </AppDialog>
    );
}
