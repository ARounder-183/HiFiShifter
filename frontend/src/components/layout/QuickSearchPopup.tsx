import React, { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";

import { ChevronDownIcon, ChevronUpIcon, MagnifyingGlassIcon } from "@radix-ui/react-icons";
import { useAppDispatch, useAppSelector } from "../../app/hooks";
import { store, type RootState } from "../../app/store";
import { useI18n } from "../../i18n/I18nProvider";
import { selectMergedKeybindings, matchesAnyKeybinding } from "../../features/keybindings";
import type { Keybinding } from "../../features/keybindings";
import {
    searchFilesRecursive,
    FILE_BROWSER_COMPUTER_PATH,
} from "../../features/fileBrowser/fileBrowserSlice";
import { searchOptionsPayload } from "../../features/search/searchSettings";
import { SearchTranslitToggle } from "./search/SearchTranslitToggle";
import { matchReasonOf } from "./search/matchReason";
import { usePreviewToggle } from "../../features/fileBrowser/usePreviewToggle";
import { isAudioFile, isMediaFile, isMidiFile } from "../../features/fileBrowser/fileKinds";
import { compareFileNames } from "../../features/fileBrowser/fileNameCompare";
import { DEFAULT_SORT_DESCENDING } from "../../features/fileBrowser/fileBrowserViewOptions";
import { emitImportMidiRequest } from "../../features/session/projectOpenEvents";
import { FileKindIcon } from "./fileBrowser/fileIcons";
import { importAudioAtPosition } from "../../features/session/thunks/importThunks";
import {
    persistUiSettings,
    setSearchSettings,
    setSearchSettingsDialogOpen,
    toggleQuickSearchAutoNormalize,
} from "../../features/session/sessionSlice";
import type { FileEntry } from "../../services/api/fileBrowser";
import {
    getQuickSearchInitialPosition,
    QUICK_SEARCH_POPUP_HEIGHT,
    QUICK_SEARCH_POPUP_WIDTH,
} from "./quickSearchPosition";
import { AppButton, AppBusy, AppEmptyState, AppIconButton, AppSelect } from "../../ui";
import { AppForm, AppSwitchRow } from "../../ui/Field";
import { useShortcutSuppression } from "../../ui/shortcutScope";

interface QuickSearchPopupProps {
    open: boolean;
    onClose: () => void;
    modeSwitchLabel?: string;
    onSwitchMode?: () => void;
}

/**
 * 快速搜索弹窗组件
 * - 在鼠标位置弹出浮动搜索框
 * - 搜索当前文件管理选中文件夹下的音频/视频媒体文件
 * - ↑/↓ 切换候选项，空格预览，回车放置到当前轨道+playhead位置
 */
export const QuickSearchPopup: React.FC<QuickSearchPopupProps> = ({
    open,
    onClose,
    modeSwitchLabel,
    onSwitchMode,
}) => {
    const dispatch = useAppDispatch();
    const { t, tVars } = useI18n();

    const keybindings = useAppSelector(selectMergedKeybindings);

    const currentPath = useAppSelector((state: RootState) => state.fileBrowser.currentPath);
    const selectedTrackId = useAppSelector((state: RootState) => state.session.selectedTrackId);
    // 注意（订阅纪律，与 App.tsx 同一条）：playheadSec 以 ~30Hz 持续变化，唯一消费方
    // 是 handleConfirm 的放置动作 —— 在回调内经 store.getState() 现读。订阅会让这个
    // 常驻组件（关闭时渲染 null，但仍挂载）随播放头移动每帧重渲。
    const quickSearchAutoNormalizeEnabled = useAppSelector(
        (state: RootState) => state.session.quickSearchAutoNormalizeEnabled,
    );
    const searchSettings = useAppSelector((state: RootState) => state.session.searchSettings);

    const [query, setQuery] = useState("");
    const [results, setResults] = useState<FileEntry[]>([]);
    const [selectedIndex, setSelectedIndex] = useState(0);
    const [loading, setLoading] = useState(false);
    // 组合框语义的 id 基（输入框 / listbox / option 见 render 段）。
    const popupId = useId();
    const [regexEnabled, setRegexEnabled] = useState(false);
    const [sortMode, setSortMode] = useState<"name" | "date" | "size">("name");
    // 初值与文件浏览器一致：名称升序（切换依据时按该依据的自然方向重置）。
    const [sortDescending, setSortDescending] = useState(DEFAULT_SORT_DESCENDING.name);
    const [position, setPosition] = useState<{ x: number; y: number }>(() =>
        getQuickSearchInitialPosition({
            viewportWidth:
                typeof window === "undefined" ? QUICK_SEARCH_POPUP_WIDTH : window.innerWidth,
            viewportHeight:
                typeof window === "undefined" ? QUICK_SEARCH_POPUP_HEIGHT : window.innerHeight,
            pointer: null,
        }),
    );
    // 试听状态与引擎调用统一走共享 hook（与文件浏览器同一份实现与同一份真值）。
    const {
        previewingFile: previewingPath,
        play: playPreview,
        stop: stopPreview,
    } = usePreviewToggle();

    const inputRef = useRef<HTMLInputElement>(null);
    const listRef = useRef<HTMLDivElement>(null);
    const debounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);
    // 搜索请求序号：每次发起搜索自增，在途的旧请求据此作废（见 `doSearch`）。
    const seqRef = useRef(0);
    const popupRef = useRef<HTMLDivElement>(null);
    const lastPointerRef = useRef<{ x: number; y: number } | null>(null);

    useEffect(() => {
        const handlePointerMove = (event: PointerEvent) => {
            lastPointerRef.current = { x: event.clientX, y: event.clientY };
        };

        window.addEventListener("pointermove", handlePointerMove);
        return () => {
            window.removeEventListener("pointermove", handlePointerMove);
        };
    }, []);

    // 打开时使用最近一次鼠标位置，若没有则回退到窗口中心
    useEffect(() => {
        if (!open) return;

        setPosition(
            getQuickSearchInitialPosition({
                viewportWidth: window.innerWidth,
                viewportHeight: window.innerHeight,
                pointer: lastPointerRef.current,
            }),
        );

        // 重置状态
        // 顺带作废上一次打开期间可能在途的搜索，避免它落地到这一轮的列表里。
        seqRef.current += 1;
        setQuery("");
        setResults([]);
        setSelectedIndex(0);
        setLoading(false);
        stopPreview();

        // 聚焦输入框
        requestAnimationFrame(() => {
            inputRef.current?.focus();
        });

        return () => {};
    }, [open, stopPreview]);

    // 关闭时停止预览
    useEffect(() => {
        if (!open) stopPreview();
    }, [open, stopPreview]);

    // 抑制全局快捷键，交给弹窗自身输入框处理（避免 ↑/↓ 与时间轴缩放冲突）。
    // 走统一作用域，取代此前的 `data-quick-search-open` body 属性。
    useShortcutSuppression(open);

    // 点击外部关闭由全屏遮罩层处理，见 render 部分

    /*
     * 下发给后端的匹配参数。正则模式下强制 `off`：正则作用于**原文**，与转写互斥
     * （把 `zhuge` 当正则去匹配「主歌」没有意义）。
     */
    const searchOptions = useMemo(() => {
        const payload = searchOptionsPayload(searchSettings);
        return regexEnabled ? { ...payload, mode: "off" as const } : payload;
    }, [searchSettings, regexEnabled]);

    // 搜索逻辑（带防抖）
    const doSearch = useCallback(
        (q: string) => {
            /*
             * 每次发起搜索都自增序号，作废所有在途请求。
             *
             * 【为什么必须有】`dispatch` 的先后与 resolve 的先后无关：慢的旧查询可能
             * 在新查询之后落地，把 `results` 覆盖成旧查询的匹配（例如切换正则触发的
             * 立即重搜，与上一次防抖查询同时在飞），而列表会一直错到下一次按键。
             * 只认最新序号的结果。
             */
            const seq = ++seqRef.current;
            if (debounceRef.current) clearTimeout(debounceRef.current);
            if (!q.trim() || !currentPath || currentPath === FILE_BROWSER_COMPUTER_PATH) {
                setResults([]);
                setSelectedIndex(0);
                setLoading(false);
                return;
            }
            setLoading(true);
            debounceRef.current = setTimeout(async () => {
                try {
                    const action = await dispatch(
                        searchFilesRecursive({
                            dirPath: currentPath,
                            query: regexEnabled ? "" : q.trim(),
                            options: searchOptions,
                        }),
                    );
                    if (seq !== seqRef.current) return;
                    if (searchFilesRecursive.fulfilled.match(action)) {
                        // 与文件浏览器开启「仅显示媒体文件」时**同一判据**
                        // （`isMediaFile` = 音频/视频 + MIDI）：两个界面对同一份目录
                        // 必须给出同一批候选。
                        let mediaResults = (action.payload as FileEntry[]).filter(isMediaFile);
                        // 正则模式下进行客户端过滤
                        if (regexEnabled) {
                            try {
                                const re = new RegExp(q.trim(), "i");
                                mediaResults = mediaResults.filter((e) => {
                                    const name = e.name || "";
                                    const dot = name.lastIndexOf(".");
                                    const stem = dot > 0 ? name.substring(0, dot) : name;
                                    return re.test(stem);
                                });
                            } catch {
                                // 正则无效，返回空结果
                                mediaResults = [];
                            }
                        }
                        setResults(mediaResults);
                        setSelectedIndex(0);
                    }
                } catch {
                    // 忽略搜索错误
                } finally {
                    // 只有最新请求能收敛 loading：否则旧请求会把新请求的加载态提前关掉。
                    if (seq === seqRef.current) setLoading(false);
                }
            }, 200);
        },
        [dispatch, currentPath, regexEnabled, searchOptions],
    );

    // 输入变化
    const handleInputChange = useCallback(
        (e: React.ChangeEvent<HTMLInputElement>) => {
            const value = e.target.value;
            setQuery(value);
            doSearch(value);
        },
        [doSearch],
    );

    // 匹配方式（含正则开关）变化时重跑：结果是后端算好的，不重跑就看不到任何变化。
    // 【为什么 regexEnabled 也要进 key】正则模式下 searchOptions.mode 恒为 "off"
    //（正则过滤在客户端做），当用户本就选着 "off" 模式时，切正则不会改变
    // searchOptions.mode —— 不进 key 就会漏掉这次重搜。
    // 【为什么不再单独盯 query】输入路径（handleInputChange）已直接调 doSearch，
    // effect 若再盯 query，每次按键都会双重搜索：seq 白自增、loading 白翻转。
    const searchOptionsKey = `${regexEnabled ? "regex" : "plain"}|${searchOptions.mode}|${searchOptions.heteronym}|${searchOptions.japaneseLongVowel}|${searchOptions.koreanChoseong}`;
    const lastSearchOptionsKeyRef = useRef(searchOptionsKey);
    useEffect(() => {
        if (lastSearchOptionsKeyRef.current === searchOptionsKey) return;
        lastSearchOptionsKeyRef.current = searchOptionsKey;
        if (query.trim()) doSearch(query);
    }, [searchOptionsKey, query, doSearch]);

    // 排序后的结果
    const sortedResults = useMemo(() => {
        const sorted = [...results];
        const direction = sortDescending ? -1 : 1;
        switch (sortMode) {
            case "name":
                // 与文件浏览器同一个比较器：裸 `localeCompare` 既不认数字（take10
                // 会排在 take2 前面），也把汉字排在拉丁之前 —— 同一个目录在两个
                // 界面里给出两种顺序，是没理由的。
                sorted.sort((a, b) => direction * compareFileNames(a.name, b.name));
                break;
            case "date":
                sorted.sort((a, b) => direction * ((a.modifiedTime ?? 0) - (b.modifiedTime ?? 0)));
                break;
            case "size":
                sorted.sort((a, b) => direction * ((a.size ?? 0) - (b.size ?? 0)));
                break;
        }
        return sorted;
    }, [results, sortMode, sortDescending]);

    /**
     * 预览播放（始终从头重新播放）。
     *
     * 【为什么只对音频生效】试听引擎解码的是音频流；候选列表现在也包含 MIDI，
     * 而 MIDI 没有可解码的音频 —— 送进去只会失败并弹一条前端错误日志。
     * 不试听、不报错，静默跳过是对"这条不能试听"最不打扰的表达。
     */
    const handlePreview = useCallback(
        (entry: FileEntry) => {
            if (!isAudioFile(entry)) return;
            playPreview(entry.path);
        },
        [playPreview],
    );

    // 确认放置：音频直接放到时间轴；MIDI 交给导入对话框（它需要选轨与 BPM 处理，
    // 不能按音频那样直接放）。候选列表现在与文件浏览器一致地包含 MIDI，
    // 因此这条分支是必需的 —— 否则选中一条 MIDI 会走音频导入并失败。
    const handleConfirm = useCallback(
        (entry: FileEntry) => {
            stopPreview();
            const { playheadSec } = store.getState().session;
            if (isMidiFile(entry)) {
                emitImportMidiRequest({
                    path: entry.path,
                    startSec: playheadSec ?? 0,
                    trackId: selectedTrackId,
                });
                onClose();
                return;
            }
            if (!selectedTrackId) return;
            void dispatch(
                importAudioAtPosition({
                    audioPath: entry.path,
                    trackId: selectedTrackId,
                    startSec: playheadSec ?? 0,
                    normalizeAfterImport: quickSearchAutoNormalizeEnabled,
                }),
            );
            onClose();
        },
        [dispatch, onClose, quickSearchAutoNormalizeEnabled, selectedTrackId, stopPreview],
    );

    const focusSearchInput = useCallback(() => {
        if (inputRef.current?.disabled) return;

        requestAnimationFrame(() => {
            inputRef.current?.focus();
        });
    }, []);

    // 将原生 React.KeyboardEvent 适配为 DOM KeyboardEvent 进行匹配
    const matchKey = useCallback(
        (e: React.KeyboardEvent<HTMLInputElement>, bindings: readonly Keybinding[]): boolean => {
            return matchesAnyKeybinding(e.nativeEvent, bindings);
        },
        [],
    );

    /*
     * 结果集缩短（换查询 / 换排序 / 过滤后）时把光标夹回有效区间；否则
     * aria-activedescendant 会指向不存在的选项，回车也没有可确认的条目。
     * 键盘处理与渲染共用这份派生值，渲染期就地校正 state（React 的派生状态模式）。
     */
    const boundedSelectedIndex = Math.min(selectedIndex, Math.max(0, sortedResults.length - 1));
    if (boundedSelectedIndex !== selectedIndex) setSelectedIndex(boundedSelectedIndex);

    // 键盘事件处理
    const handleKeyDown = useCallback(
        (e: React.KeyboardEvent<HTMLInputElement>) => {
            if (matchKey(e, keybindings["quickSearch.navigate.down"])) {
                e.preventDefault();
                // 【updater 必须纯】预览是有副作用的调用：StrictMode 下 updater 会被
                // 调用两次（并发渲染也可能重放），副作用放进 updater 会双触发。
                // 先算好 next，副作用在 setState 之外执行。无结果时不要预览第 0 项，
                // 也不要把选中项写成 -1（结果回来后会指向不存在的 DOM）。
                if (sortedResults.length === 0) return;
                const next = Math.min(boundedSelectedIndex + 1, sortedResults.length - 1);
                const entry = sortedResults[next];
                if (next !== boundedSelectedIndex && entry && isAudioFile(entry)) {
                    playPreview(entry.path);
                }
                setSelectedIndex(next);
            } else if (matchKey(e, keybindings["quickSearch.navigate.up"])) {
                e.preventDefault();
                if (sortedResults.length === 0) return;
                const next = Math.max(boundedSelectedIndex - 1, 0);
                const entry = sortedResults[next];
                if (next !== boundedSelectedIndex && entry && isAudioFile(entry)) {
                    playPreview(entry.path);
                }
                setSelectedIndex(next);
            } else if (matchKey(e, keybindings["quickSearch.preview"])) {
                // 预览试听（仅当有结果时）
                const entry = sortedResults[boundedSelectedIndex];
                if (entry) {
                    e.preventDefault();
                    handlePreview(entry);
                }
            } else if (matchKey(e, keybindings["quickSearch.confirm"])) {
                e.preventDefault();
                const entry = sortedResults[boundedSelectedIndex];
                if (entry) handleConfirm(entry);
            } else if (matchKey(e, keybindings["quickSearch.close"])) {
                e.preventDefault();
                stopPreview();
                onClose();
            }
        },
        [
            sortedResults,
            boundedSelectedIndex,
            handlePreview,
            handleConfirm,
            onClose,
            keybindings,
            matchKey,
            playPreview,
            stopPreview,
        ],
    );

    // 滚动选中项到可见区域
    useEffect(() => {
        if (!listRef.current) return;
        const items = listRef.current.querySelectorAll("[data-qs-item]");
        const activeItem = items[boundedSelectedIndex] as HTMLElement | undefined;
        activeItem?.scrollIntoView({ block: "nearest" });
    }, [boundedSelectedIndex]);

    // 清理 debounce
    useEffect(
        () => () => {
            if (debounceRef.current) clearTimeout(debounceRef.current);
        },
        [],
    );

    if (!open) return null;

    // 「计算机」虚拟层（盘符列表）没有可递归搜索的目录，与未选文件夹同样对待。
    const noFolder = !currentPath || currentPath === FILE_BROWSER_COMPUTER_PATH;

    // 组合框语义的 id 族（输入框 / 列表 / 选项），useId 保证多实例不撞。
    const inputId = `${popupId}-input`;
    const listboxId = `${popupId}-list`;
    const optionId = (index: number): string => `${popupId}-option-${index}`;
    const hasResults = !noFolder && query.trim() !== "" && !loading && sortedResults.length > 0;
    // 键盘选中项的 aria-activedescendant 指针（无结果时不挂，避免指向不存在的 id）。
    const activeDescendantId =
        hasResults && sortedResults[boundedSelectedIndex]
            ? optionId(boundedSelectedIndex)
            : undefined;

    return (
        <>
            {/* 全屏透明遮罩层 —— 点击即关闭弹窗 */}
            <div
                className="fixed inset-0 z-99998"
                style={{ background: "transparent" }}
                onMouseDown={(e) => {
                    e.stopPropagation();
                    stopPreview();
                    onClose();
                }}
            />
            <div
                ref={popupRef}
                role="dialog"
                aria-label={t("vb_normal_search")}
                className="fixed z-99999 flex flex-col"
                style={{
                    left: position.x,
                    /*
                     * 【为什么 top 是 max() 而不是裸数字】`getQuickSearchInitialPosition`
                     * 把弹窗夹在 `[0, viewportHeight - 高度]` 之间，于是"贴近顶部"是
                     * 一个合法结果 —— 而移动端的视口从状态栏底下开始（边到边）。
                     * 直接用它会让搜索框落在状态栏下方：既被系统栏盖住、又因为系统栏
                     * 吃掉触摸而点不到输入框。`max()` 让安全区成为下界，桌面形态下
                     * `--qt-safe-top` 不存在、取 0px，行为与引入这行之前完全相同。
                     */
                    top: `max(${position.y}px, var(--qt-safe-top, 0px))`,
                    width: `min(${QUICK_SEARCH_POPUP_WIDTH}px, 100vw)`,
                    // 高度同理：不能超出"可视高度减去上下安全区"。
                    maxHeight: `min(${QUICK_SEARCH_POPUP_HEIGHT}px, calc(100dvh - var(--qt-safe-top, 0px) - var(--qt-safe-bottom, 0px)))`,
                    background: "var(--qt-panel)",
                    border: "1px solid var(--qt-border)",
                    borderRadius: "var(--qt-radius-lg)",
                    boxShadow: "0 20px 44px rgba(0,0,0,0.28)",
                    overflow: "hidden",
                }}
            >
                {/* 搜索输入框 */}
                <div className="flex items-center gap-2 px-2.5 py-2 border-b border-qt-border">
                    <MagnifyingGlassIcon
                        width="14"
                        height="14"
                        className="text-qt-text-muted shrink-0"
                    />
                    <input
                        ref={inputRef}
                        type="text"
                        value={query}
                        onChange={handleInputChange}
                        onKeyDown={handleKeyDown}
                        placeholder={noFolder ? t("qs_no_folder") : t("qs_placeholder")}
                        disabled={noFolder}
                        className="min-w-0 flex-1 bg-transparent border-none outline-hidden text-qt-text text-qt-sm placeholder:text-qt-text-muted"
                        autoComplete="off"
                        spellCheck={false}
                        // 输入 + 下拉候选 = 组合框：placeholder 不能当无障碍名称
                        // （读屏通常不朗读它），显式给 aria-label；列表语义见下方
                        // 列表容器的 role="listbox"。
                        id={inputId}
                        role="combobox"
                        aria-label={noFolder ? t("qs_no_folder") : t("qs_placeholder")}
                        aria-autocomplete="list"
                        aria-expanded={hasResults}
                        aria-controls={listboxId}
                        aria-activedescendant={activeDescendantId}
                    />
                    {/* 正则切换 */}
                    <AppIconButton
                        active={regexEnabled}
                        tooltip={t("fb_regex")}
                        onClick={() => {
                            setRegexEnabled((v) => !v);
                            focusSearchInput();
                        }}
                        style={{
                            fontFamily: "monospace",
                            fontSize: "var(--qt-fs-micro)",
                            width: 24,
                            height: 24,
                            flexShrink: 0,
                        }}
                        icon=".*"
                    />
                    {/* 拼音匹配开关（与两侧的正则 / 仅媒体同为「点击 = 开/关」） */}
                    <SearchTranslitToggle
                        size={24}
                        settings={searchSettings}
                        onChange={(patch) => {
                            dispatch(setSearchSettings(patch));
                            void dispatch(persistUiSettings());
                            focusSearchInput();
                        }}
                        regexActive={regexEnabled}
                        onOpenSettings={() => {
                            onClose();
                            dispatch(setSearchSettingsDialogOpen(true));
                        }}
                    />
                    {/* 排序 */}
                    <AppSelect
                        fullWidth={false}
                        // 紧凑搜索行里的控件，不是工具条子项 —— 显式声明密度
                        density="compact"
                        value={sortMode}
                        onValueChange={(v) => {
                            const next = v as "name" | "date" | "size";
                            setSortMode(next);
                            // 与文件浏览器同一规则：切换排序依据时采用该依据的自然方向
                            // （名称升序、日期/大小降序），而不是沿用上一次的方向。
                            setSortDescending(DEFAULT_SORT_DESCENDING[next]);
                            focusSearchInput();
                        }}
                        options={[
                            { value: "name", label: t("fb_sort_name") },
                            { value: "date", label: t("fb_sort_date") },
                            { value: "size", label: t("fb_sort_size") },
                        ]}
                    />
                    {/* 升降序：箭头与提示都表达**当前**方向 */}
                    <AppIconButton
                        active={sortDescending}
                        tooltip={sortDescending ? t("fb_sort_descending") : t("fb_sort_ascending")}
                        onClick={() => {
                            setSortDescending((v) => !v);
                            focusSearchInput();
                        }}
                        style={{ width: 24, height: 24, flexShrink: 0 }}
                        icon={sortDescending ? <ChevronDownIcon /> : <ChevronUpIcon />}
                    />
                    {loading && <AppBusy className="shrink-0" />}
                </div>

                {/* 候选列表：listbox + option 让方向键/回车的键盘模型对读屏可见
                    （aria-activedescendant 挂在上方输入框上，见 combobox 语义）。 */}
                <div
                    ref={listRef}
                    id={listboxId}
                    role="listbox"
                    aria-labelledby={inputId}
                    className="hs-scroll-gutter flex-1 overflow-y-auto min-h-0"
                >
                    {noFolder ? (
                        <AppEmptyState>{t("qs_no_folder_hint")}</AppEmptyState>
                    ) : !query.trim() ? (
                        <AppEmptyState>{t("qs_type_to_search")}</AppEmptyState>
                    ) : loading ? (
                        <AppEmptyState>{t("fb_searching")}</AppEmptyState>
                    ) : sortedResults.length === 0 ? (
                        <AppEmptyState>{t("fb_no_results")}</AppEmptyState>
                    ) : (
                        sortedResults.map((entry, index) => {
                            const reason = matchReasonOf(
                                entry.matchInfo,
                                searchSettings.showMatchReason,
                            );
                            return (
                                <div
                                    key={entry.path}
                                    data-qs-item
                                    id={optionId(index)}
                                    role="option"
                                    aria-selected={index === boundedSelectedIndex}
                                    className={[
                                        "flex items-center gap-2 px-2.5 py-1.5 cursor-pointer text-qt-sm",
                                        index === boundedSelectedIndex
                                            ? "bg-[color-mix(in_oklab,var(--qt-highlight)_25%,transparent)]"
                                            : "hover:bg-[color-mix(in_oklab,var(--qt-highlight)_10%,transparent)]",
                                        previewingPath === entry.path
                                            ? "text-qt-highlight"
                                            : "text-qt-text",
                                    ]
                                        .filter(Boolean)
                                        .join(" ")}
                                    onClick={() => handleConfirm(entry)}
                                    onMouseEnter={() => setSelectedIndex(index)}
                                >
                                    {/* 图标按类型区分（音频 / 视频 / MIDI）——
                                        与文件浏览器同一份图标来源，不在这里再内联一份 */}
                                    <span className="shrink-0 flex items-center justify-center">
                                        <FileKindIcon entry={entry} />
                                    </span>
                                    {/* 文件名 + 命中原因 */}
                                    <span
                                        className="truncate flex-1 flex items-baseline gap-1"
                                        data-tooltip={entry.name}
                                    >
                                        <span className="truncate">{entry.name}</span>
                                        {reason && (
                                            <span
                                                className="shrink-0 text-qt-text-muted"
                                                style={{ fontSize: "var(--qt-fs-micro)" }}
                                            >
                                                {tVars(reason.key, reason.vars)}
                                            </span>
                                        )}
                                    </span>
                                    {/* 预览指示 */}
                                    {previewingPath === entry.path && (
                                        <span className="shrink-0 text-qt-micro text-qt-highlight animate-pulse">
                                            ♫
                                        </span>
                                    )}
                                </div>
                            );
                        })
                    )}
                </div>

                {/* 底部：放置时自动规格化。
                    快捷键提示此前放在这里，已移除 —— 它是常驻的噪音：用户已经打开
                    了这个弹窗，方向键/回车的行为在第一次使用时就会建立，不需要每次
                    都读一遍；而且它把底栏撑得很宽，把开关挤到左边。 */}
                <div className="px-2 py-1 border-t border-qt-border flex flex-wrap items-center gap-2">
                    <AppForm booleanRow="leading">
                        <AppSwitchRow
                            control="checkbox"
                            label={t("qs_auto_normalize")}
                            checked={quickSearchAutoNormalizeEnabled}
                            onCheckedChange={() => {
                                dispatch(toggleQuickSearchAutoNormalize());
                                void dispatch(persistUiSettings());
                                focusSearchInput();
                            }}
                        />
                    </AppForm>
                    {modeSwitchLabel && onSwitchMode && (
                        <AppButton
                            size="sm"
                            className="ml-auto shrink-0"
                            onClick={() => {
                                stopPreview();
                                onSwitchMode();
                            }}
                        >
                            {modeSwitchLabel}
                        </AppButton>
                    )}
                </div>
            </div>
        </>
    );
};
