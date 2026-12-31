/**
 * 对话框组合壳 —— 全应用 42 个对话框的**唯一**结构来源。
 *
 * 【现状与问题】审查时全仓有 42 处 `<Dialog.Root>` / `<Dialog.Content>`，全部
 * 手写，没有共享外壳。手写本身不是问题，**规格散落才是**：
 *
 *   - 宽度用了 14 个不同的字面量（340/360/380/400/420/440/460/480/520/560/
 *     620/720/760/860），且一半走 `maxWidth="620px"`、一半走
 *     `style={{ maxWidth: 460 }}`；
 *   - **Enter 从不确认**：全仓 `<form>` 与 `type="submit"` 数量为 0，
 *     因此 42 个对话框里约 38 个按 Enter 毫无反应 —— 桌面端最基础的
 *     默认按钮约定缺失，只有 5 处手工接了 Enter；
 *   - **Esc 与外部点击没有任何未保存护栏**：42 个里只有 1 个守卫了
 *     外部点击、1 个屏蔽了 Esc，其余 40 个转瞬即关；
 *   - **高度上限有 5 种做法**：Radix ScrollArea、内联 maxHeight+flex、
 *     Tailwind `max-h-[240px]`、`max-h-[50vh]`，以及约 30 个完全没做上限
 *     的（含 400 行的录音设置、8 个编辑对话框）—— 小窗口上内容溢出屏幕；
 *   - **关闭方式不统一**：32 处用 `<Dialog.Close>`，另约 22 处用
 *     `onClick={() => onOpenChange(false)}`；
 *   - `onKeyDown` 冒泡阻断 32/42 有、10 处漏（漏的 6 处都在 `App.tsx`，
 *     会导致对话框内按空格触发播放）。
 *
 * 本壳把这 9 件事各做一次，并且**新对话框默认就是对的** —— 作者不需要
 * 知道 Enter 要接 form、Esc 要护栏、快捷键要抑制。
 *
 * 【对扩展 API 的意义】第三方面板开对话框时，直接得到与内置一致的
 * 交互协议（Enter/Esc/焦点/快捷键抑制），不必重新发明。
 */
import { Dialog } from "@radix-ui/themes";
import { ExclamationTriangleIcon } from "@radix-ui/react-icons";
import { useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";

import { AppButton, type AppButtonIntent } from "./Button";
import { cx } from "./cx";
import { translateOutsideReact } from "../i18n/I18nProvider";
import { acquireShortcutSuppression, releaseShortcutSuppression } from "./shortcutScope";
import { frontendLog } from "../services/frontendLog";
import { appForm } from "../services/hostDetect";
import { useDialogCompressed } from "./useDialogWidthTier";

/**
 * 对话框宽度档位。四档取代历史上的 14 个字面量。
 *
 * 映射依据：340–440（小确认/单行输入）→ sm；460–560（常规设置）→ md；
 * 620–720（多列表单）→ lg；760–860（含表格/预览的大对话框）→ xl。
 */
export type AppDialogSize = "sm" | "md" | "lg" | "xl";

/**
 * 对话框严重度。
 *
 * 【取值克制】只有"会丢数据 / 会损坏文件"的场景才配 `warning` / `danger`。
 * 这两档会在消息前放一个警示色图标（消息本身保持平文本正文，呈现规则见
 * `index.css` 的 `.app-dialog__message--tone`），用多了就变成噪音 —— 用户会
 * 像忽略弹窗广告一样忽略它。默认 `default` 是**无样式**的。
 */
export type AppDialogTone = "default" | "warning" | "danger";

const SIZE_PX: Record<AppDialogSize, number> = {
    sm: 400,
    md: 520,
    lg: 640,
    xl: 800,
};

export interface AppDialogAction {
    id: string;
    label: ReactNode;
    /**
     * 按钮语义。`primary` 在一张对话框里应当只有一个。
     * 省略时按位置推断：最后一个 `end` 动作视为 primary。
     */
    intent?: AppButtonIntent;
    /**
     * 停靠在页脚左侧还是右侧。
     *
     * 右侧是默认（`[取消] [确认]`）；左侧专供**破坏性/低频动作**
     * （如「删除」「清理附件」），使它们远离主动作，避免误点。
     * 历史上 `CustomScaleDialog` / `TempoMapRulerRow` / `NotebookDialogs`
     * 各有各的左侧按钮做法，这里统一。
     */
    align?: "start" | "end";
    disabled?: boolean;
    /**
     * 点击处理。返回 Promise 时自动进入 pending 态：按钮显示加载中、
     * 全部按钮禁用、并且**不自动关闭**（成功由调用方决定何时关）。
     */
    onClick: () => void | Promise<void>;
    /** 覆盖默认的"点击后自动关闭"。异步动作默认 `false`。 */
    autoClose?: boolean;
    /**
     * 悬停提示。用于按钮文案不足以说明后果的场景（例如"打开仓库"要显示完整 URL）。
     * 走项目自定义 tooltip（`data-tooltip`），不是浏览器原生 title。
     */
    tooltip?: string;
    /**
     * 按钮前缀图标。
     *
     * 【为什么需要】上一轮迁移时，"关闭"按钮上的 ✕ 图标没有落地位置而丢失 ——
     * 动作模型只能给文字。给一个 icon 槽位即可恢复。
     */
    icon?: ReactNode;
}

export interface AppDialogProps {
    open: boolean;
    onOpenChange: (open: boolean) => void;
    title: ReactNode;
    /**
     * 主消息：**对话框想说的那句话**。渲染为 `.app-dialog__message`
     * （13px 正文色）。
     *
     * 【为什么与 `description` 分开】此前只有 `description` 一个文字槽位，
     * 于是纯确认框（"当前工程有未保存的更改…"）只好把主消息塞进副标题位置 ——
     * 11px 弱化色。这个槽位是给它们用的。
     *
     * 有表单/列表内容的对话框通常**不需要**它：正文本身就是消息。
     */
    message?: ReactNode;
    /**
     * 副标题：在正文之前做一句补充，**不承载主消息**。
     * 渲染为 `.app-dialog__description`（12px 弱化色）。
     */
    description?: ReactNode;
    /**
     * 严重度。只影响**消息前图标的配色**，不改变消息文字，也不改变按钮
     * （破坏性动作请显式给 `actions[].intent: "danger"` —— 严重度要落在
     * 后果上，而不是把消息染成告警卡）。
     *
     * 只给确实会造成数据损失/损坏的确认框用。普通提示保持 `default` ——
     * 到处报警等于没有报警。
     */
    tone?: AppDialogTone;
    size?: AppDialogSize;
    /**
     * 正文区的布局模式。
     *
     * - `"scroll"`（默认）：body 自己滚动（`overflow-y-auto`），children 按内容
     *   高度排布 —— 现有全部对话框的行为。
     * - `"pane"`：body 变成**不滚动的 flex 列容器**（`flex flex-col
     *   overflow-hidden`），高度由对话框的 `maxHeight` 裁决，由 children 自己用
     *   `flex-1 min-h-0` 划分出一个或多个滚动区。
     *
     * 【为什么 `"pane"` 是必需的】body 默认只是 flex **item**，不是 flex
     * **container**。写在 children 里的 `<div className="flex min-h-0 flex-1">`
     * 上的那个 `flex-1` 因此等于空转 —— 父级不是 flex 容器，子元素高度仍由内容
     * 决定，结果是 body 在滚、内层的 `overflow-auto` 永不触发。要做「工具条吸顶 +
     * 左右两栏各自独立滚动」，必须让 body 提供一个**确定的高度**。（这一陷阱在
     * `NotebookDialogs.tsx` 的注释里已有记录。）
     *
     * 【为什么是枚举而不是 `bodyClassName`】`.app-dialog` /
     * `.app-dialog__body` 的滚动契约（见 `src/index.css` 的 `.app-dialog` 注释）
     * 是踩过两次「两层竖直滚动条」才定下来的。给调用方一个任意覆盖 body 布局类
     * 的口子，等于把「内容框永不滚动、只有 body 滚动」这条规则变成可选项。
     * 枚举把选择收敛成两个经过验证的形态。
     */
    bodyLayout?: "scroll" | "pane";
    /** 页脚动作。省略则渲染无页脚（例如纯进度对话框）。 */
    actions?: AppDialogAction[];
    /**
     * Enter 触发的动作 id。默认取**最后一个 `align="end"` 且非 danger
     * 的动作**（即视觉上的主按钮）。
     */
    defaultActionId?: string;
    /**
     * 关闭前询问。返回 `false` 否决本次关闭（用于未保存护栏）。
     * 仅对 Esc / 外部点击生效 —— 动作按钮走各自的 `onClick`。
     */
    beforeClose?: () => boolean;
    /**
     * 是否允许 Esc / 外部点击关闭。`false` 时只能通过页脚按钮退出
     * （历史上只有诊断导出对话框这么做）。
     */
    dismissible?: boolean;
    /**
     * 是否抑制全局快捷键。默认 `true` —— 否则对话框内按空格会触发播放、
     * 按字母会触发时间轴动作。历史上 39/42 个对话框漏了这一条。
     */
    suppressGlobalShortcuts?: boolean;
    /**
     * 页脚上方是否画一条分割线。
     *
     * 默认 **false**：上一版无条件画线，于是"只有一个确定按钮"的短对话框
     * （快捷键、关于、吸附…）凭空多出一条横线。只有动作区需要与**长内容**
     * 分离时才显式打开。
     */
    footerDivider?: boolean;
    /**
     * 正文。纯确认对话框（如「确定要重置布局吗？」）可以没有正文。
     */
    children?: ReactNode;
    className?: string;
    /** 传 `undefined` 可显式关闭 Radix 的"缺少描述"控制台告警。 */
    ariaDescribedBy?: string | undefined;
}

/**
 * 统一对话框。
 *
 * @example
 * <AppDialog
 *   open={open}
 *   onOpenChange={onOpenChange}
 *   title={t("bitrate")}
 *   description={t("export_dialog_desc")}
 *   size="md"
 *   actions={[
 *     { id: "cancel", label: t("cancel"), onClick: () => onOpenChange(false) },
 *     { id: "save", label: t("save"), intent: "primary", onClick: save },
 *   ]}
 * >
 *   <AppForm>...</AppForm>
 * </AppDialog>
 */
export function AppDialog({
    open,
    onOpenChange,
    title,
    message,
    description,
    tone = "default",
    size = "md",
    bodyLayout = "scroll",
    actions,
    defaultActionId,
    beforeClose,
    dismissible = true,
    suppressGlobalShortcuts = true,
    footerDivider = false,
    children,
    className,
    ariaDescribedBy,
}: AppDialogProps) {
    /**
     * 隐藏的默认提交按钮。用于在 `onSubmit` 里区分「Enter 隐式提交」与
     * 「正文里某个按钮被点击」—— 两者都表现为一次 submit 事件。
     */
    const defaultSubmitRef = useRef<HTMLButtonElement | null>(null);
    /**
     * 内容框节点：量「实际宽度 vs 该 size 的设计宽度」，得出 data-dialog-compressed。
     *
     * 【为什么不用 @container 的绝对宽度】`@container (max-width: 420px)` 命中的
     * 不只是被挤窄的窗口：sm 对话框常态内容宽 352，永远 ≤ 420。CSS 容器查询拿不到
     * 「设计宽度」这个参照量，于是把 83% 的常态对话框都当成窄档。真正要表达的是
     * 「实际宽度 < 设计宽度」—— 那只有把 `SIZE_PX` 交给 JS 才量得出来。
     *
     * 【为什么用 state 而不是 useRef】Radix 的 Portal 要等一层 layout effect 才挂
     * 内容；首次渲染时 ref.current 是 null，之后也不会再跑 effect。回调 ref 写 state
     * 让节点一到就触发重新测量。
     */
    const [contentElement, setContentElement] = useState<HTMLDivElement | null>(null);
    const dialogCompressed = useDialogCompressed(contentElement, SIZE_PX[size]);
    /** 正在执行的异步动作 id；非空时禁用全部按钮。 */
    const [pendingActionId, setPendingActionId] = useState<string | null>(null);
    /** 异步动作失败的内联错误（动作重新开始或对话框重开时清除）。 */
    const [actionError, setActionError] = useState<string | null>(null);

    /*
     * 【错误文案为什么走 translateOutsideReact 而不是 useI18n】本壳是无 Provider
     * 也必须可渲染的基元（单测直接 createRoot 渲染 AppDialog，应用内则恒在
     * Provider 之下）。translateOutsideReact 从与 Provider 同一来源
     * （localStorage 的 locale）取词，两边不会分叉；查不到键时回落英文词典。
     */
    const actionFailedLabel = translateOutsideReact("common_dialog_action_failed");

    /*
     * 重新打开时清掉上一轮的失败提示：用户带着"新一次尝试"进来。
     * 用渲染期调整（与 NumberField 的草稿同步同一官方模式）而不是 effect ——
     * effect 里同步 setState 会触发级联渲染告警。
     */
    const [prevOpen, setPrevOpen] = useState(open);
    if (open !== prevOpen) {
        setPrevOpen(open);
        if (open) setActionError(null);
    }

    /**
     * 抑制全局快捷键。
     *
     * 只在 `open` 期间持有作用域，且引用计数使多个对话框重叠时不会
     * 提前解除（历史上三个独立 body 属性做不到这一点）。
     */
    useEffect(() => {
        if (!open || !suppressGlobalShortcuts) return;
        const token = acquireShortcutSuppression();
        return () => releaseShortcutSuppression(token);
    }, [open, suppressGlobalShortcuts]);

    /**
     * Esc / 外部点击的统一出口。
     *
     * `open` 是受控的，因此"不调用 `onOpenChange`"就等于"保持打开" ——
     * 护栏只需在这一处判一次。
     *
     * 【为什么不能只靠 `preventDefault`】Radix 的 `onEscapeKeyDown` 里
     * `preventDefault()` 在部分路径下并不能阻止它回调 `onOpenChange`。
     * 既有的诊断导出对话框正是因此写成 `onOpenChange={() => {}}`
     * （把回调整个废掉）。这里改成在校验层拦：两条路径都覆盖。
     */
    const requestClose = (next: boolean) => {
        if (next) {
            onOpenChange(true);
            return;
        }
        if (!dismissible) return;
        if (beforeClose && !beforeClose()) return;
        onOpenChange(false);
    };

    const endActions = actions?.filter((action) => (action.align ?? "end") === "end") ?? [];
    const startActions = actions?.filter((action) => action.align === "start") ?? [];
    /** 默认动作：最后一个非 danger 的右侧动作。 */
    const resolvedDefaultId =
        defaultActionId ??
        [...endActions].reverse().find((action) => action.intent !== "danger")?.id ??
        endActions.at(-1)?.id;

    const runAction = async (action: AppDialogAction) => {
        const result = action.onClick();
        if (!(result instanceof Promise)) {
            if (action.autoClose ?? true) onOpenChange(false);
            return;
        }
        setPendingActionId(action.id);
        setActionError(null);
        try {
            await result;
            if (action.autoClose ?? false) onOpenChange(false);
        } catch (err) {
            // 本 shell 是全部对话框异步动作的唯一入口：动作拒绝（典型是 invoke
            // 抛 BackendInvokeError）若无接住，会变成 unhandled rejection —— 按钮
            // pending 复位、对话框停在原地、失败原因只进控制台。统一兜底：记录、
            // 保持对话框打开（不自动关闭）让用户能重试或取消，并给出**内联**错误
            // 提示（见页脚上方的 role="alert" 条）——只进控制台等于对用户静默失败。
            frontendLog("error", `[AppDialog] action failed: ${action.id}`, err);
            const detail = err instanceof Error ? err.message : String(err);
            setActionError(detail ? `${actionFailedLabel}: ${detail}` : actionFailedLabel);
        } finally {
            setPendingActionId(null);
        }
    };

    /**
     * 表单提交处理。
     *
     * 【为什么必须校验 `submitter`】Radix 的 `Button` 不渲染 `type` 属性
     * （已核对 `base-button.js`），因此在 `<form>` 里，**对话框正文中任何一个
     * Radix 按钮都会成为 submit 按钮**。点它就会触发一次 submit；若不校验，
     * 该按钮自己的 `onClick` 与对话框的默认动作会同时执行 —— 例如"浏览文件"
     * 顺带把对话框确认掉。
     *
     * 判定方式：只接受两种来源 ——
     *   - `submitter` 是那个隐藏的默认按钮（Enter 隐式提交）；
     *   - `submitter` 为空（部分引擎对隐式提交不给 submitter）。
     *
     * 其余一律忽略，等于把正文里的按钮自动"降级"为普通按钮，无需在 40 个
     * 调用点逐处补 `type="button"`。这是机制上的一次性修复。
     */
    const onSubmit = (event: FormEvent<HTMLFormElement>) => {
        event.preventDefault();
        if (pendingActionId) return;
        // React 的 FormEvent 把 nativeEvent 放宽成 Event，而 submitter 只在
        // SubmitEvent 上定义 —— 这里收窄回真实类型。
        const submitter = (event.nativeEvent as SubmitEvent).submitter;
        if (submitter && submitter !== defaultSubmitRef.current) return;
        /*
         * 【Enter 的归属】这里**刻意不**检查"焦点是否在输入框里"。
         *
         * 桌面端惯例是：对话框里按 Enter = 按默认按钮，**即使焦点在单行输入框里**
         * （Windows / macOS 的原生设置窗都是如此）。曾试图加"焦点在文本控件就跳过
         * 默认动作"，但 Radix 打开对话框时会自动聚焦第一个可聚焦元素 —— 于是几乎所有
         * 含输入框的对话框都会失去 Enter 确认，反而违背惯例。
         *
         * 需要自己吃掉 Enter 的控件要**显式** `preventDefault`：
         * - `AppNumberField`：Enter 提交本字段并下移焦点（已实现）；
         * - 多行 `textarea`：Enter 换行由引擎处理，本来就不触发提交。
         */
        const action = actions?.find((candidate) => candidate.id === resolvedDefaultId);
        if (!action || action.disabled) return;
        void runAction(action);
    };

    const busy = pendingActionId !== null;

    /*
     * 【为什么要自己补主题作用域】Radix 把 Dialog 的内容 portal 到 `<body>`，并用它自己的
     * `<Theme asChild>` 只补 `radix-themes` 类 —— 本应用挂在外壳上的 `qt-theme` 类**不会**
     * 跟过来。而 `--qt-*` 里的**派生令牌**（值形如 `var(--accent-9)` 的 `--qt-accent` /
     * `--qt-focus-ring`）必须在与 `--accent-9` 相同的作用域里求值，否则会变成无效值并被后代
     * 继承 —— 表现为 `bg-qt-accent` 解析成 `transparent`（导出进度条的填充条就是这么消失的，
     * 详见 `src/index.css` 里 `.radix-themes` 规则的说明）。
     *
     * 模式取自 `<html data-theme>`：`AppThemeProvider` 在 render 期写入（幂等），所以这里读到
     * 的就是当帧模式；拿不到时（测试环境未挂 Provider）**不加类**，行为与修复前一致。
     */
    const themeMode = document.documentElement.dataset.theme;
    const themeScopeClass =
        themeMode === "dark" || themeMode === "light" ? `qt-theme ${themeMode}` : null;

    /*
     * 移动形态渲染成**底部 sheet**。
     *
     * 【为什么不是"居中小窗"】390×844 上，居中对话框两侧各浪费约 40px，而拇指的
     * 自然活动区在屏幕下半部：一个居中的确认框，主按钮常常正好落在够不到的位置。
     * 底部 sheet 同时解决"够得着"与"内容够宽"。
     *
     * 【为什么只改定位与尺寸、不改结构】42 个对话框都建立在本壳上，它们的内部
     * 布局（表单列宽、列表行高）已经按内容设计；换定位是**形态**问题，换结构是
     * **布局**问题。前者一处可改，后者要动 42 处。定位规则见
     * `index.css` 的 `html[data-form="mobile"] .rt-DialogContent.hs-dialog-sheet`。
     */
    const isMobileSheet = appForm() === "mobile";

    return (
        <Dialog.Root open={open} onOpenChange={requestClose}>
            <Dialog.Content
                ref={setContentElement}
                data-dialog-compressed={dialogCompressed ? "true" : undefined}
                className={cx(
                    "app-dialog flex flex-col",
                    isMobileSheet && "hs-dialog-sheet",
                    themeScopeClass,
                    className,
                )}
                style={{
                    // 【必须钳到视口】此前只写 maxWidth: SIZE_PX[size] —— 窗口比档位窄时
                    // 内容 min-content 一超就被 .app-dialog{overflow:hidden} 直接裁掉
                    // （没有滚动条，用户看不出"下面还有"）。`100vw - 24px` 给两侧各
                    // 留 12px 的呼吸位。
                    maxWidth: `min(${SIZE_PX[size]}px, calc(100vw - 24px))`,
                    minWidth: 0,
                    // 高度上限统一：小窗口上内容滚动而不是溢出屏幕。
                    // 历史上约 30 个对话框完全没有上限。
                    //
                    // 【移动端为什么换成 dvh】`vh` 在移动浏览器上是"地址栏收起时"的
                    // 高度，用它算上限会让 sheet 顶部被地址栏遮住一截；`dvh` 是当前
                    // 可视高度。安全区再减掉，顶部就永远留出可点关闭的余量。
                    //
                    // 【桌面也要 dvh 项】`86vh` 在矮窗口里仍可能比可视高度大（宿主内嵌
                    // 视图 / 浏览器地址栏）—— 加 `calc(100dvh - 24px)` 这一项作为上限，
                    // 保证对话框永远不会超过当前可见高度。
                    //
                    // 【矮窗口为什么要有 480px 兜底】86vh 在 400 高的视口里只给 344，
                    // 而 `calc(100dvh - 24px)` 明明还有 376 —— 恰恰是矮窗口最缺像素的
                    // 时候，它白扔了 14% 的视口。`max(86vh, 480px)` 让正常高度（≥558）
                    // 维持原值，矮下去时用 480 兜底、再由 `100dvh - 24px` 钳住不溢出。
                    maxHeight: isMobileSheet
                        ? "calc(100dvh - var(--qt-safe-top, 0px) - 24px)"
                        : "min(960px, calc(100dvh - 24px), max(86vh, 480px))",
                }}
                aria-describedby={ariaDescribedBy}
                /**
                 * 阻止按键冒泡到全局监听。历史上 10/42 个对话框漏了这一步，
                 * 导致框内按空格触发播放。
                 */
                onKeyDown={(event) => event.stopPropagation()}
                /**
                 * `dismissible` 之外不在这里跑 `beforeClose`：Radix 只会在
                 * 事件未被 preventDefault 时回调 `onOpenChange(false)`，
                 * 而 `requestClose` 已经在那里问过一次了。两处都问会导致
                 * 护栏副作用（如弹确认框）被执行两遍。
                 */
                onPointerDownOutside={(event) => {
                    if (!dismissible) event.preventDefault();
                }}
                onEscapeKeyDown={(event) => {
                    if (!dismissible) event.preventDefault();
                }}
            >
                {/*
                 * 用 `<form>` 包住内容与页脚，使 **Enter 确认**成为默认行为。
                 *
                 * 这是补齐桌面端默认按钮约定的关键一步：全仓此前没有任何
                 * `<form>`，靠浏览器原生提交语义才不需要为每个输入框手工接
                 * keydown。单行输入里 Enter 提交、多行 textarea 里 Enter 换行，
                 * 两种行为都由引擎给出，无需特判。
                 *
                 * 【为什么要 `noValidate`】这里借用的只是"隐式提交"这一个语义，
                 * **不**要浏览器的原生校验：它会在提交前拦下表单并弹出与本应用无关
                 * 的气泡（"请输入一个有效的值…"）。真实案例：数值字段的原生 `step`
                 * 一旦大于 1，任何非整数倍的值都会被判成 `stepMismatch`（渲染缓存的
                 * 「音频块大小下限」默认 4、步长 16，一按保存就弹）。本应用的取值
                 * 合法性由各自的处理器表达（输入即夹紧、提交时规范化），因此这里
                 * 明确关掉原生校验 —— 全仓没有任何 `required` / `pattern` /
                 * `type="email"`，关掉它不会漏掉真正的校验。
                 */}
                <form onSubmit={onSubmit} noValidate className="flex min-h-0 flex-1 flex-col">
                    {/*
                     * 隐藏的默认提交按钮必须位于**树序最前**。
                     *
                     * 浏览器对「在输入框里按 Enter」的隐式提交，会去点树序上第一个
                     * submit 按钮；而 Radix 的 Button 不渲染 type，正文里任何按钮都
                     * 是 submit 按钮。这个按钮若排在它们后面，Enter 就会点到正文里的
                     * 第一个按钮而不是默认动作。`onSubmit` 里再用 `submitter` 复核。
                     */}
                    {resolvedDefaultId ? (
                        <button
                            ref={defaultSubmitRef}
                            type="submit"
                            hidden
                            tabIndex={-1}
                            aria-hidden="true"
                        />
                    ) : null}

                    <Dialog.Title className="app-dialog__title hs-type-display">
                        {title}
                    </Dialog.Title>
                    {description ? (
                        <Dialog.Description className="app-dialog__description hs-type-muted mt-1">
                            {description}
                        </Dialog.Description>
                    ) : (
                        /*
                         * 无描述时仍渲染 `Dialog.Description`（视觉上隐藏）。
                         *
                         * 不能只挂一个 `aria-describedby` 指向自己的 span：
                         * Radix 是通过 `Dialog.Description` 这个**组件**在
                         * 上下文里打标记的，缺了它会在控制台报
                         * "Missing Description"。用组件 + sr-only 既满足
                         * 无障碍（屏幕阅读器读到标题），又不显示多余文字。
                         */
                        <Dialog.Description className="sr-only">{title}</Dialog.Description>
                    )}

                    {message ? (
                        <div
                            className={cx(
                                // 字号/行高/颜色来自角色层；本类只管图标与文字的排列。
                                // 严重度的配色只作用于下面的图标（见 index.css 的 data-tone 规则）。
                                "hs-type-body app-dialog__message mt-2",
                                tone !== "default" && "app-dialog__message--tone",
                            )}
                            /*
                             * 带严重度时，消息块自己就是可读描述；否则它仍是
                             * 描述的一部分。两种都由 Radix 的 Description
                             * 承载（上面已渲染），这里不再重复挂 aria 属性。
                             */
                            data-tone={tone === "default" ? undefined : tone}
                        >
                            {tone === "default" ? null : (
                                <ExclamationTriangleIcon
                                    className="app-dialog__tone-icon"
                                    width="16"
                                    height="16"
                                    aria-hidden
                                />
                            )}
                            <div className="min-w-0">{message}</div>
                        </div>
                    ) : null}

                    {/*
                     * 正文区**只在有内容时渲染**。
                     *
                     * 此前无条件渲染：一个 `mt-3`（12px）+ `flex-1` 的空 div，加上
                     * 页脚的 `mt-4`（16px），在"只有 title + message"的确认框里
                     * 制造出 28px 的空白 —— 而消息**上方**只有 4px。间距本该表达
                     * "谁和谁是一组"，28px 比 4px 大 7 倍等于把分组说反了。
                     */}
                    {children ? (
                        <div
                            className={cx(
                                "app-dialog__body mt-3 min-h-0 flex-1",
                                bodyLayout === "pane"
                                    ? "flex flex-col overflow-hidden"
                                    : "hs-scroll-gutter overflow-y-auto",
                            )}
                        >
                            {children}
                        </div>
                    ) : null}

                    {/*
                     * 异步动作失败的内联提示。role="alert"：出现即被读屏打断朗读，
                     * 无需焦点移动 —— 用户按了按钮却"什么都没发生"是最需要被
                     * 告知的时刻。配色走 danger 语义令牌（与 App.tsx 的错误条同款）。
                     */}
                    {actionError ? (
                        <div
                            role="alert"
                            className="hs-type-caption mt-3 flex items-start gap-1.5 rounded border border-qt-danger-border bg-qt-danger-bg px-2 py-1.5 text-qt-danger-text"
                        >
                            <ExclamationTriangleIcon
                                className="mt-[1px] shrink-0"
                                width="14"
                                height="14"
                                aria-hidden
                            />
                            <span className="min-w-0 break-words">{actionError}</span>
                        </div>
                    ) : null}

                    {actions?.length ? (
                        <div
                            className={cx(
                                // 【必须换行】动作多时（VibratoDialog 有 9 个）不换行的
                                // flex 会顶到右缘并被 .app-dialog{overflow:hidden} 裁掉。
                                "app-dialog__footer mt-4 flex shrink-0 flex-wrap items-center gap-2",
                                footerDivider && "app-dialog__footer--divided",
                            )}
                        >
                            <div className="flex min-w-0 flex-wrap items-center gap-2">
                                {startActions.map((action) => (
                                    <DialogActionButton
                                        key={action.id}
                                        action={action}
                                        busy={busy}
                                        pending={pendingActionId === action.id}
                                        isDefault={false}
                                        onRun={() => void runAction(action)}
                                    />
                                ))}
                            </div>
                            <div className="flex min-w-0 flex-1 flex-wrap items-center justify-end gap-2">
                                {endActions.map((action) => (
                                    <DialogActionButton
                                        key={action.id}
                                        action={action}
                                        busy={busy}
                                        pending={pendingActionId === action.id}
                                        isDefault={action.id === resolvedDefaultId}
                                        onRun={() => void runAction(action)}
                                    />
                                ))}
                            </div>
                        </div>
                    ) : null}
                </form>
            </Dialog.Content>
        </Dialog.Root>
    );
}

function DialogActionButton({
    action,
    busy,
    pending,
    isDefault,
    onRun,
}: {
    action: AppDialogAction;
    busy: boolean;
    pending: boolean;
    /** 是否是 Enter 触发的默认动作 —— 破坏性默认动作要实心。 */
    isDefault: boolean;
    onRun: () => void;
}) {
    const intent = action.intent ?? "default";
    return (
        <AppButton
            /*
             * 页脚按钮尺寸由**壳**固定为 32px（`md`），不由各对话框自己挑。
             * 上一版默认 `sm`（24px）把全部 42 个对话框的页脚压小了 25%。
             */
            size="md"
            intent={intent}
            /*
             * 破坏性动作若**就是本对话框的主操作**（例如"清空速度图"——那是用户
             * 打开它唯一要做的事），渲染成实心。上一轮把 danger 固定成浅色，
             * 于是这类主操作失去了应有的分量。
             *
             * 这是**壳的规则**，不是每个调用点的选择：因此不会出现同一类操作
             * 在不同对话框里深浅不一。
             */
            emphasis={intent === "danger" && isDefault ? "solid" : undefined}
            // 自定义 tooltip（data-tooltip），不是浏览器原生 title
            data-tooltip={action.tooltip}
            disabled={action.disabled || (busy && !pending)}
            loading={pending}
            onClick={onRun}
        >
            {action.icon}
            {action.label}
        </AppButton>
    );
}

/**
 * 醒目的确认对话框 —— 供 `window.alert` / `window.confirm` 的替换使用。
 *
 * 【为什么单独给一个】审查时发现 7 处 `window.alert()` 在 Tauri 桌面应用里
 * 弹出浏览器原生弹窗，绕过全部对话框约定（不可主题化、不可本地化按钮、
 * 外观与操作系统绑死）。给一个三行就能用的封装，是让这些调用点愿意迁移的
 * 前提 —— 换成通用 `AppDialog` 需要写 15 行 JSX。
 */
export interface AppConfirmDialogProps {
    open: boolean;
    onOpenChange: (open: boolean) => void;
    title: ReactNode;
    message: ReactNode;
    /** 确认按钮文案。省略用调用方传入的通用词（如「确定」）。 */
    confirmLabel: ReactNode;
    cancelLabel: ReactNode;
    intent?: "primary" | "danger";
    /**
     * 严重度。破坏性确认（会丢数据）传 `"danger"`，与 `intent: "danger"`
     * 各管一件事：`intent` 管按钮长什么样，`tone` 管消息多醒目。
     */
    tone?: AppDialogTone;
    onConfirm: () => void | Promise<void>;
}

export function AppConfirmDialog({
    open,
    onOpenChange,
    title,
    message,
    confirmLabel,
    cancelLabel,
    intent = "primary",
    tone = "default",
    onConfirm,
}: AppConfirmDialogProps) {
    return (
        <AppDialog
            open={open}
            onOpenChange={onOpenChange}
            title={title}
            /*
             * 消息走 `message` 槽位，而不是手工塞进 children 并套
             * `<p className="hs-type-body">` —— 那个写法是本壳在
             * "没有主消息槽位"时的绕路，现在槽位有了。
             */
            message={message}
            tone={tone}
            size="sm"
            actions={[
                { id: "cancel", label: cancelLabel, onClick: () => onOpenChange(false) },
                { id: "confirm", label: confirmLabel, intent, onClick: onConfirm },
            ]}
        />
    );
}

/**
 * 纯通知对话框 —— `window.alert()` 的单按钮替换。
 *
 * 【与 `AppConfirmDialog` 的区别】只有「关闭」一个动作：用于**报告**而不是
 * **征询**（导出失败、无法打开日志文件夹、未预期的异常…）。给这类调用点一个
 * 无需伪造 confirm/cancel 语义的壳，是让它们愿意离开 `window.alert` 的前提。
 */
export interface AppNoticeDialogProps {
    open: boolean;
    onOpenChange: (open: boolean) => void;
    title: ReactNode;
    message: ReactNode;
    /** 唯一按钮（关闭）的文案。 */
    closeLabel: ReactNode;
    /**
     * 关闭按钮**之前**的附加动作。
     *
     * 【为什么需要】有些通知报告的是"你要的值在这里"，例如日志路径 —— 用户看完
     * 就得把它复制走。只给一个「关闭」等于让他手抄路径，而路径恰恰最容易抄错。
     * 具体动作由调用方决定，本组件不掺和业务。
     */
    extraActions?: AppDialogAction[];
}

export function AppNoticeDialog({
    open,
    onOpenChange,
    title,
    message,
    closeLabel,
    extraActions,
}: AppNoticeDialogProps) {
    return (
        <AppDialog
            open={open}
            onOpenChange={onOpenChange}
            title={title}
            message={message}
            size="sm"
            actions={[
                ...(extraActions ?? []),
                {
                    id: "close",
                    label: closeLabel,
                    intent: "primary",
                    onClick: () => onOpenChange(false),
                },
            ]}
        />
    );
}
