import type { ParamReferenceKind } from "../../../types/api";
import type { ParamOrigStateKind } from "./origCurveState";

// ParamName 是一个字符串，可以是 "pitch"、"tension" 或声码器额外参数 ID。
// 具体可用值由后端 `get_processor_params` 动态返回。
export type ParamName = string;

export type StrokeMode = "draw" | "restore";

export type StrokePoint = { frame: number; value: number };

export type ValueViewport = { center: number; span: number };

export type WavePeaksSegment = {
    key: string;
    startSec: number;
    durSec: number;
    columns: number;
    min: number[];
    max: number[];
};

export type ParamViewSegment = {
    preview?: {
        base: Readonly<{
            key: string;
            startFrame: number;
            stride: number;
            framePeriodMs: number;
            edit: readonly number[];
            orig?: readonly number[];
        }>;
        affectedRanges: readonly { startFrame: number; frameCount: number }[];
        patches?: readonly { startFrame: number; values: readonly number[] }[];
        blockValues: ReadonlyMap<string, { startSec: number; endSec: number; value: number }>;
    };
    key: string;
    framePeriodMs: number;
    startFrame: number;
    stride: number;
    referenceKind: ParamReferenceKind;
    /// **这份原线是不是当前布局的那一份。**
    ///
    /// 【为什么它必须进数据模型】后端把"原线是按哪一份 clip 布局组装的"记在
    /// `analysis_pending` 里：`true` = 手上这条来自上一份布局（重组装还没跑完）。
    /// 少了这一格，界面无法区分"线是旧的"与"线是新的" —— 而这两种情形画出来
    /// **一模一样**，用户只能靠"再画一笔试试"来判断，这正是症状一的下一次现场。
    ///
    /// 【为什么是可选】旧后端 / 合成载荷不带它；缺省按"不是待组装"画（保持现状）。
    analysisPending?: boolean;
    /// **这条原线属于哪一份布局**（后端 `orig_state`）。
    ///
    /// 【为什么与 analysisPending 并存】后者是"重组装还在跑"的过程读数，前者是
    /// "手上这条属于哪份布局"的结论。三态让绘制侧能分开两种降级：`stale` 降透明度
    /// 照常画（形状是真的，只是属于上一份布局），`absent` 画空（真的没有原线）。
    /// 缺省（旧后端 / 非 pitch）按 `ready` 画 —— 与改动前逐像素一致。
    origState?: ParamOrigStateKind;
    orig: number[];
    edit: number[];
    /** 显式编辑位图；true = 该帧有用户编辑，false = 取当前基线。 */
    edited?: boolean[];
    /**
     * dyn 专用：后端 `edit_sentinel`「未画帧」位图，与 `edit` 逐帧对齐
     * （同一次取数、同一 stride）。
     *
     * 【为什么进 pv 数据模型】读-变换-写回类提交（拉伸 / morph / 选区拖拽）
     * 的数据源就是 pv；没有位图，"未画帧"在提交时会被物化成显式基线 ——
     * 日后 clip 移动触发基线重分析时这些帧不再跟随，响度静默漂移（见
     * `paramRanges.restoreDynSentinels`）。非 dyn 参数恒 undefined。
     */
    editSentinel?: boolean[];
};

/** 参数块（音节块）的会话级状态；第一版不写入工程文件。 */
export type ParamBlockToolState = {
    readonly active: boolean;
    readonly overlayVisible: boolean;
    readonly selectedBlockIds: readonly string[];
};

export type ParamMorphPointKind = "left" | "mid1" | "mid2" | "right";

export type ParamMorphControlPoint = {
    kind: ParamMorphPointKind;
    frame: number;
    value: number;
};

export type ParamMorphOverlay = {
    selectionStartFrame: number;
    selectionEndFrame: number;
    meanValue: number;
    baselineValues: number[];
    points: ParamMorphControlPoint[];
};
