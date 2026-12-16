// 原/插件共享 take 波形投影 —— **转发层**。
//
// 实现已搬到 `takeLaneProjection.ts`：lane 几何（等高）、内容分类（音频 / MIDI）
// 与消费窗口（clipRate × takeRate）必须与 MIDI lane 的预览同源，而那边正是
// 细节层的消费者。保留这个文件只是为了不让三十多处 import 路径同时改一遍。
export {
    MIN_TAKE_LANE_HEIGHT_PX,
    clipToSceneClip,
    expandClipToTakeSceneClips,
    hitInactiveTakeLane,
    resolveTakeLaneLayouts,
    resolveTakeLaneProjections,
} from "./takeLaneProjection";
export type { TakeLaneLayout, TakeLaneProjection } from "./takeLaneProjection";
