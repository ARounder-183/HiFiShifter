/**
 * 面板的对话框开关（一次只开一个的"模态"清单）。
 *
 * 【为什么集中成一张表】每个对话框都有自己的草稿状态（量化目标、移调半音数…），
 * 但"现在开着哪一个"是**同一个**问题。分散成十几个布尔，就会同时开出两个
 * 互相矛盾的对话框（量化 + 人性化），而且每个新对话框都要改三处。
 */

export interface MidiEditorDialogs {
    readonly newClip: boolean;
    readonly settings: boolean;
    readonly quantize: boolean;
    readonly transpose: boolean;
    readonly legato: boolean;
    readonly preview: boolean;
    readonly pitchReference: boolean;
    readonly info: boolean;
    readonly inspector: boolean;
    readonly velocityFixed: boolean;
    readonly humanize: boolean;
    readonly timeStretch: boolean;
}

export const EMPTY_DIALOGS: MidiEditorDialogs = {
    newClip: false,
    settings: false,
    quantize: false,
    transpose: false,
    legato: false,
    preview: false,
    pitchReference: false,
    info: false,
    inspector: false,
    velocityFixed: false,
    humanize: false,
    timeStretch: false,
};
