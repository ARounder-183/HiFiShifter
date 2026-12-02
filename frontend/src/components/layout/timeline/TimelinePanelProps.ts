// TimelinePanel 的公开 props。拆自 TimelinePanel。
//
// 【为什么只剩"对话框开关 + 落点"】导入参数（多轨合并 / 关闭开头空隙 / 音符 BPM）
// 属于**轨道选择器自己的高级选项**，由它持有并持久化；导入目标 / 导入位置 /
// tempo map 这些"在导入前回答的问题"已经被删除（见 MidiTrackSelectDialog 的文件头）。
// 时间轴只需要知道"对话框开没开、从哪来、落在哪"。
export interface TimelinePanelProps {
    midiClipDialogOpen: boolean;
    midiClipPath: string | null;
    midiClipStartSec: number;
    midiClipTrackId: string | null;
    onMidiClipDialogOpenChange: (open: boolean) => void;
    onMidiClipPathChange: (path: string | null) => void;
    onMidiClipStartSecChange: (sec: number) => void;
    onMidiClipTrackIdChange: (trackId: string | null) => void;
}
