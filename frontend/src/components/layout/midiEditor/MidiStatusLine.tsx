/**
 * MIDI 画布左下角的**状态行**。
 *
 * 右上角不再有任何文本：状态是"结论"，不是控件，放在画布角落比放在工具条上
 * 更接近它描述的内容。没有结论时什么都不渲染。
 */
import { AppStatusChip } from "../../../ui";
import type { MidiShellModel } from "./midiModelFacades";
import { collectMidiStatuses } from "./midiStatus";

export function MidiStatusLine({ shell }: { readonly shell: MidiShellModel }) {
    const primary = collectMidiStatuses(shell)[0] ?? null;
    if (!primary) return null;
    return (
        <div
            className="pointer-events-none absolute bottom-2.5 left-2 z-20"
            data-hs-midi-status-line
        >
            <AppStatusChip
                tone={primary.tone}
                className="max-w-[260px] truncate"
                live={primary.tone === "danger" || primary.tone === "warning" ? "polite" : "off"}
            >
                {primary.text}
            </AppStatusChip>
        </div>
    );
}
