/**
 * MIDI 编辑器的命令 provider 适配器。
 *
 * 这是应用级命令层唯一允许 import MIDI 领域注册表的文件。可用性仍由 MIDI 自己
 * 的 MidiCommandState 判断; 命令带不重算, 也不直接向 window 广播事件。
 */
import type { MessageKey } from "../../i18n/messages";
import type { KeybindingMap } from "../keybindings/types";
import { formatKeybindingList } from "../keybindings/keybindingsSlice";
import {
    MIDI_COMMAND_ACTION_IDS,
    MIDI_EDIT_COMMANDS,
    midiCommandSpec,
    type MidiCommandState,
    type MidiEditCommand,
} from "../../components/layout/midiEditor/midiCommandSpecs";
import { midiCommandGroupLabel } from "../../components/layout/midiEditor/midiCommandIndexModel";
import { type PaletteCommand } from "./commandTypes";

export interface MidiCommandBridge {
    readonly getState: () => MidiCommandState;
    readonly runCommand: (command: MidiEditCommand, payload?: string | number) => void;
}

interface MidiPaletteDeps {
    readonly t: (key: MessageKey) => string;
    readonly keybindings: KeybindingMap;
}

/**
 * MIDI 的 disabled 谓词要求一个表面。命令带不是菜单, 因此用 neutral 的
 * 空白菜单表面 (当前所有 MIDI 命令的 disabled 都不分表面); 不用虚构的“命令带
 * 菜单”。将来真有按入口分叉的谓词时, 应先改 MIDI 注册表而不是在这里猜。
 */
const NEUTRAL_SURFACE = "emptyMenu" as const;

export function buildMidiCommands(
    bridge: MidiCommandBridge,
    deps: MidiPaletteDeps,
): PaletteCommand[] {
    const { t, keybindings } = deps;
    return MIDI_EDIT_COMMANDS.map((command) => {
        const spec = midiCommandSpec(command);
        const actionId = MIDI_COMMAND_ACTION_IDS[command];
        const label = t(spec.labelKey);
        const payloadOnly = spec.payloadOnly != null;

        const getDisabledReason = (): string | null => {
            if (payloadOnly) return t("command_palette_reason_needs_midi_target");
            const state = bridge.getState();
            if (spec.visible && !spec.visible(state)) return t("command_palette_unavailable");
            if (spec.disabled?.(state, NEUTRAL_SURFACE)) return t("command_palette_unavailable");
            return null;
        };

        return {
            id: "midi." + command,
            scope: "midiEditor" as const,
            group: "midi" as const,
            label,
            keywords: [midiCommandGroupLabel(spec.group, t)],
            shortcut: actionId ? formatKeybindingList(keybindings[actionId], "") : null,
            getDisabledReason,
            run: () => bridge.runCommand(command),
        };
    });
}
