/**
 * 活动 MIDI 面板的命令目标登记。
 *
 * 面板可能有多份; 命令带只向打开时活动的那一份调用。旧路径 hifi:midiEditOp 是
 * window 广播 (active root 为空时还会所有实例同时处理) — 新命令带不再使用它。
 */
import { readActiveMidiEditorRoot } from "../../components/layout/midiEditor/midiEditorActiveRoot";
import type {
    MidiCommandState,
    MidiEditCommand,
} from "../../components/layout/midiEditor/midiCommandSpecs";

export interface MidiCommandTarget {
    readonly id: string;
    readonly getRoot: () => HTMLElement | null;
    readonly getState: () => MidiCommandState;
    readonly runCommand: (command: MidiEditCommand, payload?: string | number) => void;
}

const targets = new Map<string, MidiCommandTarget>();
const listeners = new Set<() => void>();
let version = 0;

function notify(): void {
    version += 1;
    for (const listener of listeners) listener();
}

export function subscribeMidiCommandTargets(listener: () => void): () => void {
    listeners.add(listener);
    return () => listeners.delete(listener);
}

export function getMidiCommandTargetsVersion(): number {
    return version;
}

export function registerMidiCommandTarget(target: MidiCommandTarget): () => void {
    targets.set(target.id, target);
    notify();
    return () => {
        if (targets.get(target.id) === target) targets.delete(target.id);
        notify();
    };
}

export function getMidiCommandTarget(id: string): MidiCommandTarget | null {
    return targets.get(id) ?? null;
}

/** 只认当前 active root; 无 active root 时唯一目标可用, 多目标时返回 null。 */
export function resolveActiveMidiCommandTarget(): MidiCommandTarget | null {
    const live = [...targets.values()].filter((target) => target.getRoot()?.isConnected);
    if (live.length === 0) return null;
    const activeRoot = readActiveMidiEditorRoot();
    if (activeRoot) {
        const match = live.find((target) => target.getRoot() === activeRoot);
        if (match) return match;
    }
    return live.length === 1 ? live[0]! : null;
}
