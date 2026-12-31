import { commandGroupOrder, type PaletteCommand } from "./commandTypes";

export const COMMAND_PALETTE_RECENT_MAX = 8;
export const COMMAND_PALETTE_RECENT_VISIBLE = 5;

/** 只保留字符串, 去重, 截断。坏配置不应让命令带丢掉所有最近项。 */
export function normalizeCommandPaletteRecent(value: unknown): string[] {
    if (!Array.isArray(value)) return [];
    const seen = new Set<string>();
    const out: string[] = [];
    for (const entry of value) {
        if (typeof entry !== "string" || entry.length === 0 || seen.has(entry)) continue;
        seen.add(entry);
        out.push(entry);
        if (out.length >= COMMAND_PALETTE_RECENT_MAX) break;
    }
    return out;
}

export function pushCommandPaletteRecent(recent: readonly string[], commandId: string): string[] {
    return normalizeCommandPaletteRecent([commandId, ...recent]);
}

/**
 * 旧 MIDI 设置里的名字是裸命令词, 迁移成新的命名空间 id。未知名字直接丢弃,
 * 不把它当任意字符串留在最近列表里。
 */
export function migrateMidiPaletteRecent(
    legacy: readonly string[],
    knownMidiCommands: ReadonlySet<string>,
): string[] {
    const out: string[] = [];
    for (const name of legacy) {
        if (!knownMidiCommands.has(name)) continue;
        out.push("midi." + name);
    }
    return normalizeCommandPaletteRecent(out);
}

/** 最近项在当前上下文里过滤后仍可能不可用; 排序只按列表稳定顺序, 不重排。 */
export function recentCommandsFor(
    commands: readonly PaletteCommand[],
    recentIds: readonly string[],
    scopeFilter: (command: PaletteCommand) => boolean,
): PaletteCommand[] {
    const byId = new Map(commands.map((command) => [command.id, command]));
    const out: PaletteCommand[] = [];
    for (const id of recentIds) {
        const command = byId.get(id);
        if (command && scopeFilter(command)) out.push(command);
        if (out.length >= COMMAND_PALETTE_RECENT_VISIBLE) break;
    }
    return out;
}

/** 稳定的非搜索展示顺序: 组序 -> 命令 id。 */
export function compareCommandDisplayOrder(a: PaletteCommand, b: PaletteCommand): number {
    const group = commandGroupOrder(a.group) - commandGroupOrder(b.group);
    return group !== 0 ? group : a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
}
