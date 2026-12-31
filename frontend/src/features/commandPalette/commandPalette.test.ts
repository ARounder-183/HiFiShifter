import { describe, expect, it } from "vitest";
import { DEFAULT_SEARCH_SETTINGS, type SearchSettings } from "../search/searchSettings";
import { fallbackTranslit, type TranslitForms } from "../search/translit";
import type { PaletteCommand } from "./commandTypes";
import {
    normalizeCommandPaletteRecent,
    pushCommandPaletteRecent,
    migrateMidiPaletteRecent,
    recentCommandsFor,
} from "./commandRecent";
import { searchCommands, commandQueryTokens } from "./commandSearch";
import { commandIdForActionId } from "./actionCommands";
import { commandScopesForSurface, currentCommandScope } from "./commandContext";

function cmd(id: string, label: string, scope: PaletteCommand["scope"] = "app"): PaletteCommand {
    return {
        id,
        scope,
        group: "edit",
        label,
        keywords: [],
        shortcut: null,
        getDisabledReason: () => null,
        run: () => undefined,
    };
}

function forms(
    source: string,
    compact: string,
    initials: string,
    variants: string[] = [],
): TranslitForms {
    return { ...fallbackTranslit(source), compact, initials, variants };
}

const settings = { ...DEFAULT_SEARCH_SETTINGS, translit: true, mode: "smart" as const };
const commands = [
    cmd("app.edit.undo", "撤销"),
    cmd("midi.note.quantize", "量化音符", "midiEditor"),
    cmd("timeline.clip.split", "分割音频块", "timeline"),
];
const index = new Map<string, TranslitForms>([
    ["撤销", forms("撤销", "chexiao", "cx")],
    ["量化音符", forms("量化音符", "lianghuayinfu", "lhyf")],
    ["分割音频块", forms("分割音频块", "fengeyinpinkuai", "fgyypk")],
]);

describe("command search", () => {
    it("keeps a Chinese query as one token and splits Latin words", () => {
        expect(commandQueryTokens("撤销")).toEqual(["撤销"]);
        expect(commandQueryTokens("clip, split")).toEqual(["clip", "split"]);
    });

    it("matches literal command labels", () => {
        expect(searchCommands(commands, "撤销", settings, index)[0]?.command.id).toBe(
            "app.edit.undo",
        );
    });

    it("matches pinyin full spelling and initials through translit forms", () => {
        expect(searchCommands(commands, "chexiao", settings, index)[0]?.command.id).toBe(
            "app.edit.undo",
        );
        expect(searchCommands(commands, "cx", settings, index)[0]?.command.id).toBe(
            "app.edit.undo",
        );
    });

    it("does not match pinyin when the user turned transliteration off", () => {
        const off: SearchSettings = { ...settings, translit: false };
        expect(searchCommands(commands, "chexiao", off, index)).toEqual([]);
    });

    it("supports multi-token AND across fields without order dependence", () => {
        expect(searchCommands(commands, "split clip", settings, index)[0]?.command.id).toBe(
            "timeline.clip.split",
        );
        expect(searchCommands(commands, "clip split", settings, index)[0]?.command.id).toBe(
            "timeline.clip.split",
        );
    });

    it("prefers exact label and then prefix", () => {
        const a = cmd("app.a", "撤销");
        const b = cmd("app.b", "撤销全部");
        const i = new Map([
            [a.label, forms(a.label, "chexiao", "cx")],
            [b.label, forms(b.label, "chexiaoquanbu", "cxqb")],
        ]);
        expect(searchCommands([b, a], "撤销", settings, i)[0]?.command.id).toBe(a.id);
    });

    it("fuzzy matches only in fuzzy mode", () => {
        const formsFuzzy = new Map([["撤销", forms("撤销", "chexiao", "cx")]]);
        expect(searchCommands(commands, "cxo", settings, formsFuzzy)).toEqual([]);
        expect(
            searchCommands(commands, "cxo", { ...settings, mode: "fuzzy" }, formsFuzzy)[0]?.command
                .id,
        ).toBe("app.edit.undo");
    });
});

describe("command recent", () => {
    it("normalizes duplicate and malformed recents", () => {
        expect(normalizeCommandPaletteRecent(["a", "a", "", 3, "b"])).toEqual(["a", "b"]);
    });
    it("pushes newest first with hard truncation", () => {
        const long = Array.from({ length: 20 }, (_, i) => "c" + i);
        const next = pushCommandPaletteRecent(long, "new");
        expect(next[0]).toBe("new");
        expect(next).toHaveLength(8);
        expect(pushCommandPaletteRecent(["a", "b"], "b")).toEqual(["b", "a"]);
    });
    it("migrates only known MIDI command names", () => {
        expect(migrateMidiPaletteRecent(["quantize", "gone"], new Set(["quantize"]))).toEqual([
            "midi.quantize",
        ]);
    });
    it("filters recents by current scope and order", () => {
        const recent = recentCommandsFor(
            commands,
            ["midi.note.quantize", "app.edit.undo"],
            (c) => c.scope === "app",
        );
        expect(recent.map((c) => c.id)).toEqual(["app.edit.undo"]);
    });
});

describe("action to command recents identity", () => {
    it("maps a keyboard action to the command id for its active surface", () => {
        expect(commandIdForActionId("clip.split", "timeline")).toBe("timeline.clip.split");
        expect(commandIdForActionId("edit.quantize", "pianoRoll")).toBe("pianoRoll.edit.quantize");
        expect(commandIdForActionId("edit.undo", "timeline")).toBe("app.edit.undo");
        expect(commandIdForActionId("track.delete", null)).toBeNull();
    });
});

describe("command context scope", () => {
    it("puts the active editor first and the application scope last", () => {
        expect(commandScopesForSurface("timeline")).toEqual(["timeline", "track", "app"]);
        expect(commandScopesForSurface("trackHeader")).toEqual(["track", "timeline", "app"]);
        expect(commandScopesForSurface("pianoRoll")).toEqual(["pianoRoll", "app"]);
        expect(commandScopesForSurface("midiEditor")).toEqual(["midiEditor", "app"]);
        expect(commandScopesForSurface(null)).toEqual(["app"]);
        expect(commandScopesForSurface("fileBrowser")).toEqual(["app"]);
    });

    it("reads the highest-priority scope as the current context", () => {
        expect(currentCommandScope(["timeline", "track", "app"])).toBe("timeline");
        expect(currentCommandScope(["track", "timeline", "app"])).toBe("track");
        expect(currentCommandScope(["app"])).toBe("app");
        expect(currentCommandScope([])).toBe("app");
    });
});
