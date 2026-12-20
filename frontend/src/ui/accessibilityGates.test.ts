/*
 * Accessibility static gate. Keeps the canvas semantic layers, toolbar tab
 * order and obvious ARIA mistakes from regressing without waiting for a UIA
 * run on Windows.
 */
import { readFileSync, readdirSync, statSync } from "node:fs";
import { join } from "node:path";
import * as ts from "typescript";
import { describe, expect, test } from "vitest";

function walk(dir: string, out: string[] = []): string[] {
    for (const entry of readdirSync(dir)) {
        const full = join(dir, entry);
        if (statSync(full).isDirectory()) {
            if (entry !== "node_modules") walk(full, out);
        } else if (/\.tsx?$/.test(entry) && !/\.test\./.test(entry)) {
            out.push(full);
        }
    }
    return out;
}

const sources = walk(join("src")).map((file) => ({
    file,
    text: readFileSync(file, "utf8"),
}));

function hasAttribute(node: ts.JsxAttributes, name: string): boolean {
    return node.properties.some(
        (property) =>
            ts.isJsxAttribute(property) &&
            property.name.getText().toLowerCase() === name.toLowerCase(),
    );
}

function jsxTagName(name: ts.JsxTagNameExpression): string {
    return ts.isIdentifier(name) ? name.text : name.getText();
}

function canvastViolations(file: string, text: string): string[] {
    const source = ts.createSourceFile(file, text, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
    const violations: string[] = [];
    const visit = (node: ts.Node): void => {
        if (ts.isJsxSelfClosingElement(node) || ts.isJsxOpeningElement(node)) {
            if (jsxTagName(node.tagName) === "canvas") {
                const hidden = hasAttribute(node.attributes, "aria-hidden");
                const named =
                    hasAttribute(node.attributes, "role") &&
                    (hasAttribute(node.attributes, "aria-label") ||
                        hasAttribute(node.attributes, "aria-labelledby"));
                if (!hidden && !named) {
                    violations.push(
                        `${file}:${source.getLineAndCharacterOfPosition(node.getStart()).line + 1} has no aria-hidden or named role`,
                    );
                }
            }
        }
        ts.forEachChild(node, visit);
    };
    visit(source);
    return violations;
}

describe("accessibility static gates", () => {
    test("every canvas is either aria-hidden or an explicitly named semantic control", () => {
        // Parsing every TypeScript file is unnecessary here: a file without a
        // `<canvas` JSX tag cannot contribute a violation. Filtering first keeps
        // this static gate fast enough under the full parallel test run.
        const violations = sources
            .filter(({ text }) => text.includes("<canvas"))
            .flatMap(({ file, text }) => canvastViolations(file, text));
        expect(violations).toEqual([]);
    });

    test("main toolbar toggle controls are not removed from the Tab order", () => {
        const toolbar = sources.find(({ file }) => file.endsWith("ToolbarStrip.tsx"))!;
        expect(toolbar.text).not.toContain("tabIndex={-1}");
        expect(toolbar.text).toContain('role="toolbar"');
        expect(toolbar.text).toContain('t("a11y_toolbar")');
    });

    test("timeline, MIDI and parameter canvas surfaces mount their semantic layers", () => {
        const timeline = sources.find(({ file }) => file.endsWith("TimelineKernelView.tsx"))!;
        expect(timeline.text).toContain("<TimelineA11yLayer");
        expect(timeline.text).toContain('aria-hidden="true"');
        const timelineLayer = sources.find(({ file }) =>
            file.replaceAll("\\", "/").endsWith("timeline/a11y/TimelineA11yLayer.tsx"),
        )!;
        expect(timelineLayer.text).toContain("<TimelineA11yInspector");
        const midi = sources.find(({ file }) => file.endsWith("MidiEditorArea.tsx"))!;
        expect(midi.text).toContain("<MidiA11yLayer");
        const editor = sources.find(({ file }) =>
            file.replaceAll("\\", "/").endsWith("pianoRoll/panel/EditorArea.tsx"),
        )!;
        expect(editor.text).toContain("<ParamA11yLayer");
    });

    test("focus traversal guard is part of the BPM/beat commit path", () => {
        const toolbar = sources.find(({ file }) => file.endsWith("ToolbarStrip.tsx"))!;
        expect(toolbar.text).toContain("numericCommitChanged");
        expect(toolbar.text).toContain("Focus traversal must have zero side effects");
    });

    test("semantic layers do not implement a keyboard model of their own", () => {
        const layer = (name: string) =>
            sources.find(({ file }) => file.replaceAll("\\", "/").endsWith(name))!;
        const timelineLayer = layer("timeline/a11y/TimelineA11yLayer.tsx");
        const midiLayer = layer("midiEditor/a11y/MidiA11yLayer.tsx");
        const paramLayer = layer("pianoRoll/a11y/ParamA11yLayer.tsx");
        for (const { file, text } of [timelineLayer, midiLayer, paramLayer]) {
            expect(text, file).not.toMatch(/aria-activedescendant\s*=/);
            expect(text, file).not.toContain("data-hs-owns-activation");
        }
        expect(timelineLayer.text).not.toContain("onKeyDown");
        expect(midiLayer.text).not.toContain("onKeyDown");
        // The exact-value field keeps its native Enter-to-apply handler; the
        // listbox itself must not install one.
        expect(paramLayer.text.match(/onKeyDown=/g)?.length ?? 0).toBe(1);
        const dispatcher = sources.find(({ file }) => file.endsWith("useKeybindings.ts"))!;
        expect(dispatcher.text).toContain("A11Y_PROJECTION_SELECTOR");
        expect(dispatcher.text).not.toContain("data-hs-owns-activation");
    });

    test("no empty aria-label literal", () => {
        const violations = sources
            .filter(({ text }) => /aria-label\s*=\s*["']\s*["']/.test(text))
            .map(({ file }) => file);
        expect(violations).toEqual([]);
    });
});
