import { describe, expect, it } from "vitest";
import type { ProcessorParamDescriptor } from "../../../../types/api";
import { buildParamA11yModel, paramDescriptorFor } from "./paramA11yModel";

const translate = (key: string, vars?: Record<string, string | number>) =>
    vars ? `${key}:${JSON.stringify(vars)}` : key;

function descriptor(overrides: Partial<ProcessorParamDescriptor> = {}): ProcessorParamDescriptor {
    return {
        id: "pitch",
        display_name: "Pitch",
        group: "Tuning",
        kind: {
            type: "automation_curve",
            unit: "st",
            default_value: 0,
            min_value: -12,
            max_value: 12,
        },
        ...overrides,
    };
}

describe("buildParamA11yModel", () => {
    it("exposes one option per parameter instead of per-frame curve samples", () => {
        const model = buildParamA11yModel(
            [descriptor(), descriptor({ id: "formant", display_name: "Formant" })],
            "formant",
            translate,
        );
        expect(model.options.map((option) => option.id)).toEqual(["pitch", "formant"]);
        expect(model.options.map((option) => option.selected)).toEqual([false, true]);
        expect(model.label).toBe("a11y_param_list");
    });

    it("describes the automation range and falls back to the group for static parameters", () => {
        const automation = buildParamA11yModel([descriptor()], "pitch", translate);
        expect(automation.options[0]!.description).toContain("a11y_param_range");
        expect(automation.options[0]!.description).toContain('"min":-12');
        expect(automation.options[0]!.description).toContain('"unit":"st"');
        const staticParam = buildParamA11yModel(
            [
                descriptor({
                    id: "engine",
                    display_name: "",
                    kind: { type: "static_enum", options: [["A", 0]], default_value: 0 },
                }),
            ],
            "engine",
            translate,
        );
        expect(staticParam.options[0]!.name).toBe("engine");
        expect(staticParam.options[0]!.description).toBe("Tuning");
    });

    it("finds the active descriptor and returns undefined for unknown ids", () => {
        const params = [descriptor(), descriptor({ id: "breath" })];
        expect(paramDescriptorFor(params, "breath")?.id).toBe("breath");
        expect(paramDescriptorFor(params, "missing")).toBeUndefined();
    });
});
