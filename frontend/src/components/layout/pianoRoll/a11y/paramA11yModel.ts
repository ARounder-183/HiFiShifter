/**
 * Semantic model for the parameter editor. Frame-by-frame curve samples are
 * intentionally never projected into the DOM: one option per parameter plus a
 * single exact-value editor is enough for enumeration and precise editing.
 */
import type { ProcessorParamDescriptor } from "../../../../types/api";

export interface ParamA11yOption {
    readonly id: string;
    readonly name: string;
    readonly selected: boolean;
    readonly description: string;
}

export interface ParamA11yModel {
    readonly label: string;
    readonly options: readonly ParamA11yOption[];
}

export type ParamA11yTranslate = (key: string, vars?: Record<string, string | number>) => string;

function descriptorRange(descriptor: ProcessorParamDescriptor): {
    min?: number;
    max?: number;
    unit?: string;
} {
    if (descriptor.kind.type !== "automation_curve") return {};
    return {
        min: descriptor.kind.min_value,
        max: descriptor.kind.max_value,
        unit: descriptor.kind.unit,
    };
}

export function buildParamA11yModel(
    params: readonly ProcessorParamDescriptor[],
    editParam: string,
    translate: ParamA11yTranslate,
): ParamA11yModel {
    return {
        label: translate("a11y_param_list"),
        options: params.map((param) => {
            const range = descriptorRange(param);
            const hasRange = range.min !== undefined && range.max !== undefined;
            return {
                id: param.id,
                name: param.display_name || param.id,
                selected: param.id === editParam,
                description: hasRange
                    ? translate("a11y_param_range", {
                          min: range.min!,
                          max: range.max!,
                          unit: range.unit ?? "",
                      })
                    : param.group,
            };
        }),
    };
}

export function paramDescriptorFor(
    params: readonly ProcessorParamDescriptor[],
    editParam: string,
): ProcessorParamDescriptor | undefined {
    return params.find((param) => param.id === editParam);
}
