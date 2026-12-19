/**
 * Hidden parameter surfaces: a listbox of curve parameters and one exact-value
 * field for the playhead frame. The field is a real edit path: it uses the same
 * `get_param_frames` / `set_param_frames` commands and undo grouping as the
 * canvas. No per-frame sample is ever put in the accessibility tree.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useAppDispatch, useAppSelector } from "../../../../app/hooks";
import { checkpointHistory, setEditParam } from "../../../../features/session/sessionSlice";
import { useI18n } from "../../../../i18n/I18nProvider";
import { paramsApi } from "../../../../services/api/params";
import type { ProcessorParamDescriptor } from "../../../../types/api";
import type { ParamName } from "../types";
import { formatSecondsCursor } from "../../timeline/timeFormat";
import { withParamUndoGroupAwaitBegin } from "../withParamUndoGroup";
import { buildParamA11yModel, paramDescriptorFor } from "./paramA11yModel";

function optionId(id: string): string {
    return `hs-a11y-param-${id.replace(/[^a-zA-Z0-9_-]/g, "-")}`;
}

export function ParamA11yLayer({
    params,
    editParam,
    rootTrackId,
    playheadSec,
    formatValue,
    range,
}: {
    params: readonly ProcessorParamDescriptor[];
    editParam: string;
    rootTrackId: string | null;
    playheadSec: number;
    formatValue: (value: number) => string;
    range?: { min: number; max: number };
}) {
    const dispatch = useAppDispatch();
    const { tVars } = useI18n();
    const translate = useMemo(
        () => (key: string, vars?: Record<string, string | number>) =>
            tVars(key as Parameters<typeof tVars>[0], vars ?? {}),
        [tVars],
    );
    const model = useMemo(
        () => buildParamA11yModel(params, editParam, translate),
        [params, editParam, translate],
    );
    const descriptor = paramDescriptorFor(params, editParam);
    // `pitch` is a first-class curve but has no processor descriptor; the panel
    // supplies its current range so the exact-value field is not disabled.
    const automation = useMemo(
        () =>
            descriptor?.kind.type === "automation_curve"
                ? descriptor.kind
                : range
                  ? { min_value: range.min, max_value: range.max, unit: "" }
                  : null,
        [descriptor, range],
    );
    const [valueText, setValueText] = useState("");
    const [loadedValue, setLoadedValue] = useState<number | null>(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const loadedFrameRef = useRef<number | null>(null);
    const loadedValueRef = useRef<number | null>(null);
    const valueTextRef = useRef("");
    const commitQueueRef = useRef<Promise<void>>(Promise.resolve());
    const historyRevision = useAppSelector((state) => state.session.historyRevision);

    valueTextRef.current = valueText;

    useEffect(() => {
        setValueText("");
        setLoadedValue(null);
        setError(null);
        loadedFrameRef.current = null;
        loadedValueRef.current = null;
        valueTextRef.current = "";
    }, [editParam, rootTrackId, range?.min, range?.max]);

    const frame = Math.max(0, Math.floor((playheadSec * 1000) / 5));
    const loadCurrentValue = useCallback(async () => {
        if (!rootTrackId || !automation) return;
        setLoading(true);
        setError(null);
        try {
            const result = await paramsApi.getParamFrames(rootTrackId, editParam, frame, 1, 1);
            if (!result?.ok) {
                setError(result ? "get_param_frames failed" : "get_param_frames unavailable");
                return;
            }
            const value = result.edit?.[0] ?? result.orig?.[0];
            if (typeof value !== "number" || !Number.isFinite(value)) {
                setError("no value at the playhead");
                return;
            }
            loadedFrameRef.current = frame;
            loadedValueRef.current = value;
            valueTextRef.current = String(value);
            setLoadedValue(value);
            setValueText(String(value));
        } catch (cause) {
            setError(cause instanceof Error ? cause.message : String(cause));
        } finally {
            setLoading(false);
        }
    }, [rootTrackId, automation, editParam, frame]);

    // 撤销/重做/历史跳转会推进 historyRevision；字段此前只在首次聚焦时取数，
    // 于是撤销后仍显示被撤销的旧数值。版本号变化时按当前播放头重新读取一次。
    const lastHistoryRevisionRef = useRef(historyRevision);
    useEffect(() => {
        if (lastHistoryRevisionRef.current === historyRevision) return;
        lastHistoryRevisionRef.current = historyRevision;
        if (loadedValue === null) return;
        void loadCurrentValue();
    }, [historyRevision, loadedValue, loadCurrentValue]);

    const commitValue = () => {
        const task = async () => {
            if (!rootTrackId || !automation || loadedFrameRef.current === null) return;
            const text = valueTextRef.current;
            const parsed = Number(text);
            if (!Number.isFinite(parsed)) {
                const resetText =
                    loadedValueRef.current == null ? "" : String(loadedValueRef.current);
                valueTextRef.current = resetText;
                setValueText(resetText);
                return;
            }
            const next = Math.min(automation.max_value, Math.max(automation.min_value, parsed));
            const loaded = loadedValueRef.current;
            if (loaded != null && Math.abs(next - loaded) <= 1e-9) {
                valueTextRef.current = String(loaded);
                setValueText(String(loaded));
                return;
            }
            const frame = loadedFrameRef.current;
            try {
                const result = await withParamUndoGroupAwaitBegin("param_curve", () =>
                    paramsApi.setParamFrames(rootTrackId, editParam, frame, [next], true, [true]),
                );
                if (result?.ok) {
                    loadedValueRef.current = next;
                    // 若用户已在这笔提交在途时改了输入框，不覆盖新草稿；
                    // 排队中的下一笔会用新文本继续提交。
                    if (valueTextRef.current === text) {
                        valueTextRef.current = String(next);
                        setValueText(String(next));
                    }
                    setLoadedValue(next);
                    dispatch(checkpointHistory());
                }
            } catch (cause) {
                setError(cause instanceof Error ? cause.message : String(cause));
            }
        };
        // 逐笔串行提交：一次精确输入可能因焦点弹回触发第二次 onBlur。排队后
        // 第二次读到的 loadedValueRef 已是第一笔写回的值，会走上面的等值短路，
        // 因此同一次编辑只留下一个撤销步，也不会吞掉真正的下一笔修改。
        const pending = commitQueueRef.current.then(task, task);
        commitQueueRef.current = pending.catch(() => undefined);
        return pending;
    };

    const activeIndex = Math.max(
        0,
        model.options.findIndex((option) => option.id === editParam),
    );
    const activeOption = model.options[activeIndex];

    const onListKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
        if (model.options.length === 0) return;
        let nextIndex = activeIndex;
        if (event.key === "ArrowDown" || event.key === "ArrowRight") nextIndex += 1;
        else if (event.key === "ArrowUp" || event.key === "ArrowLeft") nextIndex -= 1;
        else if (event.key === "Home") nextIndex = 0;
        else if (event.key === "End") nextIndex = model.options.length - 1;
        else if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            if (activeOption) dispatch(setEditParam(activeOption.id as ParamName));
            return;
        } else return;
        event.preventDefault();
        const next = model.options[Math.max(0, Math.min(model.options.length - 1, nextIndex))];
        if (next) dispatch(setEditParam(next.id as ParamName));
    };

    return (
        <div
            data-hs-a11y="parameters"
            className="pointer-events-none absolute left-0 top-0 z-30 h-px w-px overflow-visible"
        >
            <div
                role="listbox"
                aria-label={model.label}
                aria-activedescendant={activeOption ? optionId(activeOption.id) : undefined}
                tabIndex={model.options.length > 0 ? 0 : -1}
                onKeyDown={onListKeyDown}
                className="sr-only focus:not-sr-only focus:pointer-events-auto focus:absolute focus:left-2 focus:top-2 focus:z-50 focus:block focus:max-h-64 focus:overflow-auto hs-scroll-gutter focus:rounded focus:border focus:border-qt-highlight focus:bg-qt-window focus:p-1 focus:text-qt-xs focus:text-qt-text"
            >
                {model.options.map((option) => (
                    <div
                        key={option.id}
                        id={optionId(option.id)}
                        role="option"
                        aria-selected={option.selected}
                        aria-describedby={`${optionId(option.id)}-desc`}
                        data-hs-a11y-param={option.id}
                        onClick={() => dispatch(setEditParam(option.id as ParamName))}
                    >
                        {option.name}
                        <span id={`${optionId(option.id)}-desc`} className="sr-only">
                            {" "}
                            {option.description}
                        </span>
                    </div>
                ))}
            </div>
            <div
                role="group"
                aria-label={translate("a11y_param_editor")}
                className="sr-only focus-within:not-sr-only focus-within:pointer-events-auto focus-within:absolute focus-within:left-2 focus-within:top-24 focus-within:z-50 focus-within:block focus-within:rounded focus-within:border focus-within:border-qt-highlight focus-within:bg-qt-window focus-within:p-2 focus-within:text-qt-xs"
            >
                <label htmlFor="hs-a11y-param-value" className="block">
                    {tVars("a11y_param_value_label", {
                        param:
                            descriptor?.display_name ??
                            (editParam === "pitch" ? translate("a11y_param_pitch") : editParam),
                        time: formatSecondsCursor(playheadSec),
                    })}
                </label>
                <input
                    id="hs-a11y-param-value"
                    type="number"
                    inputMode="decimal"
                    value={valueText}
                    disabled={!automation}
                    readOnly={loading}
                    aria-busy={loading || undefined}
                    min={automation?.min_value}
                    max={automation?.max_value}
                    step="any"
                    aria-describedby="hs-a11y-param-value-desc"
                    aria-valuetext={loadedValue == null ? undefined : formatValue(loadedValue)}
                    onFocus={() => {
                        if (loadedValueRef.current == null) void loadCurrentValue();
                    }}
                    onChange={(event) => {
                        valueTextRef.current = event.target.value;
                        setValueText(event.target.value);
                    }}
                    onKeyDown={(event) => {
                        if (event.key === "Enter") {
                            event.preventDefault();
                            void commitValue();
                        }
                    }}
                    onBlur={() => void commitValue()}
                    className="mt-1 w-32 rounded border border-qt-border bg-qt-base px-1 py-0.5"
                />
                <span id="hs-a11y-param-value-desc" className="sr-only">
                    {tVars("a11y_param_value_description", {})}
                    {automation
                        ? " " +
                          tVars("a11y_param_range", {
                              min: automation.min_value,
                              max: automation.max_value,
                              unit: automation.unit,
                          })
                        : ""}
                    {error ? " " + error : ""}
                </span>
            </div>
        </div>
    );
}
