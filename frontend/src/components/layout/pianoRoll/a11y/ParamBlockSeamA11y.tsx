/**
 * Semantic projection for parameter-block seams.
 *
 * Canvas blocks are not DOM. This layer exposes each seam as a real slider with
 * a name that identifies both blocks, keyboard arrows / Home / End, and the
 * same persistent commit path as pointer drags. Only this projection and the
 * existing ParamA11yLayer are mounted while block selection is active; the
 * announcer is the application's single live region.
 */
import { useId, type KeyboardEvent } from "react";
import { announce } from "../../../../a11y/announcerStore";
import { useI18n } from "../../../../i18n/I18nProvider";

export interface ParamBlockSeamA11yItem {
    readonly key: string;
    readonly leftId: string;
    readonly rightId: string;
    readonly leftLabel: string;
    readonly rightLabel: string;
    readonly halfWidthSec: number;
    readonly leftFrames: number;
    readonly rightFrames: number;
    readonly framePeriodMs: number;
}

export interface ParamBlockSeamA11yProps {
    readonly items: readonly ParamBlockSeamA11yItem[];
    readonly onSetHalfWidth: (item: ParamBlockSeamA11yItem, frames: number) => void;
}

function framesOf(item: ParamBlockSeamA11yItem): number {
    return Math.max(0, Math.round((item.halfWidthSec * 1000) / Math.max(1, item.framePeriodMs)));
}

function maxFramesOf(item: ParamBlockSeamA11yItem): number {
    return Math.max(1, Math.floor(Math.min(item.leftFrames, item.rightFrames) / 2));
}

export function ParamBlockSeamA11y({ items, onSetHalfWidth }: ParamBlockSeamA11yProps) {
    const { t, tVars } = useI18n();
    const hintId = useId();
    if (items.length === 0) return null;

    const readout = (item: ParamBlockSeamA11yItem, frames: number): string =>
        tVars("param_block_seam_readout", {
            total: frames * 2 * item.framePeriodMs,
            half: frames * item.framePeriodMs,
        });

    const onKeyDown = (event: KeyboardEvent<HTMLButtonElement>, item: ParamBlockSeamA11yItem) => {
        const current = framesOf(item);
        const max = maxFramesOf(item);
        const step = event.shiftKey ? 10 : 1;
        let next: number;
        if (event.key === "ArrowLeft") next = current - step;
        else if (event.key === "ArrowRight") next = current + step;
        else if (event.key === "Home") next = 0;
        else if (event.key === "End") next = max;
        else return;
        event.preventDefault();
        next = Math.max(0, Math.min(max, next));
        if (next === current) return;
        onSetHalfWidth(item, next);
        announce(readout(item, next));
    };

    return (
        <div
            data-hs-a11y="param-block-seams"
            className="pointer-events-none absolute left-0 top-0 z-30 h-px w-px overflow-visible"
        >
            <div
                role="group"
                aria-label={t("param_block_seam_group")}
                aria-describedby={hintId}
                className="sr-only focus-within:not-sr-only focus-within:pointer-events-auto focus-within:absolute focus-within:left-2 focus-within:top-24 focus-within:z-50 focus-within:block focus-within:max-h-64 focus-within:overflow-auto hs-scroll-gutter focus-within:rounded focus-within:border focus-within:border-qt-highlight focus-within:bg-qt-window focus-within:p-2 focus-within:text-qt-xs focus-within:text-qt-text"
            >
                <p id={hintId} className="m-0 mb-1">
                    {t("param_block_seam_hint")}
                </p>
                {items.map((item) => {
                    const frames = framesOf(item);
                    const max = maxFramesOf(item);
                    const valueText = readout(item, frames);
                    return (
                        <button
                            key={item.key}
                            type="button"
                            role="slider"
                            aria-label={tVars("param_block_seam_aria", {
                                left: item.leftLabel,
                                right: item.rightLabel,
                            })}
                            aria-valuemin={0}
                            aria-valuemax={max * item.framePeriodMs}
                            aria-valuenow={frames}
                            aria-valuetext={valueText}
                            data-hs-midi-seam-slider={item.key}
                            className="my-0.5 block w-full rounded border border-qt-border bg-qt-panel px-1.5 py-0.5 text-left text-qt-xs text-qt-text"
                            onKeyDown={(event) => onKeyDown(event, item)}
                        >
                            {valueText}
                            <span className="sr-only">{t("param_block_seam_command_clear")}</span>
                        </button>
                    );
                })}
            </div>
        </div>
    );
}
