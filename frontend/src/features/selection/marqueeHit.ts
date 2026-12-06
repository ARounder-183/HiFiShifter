/**
 * 框选命中：时间 / 音高 / 轨道行的**区间相交**。
 *
 * 三种模式共用闭区间语义（相切即命中），与普通框选的"相交即选中"一致。
 * 纯函数，node 可测。
 */

/** 时间区间 [startSec, endSec] 与 [bandStartSec, bandEndSec] 是否相交。 */
export function timeBandIntersects(
    startSec: number,
    endSec: number,
    bandStartSec: number,
    bandEndSec: number,
): boolean {
    if (![startSec, endSec, bandStartSec, bandEndSec].every(Number.isFinite)) return false;
    const a0 = Math.min(startSec, endSec);
    const a1 = Math.max(startSec, endSec);
    const b0 = Math.min(bandStartSec, bandEndSec);
    const b1 = Math.max(bandStartSec, bandEndSec);
    return a1 >= b0 && a0 <= b1;
}

/** 音高区间 [low, high] 与 [bandLow, bandHigh] 是否相交（闭区间）。 */
export function pitchBandIntersects(
    lowPitch: number,
    highPitch: number,
    bandLow: number,
    bandHigh: number,
): boolean {
    if (![lowPitch, highPitch, bandLow, bandHigh].every(Number.isFinite)) return false;
    const a0 = Math.min(lowPitch, highPitch);
    const a1 = Math.max(lowPitch, highPitch);
    const b0 = Math.min(bandLow, bandHigh);
    const b1 = Math.max(bandLow, bandHigh);
    return a1 >= b0 && a0 <= b1;
}

/** 轨道行 [rowTop, rowTop+rowHeight] 与纵向区间是否相交。 */
export function rowBandIntersects(
    rowTopPx: number,
    rowHeightPx: number,
    bandTopPx: number,
    bandBottomPx: number,
): boolean {
    if (![rowTopPx, rowHeightPx, bandTopPx, bandBottomPx].every(Number.isFinite)) return false;
    const height = Math.max(0, rowHeightPx);
    const top = Math.min(bandTopPx, bandBottomPx);
    const bottom = Math.max(bandTopPx, bandBottomPx);
    return rowTopPx + height >= top && rowTopPx <= bottom;
}
