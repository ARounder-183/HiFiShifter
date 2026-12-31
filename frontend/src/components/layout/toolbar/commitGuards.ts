/** Numeric commit guard shared by focusable transport fields. */
export function numericCommitChanged(current: number, next: number, epsilon = 1e-9): boolean {
    return Number.isFinite(current) && Number.isFinite(next) && Math.abs(next - current) > epsilon;
}
