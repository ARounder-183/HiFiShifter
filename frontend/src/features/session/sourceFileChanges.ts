import type { SourceFileChange, SourceFileMatchCandidate } from "../../services/api/timeline";
import { waveformMipmapStore } from "../../utils/waveformMipmapStore";

// 这些状态表示工程内容刚被替换/导入，需立即执行一次缺失媒体检测，
// 不依赖窗口 focus（例如启动时通过命令行打开工程时窗口可能一直保持聚焦）。
export const SOURCE_FILE_CHECK_TRIGGER_STATUSES = new Set([
    "Project opened",
    "Project imported",
    "VocalShifter project imported",
    "Reaper project imported",
    "Pasted VocalShifter clipboard data",
    "Pasted Reaper clipboard data",
]);

export type SourceFileChangeAction =
    "pending" | "processing" | "ignored" | "reloaded" | "replaced" | "failed";

export type SourceFileChangedItem = SourceFileChange & {
    action: SourceFileChangeAction;
    /** 重新加载成功后实际使用的新文件路径。 */
    reloadedPath?: string;
    /** 已修改文件是否已经尝试过“重新加载”。之后按钮转为“替换”。 */
    reloadAttempted?: boolean;
    /** 搜索得到的候选文件（哈希完全匹配项排在前面）。 */
    candidates?: SourceFileMatchCandidate[];
    /** 用户在候选列表中当前选中的路径。 */
    selectedCandidatePath?: string;
};

export function normalizeSourceFileChanges(rawChanges: SourceFileChange[]): SourceFileChange[] {
    const seen = new Set<string>();
    return rawChanges.filter((change) => {
        if (!change || typeof change.source_path !== "string" || !change.source_path.trim()) {
            return false;
        }
        if (change.change !== "deleted" && change.change !== "modified") return false;
        const key = `${change.source_path}::${change.change}`;
        if (seen.has(key)) return false;
        seen.add(key);
        return true;
    });
}

export function markMissingSourceFilesUnavailable(changes: SourceFileChange[]): void {
    for (const change of changes) {
        if (change.change === "deleted") {
            waveformMipmapStore.markUnavailable(change.source_path);
        }
    }
}

export function resetSourceFileItemToPending(item: SourceFileChangedItem): SourceFileChangedItem {
    return {
        ...item,
        action: "pending",
        reloadedPath: undefined,
        reloadAttempted: false,
    };
}

/** 若条目保留着候选列表但没有当前选择，则默认选回第一个候选。 */
export function defaultSelectedCandidatePath(item: SourceFileChangedItem): SourceFileChangedItem {
    if (item.selectedCandidatePath) return item;
    const first = item.candidates?.[0]?.path;
    return first ? { ...item, selectedCandidatePath: first } : item;
}

export function mergeLatestSourceFileChanges(
    items: SourceFileChangedItem[],
    rawChanges: SourceFileChange[],
): SourceFileChangedItem[] {
    const rawByClipId = new Map(rawChanges.map((change) => [change.clip_id, change]));
    const rawByPath = new Map(rawChanges.map((change) => [change.source_path, change]));
    const consumedClipIds = new Set<string>();

    const merged: SourceFileChangedItem[] = items.map((item) => {
        // 优先按 clip_id 匹配：即使替换后路径从 A 变为 B/C，也仍然属于同一项目。
        const latest =
            rawByClipId.get(item.clip_id) ??
            rawByPath.get(item.source_path) ??
            (item.reloadedPath ? rawByPath.get(item.reloadedPath) : undefined);
        if (!latest) return item;
        consumedClipIds.add(latest.clip_id);

        const handled = item.action === "reloaded" || item.action === "replaced";
        if (latest.change === "deleted") {
            if (item.action === "ignored") {
                return { ...item, change: "deleted", reloadedPath: undefined };
            }
            if (handled) {
                // 替换/重新加载后的文件又失效了：回到原始文件缺失状态。
                return resetSourceFileItemToPending({
                    ...item,
                    change: "deleted",
                });
            }
            return {
                ...item,
                change: "deleted",
                action: "pending",
            };
        }

        // latest.change === "modified"
        if (item.action === "ignored") {
            return { ...item, change: "modified", reloadedPath: undefined };
        }
        if (handled) {
            // 已处理文件再次被修改：重新变为未处理，重载指向**当前**路径。
            // 【为什么在 reset 之后再补路径】`resetSourceFileItemToPending` 会把
            // `reloadedPath` 清回 undefined：替换 A→B 后 B 再被修改时，若不补上
            // `latest.source_path`（= B），「重新加载」会回退到已不存在的 A 并必然
            // 失败。deleted 分支不补是有意的：文件已消失，重载本就该失败并引导替换。
            return {
                ...resetSourceFileItemToPending({ ...item, change: "modified" }),
                reloadedPath: latest.source_path,
            };
        }
        return {
            ...item,
            change: "modified",
        };
    });

    const knownPaths = new Set(
        merged.flatMap((item) => [item.source_path, item.reloadedPath].filter(Boolean) as string[]),
    );
    for (const change of rawChanges) {
        if (consumedClipIds.has(change.clip_id) || knownPaths.has(change.source_path)) {
            continue;
        }
        merged.push({ ...change, action: "pending" as const });
        knownPaths.add(change.source_path);
    }

    return merged;
}
