// 工程与历史命令：插件参数面板使用参数历史，宿主clip几何不由本地快照撤销。
import { createAsyncThunk } from "@reduxjs/toolkit";
import { getPluginHost } from "../../../services/pluginHost";
import type { TimelineState } from "../../../types/api";
import { webApi } from "../../../services/webviewApi";
import type { ProjectSaveFormat } from "../../../services/api/project";
import { coreApi } from "../../../services/api/core";
import type { SessionState } from "../sessionSlice";
import { notifyHistoryJump } from "../historyJump";
import { publishSaveProjectAsFailure } from "../saveProjectAsNotice";

export interface ProjectVersionConfirmation {
    ok: true;
    canceled: false;
    projectVersionTooNew: true;
    path: string;
    projectFileVersion: number;
    currentProjectFileVersion: number;
}

/** 保存/另存为目标已存在版本不一致的工程文件时，后端返回的冲突信号。 */
export interface SaveVersionConflict {
    ok: false;
    canceled: false;
    versionConflict: true;
    path: string;
    format?: ProjectSaveFormat;
    existingVersion: number;
    currentVersion: number;
    existingIsNewer: boolean;
}

export type SaveProjectResponse = SaveVersionConflict | Record<string, unknown>;

/*
 * 三个历史跳转入口都先走 `notifyHistoryJump()`：否决在途的多步骤导入（目录导入的
 * 逐文件循环会持续数秒，而跳转会把时间线整体换成另一份快照 —— 循环若继续往已经
 * 消失的 trackId 上导 clip，后端 `add_clip` 会凭空造出一条 "Track"，撤销栈就此被
 * 写坏），并通知 UI 复位那些"描述旧时间线"的瞬时状态（音高分析进度）。详见该函数。
 */
export const undoRemote = createAsyncThunk(
    "session/undoRemote",
    async (options?: { parametersOnly?: boolean }) => {
        await notifyHistoryJump();
        const plugin = getPluginHost();
        if (options?.parametersOnly && plugin)
            return plugin.invoke<TimelineState>("undo_parameter_edit", {});
        return webApi.undoTimeline();
    },
);

export const redoRemote = createAsyncThunk(
    "session/redoRemote",
    async (options?: { parametersOnly?: boolean }) => {
        await notifyHistoryJump();
        const plugin = getPluginHost();
        if (options?.parametersOnly && plugin)
            return plugin.invoke<TimelineState>("redo_parameter_edit", {});
        return webApi.redoTimeline();
    },
);

/**
 * 跳到「操作记录」中的第 `position` 个状态（窗口双击条目 / 点击跳转按钮）。
 *
 * 与撤销/重做共用后端入口：越界或原地不动时后端回 `ok = false`，前端静默
 * 跳过（不套用任何快照，界面零变化）。
 */
export const setHistoryPositionRemote = createAsyncThunk(
    "session/setHistoryPositionRemote",
    async (position: number) => {
        await notifyHistoryJump();
        return webApi.setHistoryPosition(position);
    },
);

/** 新建工程的初始轨道（Main）为灰色：后端 TimelineState::default 直接
 * 创建灰色初始轨道（见 backend state.rs），此处无需再覆盖快照。 */
export const newProjectRemote = createAsyncThunk("session/newProjectRemote", async () => {
    // 新建工程前先取消旧工程的后台预渲染，避免旧渲染继续占用资源。
    await coreApi.cancelBackgroundRender();
    // 历史即将被清空：在途的目录导入循环没有继续的意义。
    await notifyHistoryJump();
    return webApi.newProject();
});

export const openProjectFromDialog = createAsyncThunk(
    "session/openProjectFromDialog",
    async (_, { rejectWithValue }) => {
        const picked = await webApi.openProjectDialog();
        if (!picked.ok) return rejectWithValue("open_project_dialog_failed");
        if (picked.canceled || !picked.path) {
            return { ok: true, canceled: true } as const;
        }
        // 打开新工程前先取消旧工程的后台预渲染。
        await coreApi.cancelBackgroundRender();
        // 历史即将被清空：在途的目录导入循环没有继续的意义（放在确认打开之后，
        // 用户取消对话框时不该打断仍在跑的导入）。
        await notifyHistoryJump();
        const timeline = await webApi.openProject(picked.path);
        if (timeline.project_version_too_new) {
            return {
                ok: true,
                canceled: false,
                projectVersionTooNew: true,
                path: picked.path,
                projectFileVersion: timeline.project_file_version ?? 0,
                currentProjectFileVersion: timeline.current_project_file_version ?? 0,
            } satisfies ProjectVersionConfirmation;
        }
        return { ok: true, canceled: false, timeline } as const;
    },
);

export const openProjectFromPath = createAsyncThunk(
    "session/openProjectFromPath",
    async (projectPath: string) => {
        await coreApi.cancelBackgroundRender();
        // 历史即将被清空：在途的目录导入循环没有继续的意义。
        await notifyHistoryJump();
        const timeline = await webApi.openProject(projectPath);
        if (timeline.project_version_too_new) {
            return {
                ok: true,
                canceled: false,
                projectVersionTooNew: true,
                path: projectPath,
                projectFileVersion: timeline.project_file_version ?? 0,
                currentProjectFileVersion: timeline.current_project_file_version ?? 0,
            } satisfies ProjectVersionConfirmation;
        }
        return timeline;
    },
);

/** 用户在版本警告对话框中确认“继续尝试加载”后的强制打开。 */
export const openProjectFromPathForced = createAsyncThunk(
    "session/openProjectFromPathForced",
    async (projectPath: string) => {
        await coreApi.cancelBackgroundRender();
        await notifyHistoryJump();
        return webApi.openProject(projectPath, true);
    },
);

/**
 * 「保存」：已有路径时直接写回原文件；没有路径时退化为首次「另存为」。
 *
 * `saveAs: true` 强制重新选路径（菜单 / 快捷键的「另存为」）。
 *
 * 【为什么保存 / 另存为共用全格式对话框】上一次另存为选择了 JSON，不代表下一次
 * 还想存 JSON —— 格式是**这一次**写文件时决定的属性，不是跨会话的用户偏好。
 * 原生对话框列出全部可保存格式；具体格式由最终路径的扩展名决定（Windows 上还能
 * 在过滤器下拉里切换）。macOS 的 NSSavePanel 没有格式下拉，但 rfd 会把所有过滤器
 * 的扩展名合并进 allowedFileTypes，因此 `.hshp` / `.json` / `.zip` 都仍可输入。
 */
export const saveProjectRemote = createAsyncThunk(
    "session/saveProjectRemote",
    async (options: { readonly saveAs?: boolean } | undefined, { rejectWithValue, getState }) => {
        const state = getState() as { session: SessionState };
        const hasPath = Boolean(state?.session?.project?.path);
        const notesMarkdown = String(state?.session?.project?.notesMarkdown ?? "");
        const saveAs = options?.saveAs === true;

        if (saveAs || !hasPath) {
            // 「保存」在还没有路径时就是首次另存；两者都重新问路径。
            const defaultName = String(state?.session?.project?.name ?? "").trim() || "Untitled";
            const picked = await webApi.pickProjectSavePath(undefined, defaultName);
            if (!picked?.ok) {
                const code = picked?.error ?? "save_project_as_failed";
                publishSaveProjectAsFailure(code);
                return rejectWithValue(code);
            }
            if (picked.canceled || !picked.path) {
                return { ok: true, canceled: true, saveAs } as const;
            }
            const res: SaveProjectResponse = await webApi.saveProjectToPath(
                picked.path,
                notesMarkdown,
                false,
                undefined,
            );
            // 目标已存在版本不一致的工程文件：作为 fulfilled 返回，由 reducer 弹出确认框。
            if (res && (res as SaveVersionConflict).versionConflict) {
                return res as SaveVersionConflict;
            }
            if (!res || (res as { ok?: boolean }).ok === false) {
                const code = (res as { error?: string })?.error ?? "save_project_failed";
                publishSaveProjectAsFailure(code);
                return rejectWithValue(code);
            }
            return res;
        }

        const res: SaveProjectResponse = await webApi.saveProject(notesMarkdown);
        // 目标已存在版本不一致的工程文件：作为 fulfilled 返回，由 reducer 弹出确认框。
        if (res && (res as SaveVersionConflict).versionConflict) {
            return res as SaveVersionConflict;
        }
        if (!res || (res as { ok?: boolean }).ok === false) {
            return rejectWithValue((res as { error?: string })?.error ?? "save_project_failed");
        }
        return res;
    },
);

/**
 * 按指定格式另存：单一过滤器选路径 → 写文件。
 *
 * 【为什么只留给「另存为其他格式」】格式已经在菜单项里一次选定，原生对话框只负责
 * 路径。macOS 的 NSSavePanel 不提供可选的文件类型 ComboBox；把格式选择留在原生
 * 对话框里等于让用户去猜扩展名。普通「保存 / 另存为」走全格式对话框（见上）。
 *
 * 【失败提示】错误码统一发布到 `saveProjectAsFailure` 总线，由状态栏翻译成可读文案；
 * 调用点不需要各自 catch（键盘通道尤其容易漏）。
 */
export const saveProjectAsFormat = createAsyncThunk(
    "session/saveProjectAsFormat",
    async (format: ProjectSaveFormat, { dispatch, getState, rejectWithValue }) => {
        const state = getState() as { session: SessionState };
        const defaultName = String(state?.session?.project?.name ?? "").trim() || "Untitled";
        const picked = await webApi.pickProjectSavePath(format, defaultName);
        if (!picked?.ok) {
            const code = picked?.error ?? "save_project_as_failed";
            publishSaveProjectAsFailure(code);
            return rejectWithValue(code);
        }
        if (picked.canceled || !picked.path) {
            return { ok: true, canceled: true } as const;
        }
        try {
            return (await dispatch(
                saveProjectToPathRemote({ path: picked.path, format, force: false }),
            ).unwrap()) as SaveProjectResponse;
        } catch (reason) {
            const code = typeof reason === "string" ? reason : "save_project_as_failed";
            publishSaveProjectAsFailure(code);
            return rejectWithValue(code);
        }
    },
);

/** 用户在"覆盖版本不一致工程文件"对话框中确认"继续保存"后的强制保存。 */
type SaveProjectToPathArg =
    | string
    | {
          readonly path: string;
          readonly format?: ProjectSaveFormat;
          readonly force?: boolean;
      };

export const saveProjectToPathRemote = createAsyncThunk(
    "session/saveProjectToPathRemote",
    async (arg: SaveProjectToPathArg, { rejectWithValue, getState }) => {
        const state = getState() as { session: SessionState };
        const notesMarkdown = String(state?.session?.project?.notesMarkdown ?? "");
        const path = typeof arg === "string" ? arg : arg.path;
        const format = typeof arg === "string" ? undefined : arg.format;
        const force = typeof arg === "string" ? true : (arg.force ?? true);
        const res: SaveProjectResponse = await webApi.saveProjectToPath(
            path,
            notesMarkdown,
            force,
            format,
        );
        // 版本冲突在协议里是 `ok: false`，但它**不是失败**：目标已存在且版本不同，
        // 需要由 reducer 弹出确认框。先于通用失败分支返回，否则确认链路永远走不到。
        if (res && (res as SaveVersionConflict).versionConflict) {
            return res as SaveVersionConflict;
        }
        if (!res || (res as { ok?: boolean }).ok === false) {
            return rejectWithValue((res as { error?: string })?.error ?? "save_project_failed");
        }
        return res;
    },
);

/**
 * 设置当前工程「保存时是否一并写出 UNDO 操作记录数据」（工程级开关）。
 *
 * 与全局「新建工程默认值」相互独立；打开工程时总是尝试读取 UNDO 数据。
 */
export const setProjectSaveUndoHistoryRemote = createAsyncThunk(
    "session/setProjectSaveUndoHistoryRemote",
    async (enabled: boolean, { rejectWithValue }) => {
        const res = await webApi.setProjectSaveUndoHistory(enabled);
        if (!res || res.ok === false) {
            return rejectWithValue("set_project_save_undo_history_failed");
        }
        return res;
    },
);

export const setProjectBaseScaleRemote = createAsyncThunk(
    "session/setProjectBaseScaleRemote",
    async (baseScale: string, { rejectWithValue }) => {
        const res = await webApi.setProjectBaseScale(baseScale);
        if (!res || res.ok === false) {
            return rejectWithValue("set_project_base_scale_failed");
        }
        return res;
    },
);

export const setProjectCustomScaleRemote = createAsyncThunk(
    "session/setProjectCustomScaleRemote",
    async (customScale: { id: string; name: string; notes: number[] }, { rejectWithValue }) => {
        const res = await webApi.setProjectCustomScale(customScale);
        if (!res || res.ok === false) {
            return rejectWithValue("set_project_custom_scale_failed");
        }
        return res;
    },
);

export const setProjectTimelineSettingsRemote = createAsyncThunk(
    "session/setProjectTimelineSettingsRemote",
    async (
        payload: { beatsPerBar: number; timeSignatureDenominator?: number; gridSize: string },
        { rejectWithValue },
    ) => {
        const res = await webApi.setProjectTimelineSettings(
            payload.beatsPerBar,
            payload.timeSignatureDenominator ?? 4,
            payload.gridSize,
        );
        if (!res || res.ok === false) {
            return rejectWithValue("set_project_timeline_settings_failed");
        }
        return res;
    },
);

export const setProjectStretchSettingsRemote = createAsyncThunk(
    "session/setProjectStretchSettingsRemote",
    async (
        payload: {
            stretchAlgorithmOverride?: "linear" | "signalsmith" | "soundtouch" | null;
            hifiganMelStretchOverride?: boolean | null;
        },
        { rejectWithValue },
    ) => {
        const res = await webApi.setProjectStretchSettings(payload);
        if (!res || res.ok === false) {
            return rejectWithValue("set_project_stretch_settings_failed");
        }
        return res;
    },
);

export const openVocalShifterFromDialog = createAsyncThunk(
    "session/openVocalShifterFromDialog",
    async (_, { rejectWithValue, getState }) => {
        const picked = await webApi.openVocalShifterDialog();
        if (!picked.ok) return rejectWithValue("open_vocalshifter_dialog_failed");
        if (picked.canceled || !picked.path) {
            return { ok: true, canceled: true } as const;
        }
        // 必须在发起导入前捕获现有 clip id 集合：await 期间其他 thunk 的
        // fulfilled 可能已把新 clip 写进 state，事后取差集会得到空集，
        // 后续选中/交叉淡化步骤全部静默失效。
        const beforeClipIds = new Set(
            (getState() as { session: SessionState }).session.clips.map((c) => c.id),
        );
        const result = await webApi.importVocalShifterProject(picked.path);
        if (!result?.ok) {
            return rejectWithValue(result?.error ?? "import_vocalshifter_failed");
        }
        const clips = (result as { clips?: Array<{ id?: string }> }).clips ?? [];
        const newClipIds = clips
            .map((c) => c.id)
            .filter((id): id is string => !!id && !beforeClipIds.has(id));
        return {
            ok: true,
            canceled: false,
            timeline: result,
            skippedFiles: result.skipped_files as string[] | undefined,
            newClipIds,
        } as const;
    },
);

export const openVocalShifterFromPath = createAsyncThunk(
    "session/openVocalShifterFromPath",
    async (vspPath: string, { rejectWithValue, getState }) => {
        // 必须在发起导入前捕获现有 clip id 集合（与 Dialog 变体同契约）：
        // await 期间其他 thunk 的 fulfilled 可能已把新 clip 写进 state，
        // 事后取差集会漏掉真正新增的 clip。
        const beforeClipIds = new Set(
            (getState() as { session: SessionState }).session.clips.map((c) => c.id),
        );
        const result = await webApi.importVocalShifterProject(vspPath);
        if (!result?.ok) {
            return rejectWithValue(result?.error ?? "import_vocalshifter_failed");
        }
        const clips = (result as { clips?: Array<{ id?: string }> }).clips ?? [];
        const newClipIds = clips
            .map((c) => c.id)
            .filter((id): id is string => !!id && !beforeClipIds.has(id));
        return {
            ok: true,
            canceled: false,
            timeline: result,
            skippedFiles: result.skipped_files as string[] | undefined,
            newClipIds,
        } as const;
    },
);

export const pickProjectToImport = createAsyncThunk(
    "session/pickProjectToImport",
    async (_, { rejectWithValue }) => {
        const picked = await webApi.importProjectDialog();
        if (!picked.ok) return rejectWithValue("import_project_dialog_failed");
        if (picked.canceled || !picked.path) {
            return { ok: true, canceled: true } as const;
        }
        return { ok: true, canceled: false, path: picked.path } as const;
    },
);

export const importProjectFromPath = createAsyncThunk(
    "session/importProjectFromPath",
    async (
        payload: {
            projectPath: string;
            placeAtPlayhead?: boolean;
            importTempoMap?: boolean;
        },
        { rejectWithValue, getState },
    ) => {
        // 必须在发起导入前捕获（理由同上）
        const beforeClipIds = new Set(
            (getState() as { session: SessionState }).session.clips.map((c) => c.id),
        );
        const result = await webApi.importProject(payload);
        if (!result?.ok) {
            return rejectWithValue(result?.error ?? "import_project_failed");
        }
        const newClipIds = ((result as { clips?: Array<{ id?: string }> }).clips ?? [])
            .map((c) => c.id)
            .filter((id): id is string => !!id && !beforeClipIds.has(id));
        return {
            ok: true,
            canceled: false,
            timeline: result,
            newClipIds,
            sourceProject: (result as { sourceProject?: string }).sourceProject,
            importedTrackCount: (result as { importedTrackCount?: number }).importedTrackCount,
            importedClipCount: (result as { importedClipCount?: number }).importedClipCount,
            tempoMapImported: (result as { tempoMapImported?: boolean }).tempoMapImported,
            tempoMapSkipped: (result as { tempoMapSkipped?: boolean }).tempoMapSkipped,
        } as const;
    },
);

export const openReaperFromDialog = createAsyncThunk(
    "session/openReaperFromDialog",
    async (_, { rejectWithValue, getState }) => {
        const picked = await webApi.openReaperDialog();
        if (!picked.ok) return rejectWithValue("open_reaper_dialog_failed");
        if (picked.canceled || !picked.path) {
            return { ok: true, canceled: true } as const;
        }
        // 必须在发起导入前捕获（理由同上）
        const beforeClipIds = new Set(
            (getState() as { session: SessionState }).session.clips.map((c) => c.id),
        );
        const result = await webApi.importReaperProject(picked.path);
        if (!result?.ok) {
            return rejectWithValue(result?.error ?? "import_reaper_failed");
        }
        const clips = (result as { clips?: Array<{ id?: string }> }).clips ?? [];
        const newClipIds = clips
            .map((c) => c.id)
            .filter((id): id is string => !!id && !beforeClipIds.has(id));
        return {
            ok: true,
            canceled: false,
            timeline: result,
            skippedFiles: result.skipped_files as string[] | undefined,
            newClipIds,
        } as const;
    },
);

export const openReaperFromPath = createAsyncThunk(
    "session/openReaperFromPath",
    async (rppPath: string, { rejectWithValue, getState }) => {
        // 必须在发起导入前捕获现有 clip id 集合（与 Dialog 变体同契约）：
        // await 期间其他 thunk 的 fulfilled 可能已把新 clip 写进 state，
        // 事后取差集会漏掉真正新增的 clip。
        const beforeClipIds = new Set(
            (getState() as { session: SessionState }).session.clips.map((c) => c.id),
        );
        const result = await webApi.importReaperProject(rppPath);
        if (!result?.ok) {
            return rejectWithValue(result?.error ?? "import_reaper_failed");
        }
        const clips = (result as { clips?: Array<{ id?: string }> }).clips ?? [];
        const newClipIds = clips
            .map((c) => c.id)
            .filter((id): id is string => !!id && !beforeClipIds.has(id));
        return {
            ok: true,
            canceled: false,
            timeline: result,
            skippedFiles: result.skipped_files as string[] | undefined,
            newClipIds,
        } as const;
    },
);
