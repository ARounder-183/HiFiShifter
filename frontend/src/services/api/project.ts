import type { TimelineResult } from "../../types/api";
import type { StretchAlgorithmOption } from "./settings";

import { invoke } from "../invoke";

/**
 * 工程保存格式。
 *
 * 「另存为其他格式」在应用内先选定格式，原生对话框只负责路径；普通「保存 / 另存为」
 * 不预先限定格式，最终格式由用户输入的文件名（扩展名）决定。
 */
export type ProjectSaveFormat = "hshp" | "json" | "zip";

/** 保存类命令的返回体：目标已存在版本不一致工程时携带冲突信号，其余字段未定形。 */
type SaveProjectResult =
    | {
          ok: false;
          canceled: false;
          versionConflict: true;
          path: string;
          format?: ProjectSaveFormat;
          existingVersion: number;
          currentVersion: number;
          existingIsNewer: boolean;
      }
    | Record<string, unknown>;

export interface AutoBackupSettings {
    saveOnSaveEnabled: boolean;
    timedBackupEnabled: boolean;
    timedBackupIntervalSec: number;
    timedBackupPathTemplate: string;
}

export const projectApi = {
    consumeStartupProjectPath: () =>
        invoke<{ ok: boolean; path?: string | null }>("consume_startup_project_path"),

    /**
     * 告诉 Rust：前端已经注册好 hs:external-project-open 监听。
     * 只有 ready 之后，macOS LaunchServices 的 Opened 事件才直接 emit；
     * 此前的路径会留在 pending，等 consume 一次性取走，避免冷启动竞态。
     */
    markFrontendReady: () => invoke<{ ok: boolean }>("mark_frontend_ready"),

    // Project meta
    getProjectMeta: () =>
        invoke<{
            name: string;
            path?: string | null;
            dirty: boolean;
            recent: string[];
            notes_markdown?: string;
            base_scale?: string;
            use_custom_scale?: boolean;
            custom_scale?: {
                id: string;
                name: string;
                notes: number[];
            } | null;
            beats_per_bar?: number;
            grid_size?: string;
            stretch_algorithm_override?: StretchAlgorithmOption | null;
            hifigan_mel_stretch_override?: boolean | null;
        }>("get_project_meta"),

    /**
     * 设置当前工程「保存时是否一并写出 UNDO 操作记录数据」（工程级开关）。
     *
     * 全局设置（`saveUndoHistoryByDefault`）只决定新工程的初值；打开工程时
     * 总是尝试读取 UNDO 数据。
     */
    setProjectSaveUndoHistory: (enabled: boolean) =>
        invoke<{
            ok: boolean;
            project?: {
                save_undo_history?: boolean;
                dirty?: boolean;
            };
        }>("set_project_save_undo_history", enabled),

    setProjectBaseScale: (baseScale: string) =>
        invoke<{
            ok: boolean;
            project?: {
                base_scale?: string;
                use_custom_scale?: boolean;
                custom_scale?: {
                    id: string;
                    name: string;
                    notes: number[];
                } | null;
            };
        }>("set_project_base_scale", baseScale),

    setProjectCustomScale: (customScale: { id: string; name: string; notes: number[] }) =>
        invoke<{ ok: boolean; project?: { custom_scale?: unknown; use_custom_scale?: boolean } }>(
            "set_project_custom_scale",
            customScale,
        ),

    setProjectTimelineSettings: (
        beatsPerBar: number,
        timeSignatureDenominator: number,
        gridSize: string,
    ) =>
        invoke<{
            ok: boolean;
            project?: {
                beats_per_bar?: number;
                time_signature_denominator?: number;
                grid_size?: string;
                dirty?: boolean;
            };
        }>("set_project_timeline_settings", beatsPerBar, timeSignatureDenominator, gridSize),

    setProjectStretchSettings: (payload: {
        stretchAlgorithmOverride?: StretchAlgorithmOption | null;
        hifiganMelStretchOverride?: boolean | null;
    }) =>
        invoke<{
            ok: boolean;
            project?: {
                stretch_algorithm_override?: StretchAlgorithmOption | null;
                hifigan_mel_stretch_override?: boolean | null;
                dirty?: boolean;
            };
        }>(
            "set_project_stretch_settings",
            payload.stretchAlgorithmOverride ?? null,
            payload.hifiganMelStretchOverride ?? null,
        ),

    newProject: () => invoke<TimelineResult>("new_project"),

    /**
     * 写入记事本内容：后端把它登记为撤销操作。连续写入在后端按**历史结构**
     * 合并（前沿一步本身就是「编辑记事本」则并入，直到其它操作介入），
     * 不依赖前端任何开窗/收尾时序。
     */
    setProjectNotes: (notesMarkdown: string) =>
        invoke<{ ok: boolean; project?: { notes_markdown?: string } }>(
            "set_project_notes",
            notesMarkdown,
        ),

    openProjectDialog: () =>
        invoke<{ ok: boolean; canceled?: boolean; path?: string }>("open_project_dialog"),

    openProject: (projectPath: string, force?: boolean) =>
        invoke<TimelineResult>("open_project", projectPath, force),

    /**
     * 列出**工程库**（移动端「打开工程」的入口）。
     *
     * 【为什么需要它】移动端的「保存 / 打开」此前不对称：保存写死到一个固定
     * 目录，打开却要用户自己走 SAF 找一个 `.hshp`。用户看不到那个目录，于是
     * 「我保存的工程去哪了」与「我该打开哪个文件」都回答不了。库把它变成
     * 一个列表：保存进库、打开看库。SAF 保留给「从设备导入…」。
     */
    listProjects: () =>
        invoke<{
            ok: boolean;
            dir?: string;
            error?: string;
            projects?: Array<{
                path: string;
                name: string;
                modifiedAtMs: number;
                sizeBytes: number;
                isCurrent: boolean;
            }>;
        }>("list_projects"),

    saveProject: (notesMarkdown?: string) =>
        invoke<SaveProjectResult>("save_project", notesMarkdown),

    saveProjectAs: (notesMarkdown?: string, format?: ProjectSaveFormat) =>
        invoke<SaveProjectResult>("save_project_as", notesMarkdown, format),

    /**
     * 打开原生保存对话框。
     *
     * `format` 缺省 = 列表包含全部可保存格式（普通保存 / 另存为）；给出时只带该格式的
     * 单一过滤器（另存为其他格式）。返回值只有路径，具体格式由路径扩展名决定。
     */
    pickProjectSavePath: (format?: ProjectSaveFormat, defaultName?: string) =>
        invoke<{ ok: boolean; canceled?: boolean; path?: string; error?: string }>(
            "pick_project_save_path",
            format,
            defaultName,
        ),

    /**
     * 保存到指定路径；`force=true` 表示用户已在"版本不一致覆盖"对话框中确认。
     * 目标已存在版本不一致的工程文件（且未 force）时返回 versionConflict 信号。
     */
    saveProjectToPath: (
        projectPath: string,
        notesMarkdown?: string,
        force?: boolean,
        format?: ProjectSaveFormat,
    ) =>
        invoke<SaveProjectResult>(
            "save_project_to_path",
            projectPath,
            notesMarkdown,
            force,
            format,
        ),

    getAutoBackupSettings: () => invoke<AutoBackupSettings>("get_auto_backup_settings"),

    saveAutoBackupSettings: (settings: AutoBackupSettings) =>
        invoke<{ ok: boolean; settings?: AutoBackupSettings }>(
            "save_auto_backup_settings",
            settings,
        ),

    runTimedAutoBackup: (pathTemplate: string) =>
        invoke<{ ok: boolean; path?: string; formatFallbackApplied?: boolean; error?: string }>(
            "run_timed_auto_backup",
            pathTemplate,
        ),

    openVocalShifterDialog: () =>
        invoke<{ ok: boolean; canceled?: boolean; path?: string }>("open_vocalshifter_dialog"),

    importVocalShifterProject: (vspPath: string) =>
        invoke<TimelineResult & { error?: string; skipped_files?: string[] }>(
            "import_vocalshifter_project",
            vspPath,
        ),

    openReaperDialog: () =>
        invoke<{ ok: boolean; canceled?: boolean; path?: string }>("open_reaper_dialog"),

    importReaperProject: (rppPath: string) =>
        invoke<TimelineResult & { error?: string; skipped_files?: string[] }>(
            "import_reaper_project",
            rppPath,
        ),

    importProjectDialog: () =>
        invoke<{ ok: boolean; canceled?: boolean; path?: string }>("import_project_dialog"),

    importProject: (payload: {
        projectPath: string;
        placeAtPlayhead?: boolean;
        importTempoMap?: boolean;
    }) =>
        invoke<
            TimelineResult & {
                error?: string;
                empty?: boolean;
                sourceProject?: string;
                importedTrackCount?: number;
                importedClipCount?: number;
                tempoMapImported?: boolean;
                tempoMapSkipped?: boolean;
            }
        >("import_project", payload.projectPath, payload.placeAtPlayhead, payload.importTempoMap),
};
