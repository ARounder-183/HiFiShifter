/**
 * 「保存 / 另存为」的对话框契约。
 *
 * 【为什么单独测】这两条入口共用同一个**全格式**保存对话框：不预设格式、不读取也不
 * 写入「上次保存格式」。用户上一次另存为 JSON 之后，下一次「另存为」仍然必须能选
 * HSHP 或 ZIP —— 这条回归只有 thunk 层能守住。
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { configureStore } from "@reduxjs/toolkit";

import reducer from "../sessionSlice";
import type { SessionState } from "../sessionSlice";
import { saveProjectRemote } from "./projectThunks";
import { webApi } from "../../../services/webviewApi";
import { settingsApi } from "../../../services/api/settings";
import { resetSaveProjectAsFailureForTests } from "../saveProjectAsNotice";

function makeStore(projectPatch: Partial<SessionState["project"]> = {}) {
    const base = configureStore({ reducer: { session: reducer } });
    const state = base.getState().session;
    return configureStore({
        reducer: { session: reducer },
        preloadedState: {
            session: {
                ...state,
                project: { ...state.project, ...projectPatch },
            },
        },
    });
}

beforeEach(() => {
    vi.spyOn(settingsApi, "saveUiSettings").mockResolvedValue({ ok: true } as never);
});

afterEach(() => {
    vi.restoreAllMocks();
    resetSaveProjectAsFailureForTests();
});

describe("saveProjectRemote", () => {
    it("没有路径时打开全格式对话框，格式交给所选路径的扩展名", async () => {
        const path = "D:/Projects/example-project.json";
        const pick = vi
            .spyOn(webApi, "pickProjectSavePath")
            .mockResolvedValue({ ok: true, canceled: false, path });
        const save = vi
            .spyOn(webApi, "saveProjectToPath")
            .mockResolvedValue({ ok: true, canceled: false, path });

        const store = makeStore();
        const result = await store.dispatch(saveProjectRemote()).unwrap();

        expect(result).toMatchObject({ ok: true, path });
        // 不传格式 = 后端列全部可保存格式；默认文件名仍是工程名 + .hshp。
        expect(pick).toHaveBeenCalledWith(undefined, "Untitled");
        expect(save).toHaveBeenCalledWith(path, "", false, undefined);
        expect(settingsApi.saveUiSettings).not.toHaveBeenCalled();
    });

    it("已有路径的「保存」直接写回，不打开对话框", async () => {
        const path = "D:/Projects/example-project.json";
        const pick = vi.spyOn(webApi, "pickProjectSavePath");
        const save = vi.spyOn(webApi, "saveProject").mockResolvedValue({ ok: true, path });

        const store = makeStore({ path });
        await store.dispatch(saveProjectRemote()).unwrap();

        expect(pick).not.toHaveBeenCalled();
        expect(save).toHaveBeenCalledWith("");
    });

    it("「另存为」即使已有路径也重新打开对话框，不被上一次的 JSON 锁死", async () => {
        const oldPath = "D:/Projects/example-project.json";
        const newPath = "D:/Projects/example-project.hshp";
        const pick = vi
            .spyOn(webApi, "pickProjectSavePath")
            .mockResolvedValue({ ok: true, canceled: false, path: newPath });
        const saveProject = vi.spyOn(webApi, "saveProject");
        const save = vi
            .spyOn(webApi, "saveProjectToPath")
            .mockResolvedValue({ ok: true, canceled: false, path: newPath });

        const store = makeStore({ path: oldPath, name: "example-project" });
        await store.dispatch(saveProjectRemote({ saveAs: true })).unwrap();

        expect(pick).toHaveBeenCalledWith(undefined, "example-project");
        expect(save).toHaveBeenCalledWith(newPath, "", false, undefined);
        expect(saveProject).not.toHaveBeenCalled();
    });

    it("取消对话框时不写文件，并区分「保存」与「另存为」", async () => {
        vi.spyOn(webApi, "pickProjectSavePath").mockResolvedValue({ ok: true, canceled: true });
        const save = vi.spyOn(webApi, "saveProjectToPath");

        const store = makeStore({
            path: "D:/Projects/example-project.json",
            name: "example-project",
        });
        const result = await store.dispatch(saveProjectRemote({ saveAs: true })).unwrap();

        expect(result).toEqual({ ok: true, canceled: true, saveAs: true });
        expect(store.getState().session.status).toBe("Save As canceled");
        expect(save).not.toHaveBeenCalled();
    });

    it("版本冲突作为结果返回，由 reducer 弹出确认框", async () => {
        const path = "D:/Projects/example-project.hshp";
        vi.spyOn(webApi, "pickProjectSavePath").mockResolvedValue({
            ok: true,
            canceled: false,
            path,
        });
        vi.spyOn(webApi, "saveProjectToPath").mockResolvedValue({
            ok: false,
            canceled: false,
            versionConflict: true,
            path,
            format: "hshp",
            existingVersion: 9,
            currentVersion: 7,
            existingIsNewer: true,
        });

        const store = makeStore();
        const result = (await store.dispatch(saveProjectRemote()).unwrap()) as {
            versionConflict?: boolean;
        };

        expect(result.versionConflict).toBe(true);
        expect(store.getState().session.saveVersionConflictDialog?.path).toBe(path);
    });
});
