/**
 * 「打开日志文件夹」的结果 → 该给用户看什么。
 *
 * 【要钉死什么】插件里点这个菜单曾经只弹一段**不可选中、不可复制**的路径文本，
 * 而它恰恰是用户最需要交给我们的时候。这里把"什么时候必须把路径摆出来"钉住。
 */
import { expect, test } from "vitest";

import { logFolderNotice } from "./logFolderNotice";

const PATH = String.raw`C:\home\someone\AppData\Local\com.arounder.hifishifter\logs`;
const FILE = `${PATH}\\plugin-vst3-reaper.log`;

test("a failure reports the backend detail", () => {
    expect(logFolderNotice({ ok: false, error: "boom" }, true)).toEqual({
        kind: "error",
        detail: "boom",
    });
});

test("the standalone app stays silent once the folder opens", () => {
    // 独立 App 的 `open_log_folder` 不带 `opened`：`ok` 即已打开。
    expect(logFolderNotice({ ok: true, path: PATH }, false)).toEqual({ kind: "none" });
});

test("the plugin stays silent when the file manager really opened", () => {
    expect(logFolderNotice({ ok: true, path: PATH, file: FILE, opened: true }, true)).toEqual({
        kind: "none",
    });
});

test("the plugin hands over the path when it could not open the file manager", () => {
    expect(logFolderNotice({ ok: true, path: PATH, file: FILE, opened: false }, true)).toEqual({
        kind: "path",
        // 优先给文件路径：用户想复制给开发者的往往是 plugin-<format>-<host>.log 本身。
        path: FILE,
    });
});

test("the directory is used when no file path is reported", () => {
    expect(logFolderNotice({ ok: true, path: PATH, opened: false }, true)).toEqual({
        kind: "path",
        path: PATH,
    });
});

test("nothing is shown when there is no path to show", () => {
    expect(logFolderNotice({ ok: true, opened: false }, true)).toEqual({ kind: "none" });
});

/*
 * 移动端：独立 App 也可能"打不开文件夹"。
 *
 * 【为什么这条必须存在】`open_log_folder` 在 Android/iOS 上**不尝试**打开文件
 * 管理器（应用私有目录打不开，Android 11 起连 `Android/data` 都被隐藏），
 * 而是返回 `opened: false` + 路径。判定不能写成"独立 App 就一定静默" ——
 * 那会让用户点完菜单什么都没看到，而路径正是他要复制给我们的东西。
 */
test("the standalone app hands over the path when it could not open the folder", () => {
    expect(logFolderNotice({ ok: true, path: PATH, file: FILE, opened: false }, false)).toEqual({
        kind: "path",
        path: FILE,
    });
});

/*
 * 日志功能本身关着（档位「无」）：路径照给，但必须先说清"里面不会有东西"。
 *
 * 【为什么这条重要】目录存在不等于里面有日志。只显示路径 = 让用户去一个
 * 空文件夹里找一个永远不会出现的文件。
 */
test("a disabled file log reports the reason instead of pretending", () => {
    expect(
        logFolderNotice(
            { ok: true, path: PATH, file: FILE, opened: false, fileEnabled: false },
            false,
        ),
    ).toEqual({ kind: "disabled", path: FILE });
});

test("an enabled file log keeps the plain path notice", () => {
    expect(
        logFolderNotice(
            { ok: true, path: PATH, file: FILE, opened: false, fileEnabled: true },
            false,
        ),
    ).toEqual({ kind: "path", path: FILE });
});
