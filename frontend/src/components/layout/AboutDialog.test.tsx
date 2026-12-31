/**
 * 关于对话框在两种形态下的行为差异。
 *
 * 【要钉死什么】插件跑在宿主进程里，WebView2 会取消一切指向外部域的导航，也没有
 * 任何打开 URL 的原生通道 —— 于是 `openExternal` 在插件里**静默什么都不做**。
 * 一个点了没反应的按钮比一个被明确替换掉的按钮更糟：用户会以为对话框坏了。
 *
 * 数据本来就是齐的（`get_about_info` 与独立 App 逐字段同形），所以插件里改成
 * "复制链接"；同时 commit 必须变成**可选中**的文本 —— 全站默认 `user-select: none`。
 */
// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { I18nProvider } from "../../i18n/I18nProvider";
import { enUS } from "../../i18n/en-US";
import { AppThemeProvider } from "../../theme/AppThemeProvider";
import { AboutDialog } from "./AboutDialog";

vi.mock("../../services/api/core", async () => {
    const actual =
        await vi.importActual<typeof import("../../services/api/core")>("../../services/api/core");
    return {
        ...actual,
        coreApi: {
            ...actual.coreApi,
            getAboutInfo: vi.fn(async () => ({
                version: "1.2.3",
                commit: "0123456789abcdef0123456789abcdef01234567",
                commitShort: "0123456789a",
                dirty: false,
                repoUrl: "https://github.com/example/repo",
            })),
        },
    };
});

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const ABOUT = {
    version: "1.2.3",
    commit: "0123456789abcdef0123456789abcdef01234567",
    commitShort: "0123456789a",
    dirty: false,
    repoUrl: "https://github.com/example/repo",
};

let container: HTMLDivElement;
let root: Root;
let writeText: ReturnType<typeof vi.fn>;

beforeEach(async () => {
    /*
     * 【为什么每条用例都重装默认回执】本文件有一条用例会 `vi.spyOn(getAboutInfo)`
     * 造一个"没有 commit"的回执，而 `afterEach` 的 `vi.restoreAllMocks()` 对
     * **模块 mock 上的 vi.fn** 只还原实现、不保证回到工厂里那份 async 回执。
     * 于是下一条用例可能拿到 undefined / 缺字段的 AboutInfo，渲染成"没有按钮"。
     * 在 beforeEach 里显式装一次，用例之间就只依赖自己声明的状态。
     */
    const core = await import("../../services/api/core");
    vi.mocked(core.coreApi.getAboutInfo).mockResolvedValue({ ...ABOUT });
    localStorage.setItem("hifishifter.locale", "en-US");
    vi.spyOn(console, "error").mockImplementation(() => undefined);
    writeText = vi.fn().mockResolvedValue(undefined);
    Object.assign(navigator, { clipboard: { writeText } });
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
});

afterEach(() => {
    act(() => root.unmount());
    container.remove();
    document.body.innerHTML = "";
    localStorage.removeItem("hifishifter.locale");
    delete window.__HFS_PLUGIN_BOOTSTRAP__;
    vi.restoreAllMocks();
});

async function render() {
    await act(async () =>
        root.render(
            <AppThemeProvider>
                <I18nProvider>
                    <AboutDialog open onOpenChange={() => undefined} />
                </I18nProvider>
            </AppThemeProvider>,
        ),
    );
}

function buttonNamed(label: string): HTMLButtonElement | undefined {
    return Array.from(document.querySelectorAll("button")).find((b) =>
        b.textContent?.includes(label),
    );
}

test("standalone offers the repository link and the commit permalink", async () => {
    await render();
    expect(buttonNamed(enUS.about_open_repo)).toBeTruthy();
    // 独立 App 里 commit 是可点击的链接，不是"复制"按钮。
    expect(buttonNamed(enUS.about_copy_commit_link)).toBeUndefined();
});

test("plugin replaces the dead link with a copy action", async () => {
    window.__HFS_PLUGIN_BOOTSTRAP__ = { version: 1, viewId: "about" };
    await render();

    // 打开仓库的按钮在插件里必须是"复制"，不能是点了没反应的链接。
    expect(buttonNamed(enUS.about_open_repo)).toBeUndefined();
    const copyRepo = buttonNamed(enUS.about_copy_repo_link);
    expect(copyRepo).toBeTruthy();

    await act(async () => copyRepo!.click());
    expect(writeText).toHaveBeenCalledWith(ABOUT.repoUrl);

    // commit 的永久链接同样可以复制。
    const copyCommit = buttonNamed(enUS.about_copy_commit_link);
    expect(copyCommit).toBeTruthy();
    await act(async () => copyCommit!.click());
    expect(writeText).toHaveBeenCalledWith(`${ABOUT.repoUrl}/tree/${ABOUT.commit}`);
});

test("plugin makes the commit selectable text", async () => {
    window.__HFS_PLUGIN_BOOTSTRAP__ = { version: 1, viewId: "about" };
    await render();
    const selectable = Array.from(
        document.querySelectorAll<HTMLElement>('[data-hs-selectable="true"]'),
    ).map((element) => element.textContent);
    // 短哈希必须能被选中 —— 否则用户连抄给开发者都做不到。
    expect(selectable).toContain(ABOUT.commitShort);
});

/**
 * **没有 commit 时仍要说明"这份构建不含 Commit"。**
 *
 * 【为什么这条必须有】此前 `showCommit` 为假时整行消失 —— 而「关于」是用户报 bug
 * 时唯一会截图的地方。"没有这一行"与"加载失败"在截图里长得一模一样，开发者
 * 第一眼要看的信息反而被藏了起来。非 git 构建（源码 zip）必须**显式**说出这件事。
 */
test("a build without a commit says so instead of hiding the row", async () => {
    const core = await import("../../services/api/core");
    vi.spyOn(core.coreApi, "getAboutInfo").mockResolvedValue({
        version: "1.2.3",
        commit: null,
        commitShort: null,
        dirty: false,
        repoUrl: "https://github.com/example/repo",
    } as never);

    await render();

    // 说明必须可见（而不是整行消失）。
    //
    // 【为什么读 document.body 而不是 container】Radix 的 Dialog 走 portal，
    // 真实 DOM 挂在 body 下，container 里只剩一个空的挂载点 —— 读 container
    // 会永远拿到空串，测试就会以"没渲染"的样子失败（与"没显示文案"同形）。
    const text = document.body.textContent ?? "";
    expect(text).toContain(enUS.about_commit_unavailable);
    // 标签仍在，读者才知道这一行说的是什么。
    expect(text).toContain(enUS.about_commit);
    // 没有 commit 就没有可点的永久链接。
    expect(buttonNamed(enUS.about_copy_commit_link)).toBeUndefined();
});

test("third-party licenses are rendered one component per line", async () => {
    await render();
    const items = Array.from(
        document.querySelectorAll<HTMLElement>('[data-testid="about-third-party-list"] > li'),
    ).map((li) => li.textContent ?? "");

    expect(items.length).toBeGreaterThanOrEqual(19);
    // 一行一项，不再把全部条目拼成一个用分隔符连接的段落。
    for (const line of items) {
        expect(line).toMatch(/^.+ — .+$/);
        expect(line).not.toContain(" · ");
    }
    // 与根 LICENSE 同步后，之前漏掉的组件与 NC 权重都要出现。
    expect(items).toContain(
        "GAME (models & derived code) — MIT / CC BY-NC-SA 4.0 (non-commercial)",
    );
    expect(items).toContain(
        "DiffSinger Community Vocoder (NSF-HiFiGAN weights) — CC BY-NC-SA 4.0 (non-commercial)",
    );
    expect(items).toContain("rusty_mp3 — Apache-2.0");
    expect(items).toContain("rusty_flac — Apache-2.0");
    expect(items).toContain("id3 — MIT");
    expect(items).toContain("CLAP headers (1.1.9) — MIT");
    expect(items).toContain(
        "Fraunhofer FDK AAC Codec Library — Fraunhofer FDK AAC License (patent notice)",
    );
    expect(items).toContain("libopus (bundled) — BSD-3-Clause");
    // 列表自身限高并允许竖直滚动：19 项全部铺开会把关于框撑成整屏高。
    const list = document.querySelector<HTMLElement>('[data-testid="about-third-party-list"]');
    expect(list).toBeTruthy();
    expect(list!.classList.contains("overflow-y-auto")).toBe(true);
    expect(list!.classList.contains("max-h-40")).toBe(true);

    // 行内必须允许折行：nowrap 会把长条目撑出横向滚动条。
    for (const li of document.querySelectorAll<HTMLElement>(
        '[data-testid="about-third-party-list"] > li',
    )) {
        expect(li.classList.contains("whitespace-nowrap")).toBe(false);
    }
});
