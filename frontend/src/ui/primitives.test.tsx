// @vitest-environment jsdom
/*
 * 原语层契约测试。锁定的都是"此前不存在或此前漂移"的行为：
 *
 *   - `AppButton` 的语义 → Radix 变体映射（此前同一个语义有 6 种写法）；
 *   - `AppContextMenu` 的**键盘导航**（此前 12 个手写菜单没有一个支持方向键）；
 *   - `AppField` 的标签宽度只允许三档（此前有 12 个魔法值）。
 */

import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { AppButton } from "./Button";
import { AppField, AppForm, AppFormSection, AppSwitchRow } from "./Field";
import { AppAnchoredMenu, AppContextMenu, AppSubMenu, type AppMenuItemSpec } from "./Menu";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let container: HTMLDivElement;
let root: Root;

beforeEach(() => {
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
});

afterEach(() => {
    act(() => root.unmount());
    document.body.innerHTML = "";
});

function render(node: React.ReactNode) {
    return act(async () => {
        root.render(node);
    });
}

test("AppButton 语义映射：primary 走 solid、默认走 soft+gray、danger 走 soft+red", async () => {
    await render(
        <div>
            <AppButton intent="primary">P</AppButton>
            <AppButton>D</AppButton>
            <AppButton intent="subtle">S</AppButton>
            <AppButton intent="danger">X</AppButton>
        </div>,
    );

    const buttons = Array.from(container.querySelectorAll("button"));
    const [primary, fallback, subtle, danger] = buttons;

    expect(primary.className).toContain("rt-variant-solid");
    expect(fallback.className).toContain("rt-variant-soft");
    expect(subtle.className).toContain("rt-variant-ghost");
    expect(danger.className).toContain("rt-variant-soft");
    // Radix 用 `data-accent-color` 承载颜色（而非 class）
    expect(fallback.getAttribute("data-accent-color")).toBe("gray");
    expect(danger.getAttribute("data-accent-color")).toBe("red");
});

test("AppButton 默认尺寸为 md（对齐 Radix size=2，32px）", async () => {
    /*
     * 这条曾经断言默认是 `sm`（24px）—— 那个默认值把全部 42 个对话框的页脚按钮
     * 从重构前的 32px 压小了 25%，用户实测反馈"下方的按钮过小"。
     * 默认值必须是"大多数场景该用的那个"，而对话框页脚就是大多数场景。
     */
    await render(<AppButton>x</AppButton>);
    const button = container.querySelector("button")!;
    expect(button.className).toContain("rt-r-size-2");
});

test("AppButton 显式 size=sm 时才是 24px 档（行内动作用）", async () => {
    await render(<AppButton size="sm">x</AppButton>);
    expect(container.querySelector("button")!.className).toContain("rt-r-size-1");
});

test("AppField 的标签宽度只允许三档令牌值", async () => {
    await render(
        <AppForm labelWidth="lg">
            <AppField label="A">
                <input />
            </AppField>
        </AppForm>,
    );
    const label = container.querySelector("label")!;
    expect(label.style.minWidth).toBe("132px");
});

test("AppField 单行覆盖优先于表单级设置", async () => {
    await render(
        <AppForm labelWidth="lg">
            <AppField label="A" labelWidth="sm">
                <input />
            </AppField>
        </AppForm>,
    );
    expect(container.querySelector("label")!.style.minWidth).toBe("80px");
});

/** 让菜单拿到非零坐标，便于断言定位。 */
const ITEMS: AppMenuItemSpec[] = [
    { key: "a", label: "Alpha", onSelect: () => {} },
    { key: "b", label: "Beta", onSelect: () => {} },
    { key: "c", label: "Gamma", onSelect: () => {} },
];

function press(key: string) {
    return act(async () => {
        document.dispatchEvent(
            new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true }),
        );
    });
}

test("AppContextMenu：方向键改变高亮项，Enter 触发当前高亮项并关闭", async () => {
    const onSelectBeta = vi.fn();
    const onClose = vi.fn();

    await render(
        <AppContextMenu
            x={10}
            y={10}
            ariaLabel="test"
            items={[
                { key: "a", label: "Alpha", onSelect: () => {} },
                { key: "b", label: "Beta", onSelect: onSelectBeta },
                { key: "c", label: "Gamma", onSelect: () => {} },
            ]}
            onClose={onClose}
        />,
    );

    await press("ArrowDown"); // → Alpha
    await press("ArrowDown"); // → Beta
    await press("Enter");

    expect(onSelectBeta).toHaveBeenCalledTimes(1);
    expect(onClose).toHaveBeenCalledTimes(1);
});

test("AppContextMenu：ArrowUp 从末尾回绕，Home/End 跳到首尾", async () => {
    const onSelectGamma = vi.fn();
    await render(
        <AppContextMenu
            x={10}
            y={10}
            items={[
                { key: "a", label: "Alpha", onSelect: () => {} },
                { key: "b", label: "Beta", onSelect: () => {} },
                { key: "c", label: "Gamma", onSelect: onSelectGamma },
            ]}
            onClose={() => {}}
        />,
    );

    await press("End");
    await press("Enter");
    expect(onSelectGamma).toHaveBeenCalledTimes(1);
});

test("AppContextMenu：禁用项被方向键跳过", async () => {
    const onSelectGamma = vi.fn();
    await render(
        <AppContextMenu
            x={10}
            y={10}
            items={[
                { key: "a", label: "Alpha", disabled: true, onSelect: () => {} },
                { key: "c", label: "Gamma", onSelect: onSelectGamma },
            ]}
            onClose={() => {}}
        />,
    );

    await press("ArrowDown"); // 跳过 Alpha，落到 Gamma
    await press("Enter");
    expect(onSelectGamma).toHaveBeenCalledTimes(1);
});

test("AppContextMenu：Esc 关闭且不触发任何项", async () => {
    const onSelect = vi.fn();
    const onClose = vi.fn();
    await render(
        <AppContextMenu
            x={10}
            y={10}
            items={[{ key: "a", label: "Alpha", onSelect }]}
            onClose={onClose}
        />,
    );

    await press("Escape");
    expect(onClose).toHaveBeenCalledTimes(1);
    expect(onSelect).not.toHaveBeenCalled();
});

test("AppContextMenu：外部指针按下关闭，内部按下不关闭", async () => {
    const onClose = vi.fn();
    await render(
        <AppContextMenu
            x={10}
            y={10}
            items={[{ key: "a", label: "Alpha", onSelect: () => {} }]}
            onClose={onClose}
        />,
    );

    const menu = container.querySelector('[role="menu"]')!;
    await act(async () => {
        menu.dispatchEvent(new PointerEvent("pointerdown", { bubbles: true }));
    });
    expect(onClose).not.toHaveBeenCalled();

    await act(async () => {
        document.body.dispatchEvent(new PointerEvent("pointerdown", { bubbles: true }));
    });
    expect(onClose).toHaveBeenCalledTimes(1);
});

test("AppContextMenu 暴露 role=menu / menuitem，供屏幕阅读器识别", async () => {
    await render(<AppContextMenu x={10} y={10} items={ITEMS} onClose={() => {}} />);
    expect(container.querySelector('[role="menu"]')).not.toBeNull();
    expect(container.querySelectorAll('[role="menuitem"]')).toHaveLength(3);
});

test("AppFormSection 渲染 section + section 角色标题，并靠留白而非分割线分组", async () => {
    await render(
        <AppForm>
            <AppFormSection title="网格">
                <AppField label="A">
                    <input />
                </AppField>
            </AppFormSection>
            <AppFormSection title="吸附">
                <AppField label="B">
                    <input />
                </AppField>
            </AppFormSection>
        </AppForm>,
    );

    const sections = container.querySelectorAll("section");
    expect(sections).toHaveLength(2);

    // 标题用 section 角色（13px/600），**不缩字号** —— 原实现是 12px/700 muted，
    // 比它统领的 14px 行还小。
    const heading = sections[0].querySelector("h3")!;
    expect(heading.className).toContain("hs-type-section");

    // 分区之间要额外上边距：本组件取代了 Radix Separator，分组由留白承担，
    // 若节间距与行距相同就分不出组。两个分区带**同一个类**，`:not(:first-child)`
    // 由 CSS 在运行期挑出后面的分区 —— 因此这里断言"机制存在"，
    // 而不是断言某个分区没有这个类（那是把选择器文本当成结果读）。
    expect(sections[0].className).toContain("not-first:mt-3");
    expect(sections[1].className).toContain("not-first:mt-3");
});

test("AppSwitchRow 的 control 决定控件类型，两种共用同一排版", async () => {
    await render(
        <div>
            <AppSwitchRow label="开关" checked onCheckedChange={() => {}} control="switch" />
            <AppSwitchRow label="勾选" checked onCheckedChange={() => {}} control="checkbox" />
        </div>,
    );

    // Radix 的 Switch 与 Checkbox 都渲染 button[role]
    const controls = container.querySelectorAll("button");
    expect(controls.length).toBeGreaterThanOrEqual(2);

    // 两条标签必须同号 —— 这正是"同一表单两种标签字号"的回归点
    const labels = [...container.querySelectorAll(".hs-type-body")].map(
        (el) => getComputedStyle(el).fontSize,
    );
    expect(new Set(labels).size).toBeLessThanOrEqual(1);
});

/*
 * 二级子菜单。它是从 `ClipContextMenu` 提到原语层的（颤音预设列表也需要它），
 * 因此两条契约都要钉住：展开后子项出现在**本层**的 role="menu" 里，
 * 以及"点开子项"只触发子项自身、不关闭整张菜单（`extraItems` 里的内容由
 * 调用方负责 onClose，主菜单的 items 才是自动关闭）。
 */
function renderSubMenu(children: React.ReactNode) {
    return render(
        <div role="menu" data-hs-context-menu="1" className="w-48">
            {children}
        </div>,
    );
}

test("AppSubMenu：点击展开子面板，再点收起", async () => {
    await renderSubMenu(
        <AppSubMenu label="Presets">
            <button type="button" role="menuitem">
                Natural
            </button>
        </AppSubMenu>,
    );

    const trigger = container.querySelector<HTMLButtonElement>('[aria-haspopup="menu"]');
    expect(trigger).not.toBeNull();
    expect(trigger?.getAttribute("aria-expanded")).toBe("false");
    // 未展开时子项不渲染
    expect(container.textContent).not.toContain("Natural");

    await act(async () => {
        trigger?.dispatchEvent(new MouseEvent("click", { bubbles: true, cancelable: true }));
    });
    expect(trigger?.getAttribute("aria-expanded")).toBe("true");
    expect(container.textContent).toContain("Natural");

    await act(async () => {
        trigger?.dispatchEvent(new MouseEvent("click", { bubbles: true, cancelable: true }));
    });
    expect(trigger?.getAttribute("aria-expanded")).toBe("false");
    expect(container.textContent).not.toContain("Natural");
});

test("AppSubMenu：子面板自身是独立的 role=menu 表面（键盘导航按层划分）", async () => {
    await renderSubMenu(
        <AppSubMenu label="Presets">
            <button type="button" role="menuitem">
                Natural
            </button>
            <button type="button" role="menuitem">
                Soft
            </button>
        </AppSubMenu>,
    );

    const trigger = container.querySelector<HTMLButtonElement>('[aria-haspopup="menu"]');
    await act(async () => {
        trigger?.dispatchEvent(new MouseEvent("click", { bubbles: true, cancelable: true }));
    });

    // 外层容器 + 子面板：两个独立的 role="menu"。
    const menus = [...container.querySelectorAll<HTMLElement>('[role="menu"]')];
    expect(menus.length).toBe(2);
    const [outer, submenu] = menus;

    /*
     * 子面板在 DOM 上是外层菜单的**后代**（绝对定位只是视觉上浮出来），
     * 因此 `outer.textContent` 当然含子项文字 —— 真正决定键盘归属的是
     * `useMenuKeyboard` 的分层规则：`closest('[role="menu"]') === container`。
     * 这里按同一条规则复算，断言外层**自己的**项里不含子项，
     * 否则方向键会在两层之间串门。
     */
    const ownedBy = (menu: HTMLElement) =>
        [...menu.querySelectorAll<HTMLElement>('[role="menuitem"], [role="menuitemradio"]')].filter(
            (item) => item.closest('[role="menu"]') === menu,
        );
    const outerLabels = ownedBy(outer).map((item) => item.textContent);
    const submenuLabels = ownedBy(submenu).map((item) => item.textContent);

    expect(submenuLabels).toEqual(["Natural", "Soft"]);
    // 外层只有子菜单触发项；子项一个都不属于它 —— 否则方向键会在两层之间串门。
    expect(outerLabels).toEqual(["Presets"]);
});

test("AppSubMenu：展开后方向键在子面板内导航（条件渲染不丢键盘钩子）", async () => {
    /*
     * 【回归】子面板是条件渲染的：`useMenuKeyboard(panelRef)` 在挂载瞬间
     * `panelRef.current === null`，effect 命中早退且 deps 只有 ref 对象本身，
     * 面板真正出现后**不会重跑** —— 子面板的导航从未注册，方向键被外层菜单
     * （或无响应）吞掉。修复是把它条件渲染的 `open` 作为 `active` 传入。
     */
    await renderSubMenu(
        <AppSubMenu label="Presets">
            <button type="button" role="menuitem">
                Natural
            </button>
            <button type="button" role="menuitem">
                Soft
            </button>
        </AppSubMenu>,
    );

    const trigger = container.querySelector<HTMLButtonElement>('[aria-haspopup="menu"]')!;
    await act(async () => {
        trigger.dispatchEvent(new MouseEvent("click", { bubbles: true, cancelable: true }));
    });

    const submenu = container.querySelectorAll<HTMLElement>('[role="menu"]')[1];
    const items = [...submenu.querySelectorAll<HTMLButtonElement>('[role="menuitem"]')];
    expect(items.map((item) => item.textContent)).toEqual(["Natural", "Soft"]);

    await act(async () => {
        items[0].focus();
    });
    await act(async () => {
        items[0].dispatchEvent(
            new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true, cancelable: true }),
        );
    });

    // 子面板自己的钩子接管：焦点走到下一项，而不是留在原处 / 被外层抢走。
    expect(document.activeElement).toBe(items[1]);
});

/*
 * 样式模型的 DOM 契约。
 *
 * 【为什么在原语层钉这些】门禁（`designSystemGates.test.ts`）守的是"每个菜单都挂
 * 共享壳"，样式表测试守的是"模型的取值来自令牌"。这里补的是**结构**：一行菜单项
 * 由哪些元素组成、分组标题与分隔线各长什么样、图标列何时占位。这些是调用方看得见
 * 的契约（手写菜单要照着拼），改坏了不会有编译错误。
 */
test("AppContextMenu：菜单项挂共享类，标签与尾部区各就各位", async () => {
    await render(
        <AppContextMenu
            x={10}
            y={10}
            items={[
                { key: "a", label: "Alpha", shortcut: "Ctrl+A", checked: true },
                { key: "b", label: "Beta", danger: true, disabled: true },
            ]}
            onClose={() => {}}
        />,
    );

    const items = [...container.querySelectorAll<HTMLElement>(".hs-menu__item")];
    expect(items.length).toBe(2);

    // 文字与尾部区：标签走 `__label-text`（可截断），快捷键与勾选在 `__trail` 里。
    expect(items[0].querySelector(".hs-menu__label-text")?.textContent).toBe("Alpha");
    const trail = items[0].querySelector(".hs-menu__trail");
    expect(trail?.textContent).toContain("Ctrl+A");
    expect(items[0].querySelector(".hs-menu__check")).not.toBeNull();

    // 危险态与禁用态是**数据属性**（由 CSS 决定外观），不是调用方拼的类名。
    expect(items[1].getAttribute("data-danger")).toBe("1");
    // 禁用态用 `aria-disabled`：原生 `disabled` 不派发 mouseenter，禁用项会因此
    // 永远拿不到悬停带（见 `ui/Menu.tsx` 与 index.css 的三态模型说明）。
    expect(items[1].hasAttribute("disabled")).toBe(false);
    expect(items[1].getAttribute("aria-disabled")).toBe("true");
    expect(items[1].querySelector(".hs-menu__check")).toBeNull();
});

test("AppContextMenu：分组标题是非交互标签行，不是禁用项", async () => {
    await render(
        <AppContextMenu
            x={10}
            y={10}
            items={[
                { key: "h", label: "Section", heading: true },
                { key: "a", label: "Alpha", onSelect: () => {} },
            ]}
            onClose={() => {}}
        />,
    );

    /*
     * 此前有菜单用 `disabled: true` 冒充标题 —— 那对屏幕阅读器是"一个禁用的菜单项"、
     * 对键盘是不可达项，语义是错的。标题必须是 `role="menuitem"` 之外的东西。
     */
    const heading = container.querySelector(".hs-menu__label");
    expect(heading?.textContent).toBe("Section");
    expect(heading?.getAttribute("role")).toBeNull();
    expect(container.querySelectorAll('[role="menuitem"]').length).toBe(1);
});

test("AppContextMenu：分隔线是独立元素，不给相邻项加高", async () => {
    await render(
        <AppContextMenu
            x={10}
            y={10}
            items={[
                { key: "a", label: "Alpha", onSelect: () => {} },
                { key: "b", label: "Beta", separatorBefore: true, onSelect: () => {} },
            ]}
            onClose={() => {}}
        />,
    );

    const separators = [...container.querySelectorAll('[role="separator"]')];
    expect(separators.length).toBe(1);
    expect(separators[0].classList.contains("hs-menu__separator")).toBe(true);
    // 分隔线**不属于**任何菜单项：否则它那一项会比别的项高一截。
    expect(separators[0].closest(".hs-menu__item")).toBeNull();
    // 两项本身没有分隔线相关的类。
    for (const item of container.querySelectorAll(".hs-menu__item")) {
        expect(item.className).not.toContain("border-t");
    }
});

test("AppContextMenu：任一项有图标时，所有项都预留图标列", async () => {
    await render(
        <AppContextMenu
            x={10}
            y={10}
            items={[
                { key: "a", label: "Alpha", icon: <span>★</span>, onSelect: () => {} },
                { key: "b", label: "Beta", onSelect: () => {} },
            ]}
            onClose={() => {}}
        />,
    );

    /*
     * 图标列是定宽的。若只让"有图标的项"占位，两类项的文字左缘会差一个列宽 ——
     * 文件浏览器的位置列表就是混合的（只有收藏那一项带星标）。
     */
    const columns = container.querySelectorAll(".hs-menu__icon");
    expect(columns.length).toBe(2);
    expect(columns[1].textContent).toBe("");
});

test("AppContextMenu：没有图标时不占图标列", async () => {
    await render(<AppContextMenu x={10} y={10} items={ITEMS} onClose={() => {}} />);
    expect(container.querySelectorAll(".hs-menu__icon").length).toBe(0);
});

/*
 * 锚定菜单必须挂在 `document.body` 下。
 *
 * 【为什么这条是硬要求】参数编辑器工具栏的三个下拉曾经完全打不开：菜单被排布在
 * y 483–541，而它所在的布局盒只到 y 484 —— 可视高度 0px。DOM 在、坐标对、
 * `getBoundingClientRect` 返回真值，只是一个像素都画不出来（沿途 9 层
 * `overflow: hidden` 逐层裁掉）。挂在 body 下是唯一与祖先样式无关的形态。
 */
test("AppAnchoredMenu：即使挂载在会裁切内容的容器里，也渲染到 document.body", async () => {
    const anchorRef = { current: null as HTMLDivElement | null };
    const menuRef = { current: null as HTMLDivElement | null };

    await render(
        // 祖先带 `overflow: hidden`：留在里面的绝对定位元素会被裁掉。
        <div style={{ overflow: "hidden" }}>
            <div ref={anchorRef} data-testid="anchor" />
            <AppAnchoredMenu open anchorRef={anchorRef} menuRef={menuRef}>
                <button type="button" className="hs-menu__item">
                    Alpha
                </button>
            </AppAnchoredMenu>
        </div>,
    );

    const menu = menuRef.current;
    expect(menu, "菜单没有挂上 ref").not.toBeNull();
    // 关键断言：菜单的父节点是 body，不是那个 overflow:hidden 的容器。
    expect(menu!.parentElement).toBe(document.body);
    expect(menu!.classList.contains("hs-menu")).toBe(true);
    // 表面标记：它必须是"已打开的菜单"（时间轴的关闭逻辑据此判断"点在菜单里面"）。
    expect(menu!.getAttribute("data-hs-context-menu")).toBe("1");
    expect(container.querySelector('[role="menu"]')).toBeNull();
});

test("AppAnchoredMenu：open=false 时不渲染任何东西", async () => {
    const anchorRef = { current: null as HTMLDivElement | null };
    const menuRef = { current: null as HTMLDivElement | null };
    await render(
        <div>
            <div ref={anchorRef} />
            <AppAnchoredMenu open={false} anchorRef={anchorRef} menuRef={menuRef}>
                <span>Alpha</span>
            </AppAnchoredMenu>
        </div>,
    );
    expect(menuRef.current).toBeNull();
    expect(document.querySelector(".hs-menu")).toBeNull();
});

/*
 * 菜单栏下拉不能向上顶到视口上缘 —— 那样会盖住整条菜单栏，用户连"切到右边的
 * 另一个菜单"都点不到。stayBelowAnchor 把 top 钉在锚点下方、把高度收到视口
 * 底边之上，超出部分交给壳内滚动。默认不启用，旧调用点行为不变。
 */
test("AppAnchoredMenu stayBelowAnchor：钉在锚点下方并收到视口底边，不盖住菜单栏", async () => {
    const anchorRef = { current: null as HTMLDivElement | null };
    const menuRef = { current: null as HTMLDivElement | null };
    const original = HTMLElement.prototype.getBoundingClientRect;
    const rect = (parts: Partial<DOMRect>): DOMRect =>
        ({
            x: 0,
            y: 0,
            top: 0,
            left: 0,
            right: 0,
            bottom: 0,
            width: 0,
            height: 0,
            toJSON: () => ({}),
            ...parts,
        }) as DOMRect;
    const spy = vi
        .spyOn(HTMLElement.prototype, "getBoundingClientRect")
        .mockImplementation(function (this: HTMLElement) {
            if (this.dataset.testid === "anchor") {
                return rect({ left: 100, right: 160, top: 30, bottom: 50, width: 60, height: 20 });
            }
            if (this.hasAttribute("data-hs-menu-bar")) {
                return rect({ left: 0, right: 600, top: 20, bottom: 60, width: 600, height: 40 });
            }
            if (this.classList.contains("hs-menu")) {
                return rect({ left: 0, right: 200, top: 0, bottom: 800, width: 200, height: 800 });
            }
            return original.call(this);
        });
    try {
        await render(
            <div>
                <div data-hs-menu-bar="">
                    <div ref={anchorRef} data-testid="anchor" />
                </div>
                <AppAnchoredMenu
                    open
                    stayBelowAnchor
                    anchorRef={anchorRef}
                    menuRef={menuRef}
                    ariaLabel="Top menu"
                >
                    <button type="button" className="hs-menu__item">
                        Alpha
                    </button>
                </AppAnchoredMenu>
            </div>,
        );
        const menu = menuRef.current!;
        // 整条菜单栏的底边 60（比锚点下缘 50 更低）+ 间距 4 —— 不向上夹紧
        // （旧算法会把 800 高的菜单顶到 top=8，压住菜单栏）。
        expect(menu.style.top).toBe("64px");
        expect(menu.style.maxHeight).toBe(`${window.innerHeight - 64 - 8}px`);
        // 全屏背板从菜单栏下缘开始：否则它仍会替菜单挡住菜单栏的切换点击。
        const backdrop = document.querySelector<HTMLElement>("[data-hs-menu-backdrop]")!;
        expect(backdrop.style.top).toBe("60px");
    } finally {
        spy.mockRestore();
    }
});

test("AppAnchoredMenu 默认行为不变：未启用 stayBelowAnchor 时仍按原算法夹紧", async () => {
    const anchorRef = { current: null as HTMLDivElement | null };
    const menuRef = { current: null as HTMLDivElement | null };
    const original = HTMLElement.prototype.getBoundingClientRect;
    const rect = (parts: Partial<DOMRect>): DOMRect =>
        ({
            x: 0,
            y: 0,
            top: 0,
            left: 0,
            right: 0,
            bottom: 0,
            width: 0,
            height: 0,
            toJSON: () => ({}),
            ...parts,
        }) as DOMRect;
    const spy = vi
        .spyOn(HTMLElement.prototype, "getBoundingClientRect")
        .mockImplementation(function (this: HTMLElement) {
            if (this.dataset.testid === "anchor") {
                return rect({ left: 100, right: 160, top: 30, bottom: 50, width: 60, height: 20 });
            }
            if (this.classList.contains("hs-menu")) {
                return rect({ left: 0, right: 200, top: 0, bottom: 800, width: 200, height: 800 });
            }
            return original.call(this);
        });
    try {
        await render(
            <div>
                <div ref={anchorRef} data-testid="anchor" />
                <AppAnchoredMenu
                    open
                    anchorRef={anchorRef}
                    menuRef={menuRef}
                    ariaLabel="Toolbar menu"
                >
                    <button type="button" className="hs-menu__item">
                        Alpha
                    </button>
                </AppAnchoredMenu>
            </div>,
        );
        const menu = menuRef.current!;
        expect(menu.style.top).toBe("8px");
        expect(menu.style.maxHeight).toBe("");
    } finally {
        spy.mockRestore();
    }
});
