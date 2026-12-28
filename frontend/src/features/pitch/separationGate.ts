/**
 * 「气声分离」开关对其它参数的依赖门禁。
 *
 * # 主要内容
 * - `SEPARATION_GATED_PARAMS`：被门禁的参数 id 列表。
 * - `isGatedBySeparation()`：某参数当前是否因开关关闭而不可用。
 * - `findBlockedEditParam()`：`editParam` 是否停在被门禁的参数上（需回退）。
 *
 * # 作用
 * `breath_enabled`（UI 名「气声分离」）是**气声音量与张力共同的前提**：
 *
 * - `breath_gain`（气声音量）：噪声支只存在于 HNSEP 分离路径；
 * - `hifigan_tension`（张力）：Rd 张力只重塑**谐波**支，同样依赖分离。
 * - `hifigan_growl`（怒音）：GRWC 怒音只调制**谐波**支，同样依赖分离。
 *
 * 开关关闭时，这两个参数在 UI 上置灰、不可选中，其曲线**不可编辑**；
 * 已经显示出来的曲线不会因为开关关闭而消失（见 `paramNeedingVisibilityOnGate`），
 * 但**门禁本身不负责点亮任何曲线** —— 曲线画不画始终由用户的"眼睛"开关决定，
 * 与横向空间是否够用无关。
 * 同时后端会把这两条曲线从下发数据中剥离，使其**不参与合成**且**不触发 HNSEP**
 * （见 `backend/src-tauri/src/pitch_editing.rs` 的 `gate_separation_curves`）。
 *
 * `formant_shift_cents`（共振峰）**不**被门禁：它走 mel 阶段的 `keyShift`，
 * 与 HNSEP 无关，关闭分离时照常可用。
 *
 * # 与其他模块的关系
 * - 消费方：`PianoRollPanel`（药丸置灰、`editParam` 回退、参数下拉置灰）。
 * - 后端对应实现：`pitch_editing::gate_separation_curves`（合成侧剥离）与
 *   `hifigan_tension_active_for_clip`（决策侧判定）。两侧判据同源，
 *   都归结为「开关是否为开」，因此本文件不重复实现阈值语义。
 *
 * # 维护说明
 * 新增"依赖分离"的参数时，只需加入 `SEPARATION_GATED_PARAMS`；
 * 后端的曲线剥离列表 `HIFIGAN_SEPARATION_GATED_CURVES` 需同步更新
 * （两侧列表必须一致，否则会出现"UI 置灰但实际生效"或反之）。
 */

/** 分离开关的静态参数 id（与后端 `HIFIGAN_SEPARATION_PARAM_ID` 一致）。 */
export const SEPARATION_PARAM_ID = "breath_enabled";

/**
 * 依赖气声分离、因而在开关关闭时被门禁的参数 id。
 *
 * 必须与后端 `pitch_editing::HIFIGAN_SEPARATION_GATED_CURVES` 保持一致。
 */
export const SEPARATION_GATED_PARAMS: readonly string[] = [
    "breath_gain",
    "hifigan_tension",
    "hifigan_growl",
];

/**
 * 开关状态是否为"开"。
 *
 * 阈值语义与后端 `extra_param_enabled` 一致：`>= 0.5` 视为开，
 * 缺失键视为关（默认值 0）。两侧必须同口径，否则会出现
 * "UI 显示可用但后端已剥离"这类不一致。
 *
 * @param rawValue 开关的原始值；`undefined` 表示尚未加载，按描述符默认值处理
 * @param defaultValue 描述符声明的默认值（当前为 0 = 关）
 */
export function isSeparationEnabled(rawValue: number | undefined, defaultValue: number): boolean {
    return (rawValue ?? defaultValue) >= 0.5;
}

/**
 * 该参数当前是否因分离开关关闭而不可用（应置灰、不可选中）。
 *
 * @param paramId 参数 id
 * @param separationEnabled 分离开关是否为开
 */
export function isGatedBySeparation(paramId: string, separationEnabled: boolean): boolean {
    return !separationEnabled && SEPARATION_GATED_PARAMS.includes(paramId);
}

/**
 * 若 `editParam` 停在一个被门禁的参数上，返回应当回退到的参数；否则返回 `null`。
 *
 * # 为什么需要回退而不是就地禁用
 * 曲线编辑的唯一闸门是 `editParam`（画布绘制路径经 `usePianoRollInteractions`
 * 读取同一状态）。被门禁的参数若仍停留在 `editParam` 上，用户在画布上的
 * 绘制操作仍会落到它身上 —— 那与"不可编辑"矛盾。把 `editParam` 移开，
 * 曲线依然**可见**（仍会被绘制），但不再接受编辑。
 *
 * # 参数
 * - `editParam`：当前编辑参数
 * - `separationEnabled`：分离开关是否为开
 * - `fallback`：回退目标（通常是 `"pitch"`）
 */
export function findBlockedEditParam(
    editParam: string,
    separationEnabled: boolean,
    fallback: string,
): string | null {
    if (!isGatedBySeparation(editParam, separationEnabled)) return null;
    // 已在回退目标上（理论上不会发生，因为 fallback 自身不被门禁）——
    // 返回 null 以避免无意义的 dispatch 循环。
    return editParam === fallback ? null : fallback;
}

/**
 * 关闭开关触发 `editParam` 回退时，需要顺带把"眼睛"打开的参数。
 *
 * # 为什么需要它
 * 曲线只在两种情况下被绘制：它是当前 `editParam`，或它的可见性标记为真。
 * 回退会把被门禁的参数从 `editParam` 移走，而它的眼睛默认是关的 ——
 * 若不补这一步，用户在编辑张力/气声音量时关掉开关，曲线会**直接消失**，
 * 这与"置灰但保持可见、只是不可编辑"的要求相反。
 *
 * @returns 需要打开可见性的参数 id；无需回退时返回 `null`
 */
export function paramNeedingVisibilityOnGate(
    editParam: string,
    separationEnabled: boolean,
    fallback: string,
): string | null {
    return findBlockedEditParam(editParam, separationEnabled, fallback) === null ? null : editParam;
}

/**
 * Compose 关闭时不可用的轨道级"合成"参数（音高之外）。
 *
 * 需求口径：Compose 只影响**音高、共振峰、气声、张力、怒音、气声强度**这些
 * 合成参数；音量 / 声相 / 动态是**混音级**参数，刻意不受 Compose 限制，不在此列。
 * 音高与子轨偏移（前缀）不在静态表里，由 `isComposeGatedParam` 统一识别。
 *
 * 【为什么必须穷举而非只列已知 id】前端得到的参数 id 由后端
 * `get_processor_params` 动态返回；漏掉一个算法专有参数（如 vslib 的
 * `breathiness`）会回到"UI 可编辑、后端已剥离"的分叉。后端 `draft::parameter`
 * 的判据是「非混音级即受 Compose 门禁」，因此这张表只做文档/测试锚点，
 * 真正的判定以 `isComposeGatedParam` 为准。
 */
export const COMPOSE_GATED_PARAMS: readonly string[] = [
    "formant_shift_cents",
    "breath_gain",
    "hifigan_tension",
    "hifigan_growl",
    "breathiness",
];

/** 子轨偏移参数（`child_*@<trackId>`）—— 同样是合成参数，受 Compose 门禁。 */
export const COMPOSE_GATED_PARAM_PREFIXES: readonly string[] = [
    "child_pitch_offset_cents@",
    "child_pitch_offset_degrees@",
    "child_formant_offset_cents@",
];

/**
 * Compose 关闭时**仍然生效**的混音级参数。
 *
 * 这些参数由音频引擎的 mix 阶段消费，不依赖任何声码器合成；Compose 关闭时
 * 它们照常生效（后端 `draft::parameter` 的 `is_mix` 判据即此三项）。
 * 旧 id `hifigan_volume` / `dyn_edit` 是历史别名，一并按混音级处理。
 */
export const COMPOSE_EXEMPT_PARAMS: readonly string[] = [
    "volume",
    "pan",
    "dyn",
    "dyn_edit",
    "hifigan_volume",
];

/**
 * 该参数是否属于受 Compose 门禁的"合成"参数。
 *
 * 【与后端的同源判据】后端 `draft::parameter` 只把
 * `volume | pan | dyn` 视为混音级，其余参数在 Compose 关闭时一律给出
 * `compose_disabled`。前端采用同构判据：**非混音级 = 受 Compose 影响**。
 * 这样才不会出现"后端剥离了、前端还画着曲线"的分叉（例如共振峰）。
 *
 * @param paramId 参数 id
 */
export function isComposeGatedParam(paramId: string): boolean {
    // 非混音级一律按受 Compose 影响处理（与后端 `draft::parameter` 的
    // `!is_mix && !compose_enabled` 判据逐字同构）。上面的显式清单/前缀只做
    // 文档与测试锚点，不能成为"新参数漏登记 ⇒ UI 以为仍生效"的缺口。
    return !COMPOSE_EXEMPT_PARAMS.includes(paramId);
}

/**
 * 该参数当前是否因 **Compose 关闭**而不可用（应置灰、不可选中、不参与合成）。
 *
 * 【显示侧】Compose 关闭时受影响的参数**连参数线都不展示**（不是仅置灰）：
 * 见 `isParamLineVisibleByCompose`。这里只回答"是否不可用"。
 *
 * @param paramId 参数 id
 * @param composeEnabled 所属轨道组的 Compose 开关是否为开
 */
export function isGatedByCompose(paramId: string, composeEnabled: boolean): boolean {
    return !composeEnabled && isComposeGatedParam(paramId);
}

/**
 * 该参数的**参数线**在参数编辑器里是否应当展示（Compose 门禁的显示侧）。
 *
 * 与 `isGatedByCompose` 同源：Compose 关闭时，音高、共振峰、气声、张力、
 * 怒音、气声强度以及子轨偏移等受 Compose 影响的参数线全部隐藏；音量 / 声相 /
 * 动态这些混音级参数线照常显示。
 *
 * 【为什么单独一个函数】"置灰不可编辑"和"曲线画不画"是两件事：分离门禁只置灰
 * 不隐藏（曲线保持可见），而 Compose 门禁关闭时需求是**完全静默**——连曲线也
 * 不应出现，否则用户会以为它仍生效。参数块图层也复用同一判据（块是参数线的
 * 附属产物，线不画则块也不画）。
 */
export function isParamLineVisibleByCompose(paramId: string, composeEnabled: boolean): boolean {
    return composeEnabled || !isComposeGatedParam(paramId);
}

/**
 * Compose 门禁下的 `editParam` 回退：停在被 Compose 门禁的参数上时返回回退目标。
 *
 * 与 `findBlockedEditParam`（分离门禁）同形，但判据不同：后者只认
 * `SEPARATION_GATED_PARAMS`，Compose 门禁的影响面更宽。曾经把
 * `composeEnabled` 直接传给 `findBlockedEditParam`，等价于拿"Compose 是否开启"
 * 去套"分离门禁列表"——共振峰不在该列表里，于是 Compose 关闭后它仍停留在
 * `editParam` 上、参数线照画。这个函数把两条门禁分开。
 */
export function findBlockedEditParamByCompose(
    editParam: string,
    composeEnabled: boolean,
    fallback: string,
): string | null {
    if (!isGatedByCompose(editParam, composeEnabled)) return null;
    return editParam === fallback ? null : fallback;
}

/**
 * 统一的效果参数门禁：Compose 关闭**或**气声分离开关闭时不可用。
 *
 * 后端在**同一处**（`gate_hifigan_effect_curves`）落地这两道门禁，
 * 前端也必须同源判断，否则会出现"UI 可编辑、后端已剥离"或反之。
 */
export function isEffectParamGated(
    paramId: string,
    separationEnabled: boolean,
    composeEnabled: boolean,
): boolean {
    return (
        isGatedBySeparation(paramId, separationEnabled) || isGatedByCompose(paramId, composeEnabled)
    );
}

/**
 * 被分离门禁的参数组中**排在最左**的参数 id —— 分离开关应渲染在它之前。
 *
 * # 为什么需要它
 * 开关是「气声 + 张力」两个参数**共同**的前提，因此在工具栏上应位于这一组的
 * **组首（左端）**：既不是挂在某一个参数上（会让人误以为只属于气声），
 * 也不是插到最右端的算法下拉之前 —— 后者会让切换算法（开关随描述符消失/出现）
 * 把音量 / 声像 / 算法整段推移，破坏「音量 → 声像 → 算法」的右侧固定序列。
 *
 * 位置由**门禁列表 + 当前排序**推导，而非写死某个 id：将来新增一个排序更靠前的
 * 被门禁参数时，开关会自动前移，不会留在原处与新组首脱节。
 *
 * @param orderedParamIds 已按工具栏顺序排好的参数 id（`orderedProcessorParams`）
 * @returns 组首参数 id；该组为空时返回 `null`
 */
export function firstGatedParamId(orderedParamIds: readonly string[]): string | null {
    for (const id of orderedParamIds) {
        if (SEPARATION_GATED_PARAMS.includes(id)) return id;
    }
    return null;
}

/**
 * 被门禁参数**逐个让位**时的隐藏顺序（先隐藏的排在前）。
 *
 * # 为什么是工具栏顺序的逆序
 * 气声药丸左侧挂着分离开关，而开关**不能**隐藏（它是重新开启的唯一入口）。
 * 若先隐藏气声，开关会独自悬空、看不出它管着什么；先隐藏它右侧的张力，
 * 再隐藏气声，观感才是"这一组从右往左收拢"。
 *
 * @param orderedParamIds 已按工具栏顺序排好的参数 id（`orderedProcessorParams`）
 * @returns 隐藏顺序下的被门禁参数 id；无可门禁参数时为空数组
 */
export function gatedParamHideOrder(orderedParamIds: readonly string[]): string[] {
    return orderedParamIds.filter((id) => SEPARATION_GATED_PARAMS.includes(id)).reverse();
}
