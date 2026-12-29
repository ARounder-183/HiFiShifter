/**
 * 当前命令上下文到命令作用域的映射。
 *
 * 数组顺序就是优先级: 第一个是用户此刻所在的具体编辑器, app 永远垫底。
 * 命令带据此把当前编辑器的可执行命令排在应用级命令之前, 并在界面上标明
 * 识别到的上下文。
 */
import type { EditSurfaceId } from "../uiFocus/focusSurface";
import type { CommandScope } from "./commandTypes";

export function commandScopesForSurface(surface: EditSurfaceId | null): readonly CommandScope[] {
    switch (surface) {
        case "timeline":
            return ["timeline", "track", "app"];
        case "trackHeader":
            return ["track", "timeline", "app"];
        case "pianoRoll":
            return ["pianoRoll", "app"];
        case "midiEditor":
            return ["midiEditor", "app"];
        default:
            return ["app"];
    }
}

export function currentCommandScope(scopes: readonly CommandScope[]): CommandScope {
    return scopes[0] ?? "app";
}
