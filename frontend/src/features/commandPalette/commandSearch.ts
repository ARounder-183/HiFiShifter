/**
 * 命令带的文本检索。语言知识全部复用 features/search/translit:
 * 后端提供转写形态 (useTranslitIndex), 这里只做与文件搜索同规则的匹配与排序。
 * 不在本文件写拼音表, 也不在每次击键时调用后端。
 */
import type { SearchSettings } from "../search/searchSettings";
import { effectiveSearchMode } from "../search/searchSettings";
import {
    buildQuery,
    fallbackTranslit,
    foldText,
    matchTranslit,
    type MatchInfo,
    type TranslitForms,
} from "../search/translit";
import type { PaletteCommand } from "./commandTypes";

export interface CommandSearchHit {
    readonly command: PaletteCommand;
    readonly score: number;
    readonly match: MatchInfo | null;
}

interface SearchField {
    readonly text: string;
    readonly weight: number;
}

/** 查询按空白/逗号切 token; 单个 CJK 词或拉丁词保持完整。 */
export function commandQueryTokens(query: string): string[] {
    const raw = query.normalize("NFKC").trim();
    if (!raw) return [];
    return raw
        .split(/[\s,，;；]+/)
        .map((token) => token.trim())
        .filter(Boolean);
}

function idPartsOf(commandId: string): string[] {
    return foldText(commandId)
        .split(/[.-_/]+/)
        .filter((part) => part.length >= 2);
}

function fieldsOf(command: PaletteCommand): SearchField[] {
    const fields: SearchField[] = [{ text: command.label, weight: 1 }];
    for (const keyword of command.keywords) {
        if (keyword.trim()) fields.push({ text: keyword, weight: 0.75 });
    }
    for (const part of idPartsOf(command.id)) fields.push({ text: part, weight: 0.5 });
    return fields;
}

/**
 * 对一个 token 取各字段的最高分; 不把同一 token 在多个字段的命中相加。
 * 这与快捷键搜索的教训一致: 偶然在 id/关键词都沾边, 不应压过标签真正更像的命令。
 */
function scoreToken(
    fields: readonly SearchField[],
    token: string,
    index: ReadonlyMap<string, TranslitForms>,
    settings: SearchSettings,
): { score: number; match: MatchInfo | null } {
    const mode = effectiveSearchMode(settings);
    const queryForms = buildQuery(token);
    let best = 0;
    let bestMatch: MatchInfo | null = null;
    for (const field of fields) {
        const forms = index.get(field.text) ?? fallbackTranslit(field.text);
        const info = matchTranslit(forms, queryForms, mode, "pinyin");
        if (!info) continue;
        const weighted = info.score * field.weight;
        if (weighted > best) {
            best = weighted;
            bestMatch = info;
        }
    }
    return { score: best, match: bestMatch };
}

/**
 * 过滤并打分。返回按分数降序的候选; 同分时由调用方按可用性与组序稳定排序。
 * query 为空时返回空数组, 空态展示由 UI 负责 (最近 / 当前可执行), 不在搜索层假装全量相关。
 */
export function searchCommands(
    commands: readonly PaletteCommand[],
    query: string,
    settings: SearchSettings,
    index: ReadonlyMap<string, TranslitForms>,
): CommandSearchHit[] {
    const tokens = commandQueryTokens(query);
    if (tokens.length === 0) return [];
    const foldedQuery = tokens.map((token) => foldText(token));
    const hits: CommandSearchHit[] = [];

    for (const command of commands) {
        const fields = fieldsOf(command);
        let total = 0;
        let bestMatch: MatchInfo | null = null;
        let matchesAll = true;

        for (let i = 0; i < tokens.length; i += 1) {
            const token = tokens[i]!;
            const scored = scoreToken(fields, token, index, settings);
            if (scored.score <= 0) {
                matchesAll = false;
                break;
            }
            total += scored.score;
            if (!bestMatch) bestMatch = scored.match;

            /*
             * 标签精确/前缀是命令带特有的“这条就是它”信号。matchTranslit 的字面档
             * 把任意子串放在同一档, 因此在这里补一个只影响命令排序的档位, 不改语言规则。
             */
            const label = foldText(command.label);
            if (i === 0 && tokens.length === 1) {
                if (label === foldedQuery[i]) total += 100;
                else if (label.startsWith(foldedQuery[i]!)) total += 30;
            }
        }
        if (!matchesAll) continue;
        hits.push({ command, score: total, match: bestMatch });
    }

    return hits.sort((a, b) => b.score - a.score || (a.command.id < b.command.id ? -1 : 1));
}
