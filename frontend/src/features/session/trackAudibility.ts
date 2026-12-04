/**
 * 轨道**可听性**的前端镜像（N-03）。
 *
 * # 为什么前端需要自己算一遍
 *
 * 后端 `compute_track_output_gains`（`state/tracks.rs`）才是"这条轨道会不会出声"的
 * 唯一权威：它沿父链累乘增益、取静音的**或**、取独奏的**或**，并且有一条容易写错的
 * 规则 —— **独奏可以压过静音**（`muted: if any_solo && soloed { false } else { muted }`）。
 *
 * 但参数编辑器的背景预览是纯前端 canvas：它拿不到（也不该为了一帧去要）后端算好的
 * 增益表。于是这里把同一条规则复述一次，并**只复述这一条**：任何"顺手加一点"的
 * 差异化都会让画面与耳朵分叉（用户看到音符亮着，却听不到声音）。
 *
 * # 为什么父链要参与
 *
 * 文件夹轨道静音时，子轨道的音符同样不出声。只看 `track.muted` 会让"静音一个
 * 文件夹"之后背景层照旧画得一片亮。
 */

/** 计算可听性所需的最小轨道形状（与 `TrackInfo` 兼容）。 */
export interface TrackAudibilityInput {
    readonly id: string;
    readonly parentId?: string | null;
    readonly muted?: boolean;
    readonly solo?: boolean;
}

/** 一条轨道的可听性结论。 */
export interface TrackAudibility {
    /** 是否会有声音（静音 / 独奏 / 父链三者合成之后）。 */
    readonly audible: boolean;
    /** 有效静音（自己或任一祖先静音；被独奏豁免时为 false）。 */
    readonly muted: boolean;
    /** 有效独奏（自己或任一祖先独奏）。 */
    readonly soloed: boolean;
}

/** 父链遍历的上限（与后端同一道护栏，防坏数据的环把循环挂死）。 */
const MAX_ANCESTOR_DEPTH = 2048;

/**
 * 一次算出**所有**轨道的可听性。
 *
 * 【为什么一次算全表】预览层每帧要问"这条片段的轨道能不能听见"，逐条沿父链走是
 * O(n·d)；一张表是 O(n·d) 一次，之后 O(1)。而 n 是轨道数（几十），d 是深度（个位）。
 *
 * @param tracks 轨道表（顺序无关）
 * @returns 以轨道 id 为键的可听性表；未知 id 查不到（调用方按"可听"处理）
 */
export function computeTrackAudibility(
    tracks: readonly TrackAudibilityInput[],
): ReadonlyMap<string, TrackAudibility> {
    const byId = new Map<string, TrackAudibilityInput>();
    for (const track of tracks) byId.set(track.id, track);
    const anySolo = tracks.some((track) => track.solo === true);
    const out = new Map<string, TrackAudibility>();

    for (const track of tracks) {
        let muted = false;
        let soloed = false;
        let cursor: TrackAudibilityInput | undefined = track;
        let depth = 0;
        while (cursor && depth < MAX_ANCESTOR_DEPTH) {
            muted = muted || cursor.muted === true;
            soloed = soloed || cursor.solo === true;
            const parentId: string | null = cursor.parentId ?? null;
            cursor = parentId ? byId.get(parentId) : undefined;
            depth += 1;
        }
        // 独奏压过静音：与后端 `compute_track_output_gains` 逐字同一条规则。
        const effectiveMuted = anySolo && soloed ? false : muted;
        out.set(track.id, {
            audible: !effectiveMuted && (!anySolo || soloed),
            muted: effectiveMuted,
            soloed,
        });
    }
    return out;
}
