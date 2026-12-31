/**
 * 波形 Mipmap 缓存管理器（整文件级）
 *
 * 每个音频文件缓存三级 Float32Array 数据：
 * - L0 (div=16):   精细级，近距离对轨，spp ≤ 512
 * - L1 (div=512):  中间级，日常编辑，512 < spp ≤ 1024
 * - L2 (div=4096): 全局级，预览/导航，spp > 1024
 *
 * 状态管理策略：
 * - 波形二进制数据存在外部 Map（不放 Redux，避免序列化开销）
 * - 文件加载状态可通过回调通知 UI
 *
 * 内存安全（2026-06-30 加固）：
 * - 文件级 cache 限定最多 MAX_FILE_CACHE_SIZE 个条目（一首歌的 3 级 mipmap
 *   通常占数 MB），通过 LRU 淘汰最久未访问的条目，防止长时间使用后
 *   内存无界增长导致的前端卡顿/泄漏。
 * - 缓存读写统一走 cacheGet/cacheSet/touchLru 三个 helper, 集中维护 LRU
 *   顺序与容量。Map 自身的"插入顺序 = LRU 顺序"是该实现的基础。
 */

import { waveformApi } from "../services/api/waveform";
import { effectiveChannels, normalizeChannelMode } from "./channelMode";
import { decodeWaveformFromBase64, type WaveformMipmapBinary } from "./waveformBinaryCodec";
import {
    wfDiag_poolAcquire,
    wfDiag_poolRelease,
    wfDiag_poolRegister,
    wfDiag_setMipmapSizeFn,
} from "./waveformDebug";
import { frontendLog } from "../services/frontendLog";

// ============== 常量 ==============

/**
 * "尚未就绪"重试冷却（毫秒）。
 *
 * 后端在波形分析/首次计算完成前会返回**空串**（而非显式错误）——这对
 * 打开工程瞬间的抢先请求是瞬时条件，不是永久失败。冷却期内不重复请求，
 * 冷却后由下一次 preload/draw 或 `refresh()`（waveform_analysis_progress
 * done/cached 事件）自然重试；同时限制对真正缺失文件的请求频率。
 */
const RETRY_NOT_READY_COOLDOWN_MS = 3000;

/** 级别选择的 spp 阈值 */
const SPP_THRESHOLDS = [512, 1024] as const;
const SPP_HYSTERESIS_ENTER_SCALE = 1.25;
const SPP_HYSTERESIS_EXIT_SCALE = 0.75;

/** mipmap 级别数量 */
const LEVEL_COUNT = 3;

/**
 * "尚未就绪"自动重试次数上限。
 *
 * 后端 `get_or_compute_waveform_peaks_v2` 是**同步阻塞**的：调用即出结果，
 * 不存在"稍后再来"的中间态，且只有被调用时才会 emit
 * `waveform_analysis_progress`。于是存在一个死锁：
 *
 *   首次请求早于后端就绪 → 拿到空串 → 前端进入 3 秒冷却并等待 refresh()；
 *   而 refresh() 只能由后端的进度事件驱动，后端又只在**被调用**时才 emit；
 *   冷却期内前端不会再调用 → 事件永不到达 → refresh() 永不触发。
 *
 * 结果就是"波形分析完了却仍然空白，非要用户滚动/缩放才出现"——用户手势是
 * 唯一能重新触发 getPeaks() 的力量，而且还得等冷却过去（这正是"只有水平
 * 放得足够大才会加载"的由来）。
 *
 * 因此冷却不能是终端态：必须由本模块自己排一次重试，把"等外部事件"改成
 * "自己回头再问一次"。上限用于兜住真正缺失的文件（否则会无限重试）。
 */
const NOT_READY_MAX_RETRY = 5;

/**
 * 文件级 mipmap 缓存的最大 backing-store 字节数。
 *
 * 每个 entry 包含三级 Float32Array，单首 5 分钟立体声歌曲约占数 MB。
 * 该上限在"避免内存累积"与"频繁切换音频不需要重新解码"之间取折中。
 */
const MAX_CACHE_BYTES = 192 * 1024 * 1024;

/**
 * 空切片的共享零长度视图。
 *
 * getSlice / getSliceFromPeaks 在空时间区间上此前每次 `new Float32Array(0)`
 * ×2（getResampledSlice 的空 interleaved 再 +1）——高频重绘路径上是纯粹的
 * 年轻代垃圾分配。切片的既有语义就是只读（subarray 视图直通缓存数据，
 * 调用方从未原地写入），共享同一常量安全。
 */
const EMPTY_F32 = new Float32Array(0);

// ============== 类型 ==============

/** 单级 peaks 数据 */
export interface LevelPeaks {
    /**
     * 跨声道合并包络（逐峰值取各声道 min 的最小值 / max 的最大值）。
     * 单声道文件即原始数据；立体声文件为合并视图（兼容所有单带消费者）。
     */
    min: Float32Array;
    max: Float32Array;
    /** 该级别的除数因子 */
    divisionFactor: number;
    /** 采样率 */
    sampleRate: number;
    /** 声道数（v2 协议携带；v1 数据视为 1） */
    channels: 1 | 2;
    /** 声道 0 的 min/max 视图（零拷贝） */
    ch0Min: Float32Array;
    ch0Max: Float32Array;
    /** 声道 1 的 min/max 视图（单声道时与 ch0 同引用） */
    ch1Min: Float32Array;
    ch1Max: Float32Array;
    /** 零拷贝视图钉住的整个后端 buffer 的字节数（见 waveformBinaryCodec 的说明） */
    backingBytes: number;
}

/**
 * 一份峰值数据的**真实驻留**字节数：零拷贝视图钉住的 backing buffer + 跨声道
 * 合并包络的两份拷贝（仅立体声 v2 存在拷贝：`min !== ch0Min` 即有拷贝）。
 *
 * 【为什么不用 min/max 两份直接相加】ch* 视图钉住整个 buffer：立体声每桶实际
 * 驻留 ≈ 24N+，只数 8N 会让 192MB 的 LRU 预算实际放行 ~3 倍内存。
 */
function residencyBytes(peaks: {
    min: Float32Array;
    max: Float32Array;
    ch0Min: Float32Array;
    backingBytes: number;
}): number {
    const mergedCopies =
        peaks.min !== peaks.ch0Min ? peaks.min.byteLength + peaks.max.byteLength : 0;
    return peaks.backingBytes + mergedCopies;
}

export type WaveformMipmapLevel = 0 | 1 | 2;

/** 文件级缓存条目 */
interface FileMipmapCache {
    /** 采样率 */
    sampleRate: number;
    /** 三级 peaks 数据（null = 尚未加载） */
    levels: [LevelPeaks | null, LevelPeaks | null, LevelPeaks | null];
    /** 正在加载中的级别 */
    loadingLevels: Set<number>;
    /** 已确认加载失败、在 invalidate() 前不再自动重试的级别 */
    failedLevels: Set<number>;
    /** 当前三级 Float32Array backing store 的总字节数 */
    bytes: number;
}

/** 加载状态回调 */
export type LoadCallback = (
    sourcePath: string,
    status: "loading" | "done" | "error" | "evicted",
    error?: string,
) => void;

// ============== 核心实现 ==============

/**
 * 后端回答"这条源还没被本会话授权"（旧后端用错误表达"还没轮到"）。
 *
 * 【为什么按字符串判】协议没有错误码，只有一句话；这句话是 `check_source` 的固定
 * 返回。新后端已经改用空载荷表达同一件事，这条分支只为旧后端兜底 —— 但它必须存在，
 * 否则一次版本错配就足以让波形永久消失。
 */
function isSourceNotAuthorizedYet(message: string): boolean {
    return message.includes("not authorized by this ARA session");
}

/**
 * 后端回答「这一级的整级载荷超过了出站预算」（`waveform_mipmap_too_large`）。
 *
 * 【为什么必须与「损坏」分开】超限不是这条源有问题，而是这一级太细：332 s 的
 * 立体声素材在 L0 是 14.7 MB 二进制、base64 之后 19.6 MB，**结构上**不可能塞进
 * 8 MiB 的出站预算。把它按损坏处理会让用户在那个缩放级别下**永远**看不到波形。
 * 正确的处置是记住这一级不可用，然后**降到粗一级**—— 波形会以更粗的分辨率出现，
 * 而不是整段消失。
 *
 * 【新后端已经自己降级了】`get_waveform_mipmap_binary` 现在从请求的那一级开始逐级
 * 变粗，直到放得下；载荷自带 `level` / `division_factor` 头，所以"请求 L0 拿到 L1"
 * 只是更粗，不会错位。于是这条分支只剩两种情形：连**最粗一级**都放不下（终态），
 * 以及旧后端。两条都必须留着——否则一次版本错配就让波形消失。
 */
function isMipmapPayloadTooLarge(message: string): boolean {
    return message.includes("waveform_mipmap_too_large");
}

class WaveformMipmapStoreImpl {
    /** sourcePath → FileMipmapCache */
    private cache = new Map<string, FileMipmapCache>();
    private cacheBytes = 0;

    /** 加载状态监听器 */
    private listeners = new Set<LoadCallback>();

    /** 正在进行的加载 Promise（用于 preload 等待已发起的加载） */
    private loadingPromises = new Map<string, Promise<void>>();

    /**
     * "尚未就绪"重试冷却表：key = `${sourcePath}|${level}`，value = 冷却
     * 截止时间戳（Date.now() 语义）。后端返回空串（暂未就绪）时写入；
     * 冷却期内 loadLevel/batchPreload 不再发起请求。
     */
    private retryCooldownUntil = new Map<string, number>();

    /**
     * interleaved 缓冲区复用池。
     * 每次 getInterleavedSlice 会优先从池中取出同等大小的 Float32Array 进行复用，
     * 避免快速缩放时每帧 new Float32Array 产生的 GC 压力。
     */
    private interleavedPool: Float32Array[] = [];
    /** 池的最大容量（条目数） */
    private static readonly POOL_MAX = 32;

    /**
     * 缓存代次（全局）：仅 `clear()` 递增 —— 全局作废时所有在途响应一律丢弃。
     */
    private globalGeneration = 0;

    /**
     * 缓存代次（按文件）：仅 `invalidate(sourcePath)` 递增。
     *
     * 【为什么必须按文件记账，而不是一个全局代次】
     * `invalidate()` 是**单文件**语义（换源 / 重算某一个文件）。而打开工程
     * 或导入音频时，后端会为每个文件各发一次 `waveform_analysis_progress`
     * done/cached → `refresh()` → `invalidate()`。若代次是全局的，第 k 个
     * 文件的 invalidate 会把前 k−1 个文件**正在途**的响应一并作废；那些
     * 文件既没有新请求、也没有任何通知，波形面不会重绘 —— 波形一直空白，
     * 直到用户滚动/缩放触发全量重建才重新取数。多文件工程/批量导入时每个
     * 文件都会互相踩，症状因此"更严重"。
     *
     * 按文件记账后，作废严格限定在真正被 invalidate 的那一个文件。
     */
    private pathGenerations = new Map<string, number>();

    /**
     * "尚未就绪"自动重试的定时器与已尝试次数，key = `${path}|${level}`。
     *
     * 用途见 NOT_READY_MAX_RETRY 的说明：把冷却从终端态改成自愈态。
     */
    private notReadyTimers = new Map<string, ReturnType<typeof setTimeout>>();
    private notReadyAttempts = new Map<string, number>();

    /**
     * 在途请求的作废令牌：全局代次 + 该文件代次。
     *
     * 发起前取值、响应后比对，不一致即表示该响应属于已被作废的旧缓存。
     */
    private loadToken(sourcePath: string): string {
        return `${this.globalGeneration}|${this.pathGenerations.get(sourcePath) ?? 0}`;
    }

    private acquireInterleaved(minLen: number): Float32Array {
        for (let i = 0; i < this.interleavedPool.length; i++) {
            if (this.interleavedPool[i].buffer.byteLength / 4 >= minLen) {
                const buf = this.interleavedPool[i];
                this.interleavedPool.splice(i, 1);
                // 取出即收回所有权标记：该 buffer 可被再次 release 归还。
                this.pooledInterleavedBuffers.delete(buf.buffer);
                wfDiag_poolAcquire("interleaved", true);
                return new Float32Array(buf.buffer, 0, minLen);
            }
        }
        wfDiag_poolAcquire("interleaved", false);
        return new Float32Array(minLen);
    }

    /**
     * 已入池 buffer 的所有权标记：同一视图双重归还会让池里出现两份共享
     * 同一 backing buffer 的条目，后续两次 acquire 返回互相覆盖的视图。
     * WeakSet O(1) 查重，不阻止 buffer 被 GC。
     */
    private pooledInterleavedBuffers = new WeakSet<ArrayBufferLike>();

    releaseInterleaved(buf: Float32Array): void {
        const capacityOk =
            buf.length > 0 && this.interleavedPool.length < WaveformMipmapStoreImpl.POOL_MAX;
        const accepted = capacityOk && !this.pooledInterleavedBuffers.has(buf.buffer);
        if (accepted) {
            this.pooledInterleavedBuffers.add(buf.buffer);
            this.interleavedPool.push(new Float32Array(buf.buffer));
        }
        wfDiag_poolRelease("interleaved", accepted);
    }

    // ---------- LRU 缓存 helper ----------
    //
    // 设计说明：
    // - 利用 JS Map 自身的"插入顺序 = 迭代顺序"特性来记录 LRU 顺序，
    //   最旧的条目即为 keys().next().value。
    // - cacheGet: 读取并将命中的 key 移到末尾（视为最近访问）。
    // - cacheSet: 写入并保证不超过 MAX_FILE_CACHE_SIZE, 超出则淘汰最旧的。
    // - touchLru: 仅刷新顺序而不修改 entry, 适用于命中后无需重写值的场景。

    /**
     * 读取缓存条目；若命中则把该 key 提升到 LRU 末尾。
     */
    private cacheGet(sourcePath: string): FileMipmapCache | undefined {
        const entry = this.cache.get(sourcePath);
        if (entry !== undefined) {
            // 移到末尾以更新 LRU 顺序
            this.cache.delete(sourcePath);
            this.cache.set(sourcePath, entry);
        }
        return entry;
    }

    /**
     * 写入或覆盖缓存条目，并按 LRU 上限淘汰最旧条目。
     */
    private cacheSet(sourcePath: string, entry: FileMipmapCache): void {
        const previous = this.cache.get(sourcePath);
        if (previous) {
            // 删除旧位置，确保重新插入到末尾
            this.cache.delete(sourcePath);
            this.cacheBytes -= previous.bytes;
        }
        this.cache.set(sourcePath, entry);
        this.cacheBytes += entry.bytes;
        this.evictIfNeeded();
    }

    /**
     * 仅把命中的 key 提升为最近访问，不修改 entry 本身。
     */
    private touchLru(sourcePath: string): void {
        const entry = this.cache.get(sourcePath);
        if (entry === undefined) return;
        this.cache.delete(sourcePath);
        this.cache.set(sourcePath, entry);
    }

    /**
     * 当数据超过字节预算时，按 LRU 顺序淘汰最旧的**有字节贡献**的条目。
     * 被淘汰条目同步 notify "evicted" 状态以便 UI 释放任何关联视图缓存
     * （几何缓存持有指向被淘汰 buffer 的 subarray 视图，不通知的话视图
     * 会把 buffer 钉在内存里，cacheBytes 与真实占用背离）。
     *
     * 注意：不能用 "done" 通知驱逐 —— "done" 的消费方（波形面）把它解释为
     * “数据就绪”并强制全量重建，驱逐会因此触发一轮“空白重建 → 重载 →
     * 再重建”的可感知闪烁。
     *
     * 0 字节条目（缺失/损坏文件的负缓存标记）对预算无贡献：淘汰它们
     * 不会释放任何内存，只会丢掉失败状态，让已损坏文件重新打后端 ——
     * 因此跳过，让负缓存标记与条目同生共死。
     */
    private evictIfNeeded(): void {
        while (this.cacheBytes > MAX_CACHE_BYTES && this.cache.size > 1) {
            let oldestKey: string | undefined;
            for (const [key, entry] of this.cache) {
                if (entry.bytes > 0) {
                    oldestKey = key;
                    break;
                }
            }
            if (!oldestKey) break;
            const oldest = this.cache.get(oldestKey);
            this.cache.delete(oldestKey);
            this.cacheBytes -= oldest?.bytes ?? 0;
            // 驱逐必须是完整的作废语义（与 invalidate() 对齐）：递增该文件的
            // 代次 + 摘掉在途登记 + 作废"尚未就绪"重试。否则驱逐时仍在途的
            // loadLevel 落地后 applyDecoded 会重建刚驱逐的条目——"复活"路径
            // 绕过一次预算判定（下一轮驱逐仍会收敛，这里修正的是预算语义，
            // 不是泄漏）。
            this.pathGenerations.set(oldestKey, (this.pathGenerations.get(oldestKey) ?? 0) + 1);
            this.releaseInFlight(oldestKey);
            this.clearNotReadyRetry(oldestKey);
            this.notify(oldestKey, "evicted");
        }
    }

    // ---------- 公共 API ----------

    /**
     * 根据 samples_per_pixel 自动选择最佳 mipmap 级别
     */
    selectLevel(samplesPerPixel: number): 0 | 1 | 2 {
        if (samplesPerPixel <= SPP_THRESHOLDS[0]) return 0;
        if (samplesPerPixel <= SPP_THRESHOLDS[1]) return 1;
        return 2;
    }

    selectLevelStable(
        samplesPerPixel: number,
        previousLevel?: WaveformMipmapLevel | null,
    ): WaveformMipmapLevel {
        let newLevel: WaveformMipmapLevel;

        if (previousLevel == null) {
            newLevel = this.selectLevel(samplesPerPixel);
        } else {
            const enterL1 = SPP_THRESHOLDS[0] * SPP_HYSTERESIS_ENTER_SCALE;
            const exitL1 = SPP_THRESHOLDS[0] * SPP_HYSTERESIS_EXIT_SCALE;
            const enterL2 = SPP_THRESHOLDS[1] * SPP_HYSTERESIS_ENTER_SCALE;
            const exitL2 = SPP_THRESHOLDS[1] * SPP_HYSTERESIS_EXIT_SCALE;

            if (previousLevel === 0) {
                if (samplesPerPixel > enterL2) newLevel = 2;
                else if (samplesPerPixel > enterL1) newLevel = 1;
                else newLevel = 0;
            } else if (previousLevel === 1) {
                if (samplesPerPixel <= exitL1) newLevel = 0;
                else if (samplesPerPixel > enterL2) newLevel = 2;
                else newLevel = 1;
            } else {
                if (samplesPerPixel <= exitL1) newLevel = 0;
                else if (samplesPerPixel <= exitL2) newLevel = 1;
                else newLevel = 2;
            }
        }

        return newLevel;
    }

    /**
     * 获取指定文件指定级别的 peaks 数据
     *
     * 如果尚未加载，会自动发起请求并返回 null。
     * 数据加载完成后通过 listener 通知。
     */
    getPeaks(sourcePath: string, level: 0 | 1 | 2): LevelPeaks | null {
        const entry = this.cacheGet(sourcePath);
        if (!entry) {
            // 首次请求，发起加载
            this.loadLevel(sourcePath, level);
            return null;
        }

        const data = entry.levels[level];
        if (data) return data;

        // 该级别尚未加载
        if (!entry.loadingLevels.has(level)) {
            this.loadLevel(sourcePath, level);
        }
        return null;
    }

    /**
     * 获取指定文件在指定时间范围内的 peaks 切片
     *
     * 使用 Float32Array.subarray（零拷贝）返回切片。
     *
     * @param sourcePath 音频文件路径
     * @param level mipmap 级别
     * @param startSec 开始时间（秒）
     * @param durationSec 持续时间（秒）
     * @returns peaks 切片，或 null（数据未加载时）
     */
    getSlice(
        sourcePath: string,
        level: 0 | 1 | 2,
        startSec: number,
        durationSec: number,
    ): { min: Float32Array; max: Float32Array } | null {
        const peaks = this.getPeaks(sourcePath, level);
        if (!peaks) return null;

        const { sampleRate, divisionFactor, min, max } = peaks;
        if (sampleRate <= 0 || divisionFactor <= 0) return null;

        // 计算索引范围
        const startIdx = Math.max(0, Math.floor((startSec * sampleRate) / divisionFactor));
        const endIdx = Math.min(
            min.length,
            Math.ceil(((startSec + durationSec) * sampleRate) / divisionFactor),
        );

        if (endIdx <= startIdx) {
            return {
                min: EMPTY_F32,
                max: EMPTY_F32,
            };
        }

        // subarray 是零拷贝视图
        return {
            min: min.subarray(startIdx, endIdx),
            max: max.subarray(startIdx, endIdx),
        };
    }

    /**
     * 获取指定文件在指定时间范围内的 peaks 切片，并 resample 到目标像素宽度
     *
     * 返回 interleaved Float32Array [min0, max0, min1, max1, ...]，
     * 与 renderWaveform / applyGainsToPeaks 兼容。
     *
     * @param sourcePath 音频文件路径
     * @param spp samples_per_pixel（用于自动选级）
     * @param startSec 开始时间（秒，源文件坐标系）
     * @param durationSec 持续时间（秒）
     * @param targetWidth 目标像素宽度
     * @returns interleaved Float32Array 或 null（数据未加载时）
     */
    getResampledSlice(
        sourcePath: string,
        spp: number,
        startSec: number,
        durationSec: number,
        targetWidth: number,
        preferredLevel?: WaveformMipmapLevel,
    ): {
        interleaved: Float32Array;
        dataStartSec: number;
        dataDurationSec: number;
    } | null {
        const resolvedLevel = preferredLevel ?? this.selectLevel(spp);
        let peaks = this.getPeaks(sourcePath, resolvedLevel);
        if (!peaks) {
            peaks = this.getNearestLoadedLevel(sourcePath, resolvedLevel);
        }
        if (!peaks) return null;

        const slice = this.getSliceFromPeaks(peaks, startSec, durationSec);
        if (!slice) return null;

        const srcLen = slice.min.length;
        const w = Math.max(1, targetWidth);

        // 计算实际的数据时间范围（用于 renderWaveform 的 dataStartSec/dataDurationSec）
        const { sampleRate, divisionFactor } = peaks;
        const startIdx = Math.max(0, Math.floor((startSec * sampleRate) / divisionFactor));
        const endIdx = Math.min(
            peaks.min.length,
            Math.ceil(((startSec + durationSec) * sampleRate) / divisionFactor),
        );
        const dataStartSec = (startIdx * divisionFactor) / sampleRate;
        const dataDurationSec = ((endIdx - startIdx) * divisionFactor) / sampleRate;

        if (srcLen === 0) {
            return {
                interleaved: EMPTY_F32,
                dataStartSec,
                dataDurationSec,
            };
        }

        // 从复用池获取 Buffer
        const interleaved = this.acquireInterleaved(w * 2);

        if (w >= srcLen) {
            // 上采样：线性插值
            // 提取除法常数，消除循环内反复计算的除法与乘法开销
            const invWM1 = w > 1 ? 1 / (w - 1) : 0;
            const scale = (srcLen - 1) * invWM1;

            for (let i = 0; i < w; i++) {
                const srcPos = srcLen > 1 ? i * scale : 0;
                const idx = Math.floor(srcPos);
                const frac = srcPos - idx;

                if (idx >= srcLen - 1) {
                    interleaved[i * 2] = slice.min[srcLen - 1];
                    interleaved[i * 2 + 1] = slice.max[srcLen - 1];
                } else {
                    interleaved[i * 2] = slice.min[idx] * (1 - frac) + slice.min[idx + 1] * frac;
                    interleaved[i * 2 + 1] =
                        slice.max[idx] * (1 - frac) + slice.max[idx + 1] * frac;
                }
            }
        } else {
            // 每像素取 min/max 聚合
            // 提取线性步长常量
            const srcStep = srcLen / w;

            for (let i = 0; i < w; i++) {
                // 使用乘法和加法替代原本的 4 次浮点乘除运算
                const srcStart = i * srcStep;
                const srcEnd = srcStart + srcStep;

                const iStart = Math.max(0, Math.floor(srcStart));
                const iEnd = Math.min(srcLen - 1, Math.ceil(srcEnd));

                let pMin = Infinity;
                let pMax = -Infinity;
                for (let j = iStart; j <= iEnd; j++) {
                    if (slice.min[j] < pMin) pMin = slice.min[j];
                    if (slice.max[j] > pMax) pMax = slice.max[j];
                }

                interleaved[i * 2] = pMin === Infinity ? 0 : pMin;
                interleaved[i * 2 + 1] = pMax === -Infinity ? 0 : pMax;
            }
        }

        return { interleaved, dataStartSec, dataDurationSec };
    }

    getBestSlice(
        sourcePath: string,
        preferredLevel: WaveformMipmapLevel,
        startSec: number,
        durationSec: number,
    ): { min: Float32Array; max: Float32Array } | null {
        let peaks = this.getPeaks(sourcePath, preferredLevel);
        if (!peaks) {
            peaks = this.getNearestLoadedLevel(sourcePath, preferredLevel);
        }
        if (!peaks) return null;
        return this.getSliceFromPeaks(peaks, startSec, durationSec);
    }

    getInterleavedSlice(
        sourcePath: string,
        preferredLevel: WaveformMipmapLevel,
        startSec: number,
        durationSec: number,
    ): {
        interleaved: Float32Array;
        dataStartSec: number;
        dataDurationSec: number;
    } | null {
        let peaks = this.getPeaks(sourcePath, preferredLevel);
        if (!peaks) {
            peaks = this.getNearestLoadedLevel(sourcePath, preferredLevel);
        }
        if (!peaks) return null;

        const slice = this.getSliceFromPeaks(peaks, startSec, durationSec);
        if (!slice) return null;

        const { sampleRate, divisionFactor } = peaks;
        const startIdx = Math.max(0, Math.floor((startSec * sampleRate) / divisionFactor));
        const endIdx = Math.min(
            peaks.min.length,
            Math.ceil(((startSec + durationSec) * sampleRate) / divisionFactor),
        );
        const dataStartSec = (startIdx * divisionFactor) / sampleRate;
        const dataDurationSec = Math.max(0, ((endIdx - startIdx) * divisionFactor) / sampleRate);

        const len = slice.min.length;
        const interleaved = this.acquireInterleaved(len * 2);
        for (let i = 0; i < len; i++) {
            interleaved[i * 2] = slice.min[i] ?? 0;
            interleaved[i * 2 + 1] = slice.max[i] ?? 0;
        }

        return {
            interleaved,
            dataStartSec,
            dataDurationSec,
        };
    }

    /**
     * 获取零拷贝 min/max 视图及其实际时间边界。
     *
     * 共享 WebGL/Canvas surface 直接消费这些 subarray，避免每帧构造
     * interleaved、gain 和 downsample 中间数组。
     *
     * 声道语义（与后端 channel_mode 条件化一致）：
     * - 有效声道数 = 2（stereo 源 × Normal/Swap）：返回 ch0/ch1 两个平面
     *   视图（`channels: 2` + `ch1Min/ch1Max`）；Swap 交换两个平面的角色；
     *   此时 `min/max` 为 ch0 平面（供单带兜底消费）。
     * - 有效声道数 = 1（mono 源，或 MonoMix/MonoLeft/MonoRight）：返回单带
     *   视图 —— MonoLeft 取 ch0、MonoRight 取 ch1、其余取跨声道合并包络
     *   （MonoMix 的混合显示与合并包络在视觉上等价）。
     */
    getBestSliceView(
        sourcePath: string,
        preferredLevel: WaveformMipmapLevel,
        startSec: number,
        durationSec: number,
        channelMode?: number,
        sourceChannels?: number,
    ): {
        min: Float32Array;
        max: Float32Array;
        dataStartSec: number;
        dataDurationSec: number;
        /** 有效声道数：2 时 ch1Min/ch1Max 为第二声道视图 */
        channels: 1 | 2;
        ch1Min?: Float32Array;
        ch1Max?: Float32Array;
    } | null {
        let peaks = this.getPeaks(sourcePath, preferredLevel);
        if (!peaks) peaks = this.getNearestLoadedLevel(sourcePath, preferredLevel);
        if (!peaks) return null;

        const { sampleRate, divisionFactor } = peaks;
        const startIdx = Math.max(0, Math.floor((startSec * sampleRate) / divisionFactor));
        const endIdx = Math.min(
            peaks.min.length,
            Math.ceil(((startSec + durationSec) * sampleRate) / divisionFactor),
        );
        if (endIdx <= startIdx) return null;

        const dataStartSec = (startIdx * divisionFactor) / sampleRate;
        const dataDurationSec = ((endIdx - startIdx) * divisionFactor) / sampleRate;
        // sourceChannels 的"缺失"在生产路径上表现为 **0** 而非 undefined：
        // 工程加载把 `source_channels <= 0` 映射为 undefined，sceneBuilder 又
        // 把缺失元数据强转为 0（`clip.sourceChannels ?? 0`）。于是
        // `sourceChannels ?? peaks.channels` 拦不住 0 —— effectiveChannels 会
        // 把 0 当成单声道，立体声 L/R 双带渲染静默退化为合并单带。因此先做
        // 归一化：非正数一律回退峰值数据自身的 channels（v1 峰值数据报告
        // channels: 1，下面的第二道闸仍然有效）。
        const src = sourceChannels != null && sourceChannels > 0 ? sourceChannels : peaks.channels;
        const effChannels = effectiveChannels(src, channelMode);

        if (effChannels === 2 && peaks.channels === 2) {
            const mode = normalizeChannelMode(channelMode);
            // Swap 交换平面角色：主平面为右声道。
            const [primary, secondary] =
                mode === 1 ? [peaks.ch1Min, peaks.ch0Min] : [peaks.ch0Min, peaks.ch1Min];
            const [primaryMax, secondaryMax] =
                mode === 1 ? [peaks.ch1Max, peaks.ch0Max] : [peaks.ch0Max, peaks.ch1Max];
            return {
                min: primary.subarray(startIdx, endIdx),
                max: primaryMax.subarray(startIdx, endIdx),
                dataStartSec,
                dataDurationSec,
                channels: 2,
                ch1Min: secondary.subarray(startIdx, endIdx),
                ch1Max: secondaryMax.subarray(startIdx, endIdx),
            };
        }

        // 等效单声道：按模式选择展示平面。
        const mode = normalizeChannelMode(channelMode);
        let min = peaks.min;
        let max = peaks.max;
        if (peaks.channels === 2) {
            if (mode === 3) {
                min = peaks.ch0Min;
                max = peaks.ch0Max;
            } else if (mode === 4) {
                min = peaks.ch1Min;
                max = peaks.ch1Max;
            }
        }
        return {
            min: min.subarray(startIdx, endIdx),
            max: max.subarray(startIdx, endIdx),
            dataStartSec,
            dataDurationSec,
            channels: 1,
        };
    }

    /**
     * 预加载文件的所有三级 mipmap 数据
     *
     * 音频导入/项目打开时调用。
     */
    async preload(sourcePath: string): Promise<void> {
        // 所有级别都已知失败时不再触发后端计算（例如源文件已缺失）。
        const existing = this.cache.get(sourcePath);
        if (existing && existing.failedLevels.size >= LEVEL_COUNT) return;

        // 先通知后端预计算（触发磁盘缓存）
        try {
            await waveformApi.preloadWaveformMipmap(sourcePath);
        } catch {
            // 预加载失败不影响后续按需加载
        }

        // 并行加载所有三级
        const promises: Promise<void>[] = [];
        for (let level = 0; level < LEVEL_COUNT; level++) {
            promises.push(this.loadLevel(sourcePath, level as 0 | 1 | 2));
        }
        await Promise.allSettled(promises);
    }

    /**
     * 批量预加载多个文件的 mipmap 数据（仅 L2 轻量级，L0/L1 按需加载）
     *
     * L2 数据量约为 L0 的 1/250，500 文件仅需 ~13MB。
     * 用户缩放时 getPeaks 按需触发 L0/L1 的 loadLevel。
     * 加载期间通过 getNearestLoadedLevel 回落已有数据，避免闪烁。
     *
     * @param sourcePaths 需要预加载的音频文件路径数组
     */
    async batchPreload(sourcePaths: string[]): Promise<void> {
        if (sourcePaths.length === 0) return;

        const needed = sourcePaths.filter((sp) => {
            const entry = this.cache.get(sp);
            if (!entry) return true;
            // L2 已确认失败（解码损坏/文件缺失）时不再自动重试。
            if (entry.failedLevels.has(2)) return false;
            // 至少 L2 未加载则需要
            if (entry.levels[2] != null) return false;
            // 已有单发 loadLevel(2) 在途 → 交给它，避免同一文件双请求。
            if (this.loadingPromises.has(`${sp}|2`)) return false;
            // 冷却期（上次拿到空结果 = 后端暂未就绪）内不重复请求。
            const until = this.retryCooldownUntil.get(`${sp}|2`);
            return until == null || Date.now() >= until;
        });

        if (needed.length === 0) return;

        // 通知进入 loading 状态（仅标记 L2），并把本批次注册进共享去重表：
        // 否则批预载在途时并发的 loadLevel(2) 找不到已有 Promise，会对
        // 同一批文件再发一轮相同请求。
        const registered: string[] = [];
        const registeredEntries: FileMipmapCache[] = [];
        for (const sp of needed) {
            if (this.loadingPromises.has(`${sp}|2`)) continue;
            let entry = this.cache.get(sp);
            if (!entry) {
                entry = {
                    sampleRate: 0,
                    levels: [null, null, null],
                    loadingLevels: new Set(),
                    failedLevels: new Set(),
                    bytes: 0,
                };
                this.cacheSet(sp, entry);
            } else {
                this.touchLru(sp);
            }
            entry.loadingLevels.add(2);
            this.notify(sp, "loading");
            registered.push(sp);
            registeredEntries.push(entry);
        }

        if (registered.length === 0) {
            return;
        }

        // 令牌快照（**发起前**、逐文件）：响应回来时某个文件的缓存可能已被
        // invalidate()/clear() 作废。旧实现把快照放在 await 之后，于是这个
        // 校验恒为假、形同虚设。
        const requestTokens = registered.map((sp) => this.loadToken(sp));
        let selfPromise: Promise<void> | null = null;

        const batchPromise = (async () => {
            try {
                // 只请求 L2：本路径只落地 L2（见下方"仅解码 L2"）。让后端别把
                // L0/L1 也编码传输、再由前端丢弃 —— L0 单级就是 ≈159MB/小时素材
                // 的 peaks，base64 后更大，长文件批量预载时纯属浪费。
                const batchResult = await waveformApi.batchGetWaveformMipmap(registered, [2]);

                // 【逐源结果】后端对每条源各回一条 `{ok, pending, error, data}`。
                // 整批要么全成功、要么整体报错的旧协议逼着调用方"猜"：一条源被拒绝
                // （未授权 / 读不出来）时，其余文件只能退回逐个重试。
                for (const entry of batchResult) {
                    const sourcePath = entry.path;
                    const index = registered.indexOf(sourcePath);
                    if (index >= 0 && this.loadToken(sourcePath) !== requestTokens[index]) {
                        // 该文件已被作废：丢弃本条响应，并按需补发一次
                        // （与 loadLevel 同一套语义，避免"丢了就没人再要"）。
                        this.requeueIfMissing(sourcePath, 2);
                        continue;
                    }
                    // 【终态失败】后端已判定这条源出不了数据：记负缓存并通知 error，
                    // **绝不排重试** —— 重试只会把同一个错误刷满日志，而波形永远
                    // 不会出现。它与下面的"尚未就绪"必须走两条不同的路。
                    if (!entry.ok && !entry.pending) {
                        const cached = this.cache.get(sourcePath);
                        if (cached) cached.failedLevels.add(2);
                        this.notify(sourcePath, "error", entry.error ?? "batch source unavailable");
                        continue;
                    }
                    // 仅解码 L2（索引 2），L0/L1 丢弃。
                    //
                    // 单个坏条目必须**逐文件**兜住：这段代码原本与 IPC 调用共用
                    // 外层 try —— 一个畸形载荷（例如非数组条目）会冲出整个循环，
                    // finally 删掉全部共享 Promise 后对**每个**已注册文件逐个
                    // preload 重试（几十个文件 = 重试风暴）。逐文件 try/catch
                    // 后，坏条目只把**自己**标进 L2 负缓存并通知 error，批次里
                    // 其余文件照常落地。
                    try {
                        const l2Base64 = entry.data?.[2];
                        if (l2Base64) {
                            const decoded = decodeWaveformFromBase64(l2Base64);
                            if (decoded) {
                                this.applyDecoded(sourcePath, 2, decoded);
                                this.notify(sourcePath, "done");
                            } else {
                                const entry = this.cache.get(sourcePath);
                                if (entry) entry.failedLevels.add(2);
                                this.notify(sourcePath, "error", "batch decode L2 failure");
                            }
                        } else {
                            // 无数据 = 后端尚未就绪（波形分析/首次计算未完成；逐源结果里
                            // 就是 `pending`），是
                            // **瞬时**条件：绝不能写 failedLevels——否则打开工程
                            // 瞬间的抢先批量请求会把 L2 永久毒化，波形要等用户
                            // 滚动/缩放才出现。进入重试冷却；与单发路径一样，
                            // 必须自己排重试而不能只等 refresh()（见
                            // NOT_READY_MAX_RETRY 的死锁说明）。
                            this.retryCooldownUntil.set(
                                `${sourcePath}|2`,
                                Date.now() + RETRY_NOT_READY_COOLDOWN_MS,
                            );
                            this.notify(sourcePath, "loading");
                            this.scheduleNotReadyRetry(sourcePath, 2);
                        }
                    } catch (err) {
                        const entry = this.cache.get(sourcePath);
                        if (entry) entry.failedLevels.add(2);
                        const msg = err instanceof Error ? err.message : String(err);
                        this.notify(sourcePath, "error", msg);
                    }
                }
            } catch (err) {
                frontendLog(
                    "warn",
                    "[WaveformMipmapStore] batchPreload failed, falling back to individual preload:",
                    err,
                );
                // 回退前先注销本批次的共享 Promise：loadLevel 以它做去重，
                // 保留键会让回退路径的 loadLevel(2) 等待本批次自身 → 死锁。
                for (const sp of registered) {
                    this.loadingPromises.delete(`${sp}|2`);
                }
                const promises = registered.map((sp) => this.preload(sp));
                await Promise.allSettled(promises);
            } finally {
                for (let i = 0; i < registered.length; i += 1) {
                    // 只清**本批次自己登记的**那个 entry：期间可能已被
                    // invalidate 并换成新 entry，误清新请求的标记会让它在
                    // getPeaks 里被判定为"没人在加载"而重复发请求。
                    registeredEntries[i].loadingLevels.delete(2);
                    const key = `${registered[i]}|2`;
                    if (this.loadingPromises.get(key) === selfPromise) {
                        this.loadingPromises.delete(key);
                    }
                }
            }
        })();

        selfPromise = batchPromise;
        for (const sp of registered) {
            this.loadingPromises.set(`${sp}|2`, batchPromise);
        }

        await batchPromise;
    }

    /**
     * 检查指定文件的指定级别是否已缓存
     */
    hasLevel(sourcePath: string, level: 0 | 1 | 2): boolean {
        const entry = this.cache.get(sourcePath);
        // 注意：此处仅做存在性检查, 不刷新 LRU 顺序; 真正消费 peaks 的 getPeaks /
        // getInterleavedSlice 等路径会通过 cacheGet 刷新顺序。
        return entry?.levels[level] != null;
    }

    /**
     * 清除指定文件缓存
     */
    invalidate(sourcePath: string): void {
        this.cacheBytes -= this.cache.get(sourcePath)?.bytes ?? 0;
        this.cache.delete(sourcePath);
        // 换源/重载时让重试冷却一并失效，新来源立即可以重新请求。
        this.retryCooldownUntil.delete(`${sourcePath}|0`);
        this.retryCooldownUntil.delete(`${sourcePath}|1`);
        this.retryCooldownUntil.delete(`${sourcePath}|2`);
        // 代次递增：本文件（**仅限本文件**）的在途响应作废。
        this.pathGenerations.set(sourcePath, (this.pathGenerations.get(sourcePath) ?? 0) + 1);
        // 该文件已被换源/重算：残留的"尚未就绪"重试必须一并作废。
        this.clearNotReadyRetry(sourcePath);
        // ★ 在途登记必须同步清除。否则 `refresh()` → `invalidate()` →
        // `batchPreload()` 的铁三角会被自己的判重挡死：
        //   - batchPreload 见 `loadingPromises.has(path|2)` 就把该文件滤掉，
        //     registered 为空 → 一个请求都不发；
        //   - 而那个在途 Promise 又因为代次不匹配被整包丢弃；
        //   - 后续 getPeaks() 拿到的也还是这个（必然空转的）旧 Promise。
        // 结果：该文件既无数据、也无新请求、更无通知 → 波形永久空白。
        this.releaseInFlight(sourcePath);
    }

    /**
     * 丢弃某文件的在途加载登记。
     *
     * 只摘掉 `loadingPromises` 里的键（Promise 本身仍在跑，只是它的结果不再
     * 被采纳 —— 由 `loadToken` 校验兜底），这样紧随其后的 `loadLevel` /
     * `batchPreload` 能立刻发出新请求，不必等旧 Promise 落地。
     */
    private releaseInFlight(sourcePath: string): void {
        for (let level = 0; level < LEVEL_COUNT; level += 1) {
            this.loadingPromises.delete(`${sourcePath}|${level}`);
        }
    }

    /**
     * 将文件标记为当前不可用（缺失/无法读取）。
     *
     * 与加载失败的自然负缓存一致：所有级别在 invalidate() 前都不会再发起
     * 自动加载，避免缺失文件在渲染循环中被反复请求并持续触发后端进度事件。
     * 若后续通过重新指定文件等方式恢复，replaceClipSourceRemote 会调用
     * invalidate() 清除该标记。
     */
    markUnavailable(sourcePath: string): void {
        const normalized = sourcePath;
        if (!normalized) return;

        let entry = this.cache.get(normalized);
        if (!entry) {
            entry = {
                sampleRate: 0,
                levels: [null, null, null],
                loadingLevels: new Set(),
                failedLevels: new Set(),
                bytes: 0,
            };
            this.cacheSet(normalized, entry);
        } else {
            this.touchLru(normalized);
        }

        const wasAlreadyMarked = entry.failedLevels.size >= LEVEL_COUNT;
        for (let level = 0; level < LEVEL_COUNT; level++) {
            entry.failedLevels.add(level);
        }
        if (!wasAlreadyMarked) {
            this.notify(normalized, "error", "source unavailable");
        }
    }

    /**
     * 数据就绪信号（后端 `waveform_analysis_progress` 的 done/cached 事件，
     * 或调用方主动重试）：清除该文件的重试冷却与失败负缓存，并按需重载。
     *
     * 打开工程瞬间的首次预加载/绘制常早于后端分析完成，拿到的是空结果；
     * 若没有本入口，曾被误判失败的级别只能等 `invalidate()`（换源）才恢复，
     * 波形要等用户滚动/缩放才出现。数据就绪后由 listener（"done"）驱动
     * 各波形面重绘。
     */
    refresh(sourcePath: string): void {
        if (!sourcePath) return;
        this.retryCooldownUntil.delete(`${sourcePath}|0`);
        this.retryCooldownUntil.delete(`${sourcePath}|1`);
        this.retryCooldownUntil.delete(`${sourcePath}|2`);
        const entry = this.cacheGet(sourcePath);
        if (!entry) {
            return;
        }
        const poisoned = entry.failedLevels.size > 0;
        const nothingLoaded =
            entry.levels[0] == null && entry.levels[1] == null && entry.levels[2] == null;
        if (!poisoned && !nothingLoaded) return;

        // ★ 有加载在途时**绝不能** invalidate。
        //
        // 后端每次 `get_or_compute_waveform_peaks_v2` 内存命中都会 emit
        // `cached`，而 `batch_get_waveform_mipmap` 每个文件各调一次 ——
        // 也就是说 **"向后端要一次数据"必然触发一次 `cached` 事件**，事件又
        // 会回到本函数。若此刻数据还没落地就 invalidate：
        //
        //   refresh() → invalidate(代次++) → batchPreload 发新请求
        //     → 后端再 emit `cached` → 再 refresh() → 再 invalidate …
        //
        // 每一轮都把上一轮的在途响应按代次作废，**数据永远写不进缓存**，
        // L0/L1 的在途加载也接连被杀（日志实测：`mipmap.load` 紧跟
        // `staleDrop` 无限交替，130ms 内二十余轮 IPC）——这就是"波形永不
        // 出现 + 无论工程大小都一直卡顿"的根源。
        //
        // 在途请求要么成功（applyDecoded 清 failedLevels、notify "done"
        // 驱动重绘），要么空结果走"未就绪自愈重试"。两条路都会收敛，等它
        // 即可；invalidate 只该发生在真正无人负责该文件数据的时候。
        const inFlight =
            entry.loadingLevels.size > 0 ||
            [0, 1, 2].some((level) => this.loadingPromises.has(`${sourcePath}|${level}`));
        if (inFlight) return;

        // 清掉陈旧条目后整体重载（含三级），后端此时应已就绪。
        this.invalidate(sourcePath);
        void this.batchPreload([sourcePath]);
    }

    /**
     * 清除所有缓存
     */
    clear(): void {
        this.cache.clear();
        this.cacheBytes = 0;
        this.interleavedPool.length = 0;
        // 在途请求与重试冷却一并清空：否则 clear() 之后完成的在途加载会
        // 通过 applyDecoded 让"已清空"的缓存悄悄复活，冷却键也会残留。
        this.loadingPromises.clear();
        this.retryCooldownUntil.clear();
        for (const timer of this.notReadyTimers.values()) clearTimeout(timer);
        this.notReadyTimers.clear();
        this.notReadyAttempts.clear();
        // 全局代次递增：所有在途响应作废（按文件代次表一并复位，避免残留
        // 令牌让新加载被误判为过期）。
        this.globalGeneration += 1;
        this.pathGenerations.clear();
    }

    /**
     * 添加加载状态监听器
     */
    addListener(cb: LoadCallback): () => void {
        this.listeners.add(cb);
        return () => this.listeners.delete(cb);
    }

    /**
     * 获取当前缓存的文件数量
     */
    get size(): number {
        return this.cache.size;
    }

    // ---------- 内部方法 ----------

    /**
     * 加载指定文件的指定级别（异步，去重）
     *
     * 返回的 Promise 可被多次 await，确保 preload 能等待正在进行的加载。
     */
    private loadLevel(sourcePath: string, level: 0 | 1 | 2): Promise<void> {
        // 确保缓存条目存在
        let entry = this.cache.get(sourcePath);
        if (!entry) {
            entry = {
                sampleRate: 0,
                levels: [null, null, null],
                loadingLevels: new Set(),
                failedLevels: new Set(),
                bytes: 0,
            };
            this.cacheSet(sourcePath, entry);
        } else {
            this.touchLru(sourcePath);
        }
        // 闭包内需要稳定引用：`entry` 是 let，TS 不会把窄化结果带进 async
        // 闭包（原实现只能靠 `entry!` 断言）。
        const ownedEntry = entry;

        // 已加载 → 立即返回
        if (entry.levels[level]) return Promise.resolve();

        // 已确认失败 → 不再自动重试，避免缺失文件在每次渲染时反复触发后端计算。
        if (entry.failedLevels.has(level)) return Promise.resolve();

        // 冷却期（上次拿到空结果 = 后端暂未就绪）内不重复请求，等待
        // refresh()（波形分析完成事件）或冷却结束后的下一次绘制重试。
        const retryKey = `${sourcePath}|${level}`;
        const cooldownUntil = this.retryCooldownUntil.get(retryKey);
        if (cooldownUntil != null && Date.now() < cooldownUntil) return Promise.resolve();

        // 正在加载 → 返回已有 Promise（等待完成）
        const promiseKey = `${sourcePath}|${level}`;
        const existing = this.loadingPromises.get(promiseKey);
        if (existing) return existing;

        entry.loadingLevels.add(level);
        this.notify(sourcePath, "loading");
        // 在途令牌快照（**必须在发起前取**）：响应回来时该文件的缓存可能
        // 已被 clear()/invalidate() 作废。
        const requestToken = this.loadToken(sourcePath);
        let selfPromise: Promise<void> | null = null;

        const promise = (async () => {
            let stale = false;
            try {
                const raw = await waveformApi.getWaveformMipmapBinary(sourcePath, level);
                // 令牌不匹配 = 响应属于已被清除/换源的旧缓存：整体丢弃，
                // 不得让旧数据复活（也不得重新创建缓存条目）。
                // 丢弃**不是终态**——见 finally 里的 requeueIfMissing。
                if (this.loadToken(sourcePath) !== requestToken) {
                    stale = true;
                    return;
                }
                const decoded = decodeWaveformFromBase64(raw);

                if (decoded) {
                    this.applyDecoded(sourcePath, level, decoded);
                    this.clearNotReadyRetry(sourcePath, level);
                    this.notify(sourcePath, "done");
                } else if (raw === "") {
                    // 空串 = 后端尚未就绪（波形分析/首次计算未完成），
                    // 是**瞬时**条件：绝不写 failedLevels（否则打开工程
                    // 瞬间的抢先请求会把该级别永久毒化，波形要等用户
                    // 滚动/缩放才出现）。进入重试冷却——但**不能只等
                    // refresh()**：见 NOT_READY_MAX_RETRY，必须自己排重试。
                    this.retryCooldownUntil.set(retryKey, Date.now() + RETRY_NOT_READY_COOLDOWN_MS);
                    this.notify(sourcePath, "loading");
                    this.scheduleNotReadyRetry(sourcePath, level);
                } else {
                    // 非空但解码失败 = 数据损坏，视为永久失败。
                    const current = this.cache.get(sourcePath);
                    if (current) current.failedLevels.add(level);
                    this.notify(sourcePath, "error", "decode failed");
                }
            } catch (err) {
                const msg = err instanceof Error ? err.message : String(err);
                if (isMipmapPayloadTooLarge(msg)) {
                    // 这一级太大，不是这条源坏了：拉黑**这一级**（不再重犯），并立刻
                    // 请求粗一级。降级之后用户仍然看得到波形，只是分辨率更粗。
                    const current = this.cache.get(sourcePath);
                    if (current) current.failedLevels.add(level);
                    this.notify(sourcePath, "error", msg);
                    if (level < 2) {
                        void this.loadLevel(sourcePath, (level + 1) as 0 | 1 | 2);
                    }
                    return;
                }
                if (isSourceNotAuthorizedYet(msg)) {
                    // 旧后端用一条**错误**回答"这条源还没被授权"。它与"文件真的不可用"
                    // 不是一回事：写成 failedLevels 会让波形永久消失到重载为止 —— 用户
                    // 报的"新导入的 Clip 不显示波形、重载后才恢复"正是这条路径。按
                    // "尚未就绪"处理，与新后端的空载荷走同一条冷却 + 有界重试。
                    this.retryCooldownUntil.set(retryKey, Date.now() + RETRY_NOT_READY_COOLDOWN_MS);
                    this.notify(sourcePath, "loading");
                    this.scheduleNotReadyRetry(sourcePath, level);
                    return;
                }
                const current = this.cache.get(sourcePath);
                if (current) current.failedLevels.add(level);
                this.notify(sourcePath, "error", msg);
            } finally {
                ownedEntry.loadingLevels.delete(level);
                // 只摘掉**自己**的登记：作废路径可能已经清掉旧键并登记了新
                // 请求，无条件 delete 会把新请求连坐掉（又一次“无人重试”）。
                if (this.loadingPromises.get(promiseKey) === selfPromise) {
                    this.loadingPromises.delete(promiseKey);
                }
                if (stale) this.requeueIfMissing(sourcePath, level);
            }
        })();

        selfPromise = promise;
        this.loadingPromises.set(promiseKey, promise);
        return promise;
    }

    /**
     * 清掉某个（或某文件全部）级别的"尚未就绪"重试状态。
     *
     * 数据到手、缓存条目作废、整体清空时都必须调用，否则定时器会在之后
     * 把已经不需要的重试重新点起来。
     */
    private clearNotReadyRetry(sourcePath: string, level?: 0 | 1 | 2): void {
        if (level == null) {
            for (let l = 0; l < LEVEL_COUNT; l += 1) {
                this.clearNotReadyRetry(sourcePath, l as 0 | 1 | 2);
            }
            return;
        }
        const key = `${sourcePath}|${level}`;
        const timer = this.notReadyTimers.get(key);
        if (timer != null) {
            clearTimeout(timer);
            this.notReadyTimers.delete(key);
        }
        this.notReadyAttempts.delete(key);
    }

    /**
     * 为"后端暂未就绪"排一次自动重试（有界）。
     *
     * 冷却到点后先摘掉冷却键（否则 loadLevel 会立刻被冷却挡回去），再补发
     * 一次请求；成功则 notify "done"，波形面随即重绘——全程不需要用户操作。
     */
    private scheduleNotReadyRetry(sourcePath: string, level: 0 | 1 | 2): void {
        const key = `${sourcePath}|${level}`;
        if (this.notReadyTimers.has(key)) return;
        const attempts = this.notReadyAttempts.get(key) ?? 0;
        if (attempts >= NOT_READY_MAX_RETRY) return;
        this.notReadyAttempts.set(key, attempts + 1);
        const timer = setTimeout(() => {
            this.notReadyTimers.delete(key);
            this.retryCooldownUntil.delete(key);
            this.requeueIfMissing(sourcePath, level);
        }, RETRY_NOT_READY_COOLDOWN_MS + 50);
        this.notReadyTimers.set(key, timer);
    }

    /**
     * 过期响应被丢弃后的补发。
     *
     * 【为什么必须有它】只丢不补 = 终态：既没有数据、也没有通知，波形面
     * 永远等不到重绘时机，波形要等用户滚动/缩放触发全量重建才出现 —— 正是
     * 本修复要根治的症状（"分析完成后波形仍空白"）。
     *
     * 【什么时候不补】缓存里已经没有该条目时说明没人再需要它（invalidate/
     * clear 之后尚未有人重新登记），补发会把刚作废的旧数据重新拉回来，
     * 违背代次机制的初衷，故直接放弃。
     */
    private requeueIfMissing(sourcePath: string, level: 0 | 1 | 2): void {
        const entry = this.cache.get(sourcePath);
        if (!entry || entry.levels[level]) return;
        if (entry.failedLevels.has(level)) return;
        if (entry.loadingLevels.has(level)) return;
        const cooldownUntil = this.retryCooldownUntil.get(`${sourcePath}|${level}`);
        if (cooldownUntil != null && Date.now() < cooldownUntil) return;
        void this.loadLevel(sourcePath, level);
    }

    /**
     * 将解码后的二进制数据写入缓存
     */
    private applyDecoded(sourcePath: string, level: number, decoded: WaveformMipmapBinary): void {
        let entry = this.cache.get(sourcePath);
        if (!entry) {
            entry = {
                sampleRate: decoded.sampleRate,
                levels: [null, null, null],
                loadingLevels: new Set(),
                failedLevels: new Set(),
                bytes: 0,
            };
            this.cacheSet(sourcePath, entry);
        } else {
            this.touchLru(sourcePath);
        }

        entry.sampleRate = decoded.sampleRate;
        const clampedLevel = Math.min(level, 2) as 0 | 1 | 2;
        entry.failedLevels.delete(clampedLevel);
        this.retryCooldownUntil.delete(`${sourcePath}|${clampedLevel}`);
        const previous = entry.levels[clampedLevel];
        // 记账口径 = 真实驻留（backing buffer + 立体声合并拷贝），见 residencyBytes。
        const previousBytes = previous ? residencyBytes(previous) : 0;
        const next: LevelPeaks = {
            min: decoded.min,
            max: decoded.max,
            divisionFactor: decoded.divisionFactor,
            sampleRate: decoded.sampleRate,
            channels: decoded.channels,
            ch0Min: decoded.ch0Min,
            ch0Max: decoded.ch0Max,
            ch1Min: decoded.ch1Min,
            ch1Max: decoded.ch1Max,
            backingBytes: decoded.backingBytes,
        };
        const nextBytes = residencyBytes(next);
        entry.levels[clampedLevel] = next;
        entry.bytes += nextBytes - previousBytes;
        this.cacheBytes += nextBytes - previousBytes;
        this.evictIfNeeded();
    }

    private getSliceFromPeaks(
        peaks: LevelPeaks,
        startSec: number,
        durationSec: number,
    ): { min: Float32Array; max: Float32Array } | null {
        const { sampleRate, divisionFactor, min, max } = peaks;
        if (sampleRate <= 0 || divisionFactor <= 0) return null;

        const startIdx = Math.max(0, Math.floor((startSec * sampleRate) / divisionFactor));
        const endIdx = Math.min(
            min.length,
            Math.ceil(((startSec + durationSec) * sampleRate) / divisionFactor),
        );

        if (endIdx <= startIdx) {
            return {
                min: EMPTY_F32,
                max: EMPTY_F32,
            };
        }

        return {
            min: min.subarray(startIdx, endIdx),
            max: max.subarray(startIdx, endIdx),
        };
    }

    private getNearestLoadedLevel(
        sourcePath: string,
        preferredLevel: 0 | 1 | 2,
    ): LevelPeaks | null {
        const entry = this.cacheGet(sourcePath);
        if (!entry) return null;

        const offsets = [0, -1, 1, -2, 2] as const;
        for (const offset of offsets) {
            const candidate = preferredLevel + offset;
            if (candidate < 0 || candidate >= LEVEL_COUNT) continue;
            const peaks = entry.levels[candidate as 0 | 1 | 2];
            if (peaks) return peaks;
        }

        return null;
    }

    /**
     * 通知所有监听器
     */
    private notify(
        sourcePath: string,
        status: "loading" | "done" | "error" | "evicted",
        error?: string,
    ): void {
        for (const cb of this.listeners) {
            try {
                cb(sourcePath, status, error);
            } catch {
                // 忽略监听器错误
            }
        }
    }
}

/** 全局单例 */
export const waveformMipmapStore = new WaveformMipmapStoreImpl();

// ── 诊断：注册 mipmap 文件缓存大小 ──
wfDiag_setMipmapSizeFn(() => waveformMipmapStore.size);

// ── 诊断：注册 interleaved 池 ──
wfDiag_poolRegister("interleaved", () => waveformMipmapStore["interleavedPool"].length);
