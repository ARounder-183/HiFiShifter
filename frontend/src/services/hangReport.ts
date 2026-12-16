/**
 * hangReport — 挂起记录**落盘**的那一层。
 *
 * # 为什么必须落盘
 *
 * 主线程永久阻塞时进程会被任务管理器杀掉，内存里的任何东西（上一轮的
 * `markUiAction` 状态）都随之消失。日志文件是唯一能活过进程死亡的介质，而写日志要
 * 走 IPC —— IPC 又需要主线程。**唯一能在阻塞期间写下去的通道是 Worker 里的
 * IndexedDB**。
 *
 * # 为什么不是 localStorage
 *
 * 主线程阻塞时 `localStorage` 写不进去（它同步跑在主线程上），而 Worker 根本读不到
 * `localStorage`。两个理由各自都足以否掉它。
 *
 * # 职责边界
 *
 * 本模块只负责**存**与**取**，不认识 `frontendLog`。原因是它要被 Worker 引用：
 * 一旦它 import 了 `frontendLog`（连带 `pluginHost` / `api/logSettings`），Worker 就会把
 * 主线程那一整套宿主桥接也打包进来。上报由主线程侧的
 * `mainThreadWatchdog.ts` 用注入的 `log` 完成。
 */

/** 一条挂起记录（**结构化克隆友好**：只能是原始值与普通对象）。 */
export interface HangRecord {
    /** 主线程当时所在的阶段名（见 `beaconWire.HANG_STAGES`）。 */
    readonly stage: string;
    /** 阶段 id（便于按表反查；名字拼错时仍然有信息）。 */
    readonly stageId: number;
    /** `withStage` 嵌套深度；> 0 表示卡在一个受控块**内部**。 */
    readonly depth: number;
    /** 判定挂起的墙钟时刻（`Date.now()`，可与后端日志对齐）。 */
    readonly detectedAt: number;
    /** 判定时主线程已经静止了多久（毫秒）。 */
    readonly elapsedMs: number;
    /** true = 主线程后来恢复了（本进程内已上报）；false = 进程被杀（下次启动上报）。 */
    readonly recovered: boolean;
}

export interface HangJournal {
    /** 追加一条记录（**不等待**：Worker 在阻塞期间没有时间等事务提交）。 */
    append(record: HangRecord): void;
    /** 读出全部记录并清空。 */
    takeAll(): Promise<HangRecord[]>;
}

const DB_NAME = "hifishifter-diagnostics";
const DB_VERSION = 1;
const STORE = "hang";
/** 单次启动最多上报多少条：一条挂起会留下若干条刷新记录，没必要全部铺开。 */
export const HANG_REPORT_MAX_RECORDS = 8;

/**
 * 一次上报里最多带多少条**阶段序列**。
 *
 * 【为什么要有上限】日志本会跨进程存活；如果上一次挂起反复刷新了 200 次，序列会
 * 把这条日志撑成几 KB 的 JSON。24 条已经覆盖「挂起前最后几秒」的全部阶段切换。
 */
export const HANG_TRACE_MAX_RECORDS = 24;

function openDatabase(factory: IDBFactory): Promise<IDBDatabase> {
    return new Promise((resolve, reject) => {
        let request: IDBOpenDBRequest;
        try {
            request = factory.open(DB_NAME, DB_VERSION);
        } catch (error) {
            reject(error);
            return;
        }
        request.onupgradeneeded = () => {
            const db = request.result;
            if (!db.objectStoreNames.contains(STORE)) {
                db.createObjectStore(STORE, { keyPath: "id", autoIncrement: true });
            }
        };
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error ?? new Error("indexedDB open failed"));
        request.onblocked = () => reject(new Error("indexedDB open blocked"));
    });
}

/**
 * IndexedDB 日志本。
 *
 * `append` 是「发起事务就走」，不等 `oncomplete`：主线程已经卡死，Worker 随时可能随
 * 进程一起消失，等提交只会让记录更可能丢。`takeAll` 在**同一个读写事务**里
 * `getAll` + `clear`，因此不会出现「读到了但没清掉」导致下次启动重复上报。
 */
export function createIdbHangJournal(factory?: IDBFactory | null): HangJournal | null {
    // 显式传 null = 「本环境没有 IndexedDB」；不传 = 用全局那个。
    const idb =
        factory === null
            ? null
            : (factory ?? (typeof indexedDB === "undefined" ? null : indexedDB));
    if (!idb) return null;
    let database: IDBDatabase | null = null;
    let opening: Promise<IDBDatabase | null> | null = null;

    const ready = (): Promise<IDBDatabase | null> => {
        if (database !== null) return Promise.resolve(database);
        if (opening !== null) return opening;
        const created = openDatabase(idb)
            .then((db) => {
                database = db;
                return db;
            })
            .catch(() => {
                // 打不开就当没有：观测设施不得让调用方失败。
                opening = null;
                return null;
            });
        opening = created;
        return created;
    };

    return {
        append(record: HangRecord) {
            void ready().then((db) => {
                if (db === null) return;
                try {
                    const tx = db.transaction(STORE, "readwrite");
                    tx.objectStore(STORE).add({ ...record });
                } catch {
                    // 同上：不得抛错。
                }
            });
        },
        takeAll() {
            return ready().then(
                (db) =>
                    new Promise<HangRecord[]>((resolve) => {
                        if (db === null) {
                            resolve([]);
                            return;
                        }
                        try {
                            const tx = db.transaction(STORE, "readwrite");
                            const store = tx.objectStore(STORE);
                            const request = store.getAll();
                            let rows: HangRecord[] = [];
                            request.onsuccess = () => {
                                rows = Array.isArray(request.result)
                                    ? (request.result as HangRecord[])
                                    : [];
                                store.clear();
                            };
                            tx.oncomplete = () => resolve(rows);
                            tx.onerror = () => resolve(rows);
                            tx.onabort = () => resolve(rows);
                        } catch {
                            resolve([]);
                        }
                    }),
            );
        },
    };
}

/** 内存日志本：IndexedDB 不可用时（隐私模式 / 受限 WebView）的降级，也是单测替身。 */
export function createMemoryHangJournal(seed?: readonly HangRecord[]): HangJournal {
    let rows: HangRecord[] = seed ? [...seed] : [];
    return {
        append(record: HangRecord) {
            rows.push({ ...record });
        },
        takeAll() {
            const out = rows;
            rows = [];
            return Promise.resolve(out);
        },
    };
}

/** 日志本是否可用（不可用时调用方不应声称「已落盘」）。 */
export function journalIsAvailable(journal: HangJournal | null): boolean {
    return journal !== null;
}

/**
 * 上报并清空。
 *
 * 【为什么上报与清空是同一个动作】留下记录不清理，下一次启动会把同一段历史再报
 * 一遍，几轮之后日志里全是重复的旧挂起 —— 而真正新的那一条被淹没。这正是上一轮
 * 的教训（诊断信息说谎比没有更贵）。
 *
 * @param recovered true = 主线程已经恢复（本进程内上报）；false = 上一次进程被杀。
 */
export async function reportPendingHangs(
    journal: HangJournal | null,
    log: (message: string, detail: Record<string, unknown>) => void,
    recovered = false,
): Promise<number> {
    if (journal === null) return 0;
    let rows: HangRecord[];
    try {
        rows = await journal.takeAll();
    } catch {
        return 0;
    }
    if (rows.length === 0) return 0;
    /*
     * 一次挂起会留下「首次判定」+「每 5 秒刷新」若干条。只报最长的那一条：
     * 它同时给出了起点（detectedAt − elapsedMs）与总时长，其余都是同一个事件的
     * 中间读数。
     */
    const worst = rows.reduce((a, b) => (b.elapsedMs > a.elapsedMs ? b : a));
    /*
     * 【为什么要连整条阶段序列一起报】只报最长的那一条能回答「卡在哪个阶段」，
     * 却回答不了「那个阶段是一直停在那里，还是它前面刚刚换过一次」。两者是
     * 完全不同的故障：前者是那个阶段自己算不完；后者是上一个阶段把主线程交出去
     * 之后再没回来（例如它触发的取数在微任务里连成一串）。
     *
     * 2026-12-05 的三次现场都只有单条读数（`slip.preview` / `history.checkpoint`），
     * 于是每一轮都只能靠猜 —— 而序列把这一步变成读出来的事实。一次挂起最多十几条，
     * 代价可以忽略。
     */
    const ordered = rows
        .slice()
        .sort((a, b) => a.detectedAt - b.detectedAt || a.elapsedMs - b.elapsedMs);
    const trace = ordered
        .slice(-HANG_TRACE_MAX_RECORDS)
        .map(
            (row) =>
                row.stage +
                "#" +
                row.stageId +
                (row.depth > 0 ? "+" + row.depth : "") +
                "@" +
                Math.round(row.elapsedMs) +
                "ms",
        );
    const firstDetectedAt = ordered[0]?.detectedAt ?? worst.detectedAt;
    try {
        log("ui.hang.forensic", {
            stage: worst.stage,
            stageId: worst.stageId,
            depth: worst.depth,
            elapsedMs: Math.round(worst.elapsedMs),
            detectedAt: worst.detectedAt,
            firstDetectedAt,
            records: rows.length,
            trace,
            recovered,
        });
    } catch {
        // 不得抛错。
    }
    return rows.length;
}
