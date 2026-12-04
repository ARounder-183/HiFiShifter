/**
 * 挂起记录的落盘与上报。
 *
 * 【要钉死什么】两条：
 * 1. 记录必须**读得回来**（IndexedDB 事务的真实形状：`getAll` + `clear` 同事务）；
 * 2. 上报后必须**清空** —— 不清就会在之后每次启动重复报同一条历史挂起，
 *    把新的那一条挤掉（这正是上一轮「诊断信息说谎」的同一个病）。
 */
import { describe, expect, it, vi } from "vitest";

import {
    createIdbHangJournal,
    createMemoryHangJournal,
    HANG_TRACE_MAX_RECORDS,
    reportPendingHangs,
    type HangRecord,
} from "./hangReport";

type Handler = (() => void) | null;

class FakeRequest {
    result: unknown = undefined;
    error: unknown = null;
    onsuccess: Handler = null;
    onerror: Handler = null;
    onupgradeneeded: Handler = null;
    onblocked: Handler = null;
}

class FakeObjectStore {
    private readonly rows: unknown[];
    private readonly nextId: { value: number };
    private readonly onOpDone: () => void;

    constructor(rows: unknown[], nextId: { value: number }, onOpDone: () => void) {
        this.rows = rows;
        this.nextId = nextId;
        this.onOpDone = onOpDone;
    }

    add(value: unknown) {
        const request = new FakeRequest();
        queueMicrotask(() => {
            this.rows.push({ id: this.nextId.value++, ...(value as object) });
            request.onsuccess?.();
            this.onOpDone();
        });
        return request;
    }

    getAll() {
        const request = new FakeRequest();
        queueMicrotask(() => {
            request.result = this.rows.map((row) => ({ ...(row as object) }));
            request.onsuccess?.();
            this.onOpDone();
        });
        return request;
    }

    clear() {
        const request = new FakeRequest();
        queueMicrotask(() => {
            this.rows.length = 0;
            request.onsuccess?.();
            this.onOpDone();
        });
        return request;
    }
}

class FakeTransaction {
    oncomplete: Handler = null;
    onerror: Handler = null;
    onabort: Handler = null;

    private readonly db: FakeDatabase;

    constructor(db: FakeDatabase) {
        this.db = db;
    }

    objectStore(name: string) {
        return this.db.objectStore(name, () => {
            // 每个操作完成后排一次「事务结束」；重复触发是幂等的。
            setTimeout(() => this.oncomplete?.(), 0);
        });
    }
}

class FakeDatabase {
    private readonly stores = new Map<string, unknown[]>();
    private readonly counters = new Map<string, { value: number }>();
    readonly objectStoreNames = {
        contains: (name: string) => this.stores.has(name),
    };

    createObjectStore(name: string) {
        this.stores.set(name, []);
        this.counters.set(name, { value: 1 });
        return {};
    }

    objectStore(name: string, onOpDone: () => void) {
        const rows = this.stores.get(name);
        const counter = this.counters.get(name);
        if (!rows || !counter) throw new Error("unknown store: " + name);
        return new FakeObjectStore(rows, counter, onOpDone);
    }

    transaction(_name: string) {
        return new FakeTransaction(this);
    }
}

function createFakeIdbFactory(): IDBFactory {
    const databases = new Map<string, FakeDatabase>();
    return {
        open(name: string) {
            const request = new FakeRequest();
            const db = databases.get(name) ?? new FakeDatabase();
            databases.set(name, db);
            request.result = db;
            queueMicrotask(() => {
                if (!db.objectStoreNames.contains("hang")) request.onupgradeneeded?.();
                request.onsuccess?.();
            });
            return request as unknown as IDBOpenDBRequest;
        },
    } as unknown as IDBFactory;
}

const sample: HangRecord = {
    stage: "midi.sourceLine",
    stageId: 6,
    depth: 1,
    detectedAt: 1_700_000_000_000,
    elapsedMs: 1_250,
    recovered: false,
};

/** 让 IndexedDB 的微任务 + 事务结束的宏任务都跑完。 */
async function settle(): Promise<void> {
    for (let i = 0; i < 5; i += 1) {
        await new Promise((resolve) => setTimeout(resolve, 0));
    }
}

describe("createIdbHangJournal", () => {
    it("写入后能原样读回，并在读的同时清空", async () => {
        const journal = createIdbHangJournal(createFakeIdbFactory());
        expect(journal).not.toBeNull();
        journal!.append(sample);
        await settle();
        const rows = await journal!.takeAll();
        expect(rows).toHaveLength(1);
        expect(rows[0]).toMatchObject(sample);
        await settle();
        // 第二次读必须是空的：否则每次启动都会重复上报同一条历史挂起。
        expect(await journal!.takeAll()).toEqual([]);
    });

    it("IndexedDB 不可用时返回 null（调用方据此降级，而不是崩溃）", () => {
        expect(createIdbHangJournal(null as unknown as IDBFactory)).toBeNull();
    });
});

describe("reportPendingHangs", () => {
    it("没有记录时不打日志", async () => {
        const log = vi.fn();
        const count = await reportPendingHangs(createMemoryHangJournal(), log);
        expect(count).toBe(0);
        expect(log).not.toHaveBeenCalled();
    });

    it("★ 多条刷新记录只报**最长**的那一条，且日志名固定为 ui.hang.forensic", async () => {
        const journal = createMemoryHangJournal([
            { ...sample, elapsedMs: 1_250 },
            { ...sample, elapsedMs: 8_000 },
            { ...sample, elapsedMs: 3_000 },
        ]);
        const log = vi.fn();
        const count = await reportPendingHangs(journal, log);
        expect(count).toBe(3);
        expect(log).toHaveBeenCalledTimes(1);
        const [message, detail] = log.mock.calls[0];
        expect(message).toBe("ui.hang.forensic");
        expect(detail).toMatchObject({
            stage: "midi.sourceLine",
            elapsedMs: 8_000,
            records: 3,
            recovered: false,
        });
        // 报完即清：下一次启动不会重复报。
        expect(await journal.takeAll()).toEqual([]);
    });

    it("★ 上报里带**整条阶段序列**：只报最长的一条回答不了「前面刚换过阶段」", async () => {
        /*
         * 2026-12-05 的三次现场都只有单条读数，于是每一轮都只能猜「是那个阶段
         * 自己算不完，还是它前面刚刚换过一次」。序列把这一步变成读出来的事实。
         */
        const journal = createMemoryHangJournal([
            {
                ...sample,
                stage: "pianoroll.fetch",
                stageId: 3,
                depth: 0,
                detectedAt: 1_700_000_000_000,
                elapsedMs: 900,
            },
            {
                ...sample,
                stage: "slip.preview",
                stageId: 1,
                depth: 0,
                detectedAt: 1_700_000_001_000,
                elapsedMs: 4_000,
            },
            {
                ...sample,
                stage: "slip.preview",
                stageId: 1,
                depth: 0,
                detectedAt: 1_700_000_005_000,
                elapsedMs: 68_000,
            },
        ]);
        const log = vi.fn();
        await reportPendingHangs(journal, log);
        const detail = log.mock.calls[0][1] as Record<string, unknown>;
        expect(detail.trace).toEqual([
            "pianoroll.fetch#3@900ms",
            "slip.preview#1@4000ms",
            "slip.preview#1@68000ms",
        ]);
        // 起点必须是最早那条的判定时刻 —— 它才是「主线程从什么时候开始不动」。
        expect(detail.firstDetectedAt).toBe(1_700_000_000_000);
    });

    it("阶段序列有条数上限（日志本会跨进程存活，不能把日志撑爆）", async () => {
        const many = Array.from({ length: HANG_TRACE_MAX_RECORDS + 10 }, (_, index) => ({
            ...sample,
            detectedAt: 1_700_000_000_000 + index * 1_000,
            elapsedMs: 1_000 + index * 100,
        }));
        const log = vi.fn();
        await reportPendingHangs(createMemoryHangJournal(many), log);
        const detail = log.mock.calls[0][1] as Record<string, unknown>;
        expect(detail.trace).toHaveLength(HANG_TRACE_MAX_RECORDS);
        // 保留的是**最后**若干条：挂起前的那几秒才是现场。
        expect((detail.trace as string[])[HANG_TRACE_MAX_RECORDS - 1]).toBe(
            "midi.sourceLine#6+1@" + (1_000 + (HANG_TRACE_MAX_RECORDS + 9) * 100) + "ms",
        );
    });

    it("主线程恢复的那一次标 recovered=true", async () => {
        const journal = createMemoryHangJournal([sample]);
        const log = vi.fn();
        await reportPendingHangs(journal, log, true);
        expect(log.mock.calls[0][1]).toMatchObject({ recovered: true });
    });

    it("日志本为 null 时静默返回 0", async () => {
        const log = vi.fn();
        expect(await reportPendingHangs(null, log)).toBe(0);
        expect(log).not.toHaveBeenCalled();
    });
});
