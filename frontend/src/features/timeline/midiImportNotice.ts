/**
 * MIDI 导入 / 拆分后的状态栏提示。
 *
 * 【为什么是一条 4 秒 notice，而不是一个结果卡】考虑过带动作的 toast（拆分 /
 * 转换 / 撤销），最后否决：撤销有全局快捷键，转换角色与拆分轨道都在片段自己的
 * 右键菜单里。再引入一套浮层通知 = 项目里第二套 toast 栈，而状态栏提示位已经
 * 存在且被门禁保护。这里只报告事实，动作留在它该在的菜单里。
 *
 * 【为什么用发布/订阅而不是 Redux 状态】提示的生命周期是"显示 4 秒然后消失"，
 * 它不属于工程、不参与撤销、不该被持久化。把它写进 session 状态会让每次导入都
 * 产生一次全树渲染，并且留下一个"下次启动还挂着"的字段。
 */

export type MidiNotice =
    | {
          readonly kind: "import";
          /** 实际导入的轨道数。 */
          readonly tracks: number;
          /** 实际导入的音符数。 */
          readonly notes: number;
      }
    | {
          readonly kind: "split";
          /** 拆分出的片段数。 */
          readonly count: number;
      };

type Listener = (notice: MidiNotice) => void;

const listeners = new Set<Listener>();

/** 广播一条提示（没有订阅者时是空操作）。 */
export function publishMidiNotice(notice: MidiNotice): void {
    for (const listener of listeners) listener(notice);
}

/** 订阅提示；返回值用于取消订阅。 */
export function subscribeMidiNotice(listener: Listener): () => void {
    listeners.add(listener);
    return () => {
        listeners.delete(listener);
    };
}
