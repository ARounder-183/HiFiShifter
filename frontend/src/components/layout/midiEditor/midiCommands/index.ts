/**
 * 命令注册表的八个主题文件。
 *
 * 【为什么要有这个 barrel】装配点在 `midiCommandSpecs`，但门禁与文档要能一次列出
 * "注册表由哪几份组成"。有了它，"新增一族命令"只需要改这里与装配点各一行，而不是
 * 让读代码的人自己去猜目录里哪些文件是活的。
 */
export { editCommands } from "./edit";
export { transformCommands } from "./transform";
export { fileCommands } from "./file";
export { velocityCommands } from "./velocity";
export { selectCommands } from "./select";
export { viewCommands } from "./view";
export { pitchSourceCommands } from "./pitchSource";
export { laneCommands } from "./lane";
