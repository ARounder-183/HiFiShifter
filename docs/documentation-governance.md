# 文档治理与语言策略

本文定义 HiFiShifter 各类文档的读者、规范语言、单一来源和变更规则。核心原则：**面向 Agent 的规范文档只有一份简体中文正文；人类界面与用户手册另行本地化；机器标识不翻译。**

## 1. 文档分层

| 类别 | 读者 | 规范语言 | 权威位置 | 是否多语言 |
| --- | --- | --- | --- | --- |
| Agent 工作流 Skill | 连接 App / 插件的 Agent | 简体中文 | `skills/hfs-use/**/*.md` | 否 |
| MCP 使用说明与 API 参考 | Agent、集成开发者 | 简体中文 | `docs/mcp.md`、`docs/mcp-api-reference.md` | 否 |
| 插件版 MCP 快速开始 | 插件内 Agent | 简体中文 | `backend/hifishifter-mcp-contract/src/guide.rs` 的 `PLUGIN_START_MARKDOWN` | 否 |
| MCP 机器契约 | 客户端、Agent | 英文标识 | `docs/schemas/mcp-tools.schema.json`、`backend/hifishifter-mcp-contract` | 否，禁止翻译标识 |
| 产品界面与人类文档 | 最终用户 | 界面五语 i18n | `frontend/src/i18n`、`docs/i18n`、安装器 | 是 |
| 仓库开发文档与开发 Skill | 维护者 | 沿用所在文件既有语言 | `docs/*.md`、`.github/skills/hfs-*` | 不做产品本地化 |

### Skill 文档命名

`skills/hfs-use` 的文档文件名统一为小写 kebab-case 英文 slug，并与 `hfs_get_guide` 的 topic 对齐：`project-edit.md`、`midi.md`、`beat-transcription.md`、`audition-delivery.md`、`headless.md`、`computer-use.md`，以及 `voicebank/workflow.md`（topic `voicebank`）与 `voicebank-production/workflow.md`（topic `voicebank-production`）。`SKILL.md` 与 `agents/openai.yaml` 是加载器约定的固定名称；Python 辅助脚本沿用 snake_case。`.github/skills` 的维护者 skill 文件名同样使用小写 kebab-case（`SKILL.md` 除外）。

## 2. 语言规则

- **Agent 规范正文只用简体中文。** 新增或改写 `skills/hfs-use`、`docs/mcp.md`、`docs/mcp-api-reference.md` 和插件版快速开始时直接写中文，不创建 `*.en.md`、`*_ja.md` 之类的平行规范副本。
- **机器标识保持英文原样。** 工具名、参数字段、枚举、错误码、资源 URI、`automationId`、JSON key、CLI 参数和文件路径不翻译。
- **协议元数据不当作正文。** 工具 `title` / `description`、`server instructions`、`GuideDoc.title` 等 MCP 协议元数据保持英文；`hfs_get_guide` 返回的 Markdown 正文使用简体中文。
- **Agent 用用户的语言回复。** 文档语言不决定回答语言。`skills/hfs-use/SKILL.md` 与 `docs/mcp.md` 顶部的语言约定是强制入口说明。
- **界面标签可能已本地化。** Agent 必须按 `automationId` 或不随语言变化的稳定名称定位控件，不要依赖界面可见标签文字。
- **人类文案走 i18n。** 菜单、设置、安装器、README 与用户手册分别使用 `frontend/src/i18n` 和 `docs/i18n` 的翻译；不要把多语言文案复制进 Agent 文档。

## 3. 单一来源与发布

- `backend/hifishifter-mcp-contract/src/guide.rs` 通过 `include_str!` 直接嵌入 `skills/hfs-use` 与 `docs` 的源文件；不要在 Rust 里复制第二份正文。插件版 `PLUGIN_START_MARKDOWN` 是唯一的内嵌例外，因为独立 App 的 `start` 指南不适用于 DAW 宿主。
- `GUIDE_VERSION` 是全部内嵌指南的全局版本。修改任何 `hfs_get_guide` 可见内容时同步递增它，并更新对应指南测试。
- `scripts/release/mcp-docs.json` 是安装包文档束的单一来源。从已打包文档新增链接时，目标也必须进入该清单，否则 `check-mcp-docs-bundle.py` 会报错。
- `docs/schemas/mcp-tools.schema.json` 是机器契约快照；修改 MCP schema 后用 `HFS_UPDATE_SCHEMAS=1 cargo test --manifest-path backend/Cargo.toml -p hifishifter-mcp --test schema_snapshot` 重新生成。运行时 `tools/list` 始终是最终权威。
- `docs/accessibility.md` 等开发文档与 `.github/skills/hfs-*` 开发 Skill 面向维护者，不属于用户端 MCP 文档束，不参与产品多语言化。

## 4. 变更检查表

1. 确认改动属于哪一层；用户界面文案不要写进 Agent 规范文档。
2. 保持规范正文为简体中文，标识符不翻译；不新增语言分叉。
3. 只改权威源文件，不复制正文到别处。
4. 修改指南内容时递增 `GUIDE_VERSION`；修改 schema 时重新生成快照。
5. 运行 `python scripts/checks/run-fast-gates.py` 和 `python scripts/checks/verify-changed.py --run`；触及指南时运行 `hifishifter-mcp-contract` 测试。

## 5. 自动化

`scripts/checks/check-mcp-docs-language.py` 是快速静态门禁：检查 Agent 规范文档确实包含中文正文、入口文件保留语言约定、`PLUGIN_START_MARKDOWN` 已中文化，拒绝新增按语言分叉的 MCP / Skill 文档，并锁定 `skills/hfs-use` 与 `.github/skills` 的文档文件名风格。`scripts/checks/check-mcp-docs-bundle.py` 继续负责文档束、链接与打包一致性。
