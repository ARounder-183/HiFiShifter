# CI 流水线

构建流水线**只负责构建与打包**，不运行任何测试：单元测试、集成测试、testkit、
Rust / 插件的黑盒自检与 AppImage 冒烟均已从工作流中移除。依赖漏洞扫描也不再由 CI
承担，只在本地按需运行。需要跑测试时请在本地直接调用 `scripts/checks/` 下的脚本。

唯一的例外是安装包的**打包断言**：macOS 的 `.pkg` 与 Linux 的 `.deb` / `.rpm` 会在 runner 上
真的装一遍、检查布局、再卸一遍。那不是测试代码，而是「这个安装包能不能装」的最后
一环——只有真正运行过才知道，读源码永远读不出来。

## 工作流

| 工作流                | 触发                  | 职责                                                                  | 产物                                                   |
| --------------------- | --------------------- | --------------------------------------------------------------------- | ------------------------------------------------------ |
| `frontend-build.yml` | 被调用 / 手动         | 构建前端 `dist`（typecheck + vite build），供各产物流水线复用        | `frontend-dist`                                        |
| `build.yml`          | PR、`v*` tag、手动    | 六平台产物；Windows x64 出一个合并安装器 + 便携包；macOS 出「App + 插件 + 共享模型库」三合一 pkg；Linux 出原生包 + 便携包 | Windows 安装器 / 便携包；macOS `.pkg`；Linux `.deb` / `.rpm` / AppImage / `-portable.tar.xz` |

## 构建脚本与自检

- 工作流只调用 `scripts/` 下的构建脚本，YAML 里不重复实现编译逻辑。
- 本地构建默认会跑产物的黑盒自检（dlopen / 导出符号 / ABI oracle / AppImage 冒烟）。
  CI 只构建，因此显式传入跳过自检的开关：
  - `scripts/vst3/unix/build.sh --no-verify`
  - `scripts/clap/unix/build.sh --no-verify`（由 `package.sh` 传入）
  - `scripts/build/build.ps1 -SkipVerify`
  - `scripts/build/unix/package.sh --no-verify`
  - `linux-appimage.sh` 通过 `HIFISHIFTER_SKIP_SMOKE=1` 跳过启动冒烟。
- 安装包断言：`Assert macOS pkg layout and round trip`、`Assert Linux package layout`、
  `Install and uninstall Linux packages (Ubuntu)`、`Install and uninstall Linux packages (Fedora)`
  与 `Run the portable installer round trip` 五步在 CI 里运行真实产物（展开、安装、
  检查菜单项 / 清单 / 插件、卸载、确认用户数据保留），并在安装前跑对应的静态门禁
  （`check-macos-pkg.py` / `check-linux-packages.py`）。
- Linux 的 AppStream 元数据（`scripts/release/linux-packages/assets/com.arounder.hifishifter.metainfo.xml`）
  随 `hifishifter` 包、AppImage 与 portable 安装；`Assert Linux package layout` 用
  `appstreamcli validate --no-net` 校验解包后的文件，`check-linux-appstream.py` 快速门禁锁定
  文件、版本（与 `tauri.conf.json` 同源）与三处安装点。
- 想在本地复现 CI 的构建步骤，去掉上述开关即可；想在本地跑 Rust 测试，使用
  `pwsh scripts/checks/run-rust-gates.ps1`。依赖漏洞扫描可手动运行
  `python3 scripts/checks/check-dependency-advisories.py --verbose`。

## Headless CLI 冒烟

发布前（或安装包装好后）对真实二进制跑：

```text
python scripts/checks/smoke-headless-cli.py --hifs <path to hifs>
```

它检查 `hifs --version`、`hifs describe --check`、`hifs project new` → `hifs edit` → `hifs validate`；模型就绪时再跑 `hifs render` 与 `hifs verify --deep`。CI 只构建，不跑这一步。

## 前端产物

前端只构建一次，以 `frontend-dist` artifact 分发给同一工作流内的各平台腿。
生产构建命令是 `npm --prefix frontend run build`（typecheck + vite build），
不包含 `vitest`。

## 触发与矩阵

- PR：`build.yml` 跑三个平台（windows-x86_64 / macos-universal / linux-x86_64）；
  macOS 是 arm64 + x86_64 的 universal 包。windows-arm64 与 linux-aarch64 只在
  tag / 手动触发时构建。插件不再有独立流水线，随各平台安装包一起构建
  （Windows arm64 安装器不含 VST3/CLAP 插件，插件为 x86_64）。
- `v*` tag：`build.yml` 跑全量五条腿（Windows x64/arm64、macOS universal、
  Linux x64/arm64）。
- tag 与版本号必须一致：`build.yml` 的 `assert-version` 用
  `backend/src-tauri/tauri.conf.json` 的 `version` 比对 tag，不一致直接停。
- 矩阵用 `fromJSON` 直接展开，不使用 `exclude` 里的表达式（GitHub 对后者不会报错，
  只会让整个矩阵一个实例都不创建）。

## 模型权重

权重不在仓库里。每条产物流水线在编译前都会调 `scripts/setup/fetch-models.py` 从
release 资产取（缓存键是 `models.json` 的哈希，模型一换键就变），因此**清单的改动
必须在上传资产之后合并**：资产不存在时脚本退出 1，六平台会一起红。

发布流程（打包、`gh release`、验证、顺序）见 [`models.md`](models.md)。

## 失败之后

- **构建类失败**：先看对应 job 的 diagnostics artifact（`*-diagnostics`），里面有
  构建日志与 bundle 目录清单。`ara2-bridge-companion` 的 build.rs panic 写在日志
  中段、后面跟着几百行 World C++ 告警，按 `^error` 定位才看得见；
  `vst3/unix/build.sh` 的 `sync_submodule` 负责初始化 `pluginterfaces` 与 ARA_API
  两个 gitlink。
- **测试类失败**：CI 不再产生这类红灯；请本地运行
  `pwsh scripts/checks/run-rust-gates.ps1`（Rust）或
  `bash scripts/checks/run-frontend-gates.sh`（前端）。

## 分支保护

原 required checks（`gates / static`、`gates / rust-test`、
`gates / frontend`）已随测试工作流删除而不复存在。启用本改动前，请在 GitHub 仓库
设置中移除这些 required checks，只保留需要的构建 job（例如
`build / Build Backend (windows-x86_64)`），否则 PR 会一直等待永远不会出现的检查。

## 已知警告（上游 / 第三方，无行为影响）

以下 warning 仍会出现在构建日志里，均来自上游工具链或第三方目标文件，与本仓代码无关；**不要**用 `-Wl,-w` 或 `RUSTFLAGS=-Awarnings` 全局静音。

- macOS 链接（universal `HiFiShifter` 与 `hifs`）：`ld: reducing alignment of section __TEXT,__text from 0x10000 to 0x1000 because it exceeds segment maximum alignment`。该警告在 2026-12-20 的 run `50570762824`（`HiFiShifter` 的 universal 链接）里已经出现，不是 `hifs` 引入；本仓 macOS 的 `cargo:rustc-link-arg` 只有 `-rpath`，没有任何对齐开关，64 KB 对齐只能来自某个被链接的输入（第三方静态库/对象；要定位具体文件可在 macOS 上 `cargo build -vv` 看 link 命令行与 `otool -l`）。`ld` 会把节对齐压回段上限 0x1000（消息里的 "reducing" 即此意），无行为影响。**不要**用 `-Wl,-w` 全局静音。
- rustup：`warn: auto-installation is deprecated for most rustup commands`（`setup-rust-toolchain` 按 `rust-toolchain.toml` 自动安装当前工具链时的上游提示）。
- Node：`[DEP0005] DeprecationWarning: Buffer()`（GitHub action 自带 Node 运行时）。
- Linux：`Unrecognised xattr prefix system.posix_acl_access`（appimagetool 读取 xattr）。
- Linux：`Warning: skipped OpenPGP checks for 5 packages`（runner 的 apt）。
