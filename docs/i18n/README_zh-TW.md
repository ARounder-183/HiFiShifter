# HiFiShifter

[简体中文](../../README.md) | [繁體中文](README_zh-TW.md) | [English](README_en.md) | [日本語](README_ja.md) | [한국어](README_ko.md)

HiFiShifter 是一個圖形化人聲編輯與合成工具。它支援多軌道音訊塊處理，並以軌道組為單位，使用多種聲碼器完成人聲修音、人力調參功能，實現人力 VOCALOID 製作的拼調一體化。

**當前專案仍在開發迭代中，未對全鏈路進行測試，可能存在諸多 BUG 或不穩定問題。**

![預覽圖](../preview.png)

## 功能一覽

- **軌道編輯**：類 DAW 的多軌時間軸，支援音訊塊的裁切、拉伸、Slip、淡入淡出與交叉淡化、編組、Take 管理、靜音偵測、波紋編輯、速度映射（BPM / 拍號 / 音階）、節拍器與錄音等。
- **參數編輯**：以軌道群組為單位，透過鋼琴捲簾式參數編輯器調整音高、音量、動態、聲相、共振峰、氣聲、張力等參數線；支援繪製 / 直線 / 顫音工具、多選區編輯與顫音預設管理，子軌道可疊加 `音分差` / `度數差` / `共振峰差` 製作和聲。
- **三種聲碼器演算法**：nsf-hifigan（PC-NSF-HiFiGAN）、World、VsLib，詳見[演算法](#演算法)。
- **互操作性**：匯入 REAPER（`.rpp`）與 VocalShifter（`.vshp` / `.vsp`）專案，雙向讀寫 REAPER 與 VocalShifter 剪貼簿；MIDI 可匯入為音高參考塊 / MIDI 片段 / 音高參數 / 速度映射，MIDI 片段可在內建的 MIDI 音符編輯器裡直接編輯，也可複製成標準 MIDI 檔案交給其它 DAW；音訊塊與音高線可匯出為 MIDI。
- **匯入匯出**：常見音訊 / 視訊格式匯入（視訊檔自動提取音訊軌），專案與分軌匯出為 `wav` / `mp3` / `flac`。
- **VST3 ARA 外掛與 CLAP 外掛**：除獨立 App 外，三個平台的安裝包都包含 VST3 與 CLAP 外掛。VST3 外掛可透過 ARA 在 REAPER 中直接開啟同一套編輯介面：宿主負責片段幾何、BPM 與漸變聲音，HiFiShifter 負責參數曲線，編輯自動套用回宿主。CLAP 外掛是同一套編輯器的插入效果器形態（不與 REAPER 建立 ARA 綁定）。詳見使用手冊的 [外掛](USERMANUAL_zh-TW.md#八vst3-ara-外掛與-clap-外掛reaper)章節。
- **其他**：內建檔案瀏覽器與快速搜尋、記事本、自動備份、多語言介面（简体中文 / 繁體中文 / English / 日本語 / 한국어）、深淺色主題、推理裝置選擇與基準測試。
- **Agent MCP**：獨立 App 可作為本機 MCP 服務，讓 Agent 在明確授權下查看與編輯工程、處理 MIDI、離線試聽並匯出；預設唯讀，存取權杖預設關閉（可在設定中開啟），並有可見的復原記錄。見[一般使用者快速開始](#agent-mcp本機-agent-連線)。

## 安裝

從 [Releases](https://github.com/ARounder-183/HiFiShifter/releases) 頁面下載對應作業系統與架構的安裝包：

- **Windows**：NSIS 安裝包（`installer`）或可攜版壓縮包（`portable`），提供 x86_64 與 arm64 架構。安裝包包含獨立 App、VST3/CLAP 外掛與共享模型庫。
- **macOS**：一個 `macos-universal` 三合一 `.pkg`（Intel 與 Apple Silicon 通用）裝上 `/Applications/HiFiShifter.app`、VST3/CLAP 外掛與共享模型庫；安裝精靈裡可以只勾選需要的外掛格式，App 與模型庫必裝。裝完後 `/Applications/Uninstall HiFiShifter.app` 可一鍵移除 App、外掛、模型庫與快取（同版本的 `-uninstaller.zip` 也會一起發布），不碰專案、音訊檔與你的設定。安裝包未簽名，首次安裝需要手動放行；若提示「檔案已損毀」，請按照[使用手冊](USERMANUAL_zh-TW.md#一安裝)中的步驟處理。
- **Linux**：依發行版提供原生安裝包（x86_64 / arm64）。Debian/Ubuntu 用 `.deb`：`sudo apt install ./hifishifter*.deb`，或在檔案管理器裡雙擊以軟體中心開啟；Fedora/RHEL 用 `.rpm`：`sudo dnf install ./hifishifter*.rpm`。下載目錄裡是五個套件 —— `hifishifter`（本體與桌面項）、`hifishifter-models`（共享模型庫）、`hifishifter-vst3`、`hifishifter-clap`、`hifs`（可選的 Headless CLI 無頭命令列，命令名 `hifs`）；一次裝齊即可，外掛裝進 `/usr/lib/vst3` 與 `/usr/lib/clap`，裝完在 DAW 裡重新掃描外掛。卸載用 `sudo apt remove hifishifter hifishifter-vst3 hifishifter-clap`（模型庫隨後由 `apt autoremove` 清掉）或對應的 `dnf remove`；設定、專案與你自備的模型（`~/.local/share/HiFiShifter/models-user`）不會被刪除。發行版沒有對應的套件時，用可攜包 `-portable.tar.xz`：解壓後 `./install-user.sh` 全部裝進目前使用者（`~/.local`、`~/.vst3`、`~/.clap`，`--yes` 無人值守），`~/.local/bin/hifishifter-uninstall` 卸載；包裡的 AppImage 也可以直接執行。原生套件會宣告相依性；AppImage 與可攜包需要系統自備 `webkit2gtk-4.1`（Arch/CachyOS、Ubuntu 24.04+、Fedora 39+、Debian 13+ 等均已提供；Ubuntu 22.04 僅有 `webkit2gtk-4.0`，不支援）。

**VST3 ARA 外掛與 CLAP 外掛**：三個平台都包含兩種外掛形態。在 REAPER 裡請以 VST3 外掛作為 ARA 嵌入介面使用（目前主要針對 REAPER 驗證），CLAP 外掛則可作為一般插入效果器。安裝方式、執行依賴與使用限制見使用手冊的 [外掛](USERMANUAL_zh-TW.md#八vst3-ara-外掛與-clap-外掛reaper)章節。

GPU 加速：Windows 使用 DirectML（DirectX 12），macOS（Apple Silicon）使用 CoreML + WebGPU，Linux x86_64 使用 WebGPU（Dawn/Vulkan），其餘平台回退 CPU。可在應用內 `選項 → 推理裝置` 中切換裝置並執行基準測試。

## 基本原理

HiFiShifter 使用類似 UTAU 的離線渲染方式，對時間線中的每個音訊塊進行處理、渲染、快取，最後再輸入到播放系統中，因此其對短音訊塊有著更快的處理效率。

HiFiShifter 提供了一個統一的渲染介面，以便未來增添更多的演算法支援。

## 推薦工作流

我們推薦的工作流是：

1. 透過其他 DAW 或切片軟體準備好人力所需的短片段音源。
2. 在 HiFiShifter 中完成音訊的拼貼和調音。

如果你已經在 REAPER 裡工作，也可以直接用 [VST3 ARA 外掛](USERMANUAL_zh-TW.md#八vst3-ara-外掛與-clap-外掛reaper)在 REAPER 專案內完成拼貼與調音，不必再把音訊匯入獨立 App。

當然，HiFiShifter 也支援以下操作方便從其他軟體的專案遷移：

1. 直接開啟 VocalShifter 專案。
2. 直接開啟 Reaper 專案。
3. 解析 VocalShifter 剪貼簿內容，支援將 VocalShifter 中的參數貼到 HiFiShifter 參數區中。
4. 解析 Reaper 剪貼簿內容，支援直接將 Reaper 的 Items 貼到 HiFiShifter 中。

## 介面與演算法

### 佈局

HiFiShifter 大致分為上部的軌道面板和下部的參數面板：軌道面板負責音訊塊的編輯與編排，參數面板負責對音訊進行調參處理。各面板可停靠、浮動與重排（`檢視 → 視窗 / 佈局`）。

軌道支援巢狀：將一個軌道拖曳到另一個軌道下，即可組成軌道群組（根軌道 + 子軌道）。軌道群組共用一個演算法和一套參數線，參數線會按位置作用到群組內每一個音訊塊上；調參前需要先按下軌道的合成按鈕 `C`。

### 演算法

目前 HiFiShifter 支援三種演算法進行處理：

- **World**：老牌聲碼器。支援 `音高`、`音量`、`動態`、`聲相` 參數的編輯。
- **PC-NSF-HiFiGAN**（介面演算法清單中顯示為 `nsf-hifigan`）：OpenVPI 開源、為歌聲特化的 HiFi-GAN 聲碼器，也是預設演算法。支援 `音高`、`共振峰偏移`、`氣聲音量`、`張力`、`音量`、`動態`、`聲相` 參數的編輯。其中 `氣聲音量` 與 `張力` 依賴 `氣聲分離` 開關：開啟後會把音訊塊分離為諧波與噪聲兩部分（使用 hnsep 模型），**會增加額外的渲染成本**（首次每個音訊塊都要做一次分離，可能較慢）；關閉時則完全不進行分離，這兩個參數會被置灰、其曲線保持可見但不可編輯，也不參與合成。
- **VsLib**（介面演算法清單中顯示為 `vslib`）：VocalShifter 官方提供的演算法庫。支援 `音高`、`共振峰偏移`、`氣聲強度`、`音量`、`動態`、`聲相` 與 `合成模式` 參數的編輯。**僅 Windows x86_64 版本可用**；由於官方函式庫的素材輸入介面只接受 WAV 檔案路徑，本實作需要先把記憶體中的 PCM 寫成暫存 WAV，並讓 vslib 重新分析；混音結果則透過 `VslibGetMixData` 直接讀入記憶體。此函式庫仍屬離線／預先渲染模式，不適合即時串流處理。

軌道面板與參數面板的詳細操作（淡化編輯、吸附設定、顫音預設、匯出與錄音等）請閱讀[使用手冊](USERMANUAL_zh-TW.md)。

## 常用快捷鍵速查

> 快捷鍵均可在應用內 `選項 → 鍵盤快捷鍵...` 中自訂，下表為預設值；macOS 上 `Ctrl` 對應 `⌘`、`Alt` 對應 `⌥`。macOS 的 Delete 鍵是 `⌫`，預設 Delete / Backspace 快速鍵按 `⌫` 使用（`Fn+Delete` 為向前刪除）。

| 操作                           | 快捷鍵 / 滑鼠                                                |
| :----------------------------- | :----------------------------------------------------------- |
| 播放 / 暫停（不返回起播點）    | `Space`                                                      |
| 播放 / 停止（返回起播點）      | `Enter`                                                      |
| 開關節拍器                     | `K`                                                          |
| 平移檢視                       | 滑鼠中鍵拖曳                                                 |
| 滾動時間軸                     | 滑鼠滾輪（雙軸自由滾動）                                     |
| 橫向 / 縱向滾動                | `Shift` / `Alt` + 滑鼠滾輪                                   |
| 縮放軌道高度                   | `Ctrl` + 滑鼠滾輪                                            |
| 復原 / 重做                    | `Ctrl + Z` / `Ctrl + Shift + Z`（或 `Ctrl + Y`）             |
| 剪下 / 複製 / 貼上             | `Ctrl + X` / `Ctrl + C` / `Ctrl + V`                         |
| 刪除選取音訊塊                 | `Delete`                                                     |
| 分割音訊塊（播放頭處）         | `S`                                                          |
| 編組 / 解組                    | `G` / `U`                                                    |
| 循環切換 Take                  | `T`（`Shift + T` 切換上一個）                                |
| 框選多選                       | 在時間軸空白處按住滑鼠右鍵拖曳                               |
| 複製拖動                       | 按住 `Ctrl` 拖曳音訊塊                                       |
| 拉伸音訊塊 / Slip 編輯         | 按住 `Alt` 拖曳音訊塊邊緣 / 主體                             |
| 暫時切換吸附                   | 按住 `Shift` 拖曳                                            |
| 新建專案 / 開啟專案            | `Ctrl + N` / `Ctrl + Shift + O`                              |
| 匯入媒體檔案 / 匯出音訊        | `Ctrl + O` / `Ctrl + E`                                      |
| 儲存 / 另存新檔                | `Ctrl + S` / `Ctrl + Shift + S`                              |
| 新增軌道 / 錄音                | `Ctrl + T` / `Ctrl + R`                                      |
| 模式切換（選取 ↔ 繪製類工具）  | `Alt+1`                                                             |
| 快速搜尋                       | `Ctrl + F`                                                   |
| 參數線整體上移 / 下移          | `=` / `-`（選取範圍用 `[` / `]`），`Shift` 大幅、`Ctrl` 微調 |
| 參數編輯器多選區               | 按住 `Ctrl` 拖曳追加選區、點擊已有選區取消                   |
| 開啟 MIDI 音符編輯器 / 選工具  | 雙擊 MIDI 片段；`V` / `D` / `E` 切換選取 / 繪製 / 擦除       |
| 自動捲動開關                  | `F`（與主工具列的自動捲動按鈕同一個狀態） |

完整快捷鍵與修飾鍵清單見[使用手冊](USERMANUAL_zh-TW.md#三軌道介面)或應用內快捷鍵設定。

## Agent MCP（本機 Agent 連線）

HiFiShifter 獨立 App 可作為本機 MCP 服務，讓支援 MCP 的 Agent 查看工程、編輯軌道與 MIDI、離線試聽並匯出。預設唯讀，連線與寫入權限都由你明確開啟。

1. 開啟 **選項 → Agent MCP**，開啟「允許 Agent 連線」。服務只監聽本機迴環位址。首選埠（預設 39393，設為 0 表示自動選擇）、存取權杖（預設關閉）與「啟動 HiFiShifter 時自動啟用 MCP」都在展開後的「進階設定」裡。
2. 在「連線 Agent」區塊依 Agent 的視覺化 MCP 表單（名稱、啟動命令、參數、URL、驗證）填寫，或點擊「複製連線設定」複製完整 JSON：開啟存取權杖時 Streamable HTTP 設定包含 `Authorization: Bearer ...` 要求標頭（未開啟時只有 `url`）。只支援 stdio 的用戶端可在進階設定點擊「複製本機命令設定」（App 使用 `HiFiShifter --mcp-stdio`，插件使用隨包攜帶的 `hfs-mcp-bridge --mcp-plugin`，開啟時自動帶上 token）。
3. 預設只讀。開啟「允許 Agent 修改工程」授權編輯；「更多權限…」可再開啟「允許 Agent 控制播放和選取」「允許 Agent 覆寫現有檔案」，並用「允許存取的資料夾」授權目錄。
4. 在進階設定點擊「測試本機服務」。主介面狀態列會顯示 Agent 已連線、正在編輯或渲染；每次 Agent 修改都會出現在復原歷史並標為「Agent：…」，可用「復原」撤回。關閉「允許 Agent 連線」或結束 App 後連線立即失效；若開啟存取權杖，每次重新啟用會換新 token，請重新複製設定。
5. 需要了解完整工具、權限與安全邊界時，讓 Agent 呼叫 `hfs_get_guide(topic="start")`，或閱讀 [MCP 使用說明](../../docs/mcp.md) 與 [API 參考](../../docs/mcp-api-reference.md)。安裝程式同樣攜帶本機副本與 `skills/hfs-use` 腳本，安裝後可在 **選項 → Agent MCP** 點擊「開啟 MCP 文件」。

## 開發

該部分內容為開發者提供，普通使用者可以跳過。

### 1. 克隆倉庫

```bash
git clone https://github.com/ARounder-183/HiFiShifter.git
cd HiFiShifter
```

### 2. 安裝依賴

#### Windows

請確保已安裝以下工具：

- **Node.js**（建議 20+，CI 使用 24）及 npm
- **Rust 工具鏈**（參見 `rust-toolchain.toml`）
- **Tauri 2 CLI**：`cargo install tauri-cli --version "^2"`
- **CMake**（用於編譯 SoundTouch 函式庫）

ONNX Runtime (DirectML) 由 ort crate 在編譯時自動下載，無需額外設定。

也可以執行 `scripts/setup/install_deps_windows.ps1`，透過 Chocolatey 安裝 NSIS / CMake / LLVM 並安裝 tauri-cli（需要已安裝 Chocolatey）。

安裝前端依賴：

```bash
npm --prefix frontend install
```

#### macOS

```bash
chmod +x ./scripts/setup/install_deps_macos.sh
SKIP_FRONTEND=0 bash ./scripts/setup/install_deps_macos.sh
```

#### Linux

請確保已安裝以下工具：

- **Node.js**（建議 20+，CI 使用 24）及 npm
- **Rust 工具鏈**（參見 `rust-toolchain.toml`，專案會自動選擇對應平台的 stable 工具鏈）
- **Tauri 2 CLI**：`cargo install tauri-cli --version "^2"`
- **CMake**、**pkg-config** 及系統構建工具
- **GTK3、WebKit2GTK、ALSA** 等 Tauri 執行時開發函式庫（詳見安裝腳本）

執行一鍵安裝腳本：

```bash
chmod +x ./scripts/setup/install_deps_linux.sh
bash ./scripts/setup/install_deps_linux.sh
```

腳本會自動安裝系統依賴、Node.js（如未安裝）、appimagetool 及前端 npm 依賴。

安裝前端依賴（如未使用腳本）：

```bash
npm --prefix frontend ci
```

### 3. 第三方原始碼

SoundTouch、WORLD、Signalsmith Stretch 均在編譯時從原始碼構建，首次構建時會**自動克隆**，無需手動操作。

如需離線構建，可提前手動克隆，例如 SoundTouch：

```bash
cd backend/src-tauri/third_party/soundtouch-static
git clone --depth 1 --branch 2.3.3 https://codeberg.org/soundtouch/soundtouch.git soundtouch
# Verify against the pin: expect e83424d5928ab8513d2d082779c275765dee31b9
# (scripts/env/plugin-sdks.json, soundtouch section; if it differs, delete soundtouch/ and re-clone):
git -C soundtouch rev-parse HEAD
```

#### 模型權重（按需取得）

倉庫裡只提交清單 `backend/src-tauri/resources/models/models.json`；權重本身作為 release 資產
`models-<清單版本>.zip` 分發（體積以清單的 `bytes` 為準；版本號是內容雜湊，取錯版本會在
逐檔驗證裡立刻失敗）。建置腳本會自動呼叫取權重腳本 —— 它是幂等的，已完整時只做一次目錄掃描：

```bash
python scripts/setup/fetch-models.py                # 缺就取
python scripts/setup/fetch-models.py --check        # 只檢查
python scripts/setup/fetch-models.py --source DIR   # 離網：從既有模型目錄複製
```

`HIFISHIFTER_MODELS_BASE_URL` 可以指向鏡像站台。

### 4. 開發與構建

```bash
# 開發模式（熱更新）
cd backend
cargo tauri dev

# 構建 Release
# Windows / macOS（預設 features：onnx + vslib）
cargo tauri build

# Linux AppImage（vslib 僅限 Windows，需排除預設 feature）
cargo tauri build --bundles appimage --config tauri.linux.x86_64.conf.json -- --no-default-features --features onnx  # x86_64
cargo tauri build --bundles appimage -- --no-default-features --features onnx  # arm64 (no dawn resource)
# 或使用輔助腳本：bash scripts/build/build-linux-appimage.sh

# Windows：合併安裝程式（App + VST3 + 模型庫）+ 可攜版 ZIP
.\build.bat

# VST3 only
.\build.bat -Target Plugin
```

AppImage 的打包內容由 `scripts/build/linux-appimage.sh` 統一決定，CI 與本地共用同一份邏輯：先將 WebKitGTK / GStreamer / GL / Wayland 這些**必須由系統提供**的函式庫從包裡剪掉，再用 `ldd` 斷言執行檔確實解析到系統的副本，然後重新打包並做一次 Headless CLI 無頭命令列啟動冒煙。需要單獨重用某一步時：`bash scripts/build/linux-appimage.sh package <Tauri 產物目錄>`（或 `verify <AppDir>` 只做斷言）。

雙擊 `build.bat` 會一次構建 App 與 VST3；可用參數見 `scripts/build/build.ps1`。

前端啟動模式可透過環境變數 `TAURI_UI_MODE` 切換：

- `dev`：開發模式（預設，使用 Vite dev server，支援熱更新）
- `build`：建置模式（先建置前端靜態資源，再啟動）

Linux/macOS（bash/zsh）：

```bash
cd backend
TAURI_UI_MODE=build cargo tauri dev
```

Windows PowerShell：

```powershell
cd backend
$env:TAURI_UI_MODE='build'; cargo tauri dev
```

**注意：** 首次編譯需要很長的時間，請耐心等待。

### 5. GPU 加速

HiFiShifter 在支援的平台上自動啟用 GPU 推理加速。你可以在選單列的**推理裝置（Inference Device）**中選擇 Auto / CPU / GPU，並透過**執行基準測試（Run Benchmark）**比較各裝置的推理延遲。

| 平台                        | GPU 技術                     | 說明                                                        |
| --------------------------- | ---------------------------- | ----------------------------------------------------------- |
| Windows x86_64 / ARM64      | DirectML (DirectX 12)        | 成熟穩定的 GPU 路徑，支援 NVIDIA / AMD / Intel Arc          |
| macOS ARM64 (Apple Silicon) | CoreML + WebGPU (Dawn/Metal) | CoreML 利用 Apple Neural Engine；WebGPU 作為補充 GPU 後端   |
| macOS x86_64 (Intel)        | —                            | 僅 CPU（使用 ort-tract 替代後端）                           |
| Linux x86_64                | WebGPU (Dawn/Vulkan)         | Dawn 透過 Vulkan API 存取 GPU；無 GPU 時自動回退到 CPU      |
| Linux ARM64                 | —                            | 僅 CPU（此目標尚無預編譯的 WebGPU ONNX Runtime 二進位檔案） |

> **注意**：Windows 平台未啟用 WebGPU。其 Dawn/D3D12 後端在部分 GPU/驅動組合上存在原生崩潰風險。DirectML 是 Windows 上成熟穩定的 GPU 路徑。

ONNX Runtime 二進位檔案由 ort crate 在編譯時透過 `download-binaries` 特性自動下載，無需手動設定。GPU 提供程序（DirectML / WebGPU / CoreML）在編譯時根據目標平台自動啟用，無需額外的 `--features` 標誌。

**WSL2 使用者**：

- WSL2 不向 Linux 子環境暴露硬體 Vulkan。WebGPU/Dawn 只能使用 Lavapipe（CPU 軟體渲染），效能極差。如需 GPU 加速，請使用 Windows 原生版本的 DirectML。
- 因缺少 FUSE 支援，Tauri bundler 的 linuxdeploy 步驟可能失敗（錯誤：`failed to run linuxdeploy`）。這是 WSL2 已知限制，不影響實際 AppImage 產出——AppDir 已正確組裝在 `target/release/bundle/appimage/` 中。可設定 `APPIMAGE_EXTRACT_AND_RUN=1` 後手動執行 `appimagetool` 打包。在真實 Linux 機器與 CI 中不存在此問題。

## 日誌與故障排除

應用程式會自動將執行日誌寫入系統標準日誌目錄，無需任何命令列參數：

| 系統    | 日誌目錄                           |
| ------- | ---------------------------------- |
| Windows | `%LOCALAPPDATA%\HiFiShifter\logs`  |
| macOS   | `~/Library/Logs/HiFiShifter`       |
| Linux   | `$XDG_STATE_HOME/HiFiShifter/logs` |

- 在應用程式內透過 **說明 → 開啟日誌資料夾** 可以直接定位日誌；**說明 → 匯出診斷資訊** 可以一鍵產生診斷套件（系統資訊 + 全部日誌 + 推理裝置基準測試結果），提交 issue 時附上即可。
- 日誌依大小自動輪替：單一檔案上限 8 MiB，預設保留 3 份歷史（`hifishifter.1.log` ~ `hifishifter.3.log`）。
  - 高頻重複的錯誤 / 警告會自動限流：同一位置的日誌預設每 10 秒最多輸出一條，被抑制的條數會在下一條輸出前以 `[throttled]` 彙總行補記。
- 前端與後端的錯誤都會統一記錄在同一份日誌檔案裡，方便按時間軸對照排查。

進階選項：

- 啟動參數 `--log-file=<path>`：將日誌寫入指定路徑；`--log-file=-` 明確關閉檔案日誌。
- **說明 → 日誌詳細程度** 子選單只有四個單選項（無 / 低 / 中 / 高，預設低），一級選單只顯示一行目前檔位；`HIFISHIFTER_LOG_VERBOSITY` / `--log-verbosity` 用於覆寫，舊 `HIFISHIFTER_LOG` 仍對應四檔。
- 環境變數 `HIFISHIFTER_LOG_DIR`：覆蓋預設日誌目錄。
- 環境變數 `HIFISHIFTER_GDK_BACKEND=x11|wayland`：覆蓋 AppImage 預設強制的 `x11`。Wayland 桌面若遇到縮放模糊／輸入法問題，可試試 `wayland`。
- 環境變數 `HIFISHIFTER_SAFE_GL=1`：GPU 驅動有問題、介面起不來時使用，關閉 WebKit 合成器並強制軟體渲染（能出介面，繪製會變慢）。
- 啟動日誌固定有兩行圖形診斷：`[linux] session:`（GTK 後端／`DISPLAY`／`WAYLAND_DISPLAY`／是否 AppImage）與 `[linux] egl:`（EGL vendor 與版本）。回報圖形相關 issue 時請附上這兩行。
- 在終端機執行 `HiFiShifter --benchmark`：直接執行推理裝置基準測試並輸出 JSON 結果。

### 資料目錄

除日誌之外，其餘使用者資料的位置如下（獨立 App 與外掛共用同一套目錄）：

| 用途 | Windows | macOS | Linux |
| --- | --- | --- | --- |
| 設定 | `%APPDATA%\HiFiShifter` | `~/Library/Application Support/HiFiShifter` | `$XDG_CONFIG_HOME/HiFiShifter`（預設 `~/.config/HiFiShifter`） |
| 快取（波形 / 整段算圖） | `%LOCALAPPDATA%\HiFiShifter\cache` | `~/Library/Caches/HiFiShifter` | `$XDG_CACHE_HOME/HiFiShifter`（預設 `~/.cache/HiFiShifter`） |
| 未儲存工作階段的匯入素材 | `%LOCALAPPDATA%\HiFiShifter\unsaved\<工作階段>` | `~/Library/Application Support/HiFiShifter/unsaved/<工作階段>` | `$XDG_DATA_HOME/HiFiShifter/unsaved/<工作階段>` |
| 共用模型庫（僅 Windows，由安裝程式寫入） | `%PROGRAMDATA%\HiFiShifter\models\<版本>` | — | — |

- 已儲存工程的匯入素材放在工程檔旁的 `<工程名>_media` 目錄裡，連同工程一起拷走即可。
- 從舊版升級時，首次啟動會自動把原本的 `com.arounder.hifishifter` 目錄搬到新位置；若新舊目錄同時存在則**不合併**（兩邊原樣保留），並在日誌留下一行說明。

## 文件

- 使用手冊：[简体中文](../../docs/i18n/USERMANUAL.md) · [繁體中文](USERMANUAL_zh-TW.md) · [English](USERMANUAL_en.md) · [日本語](USERMANUAL_ja.md) · [한국어](USERMANUAL_ko.md)

面向腳本與自動化：

- 無頭命令列（Headless CLI，`hifs`）：[docs/headless-cli.md](../../docs/headless-cli.md)
- 無頭命令列腳本指南：[docs/headless-scripting.md](../../docs/headless-scripting.md)
- Headless Agent 協議：[docs/headless-agent-protocol.md](../../docs/headless-agent-protocol.md)

面向開發者：

- 擴充功能（Extension）API：[docs/extension-api.md](../../docs/extension-api.md)
- 介面文案風格指南（i18n Style Guide）：[docs/i18n/style-guide.md](../../docs/i18n/style-guide.md)
- 模型權重（取得與發佈）：[docs/models.md](../../docs/models.md)

## 致謝

本專案使用了以下開源函式庫的程式碼或模型結構：

- [WORLD](https://github.com/mmorise/World) - 高品質語音分析與合成系統
- [SoundTouch](https://www.surina.net/soundtouch/) - 音訊時間拉伸與變調函式庫（LGPL）
- [Signalsmith Stretch](https://github.com/Signalsmith-Audio/signalsmith-stretch) - 高品質音訊時間拉伸函式庫（MIT）
- [VocalShifter Library (vslib)](https://ackiesound.ifdef.jp/) - 語音解析與合成函式庫
- [SingingVocoders](https://github.com/openvpi/SingingVocoders) - 歌聲合成聲碼器（OpenVPI）
- [HiFi-GAN](https://github.com/jik876/hifi-gan) - 高保真生成對抗網路聲碼器
- [vocal-remover (hnsep)](https://github.com/stakira/vocal-remover) - 諧波 / 噪聲分離模型（用於氣聲分離）

## 授權條款

本專案的原始碼基於 [MIT 授權條款](../../LICENSE) 發布。發行物隨附第三方元件的授權全文與聲明，
見 [`licenses/`](../../licenses/README.md)：SoundTouch（LGPL-2.1，動態連結、未修改的上游版本）、
ARA SDK 等（Apache-2.0）、DiffSinger 聲碼器權重（CC BY-NC-SA 4.0，僅限非商業使用）。
[LICENSE](../../LICENSE) 的 Third-Party Notices 是完整的元件清單。
