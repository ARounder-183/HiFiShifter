# HiFiShifter

[简体中文](../../README.md) | [繁體中文](README_zh-TW.md) | [English](README_en.md) | [日本語](README_ja.md) | [한국어](README_ko.md)

HiFiShifter 是一個圖形化人聲編輯與合成工具。它支援多軌道音訊塊處理，並以軌道組為單位，使用多種聲碼器完成人聲修音、人力調參功能，實現人力 VOCALOID 製作的拼調一體化。

**目前專案仍在開發迭代中，未對全鏈路進行測試，可能存在諸多 BUG 或不穩定問題。**

![預覽圖](../preview.png)

HiFiShifter 提供四種使用形態，共用同一套 Rust 離線核心與前端介面：

- **獨立 App**：多軌時間軸、參數編輯器、內建檔案瀏覽器、錄音與 MIDI 編輯，可離線完成拼貼與調音。
- **VST3 / ARA2 外掛**：在 REAPER 等 DAW 中以 ARA2 讀取宿主音訊，編輯結果直接同步回宿主工程，也可匯入 / 匯出 REAPER Take 音高封套。
- **CLAP 外掛**：同一套編輯器的插入效果器形態；宿主不提供 ARA 時可用工具列的「從宿主捕獲...」按鈕錄製宿主播放內容。
- **無頭命令列 `hifs`**：對工程檔做腳本化編輯、批次處理與算圖，也可作為本機 MCP 服務運行。

## 安裝

從 [Releases](https://github.com/ARounder-183/HiFiShifter/releases) 頁面下載對應作業系統與架構的安裝包。

- **Windows**：NSIS 安裝包（`installer`）或可攜版壓縮包（`portable`），提供 x86_64 與 arm64 架構。安裝包可一次裝上獨立 App、VST3/CLAP 外掛與全機共享模型庫。
- **macOS**：一個 `macos-universal` 三合一 `.pkg`（Intel 與 Apple Silicon 通用）裝上 `/Applications/HiFiShifter.app`、VST3/CLAP 外掛與共享模型庫；安裝精靈裡可以只勾選需要的外掛格式，App 與模型庫必裝。裝完後 `/Applications/Uninstall HiFiShifter.app` 可一鍵移除 App、外掛、模型庫與快取（同版本的 `-uninstaller.zip` 也會一起發布），不碰工程、音訊檔與你的設定。安裝包未簽名，首次安裝需要手動放行；若提示「檔案已損毀」，請按[使用手冊](USERMANUAL_zh-TW.md#一安裝)中的步驟處理。
- **Linux**：依發行版提供原生安裝包（x86*64 / arm64）。Debian/Ubuntu 用 `.deb`：`sudo apt install ./hifishifter*.deb`，或在檔案管理器裡雙擊用軟體中心開啟；Fedora/RHEL 用 `.rpm`：`sudo dnf install ./hifishifter*.rpm`。下載目錄裡是五個套件 —— `hifishifter`（本體與桌面項）、`hifishifter-models`（共享模型庫）、`hifishifter-vst3`、`hifishifter-clap`、`hifs`（可選的 Headless CLI 無頭命令列，命令名 `hifs`）；一次裝齊即可，外掛裝進 `/usr/lib/vst3`與`/usr/lib/clap`，裝完在 DAW 裡重新掃描外掛。卸載用 `sudo apt remove hifishifter hifishifter-vst3 hifishifter-clap`（模型庫隨後由 `apt autoremove`清掉）或對應的`dnf remove`；設定、工程與你自備的模型（`~/.local/share/HiFiShifter/models-user`）不會被刪除。發行版沒有對應的套件時，用可攜包 `HiFiShifter*...\_linux-<架構>-portable.tar.xz`：解壓後 `./install-user.sh` 全部裝進目前使用者（`~/.local`、`~/.vst3`、`~/.clap`，`--yes` 無人值守），`~/.local/bin/hifishifter-uninstall`卸載；包裡的 AppImage 也可以直接執行。原生套件會宣告相依性；AppImage 與可攜包需要宿主自備`webkit2gtk-4.1`（Arch/CachyOS、Ubuntu 24.04+、Fedora 39+、Debian 13+ 等均已提供；Ubuntu 22.04 只有 `webkit2gtk-4.0`，不受支援）。

**VST3 / ARA2 與 CLAP 外掛**：三個平台的安裝包都包含 VST3 與 CLAP 外掛。在 REAPER 中請以 VST3 作為 ARA2 嵌入介面使用（目前主要針對 REAPER 驗證）；CLAP 外掛是同一套編輯器的插入效果器形態，在 REAPER 中透過捕獲模式工作。安裝方式、執行依賴與已知限制見[使用手冊](USERMANUAL_zh-TW.md#九為-daw-宿主提供的-vst3clap-外掛)的外掛章節。

GPU 加速：Windows 使用 DirectML（DirectX 12），macOS（Apple Silicon）使用 CoreML + WebGPU，Linux x86_64 使用 WebGPU（Dawn/Vulkan），其餘平台回退 CPU。可在應用內 `選項 → 推理裝置` 中切換裝置並執行基準測試。

## 基本原理

HiFiShifter 使用類似 UTAU 的離線算圖方式，對時間線中的每個音訊塊進行處理、算圖、快取，最後再輸入到播放系統中，因此其對短音訊塊有著更快的處理效率。

HiFiShifter 提供了一個統一的算圖介面，以便未來增添更多的演算法支援。

## 推薦工作流

我們推薦的工作流是：

1. 透過其他 DAW 或切片軟體準備好人力所需的短切片音源
2. 在 HiFiShifter 中完成音訊的拼貼和調音

如果你已經在 REAPER 裡工作，也可以直接用 [VST3 / ARA2 外掛](USERMANUAL_zh-TW.md#九為-daw-宿主提供的-vst3clap-外掛)在 REAPER 工程內完成拼貼與調音，不必再把音訊匯入獨立 App。

當然，HiFiShifter 也支援以下操作方便從其他軟體的工程遷移：

1. 直接開啟 VocalShifter 工程。
2. 直接開啟 Reaper 工程。
3. 解析 VocalShifter 剪貼簿內容，支援將 VocalShifter 中的參數貼到 HiFiShifter 參數區中。
4. 解析 Reaper 剪貼簿內容，支援直接將 Reaper 的 Items 貼到 HiFiShifter 中。

## 功能介紹

### 佈局介紹

HiFiShifter 可以大致分為兩個功能區，分別是上部的軌道面板和下部的參數面板。軌道面板主要負責對音訊塊的處理，參數面板則負責對音訊進行調參處理。各面板可停靠、浮動與重排（`檢視 → 視窗 / 佈局`）。

### 軌道面板

HiFiShifter 提供了一個基本完備的軌道面板與音訊塊功能。該功能與大多數現代 DAW 類似。

#### 音訊匯入

HiFiShifter 支援三種方式匯入音訊：

1. 直接從系統檔案管理器中拖曳音訊到軌道上
2. 點擊工具列的資料夾圖示，開啟內建檔案管理器並拖曳音訊到軌道上
3. 按下 `Ctrl + F` 開啟快速搜尋，選擇音訊匯入到軌道上（快速搜尋的檔案路徑與內建檔案管理器的目前路徑一致）

#### 音訊編輯

- **吸附格線**：剪輯移動 / 裁切預設吸附格線；按住 `Shift` 可暫時關閉吸附。
- **裁切 / 伸縮範圍**：拖曳剪輯左右邊界進行裁切或延長。
- **伸縮（Time Stretch）**：按住 `Alt` + 滑鼠左鍵拖曳剪輯左右邊界，可伸縮音訊。
- **內部偏移（Slip-Edit）**：按住 `Alt` + 滑鼠左鍵拖曳剪輯主體，可左右滑移剪輯的內部內容。
- **淡入淡出**：拖曳剪輯左上角 / 右上角調整淡入 / 淡出長度，也支援交叉淡化與淡化曲率編輯。
- **增益（dB）**：拖曳剪輯左上角的旋鈕（上下拖曳）調整增益，剪輯右上角會顯示目前 dB。
- **剪輯靜音（M）**：剪輯左上角 `M` 按鈕可對該剪輯靜音，靜音後剪輯整體變灰。
- **框選多選**：在時間軸空白處按住滑鼠右鍵拖曳可框選多個剪輯。
- **複製拖曳**：按住 `Ctrl` 後拖曳剪輯，會在目標位置建立副本並保持原剪輯不動（複製完成在鬆手時生效）。
- **膠合**：右鍵剪輯開啟選單，選擇「膠合」（要求同一軌道且至少 2 個剪輯）。
- **切分**：選取剪輯後按 `S` 可在播放頭位置切分。
- **複製貼上**：選取剪輯後按 `Ctrl + C` 將選取剪輯複製到應用內剪貼簿。`Ctrl + V` 會把「所選剪輯中最靠左的起點」對齊到播放頭位置，其餘剪輯保持相對間距。
- **其他**：Take 管理、編組、靜音偵測、波紋編輯、速度對應（BPM / 拍號 / 音階）、節拍器與錄音。

需要特別注意的，軌道支援巢狀，可以將軌道拖曳到另一個軌道下成為該軌道的子軌道，形成一個軌道組。在接下來的調參過程中，軌道組將十分有用。

### 參數面板

HiFiShifter 的參數面板提供了類似 VocalShifter 的操作支援以方便使用者調整參數。

需要注意的是，HiFiShifter 的軌道上有一個特殊的 `C` 按鈕，只有按下這個按鈕，該軌道上的音訊才能被後續調參處理。

在調參中，HiFiShifter 以軌道組為單位，透過根軌道開啟 `C` 來決定，一個軌道組共用一個演算法和一套參數線。參數線會按位置作用到每一個音訊塊上。

HiFiShifter 中的每個演算法都有不同的參數可供調整，其中通用參數為音高。

在首次開啟時，HiFiShifter 需要一些時間對切片的音高進行分析。分析完成後，面板中的實線表示該軌道組的整體目前音高，虛線表示整體原始音高，彩線表示每個切片自己的原始音高。

其他面板與音高面板類似，只是不會顯示切片自己的原始音高。

面板旁邊的小眼睛可以開啟該面板在未選取下的可見性。

參數編輯器支援繪製 / 直線 / 顫音工具、多選區編輯與顫音預設管理，子軌道可疊加 `音分差` / `度數差` / `共振峰差` 製作和聲。MIDI 可匯入為音高參考塊 / MIDI 片段 / 音高參數 / 速度對應，MIDI 片段可在內建的 MIDI 音符編輯器裡直接編輯，也可把音高線匯出為 MIDI。

### 演算法

目前 HiFiShifter 支援三種演算法進行處理。

#### World 演算法

老牌聲碼器。支援 `音高`、`音量`、`動態`、`聲相` 參數的編輯。

#### PC-NSF-HiFiGAN

OpenVPI 開源、為歌聲特化的 HiFi-GAN 聲碼器（介面演算法清單中顯示為 `nsf-hifigan`），也是預設演算法。支援 `音高`、`共振峰偏移`、`氣聲音量`、`張力`、`怒音`、`音量`、`動態`、`聲相` 參數的編輯。

需要注意的是，`氣聲音量`、`張力` 與 `怒音` 的編輯需要額外開啟 `氣聲分離` 開關，將會使用 hnsep 模型對音訊塊進行諧波 / 噪聲分離，**會增加額外的算圖成本**（首次每個音訊塊都要做一次分離，可能較慢）；關閉時這兩個參數會被置灰、曲線保持可見但不可編輯，也不參與合成。

#### Vslib

VocalShifter 提供的演算法庫（介面演算法清單中顯示為 `vslib`）。支援 `音高`、`共振峰偏移`、`氣聲強度`、`音量`、`動態`、`聲相` 與 `合成模式` 參數的編輯。

**僅 Windows x86_64 版本可用**；由於官方庫提供的 dll 僅支援檔案 IO，因此相對 VocalShifter 本體需要先把記憶體 PCM 寫成暫存 WAV 並讓 vslib 重新分析，處理時間更長，仍是離線 / 預先算圖模式，不適合即時串流處理。

軌道面板與參數面板的詳細操作（淡化編輯、吸附設定、顫音預設、匯出與錄音等）請閱讀[使用手冊](USERMANUAL_zh-TW.md)。

### 互操作、匯出與其他

HiFiShifter 可匯入 REAPER（`.rpp`）與 VocalShifter（`.vshp` / `.vsp`）工程，雙向讀寫 REAPER 與 VocalShifter 剪貼簿；常見音訊 / 視訊格式匯入（視訊自動提取音軌），工程與分軌匯出為 `wav` / `mp3` / `flac`（支援取樣率、位元深度、VBR / CBR、ID3 標籤、抖動與佔位符路徑）。

此外還提供內建檔案瀏覽器與快速搜尋、記事本與操作記錄、自動備份、多語言介面（简体中文 / 繁體中文 / English / 日本語 / 한국어）、深淺色主題、推理裝置選擇與基準測試，以及日誌匯出診斷資訊（見[日誌與故障排查](#日誌與故障排查)）。

## 常用快速鍵速查

> 快速鍵均可在應用內 `選項 → 鍵盤快捷鍵` 中自訂，下表為預設值；macOS 上 `Ctrl` 對應 `⌘`、`Alt` 對應 `⌥`。macOS 的 Delete 鍵是 `⌫`，預設 Delete / Backspace 快速鍵按 `⌫` 使用（`Fn+Delete` 為前向刪除）。

| 操作                            | 快速鍵 / 滑鼠                                                                                                  |
| :------------------------------ | :------------------------------------------------------------------------------------------------------------- |
| 播放 / 暫停（不返回起播點）     | `Space`                                                                                                        |
| 播放 / 停止（返回起播點）       | `Enter`                                                                                                        |
| 開關節拍器                      | `K`                                                                                                            |
| 平移檢視（時間軸）              | 滑鼠中鍵拖曳                                                                                                   |
| 滾動時間軸                      | 滑鼠滾輪（雙軸自由滾動）                                                                                       |
| 橫向 / 縱向滾動                 | `Shift` / `Alt` + 滑鼠滾輪                                                                                     |
| 縱向縮放（軌道高度 / 參數軸）   | `Ctrl` + 滑鼠滾輪                                                                                              |
| 復原 / 重做                     | `Ctrl + Z` / `Ctrl + Shift + Z`（或 `Ctrl + Y`）                                                               |
| 剪切 / 複製 / 貼上              | `Ctrl + X` / `Ctrl + C` / `Ctrl + V`                                                                           |
| 刪除選取剪輯                    | `Delete`                                                                                                       |
| 分割剪輯（播放頭位置）          | `S`                                                                                                            |
| 編組 / 解組                     | `G` / `U`                                                                                                      |
| 循環切換 Take                   | `T`（`Shift + T` 切換上一個）                                                                                  |
| 框選多選                        | 在時間軸空白處按住滑鼠右鍵拖曳                                                                                 |
| 複製拖曳                        | 按住 `Ctrl` 拖曳剪輯                                                                                           |
| 伸縮 / Slip 編輯                | 按住 `Alt` 拖曳剪輯邊緣 / 主體                                                                                 |
| 暫時切換吸附                    | 按住 `Shift` 拖曳                                                                                              |
| 新建工程 / 開啟工程             | `Ctrl + N` / `Ctrl + Shift + O`                                                                                |
| 匯入媒體檔案 / 匯出音訊         | `Ctrl + O` / `Ctrl + E`                                                                                        |
| 儲存 / 另存新檔                 | `Ctrl + S` / `Ctrl + Shift + S`                                                                                |
| 新建軌道 / 錄音                 | `Ctrl + T` / `Ctrl + R`                                                                                        |
| 模式切換（選取 / 繪製）         | `Alt + 1`                                                                                                      |
| 快速搜尋                        | `Ctrl + F`                                                                                                     |
| 參數線整體上移 / 下移           | `=` / `-`（選取範圍用 `[` / `]`），`Shift` 大幅、`Ctrl` 微調                                                   |
| 參數編輯器多選區                | 按住 `Ctrl` 拖曳追加選區、點擊已有選區取消                                                                     |
| 開啟 MIDI 音符編輯器            | 雙擊 MIDI 片段（或右鍵選單選「編輯 MIDI...」）                                                                 |
| MIDI 音符：畫 / 刪 / 選         | 左拖空白 = 畫；雙擊音符或 `Alt` + 左拖 = 刪；點擊 = 選，`Ctrl` 點擊 = 切換，`Shift` 點擊 = 範圍，右鍵拖 = 框選 |
| MIDI 音符：移動 / 複製 / 免吸附 | 左拖音符 = 移動；`Ctrl` 拖 = 複製；`Shift` 拖 = 免吸附                                                         |
| MIDI 吸附開關                   | 工具列磁鐵按鈕（左鍵開關，右鍵選劃分）；與時間軸吸附**互不影響**                                               |
| 自動捲動開關                    | `F`（與主工具列的自動捲動按鈕同一個狀態）                                                                      |

完整快速鍵與修飾鍵清單見[使用手冊](USERMANUAL_zh-TW.md#三軌道介面)或應用內快速鍵設定。

## Agent MCP 與無頭命令列

### Agent MCP（本機 Agent 連線）

HiFiShifter 獨立 App 可以作為本機 MCP 服務，讓支援 MCP 的 Agent 查看工程、編輯軌道與 MIDI、離線試聽並匯出。預設唯讀，連線和寫入權限都由你明確開啟；存取權杖預設關閉，可在設定中開啟。外掛也提供處理序級 MCP Hub，針對目前 ARA 文件或 Capture 工作階段做受控編輯，權限按 target 單獨授予，與 App 不共用 token 或權限。

1. 開啟 **選項 → Agent MCP**，開啟「允許 Agent 連線」。服務只監聽本機迴環位址。首選連接埠（預設 39393，設為 0 表示自動選擇）、存取權杖（預設關閉）與「啟動 HiFiShifter 時自動啟用 MCP」都在展開後的「進階設定」裡。
2. 在「連線 Agent」區依 Agent 的視覺化 MCP 表單填寫：名稱、啟動命令、參數（本機命令）或 URL、驗證（URL）；點欄位旁的「複製」可直接貼上。也可點「複製連線設定」複製完整 JSON（開啟存取權杖時包含 `Authorization: Bearer ...` 請求標頭，未開啟時只有 `url`）。只支援 stdio 的用戶端可在進階設定裡點擊「複製本機命令設定」（App 使用 `HiFiShifter --mcp-stdio`；外掛使用隨包攜帶的 `hfs-mcp-bridge --mcp-plugin`，開啟權杖時自動帶上 token）。
3. 預設唯讀。開啟「允許 Agent 修改工程」授權編輯；「更多權限...」裡可再開啟「允許 Agent 控制播放和選取」「允許 Agent 覆寫現有檔案」，並用「允許存取的資料夾」授權預覽、匯出和 `.mid` 檔案的讀寫目錄。
4. 在進階設定裡點擊「測試本機服務」。主介面狀態列會顯示 Agent 已連線、正在修改或算圖；每次 Agent 修改都會出現在復原歷史並標為「Agent：...」，可以用「復原」撤回。關閉「允許 Agent 連線」或結束 App 後連線立即失效；開啟存取權杖時，每次重新啟用會換新 token，請重新複製設定。
5. 需要了解完整工具、權限與安全邊界時，讓 Agent 呼叫 `hfs_get_guide(topic="start")`，或閱讀 [MCP 使用說明](../mcp.md) 與 [API 參考](../mcp-api-reference.md)。安裝包同樣攜帶本機副本與 `skills/hfs-use` 腳本，安裝後可在 **選項 → Agent MCP** 中點擊「開啟 MCP 文件」。

### 無頭命令列（`hifs`）

安裝包可選安裝 `hifs`，把同一套離線核心、MCP 工具契約與編輯規劃器搬進無視窗處理序，用於腳本化編輯、批次處理與算圖：

- `hifs flow` / `hifs batch`：對一個或多個音訊檔執行內建或自訂參數化流程，或按清單批次執行工具步驟。
- `hifs project new` / `hifs query` / `hifs edit`：新建工程、查詢時間軸、套用工程編輯操作。
- `hifs render` / `hifs preview`：匯出混音音訊或算圖試聽片段。
- `hifs mcp`：以 stdio 或本機 HTTP 提供共享 MCP 服務（`surface: "headless"`）。
- `hifs describe` / `hifs guide` / `hifs capabilities` / `hifs completions`：查看機器可讀能力清單與內嵌指南、產生 shell 補全腳本。

常用流程與機器可讀 JSON 信封見 [無頭命令列手冊](../headless-cli.md) 與 [腳本指南](../headless-scripting.md)；面向 Agent 的通用操作協議見 [Headless Agent 協議](../headless-agent-protocol.md)。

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
- **Rust 工具鏈**（參見 `rust-toolchain.toml`，專案會使用 rust-toolchain.toml 釘死的工具鏈版本）
- **Tauri 2 CLI**：`cargo install tauri-cli --version "^2"`
- **CMake**、**pkg-config** 及系統建置工具
- **GTK3、WebKit2GTK、ALSA** 等 Tauri 執行階段開發函式庫（詳見安裝腳本）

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

第三方原始碼分兩類：

- **隨倉庫分發（vendored）**：WORLD 聲碼器、Signalsmith Stretch（含 signalsmith-linear）、vslib 匯入庫都在 `backend/src-tauri/third_party/` 裡，克隆倉庫即得，建置不連網。
- **建置期取得**：SoundTouch（codeberg）在首次建置時自動淺克隆；ARA / VST3 兩份 SDK（GitHub，許可與本倉庫的 MIT 不同，**不隨倉庫分發**）由 `scripts/env/plugin-sdks.json` 釘死 revision、下載到 `third_party/sdk/`（該目錄被 gitignore）。首次建置 VST3 外掛前先執行一次：

```powershell
.\scripts\setup\prepare-plugin-sdks.ps1
```

腳本按 revision 淺克隆並做倉庫 + commit + tree 三重校驗，重複執行是冪等的。快取與鏡像路徑的唯一事實來源是 `scripts/env/sdk-env.ps1`（它同時定義建置需要的 `ARA_SDK_DIR` / `ARA_VST3_SDK_DIR` 兩個環境變數），建置腳本與 CI 都從它取，不再各自硬編碼。

#### 無網路 / 連不上 GitHub 時建置

取源不要求即時存取 GitHub：只要源已在本地（快取或鏡像），取源步驟全程不觸網。為此提供**本機 SDK 鏡像**——一份可整體拷貝的源快取（含 `ARA_SDK`、`vst3sdk` 與 `soundtouch`）：

```powershell
# 1) 在一台能連網的機器上匯出鏡像（預設 third_party/sdk-mirror，被 gitignore）
.\scripts\setup\export-sdk-mirror.ps1
#    也可直接寫到 U 碟 / 區域網路共用：-MirrorDirectory E:\hfs-sdk-mirror

# 2) 在離網機器上指向該鏡像並建置（HIFISHIFTER_OFFLINE=1 禁止一切取源連網）
$env:HIFISHIFTER_SDK_MIRROR = 'E:\hfs-sdk-mirror'
$env:HIFISHIFTER_OFFLINE = '1'
.\build.bat
```

`HIFISHIFTER_OFFLINE=1` 同時作用於 SDK 取源、SoundTouch 自動克隆與 `cargo`（走本機 registry 快取）。因此離網建置還需具備：一次連網建置留下的 Cargo 依賴快取，以及已安裝的 `frontend/node_modules`。快取或鏡像與 pin 不一致時，取源會快速失敗並指出該跑哪條命令，而不是讓 git 去連網。

#### 模型權重（按需取得）

倉庫裡只提交清單 `backend/src-tauri/resources/models/models.json`；權重本身作為 release 資產 `models-<清單版本>.zip` 分發（體積以清單裡的 `bytes` 為準；版本號是內容雜湊，取錯版本會在逐檔校驗裡立刻失敗）。建置腳本會自動呼叫取權重腳本 —— 它是冪等的，已完整時只做一次目錄掃描：

```bash
python scripts/setup/fetch-models.py                # 缺就取
python scripts/setup/fetch-models.py --check        # 只檢查
python scripts/setup/fetch-models.py --source DIR   # 離網：從既有模型目錄拷貝
python scripts/setup/fetch-models.py --fetch-game    # GAME 音符分塊權重（可選）
```

`HIFISHIFTER_MODELS_BASE_URL` 可以指向一個鏡像站台。使用者也可以把自訂權重放進本機資料目錄下的 `models-user` 覆寫對應檔案，無需改清單或重新打包。

### 4. 開發與建置

```bash
# 開發模式（熱更新）
cd backend
cargo tauri dev

# 建置 Release
# Windows / macOS（預設 features：onnx + vslib）
cargo tauri build

# Linux AppImage（vslib 僅限 Windows，需排除預設 feature）
cargo tauri build --bundles appimage --config tauri.linux.x86_64.conf.json -- --no-default-features --features onnx  # x86_64
cargo tauri build --bundles appimage -- --no-default-features --features onnx  # arm64 (no dawn resource)
# 或使用輔助腳本：bash scripts/build/build-linux-appimage.sh

# Linux 原生包（deb + rpm）+ 可攜包：
# HIFISHIFTER_EXTERNAL_MODELS=1 bash scripts/build/linux-appimage.sh package backend/target/release
# bash scripts/build/unix/package.sh --reuse-frontend \
#   --appimage backend/target/release/bundle/appimage/HiFiShifter_*.AppImage
# 產物是 dist/HiFiShifter_v<版本>_<平台>-packages/：四個 deb、四個 rpm、AppImage、可攜 tar.xz 與 SHA256SUMS；
# 包定義在 scripts/release/linux-packages/，可攜安裝器在 scripts/release/linux-portable/。

# macOS 三合一（.app + VST3/CLAP + 共享模型庫）：
# cargo tauri build --bundles app -- --locked --no-default-features --features onnx
# bash scripts/build/unix/package.sh --reuse-frontend \
#   --app-bundle backend/target/release/bundle/macos/HiFiShifter.app
# 產物兩份：-unified.pkg（帶元件選擇的安裝精靈）與 -uninstaller.zip（Uninstall HiFiShifter.app）；
# 安裝精靈的文案與 .lproj 頁面由 scripts/release/build-macos-pkg.mjs 從 frontend/src/i18n 生成。

# Windows：合併安裝器（App + VST3 + 模型庫）+ 可攜 ZIP，產物全在 dist\
.\build.bat

# 只出 VST3 / 只出 App / 只重打安裝器
.\build.bat -Target Plugin
.\build.bat -Target App
.\build.bat -Target Installer
```

AppImage 的打包內容由 `scripts/build/linux-appimage.sh` 統一決定，本機與建置流水線共用同一份邏輯：先把 WebKitGTK / GStreamer / GL / Wayland 這些**必須由宿主提供**的函式庫從包裡剪掉，再用 `ldd` 斷言可執行檔確實解析到宿主的副本，然後重新打包。本機預設還會做一次無頭命令列啟動冒煙；CI 只建置，透過 `HIFISHIFTER_SKIP_SMOKE=1` 跳過冒煙。需要單獨重用某一步時：`bash scripts/build/linux-appimage.sh package <Tauri 產物目錄>`（或 `verify <AppDir>` 只做斷言）。

雙擊 `build.bat` 就是一次完整建置（合併安裝器 + 可攜包）；參數見 `scripts/build/build.ps1`。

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

**程式碼風格與格式化**：前端由 Prettier 管轄（`frontend/` 內 `npm run format` 與 `npm run format:check`；倉庫級 `scripts/` 由根 `.prettierrc.json` 與 `format:scripts` 門禁管轄），Rust 由 `cargo fmt` 管轄（workspace 與 `backend/hfs-gui` 兩個口徑）。**CI workflow 的 yml 有意不納入 Prettier 範圍**：它對 YAML 的重排與 GitHub Actions 運算式（`${{ }}`）及多行 run 腳本相處不佳，決策記錄見根 `.prettierignore` 的頭註解。

### 5. GPU 加速

HiFiShifter 在支援的平台上自動啟用 GPU 推理加速。你可以在選單列中的 **推理裝置（Inference Device）** 裡選擇 Auto / CPU / GPU，並透過 **執行基準測試（Run Benchmark）** 比較各裝置的推理延遲。

| 平台                        | GPU 技術                     | 說明                                                      |
| --------------------------- | ---------------------------- | --------------------------------------------------------- |
| Windows x86_64 / ARM64      | DirectML (DirectX 12)        | 成熟穩定的 GPU 路徑，支援 NVIDIA / AMD / Intel Arc        |
| macOS ARM64 (Apple Silicon) | CoreML + WebGPU (Dawn/Metal) | CoreML 利用 Apple Neural Engine；WebGPU 作為補充 GPU 後端 |
| macOS x86_64 (Intel)        | —                            | 僅 CPU（使用 ort-tract 替代後端）                         |
| Linux x86_64                | WebGPU (Dawn/Vulkan)         | Dawn 透過 Vulkan API 使用 GPU；無 GPU 時自動回退到 CPU    |
| Linux ARM64                 | —                            | 僅 CPU（暫無預編譯 WebGPU ONNX Runtime 二進位檔）         |

> **注意**：Windows 平台暫不啟用 WebGPU。其 Dawn/D3D12 後端在部分 GPU/驅動組合上存在原生崩潰風險。DirectML 是 Windows 上成熟穩定的 GPU 路徑。

ONNX Runtime 二進位檔由 ort crate 在編譯時透過 `download-binaries` 特性自動下載，無需手動安裝。GPU 提供者（DirectML / WebGPU / CoreML）的程式碼在編譯時根據目標平台自動啟用，無需額外的 `--features` 標誌。

**WSL2 使用者**：

- WSL2 不向 Linux 子環境暴露硬體 Vulkan。WebGPU/Dawn 只能使用 Lavapipe（CPU 軟體算圖），效能極差。如需 GPU 加速，請使用 Windows 原生版本（DirectML）。
- 因缺少 FUSE 支援，Tauri bundler 的 linuxdeploy 步驟可能失敗（錯誤：`failed to run linuxdeploy`）。這是 WSL2 已知限制，不影響實際 AppImage 產出——AppDir 已正確組裝在 `target/release/bundle/appimage/` 中。可設定 `APPIMAGE_EXTRACT_AND_RUN=1` 後手動執行 `appimagetool` 打包。在真實 Linux 機器與 CI 中不存在此問題。

### 6. 本機驗證

GitHub Actions 只建置並打包產物，**不跑單元測試與靜態門禁**。提交前請在本機執行：

```bash
python scripts/checks/run-fast-gates.py      # 19 項跨平台快速靜態門禁
python scripts/checks/verify-changed.py --run # 按改動範圍執行單元測試與型別檢查
```

在 Windows 上把 `python` 換成 `py -3` 或直接執行 `python`；詳細測試入口見 [docs/testing.md](../testing.md) 與 [docs/ci.md](../ci.md)。

## 日誌與故障排查

應用程式會在**說明 → 日誌詳細程度**子選單裡提供四檔單選項（無 / 低 / 中 / 高，出廠預設「低」）；一級選單只顯示一行帶目前檔位，展開後僅有這四項，改動立即生效，不需要重啟 App 或重開 DAW。獨立 App 與外掛共用同一份設定和同一個日誌目錄，但各自使用不同檔案名稱。

| 檔位       | 內容                                                                         |
| ---------- | ---------------------------------------------------------------------------- |
| 無         | 嚴格零產出：不建立日誌檔案/目錄、不接管 stderr、不回顯控制台、前端不上報錯誤 |
| 低（預設） | 故障訊號：panic、命令失敗、宿主拒絕、資源缺失、前端異常                      |
| 中         | 低 + 工作階段邊界、使用者操作、關鍵生命週期、設定變更、診斷匯出              |
| 高         | 中 + 逐回呼/逐區塊追蹤、ORT/算圖快取明細、前端開發診斷（仍限流）             |

選擇「無」後，說明選單仍可讀取設定並改回來。若檔位由啟動參數或環境變數覆蓋，子選單裡的四個單選項會禁用。

日誌檔案寫入系統標準日誌目錄：

| 系統    | 日誌目錄                           |
| ------- | ---------------------------------- |
| Windows | `%LOCALAPPDATA%\HiFiShifter\logs`  |
| macOS   | `~/Library/Logs/HiFiShifter`       |
| Linux   | `$XDG_STATE_HOME/HiFiShifter/logs` |

- 在應用內透過 **說明 → 開啟日誌資料夾** 可以直接定位日誌；**說明 → 匯出診斷資訊...** 可以一鍵產生診斷包（系統資訊 + 全部日誌 + 推理裝置基準測試結果），提交 issue 時附上即可。
- 日誌依大小自動輪替：單一檔案上限 8 MiB，「低/中」保留 3 份歷史，「高」保留 5 份；每行有長度上限，緩衝寫降低 I/O 放大。
    - 高頻重複的錯誤 / 警告會自動限流：同一位置的日誌預設每 10 秒最多輸出一條，被抑制的條數會在下一條輸出前以 `[throttled]` 彙總行補記。
- 前端與後端的錯誤都會統一記錄在同一份日誌檔案裡，方便按時間軸對照排查。

進階選項：

- 啟動參數 `--log-file=<path>`：把日誌寫到指定路徑；`--log-file=-` 明確關閉檔案日誌。
- 啟動參數 `--log-verbosity=off|low|medium|high`，或環境變數 `HIFISHIFTER_LOG_VERBOSITY`：排障時覆蓋 UI 設定（優先權最高）。
- 相容舊環境變數 `HIFISHIFTER_LOG=off|error|warn|info|debug|trace`：依次對應為 無 / 低 / 低 / 中 / 高 / 高。
- 環境變數 `HIFISHIFTER_LOG_DIR`：覆蓋預設日誌目錄。
- 環境變數 `HIFISHIFTER_GDK_BACKEND=x11|wayland`：覆蓋 AppImage 裡預設強制的 `x11`。Wayland 桌面若遇到縮放模糊／輸入法問題，可以試試 `wayland`。
- 環境變數 `HIFISHIFTER_SAFE_GL=1`：GPU 驅動有問題、介面起不來時用，關掉 WebKit 合成器並強制軟體算圖（能出介面，繪製會變慢）。
- 啟動日誌裡固定有兩行圖形診斷：`[linux] session:`（GTK 後端 / `DISPLAY` / `WAYLAND_DISPLAY` / 是否 AppImage）與 `[linux] egl:`（EGL vendor 與版本）。提交圖形相關的 issue 時請附上這兩行。
- 終端機執行 `HiFiShifter --benchmark`：直接執行推理裝置基準測試並輸出 JSON 結果。

### 資料目錄

除日誌之外，其餘使用者資料的位置如下（獨立 App 與外掛共用同一套目錄）：

| 用途                       | Windows                                         | macOS                                                          | Linux                                                                                      |
| -------------------------- | ----------------------------------------------- | -------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| 設定                       | `%APPDATA%\HiFiShifter`                         | `~/Library/Application Support/HiFiShifter`                    | `$XDG_CONFIG_HOME/HiFiShifter`（預設 `~/.config/HiFiShifter`）                             |
| 快取（波形 / 整段算圖）    | `%LOCALAPPDATA%\HiFiShifter\cache`              | `~/Library/Caches/HiFiShifter`                                 | `$XDG_CACHE_HOME/HiFiShifter`（預設 `~/.cache/HiFiShifter`）                               |
| 未儲存工作階段的匯入素材   | `%LOCALAPPDATA%\HiFiShifter\unsaved\<工作階段>` | `~/Library/Application Support/HiFiShifter/unsaved/<工作階段>` | `$XDG_DATA_HOME/HiFiShifter/unsaved/<工作階段>`                                            |
| 共享模型庫（由安裝器寫入） | `%PROGRAMDATA%\HiFiShifter\models\<版本>`       | `/Library/Application Support/HiFiShifter/models/<版本>`       | `$XDG_DATA_HOME/HiFiShifter/models/<版本>` 或 `/usr/local/share/HiFiShifter/models/<版本>` |

- 已儲存工程的匯入素材放在工程檔旁的 `<工程名>_media` 目錄裡，隨工程一起拷走即可。
- 從舊版本升級時，首次啟動會自動把原本的 `com.arounder.hifishifter` 目錄搬到新位置；若新舊目錄同時存在則**不合併**（兩邊原樣保留），並在日誌裡記一條說明。

## 文件

- 使用手冊：[简体中文](../../docs/i18n/USERMANUAL.md) · [繁體中文](USERMANUAL_zh-TW.md) · [English](USERMANUAL_en.md) · [日本語](USERMANUAL_ja.md) · [한국어](USERMANUAL_ko.md)

面向腳本與自動化：

- 無頭命令列（Headless CLI，`hifs`）：[docs/headless-cli.md](../headless-cli.md)
- 無頭命令列腳本指南：[docs/headless-scripting.md](../headless-scripting.md)
- Headless Agent 協議：[docs/headless-agent-protocol.md](../headless-agent-protocol.md)

面向開發者：

- 擴充功能（Extension）API：[docs/extension-api.md](../extension-api.md)
- 介面文案風格指南（i18n Style Guide）：[style-guide.md](style-guide.md)
- MCP / Agent 文件治理與語言策略：[docs/documentation-governance.md](../documentation-governance.md)
- 模型權重（取得與發布）：[docs/models.md](../models.md)

## 致謝

本專案使用了以下開源函式庫的程式碼或模型結構：

- [WORLD](https://github.com/mmorise/World) - 高品質語音分析與合成系統
- [SoundTouch](https://www.surina.net/soundtouch/) - 音訊時間拉伸與變調函式庫（LGPL）
- [Signalsmith Stretch](https://github.com/Signalsmith-Audio/signalsmith-stretch) - 高品質音訊時間拉伸函式庫（MIT）
- [VocalShifter Library (vslib)](https://ackiesound.ifdef.jp/) - 音聲解析與合成函式庫
- [SingingVocoders](https://github.com/openvpi/SingingVocoders) - 歌聲合成聲碼器（OpenVPI）
- [HiFi-GAN](https://github.com/jik876/hifi-gan) - 高保真生成對抗網路聲碼器
- [vocal-remover (hnsep)](https://github.com/stakira/vocal-remover) - 諧波 / 噪聲分離模型（用於氣聲分離）

## License

本專案的原創程式碼基於 [MIT License](../../LICENSE) 發布。發行物隨附第三方元件的授權全文與聲明，
見 [`licenses/`](../../licenses/README.md)：SoundTouch（LGPL-2.1，動態連結、未修改的上游版本）、
ARA SDK 等（Apache-2.0）、DiffSinger 聲碼器權重（CC BY-NC-SA 4.0，僅限非商業使用）。
[LICENSE](../../LICENSE) 裡的 Third-Party Notices 是完整的元件清單。
