# HiFiShifter

[简体中文](../../README.md) | [繁體中文](README_zh-TW.md) | [English](README_en.md) | [日本語](README_ja.md) | [한국어](README_ko.md)

HiFiShifterは、グラフィカルなボーカル編集・合成ツールです。マルチトラックのオーディオクリップ処理をサポートし、トラックグループ単位で複数のボコーダーを使用してボーカルのピッチ補正やパラメータ調整を行い、人力VOCALOID制作における編集と調声を一体化します。

**このプロジェクトはまだ開発中です。全体的なテストは完了しておらず、多くのバグや不安定な問題が存在する可能性があります。**

![プレビュー](../preview.png)

## 機能一覧

- **トラック編集**：DAW ライクなマルチトラックタイムライン。クリップのトリミング、ストレッチ、スリップ、フェードイン / フェードアウトとクロスフェード、グループ化、テイク管理、無音検出、リップル編集、テンポマップ（BPM / 拍子 / 音階）、メトロノームや録音などに対応。
- **パラメータ編集**：トラックグループ単位で、ピアノロール式のパラメータエディターによりピッチ、ボリューム、ダイナミクス、パン、フォルマント、ブレス、テンションなどのパラメータラインを調整。描画 / 直線 / ビブラートツール、複数選択範囲の編集、ビブラートプリセット管理に対応し、子トラックでは `セント差` / `度数差` / `フォルマント差` を重ねてハーモニーを作成できます。
- **3 種類のボコーダーアルゴリズム**：nsf-hifigan（PC-NSF-HiFiGAN）、World、VsLib。詳細は[アルゴリズム](#アルゴリズム)を参照。
- **相互運用性**：REAPER（`.rpp`）および VocalShifter（`.vshp` / `.vsp`）プロジェクトのインポート、REAPER / VocalShifter クリップボードとの双方向の読み書きに対応。MIDI は音高リファレンスブロック / MIDI クリップ / 音高パラメータ / テンポマップとしてインポートでき、MIDI クリップは内蔵の MIDI ノートエディターで直接編集でき、標準 MIDI ファイルとして他の DAW へコピーすることもできます。クリップとピッチラインは MIDI としてエクスポートできます。
- **インポート / エクスポート**：一般的なオーディオ / 動画フォーマットをインポート（動画からは自動で音声トラックを抽出）。プロジェクトと分離トラックを `wav` / `mp3` / `flac` でエクスポート。
- **VST3 ARA プラグインと CLAP プラグイン**：スタンドアロン版とは別に、3 プラットフォームのインストーラーに VST3 と CLAP プラグインが含まれます。VST3 プラグインは REAPER 内で ARA 経由で同じ編集インターフェースを直接開けます。ホストがクリップのジオメトリ、BPM、フェード音声を担当し、HiFiShifter がパラメータ曲線を担当します。編集は自動的にホストへ適用されます。CLAP プラグインは同じエディターのインサートエフェクト形態です（REAPER との ARA バインドは行いません）。詳細はユーザーマニュアルの [プラグイン](USERMANUAL_ja.md#八vst3-ara-プラグインと-clap-プラグインreaper)の章を参照してください。
- **その他**：内蔵ファイルブラウザーとクイック検索、ノート、自動バックアップ、多言語 UI（简体中文 / 繁體中文 / English / 日本語 / 한국어）、ライト / ダークテーマ、推論デバイスの選択とベンチマーク。
- **Agent MCP**：スタンドアロン App がローカル MCP サーバーとなり、エージェントが明示的な許可のもとでプロジェクトを確認・編集し、MIDI を扱い、オフライン試聴とエクスポートができます。既定は読み取り専用で、アクセストークンは既定で無効（設定で有効化可能）のほか、見える元に戻す履歴があります。詳しくは[クイックスタート](#agent-mcpローカルエージェント接続)をご覧ください。

## インストール

[Releases](https://github.com/ARounder-183/HiFiShifter/releases) ページから、お使いの OS とアーキテクチャに対応したインストーラーをダウンロードしてください：

- **Windows**：NSIS インストーラー（`installer`）またはポータブル版 ZIP（`portable`）。x86_64 と arm64 の両アーキテクチャを提供しています。インストーラーにはスタンドアロン版、VST3/CLAP プラグイン、共有モデルライブラリが含まれます。
- **macOS**：`macos-universal` の統合 `.pkg`（Intel と Apple Silicon 共通の 1 ファイル）で `/Applications/HiFiShifter.app`、VST3/CLAP プラグイン、共有モデルライブラリをインストールします。ウィザードでは必要なプラグイン形式だけを選べます（本体とモデルライブラリは常にインストール）。`/Applications/Uninstall HiFiShifter.app` がアプリ・プラグイン・モデルライブラリ・キャッシュをまとめて削除し、同じ `-uninstaller.zip` もダウンロードページから取得できます —— プロジェクト、音声ファイル、設定には触れません。パッケージは未署名のため、初回インストール時に手動で許可する必要があります。「ファイルが破損しています」と表示された場合は、[ユーザーマニュアル](USERMANUAL_ja.md#一インストール)の手順に従ってください。
- **Linux**：ディストリビューションごとのネイティブパッケージ（x86_64 / arm64）です。Debian/Ubuntu では `.deb` を `sudo apt install ./hifishifter*.deb`（またはファイルマネージャーからダブルクリックしてソフトウェアセンターで）インストールし、Fedora/RHEL では `.rpm` を `sudo dnf install ./hifishifter*.rpm` でインストールします。ダウンロードには 5 つのパッケージが入っています —— `hifishifter`（本体とデスクトップ項目）、`hifishifter-models`（共有モデルライブラリ）、`hifishifter-vst3`、`hifishifter-clap`、`hifs`（オプションのヘッドレス CLI（Headless CLI）コマンドライン、コマンド名は `hifs`）。まとめてインストールすれば完了です。プラグインは `/usr/lib/vst3` と `/usr/lib/clap` に入るので、DAW でプラグインを再スキャンしてください。削除は `sudo apt remove hifishifter hifishifter-vst3 hifishifter-clap`（モデルは続けて `apt autoremove` で削除）または対応する `dnf remove` です。設定・プロジェクト・ご自身で追加したモデル（`~/.local/share/HiFiShifter/models-user`）は削除されません。パッケージが用意されていないディストリビューションでは、`-portable.tar.xz` を展開して `./install-user.sh` を実行すると現在のユーザー向け（`~/.local`、`~/.vst3`、`~/.clap`、`--yes` で無人）にインストールでき、`~/.local/bin/hifishifter-uninstall` で削除できます。中の AppImage は単体でも実行できます。ネイティブパッケージは依存関係を宣言します。AppImage とポータブルバンドルは `webkit2gtk-4.1` をホスト側に要求します（Arch/CachyOS、Ubuntu 24.04+、Fedora 39+、Debian 13+ などが提供。Ubuntu 22.04 は `webkit2gtk-4.0` のみのため非対応）。

**VST3 ARA プラグインと CLAP プラグイン**：3 プラットフォームすべてに両方の形態があります。REAPER 内では VST3 プラグインを ARA の埋め込みインターフェースとして使用し（現在は REAPER でのみ検証済み）、CLAP プラグインは通常のインサートエフェクトとして使用できます。インストール方法、実行時依存、使用上の制限はユーザーマニュアルの [プラグイン](USERMANUAL_ja.md#八vst3-ara-プラグインと-clap-プラグインreaper)の章を参照してください。

GPU アクセラレーション：Windows では DirectML（DirectX 12）、macOS（Apple Silicon）では CoreML + WebGPU、Linux x86_64 では WebGPU（Dawn/Vulkan）を使用し、その他のプラットフォームでは CPU にフォールバックします。アプリ内の `オプション → 推論デバイス` からデバイスを切り替えて、ベンチマークを実行できます。

## 基本原則

HiFiShifterはUTAUと同様のオフラインレンダリング方式を使用し、タイムライン上の各オーディオクリップを処理、レンダリング、キャッシュしてから再生システムに送り込むため、短いクリップの処理効率が高くなっています。

HiFiShifterは統一されたレンダリングインターフェースを提供し、将来的にアルゴリズムを追加しやすくしています。

## 推奨ワークフロー

推奨するワークフローは以下の通りです：

1. 他のDAWやスライシングソフトウェアを使用して、人力ボーカルに必要な短いクリップソースを準備する。
2. HiFiShifterでオーディオのスプライシングとチューニングを完了する。

すでに REAPER で作業している場合は、[VST3 ARA プラグイン](USERMANUAL_ja.md#八vst3-ara-プラグインと-clap-プラグインreaper)を使って REAPER プロジェクト内でそのままスプライシングとチューニングを完了でき、オーディオをスタンドアロン版へインポートし直す必要はありません。

HiFiShifterは他のソフトウェアからのプロジェクト移行を容易にする以下の操作もサポートしています：

1. VocalShifterプロジェクトを直接開く。
2. Reaperプロジェクトを直接開く。
3. VocalShifterクリップボードの内容を解析し、VocalShifterのパラメータをHiFiShifterのパラメータ領域に貼り付ける。
4. Reaperクリップボードの内容を解析し、ReaperのアイテムをHiFiShifterに直接貼り付ける。

## UI とアルゴリズム

### レイアウト

HiFiShifter は大きく分けて上部のトラックパネルと下部のパラメータパネルで構成されます。トラックパネルはクリップの編集と配置を担当し、パラメータパネルはオーディオへのパラメータ調整を担当します。各パネルはドッキング・フロート・再配置が可能です（`表示 → ウィンドウ / レイアウト`）。

トラックはネストに対応しています。あるトラックを別のトラックの下にドラッグすると、トラックグループ（ルートトラック + 子トラック）を作成できます。トラックグループは 1 つのアルゴリズムと 1 組のパラメータラインを共有し、パラメータラインは位置に応じてグループ内のすべてのクリップに適用されます。パラメータ調整の前に、トラックのコンポーズボタン `C` を押しておく必要があります。

### アルゴリズム

現在、HiFiShifter は 3 種類のアルゴリズムで処理をサポートしています：

- **World**：定評あるボコーダー。`ピッチ`、`ボリューム`、`ダイナミクス`、`パン` パラメータの編集に対応。
- **PC-NSF-HiFiGAN**（アルゴリズムリストでは `nsf-hifigan` と表示）：OpenVPI がオープンソースで公開している歌声特化の HiFi-GAN ボコーダーで、デフォルトのアルゴリズムです。`ピッチ`、`フォルマントシフト`、`ブレスゲイン`、`テンション`、`ボリューム`、`ダイナミクス`、`パン` パラメータの編集に対応。このうち `ブレスゲイン` と `テンション` は `ハーモニック分離` スイッチに依存します。スイッチをオンにすると、クリップを倍音とノイズの 2 つの成分に分離し（hnsep モデルを使用）、**レンダリングコストが増加します**（初回は各クリップの分離が必要なため、時間がかかることがあります）。オフの場合は分離を一切行わず、これら 2 つのパラメータはグレーアウトされ、カーブは表示されたまま編集できず、合成にも関与しません。
- **VsLib**（アルゴリズムリストでは `vslib` と表示）：VocalShifter 公式のアルゴリズムライブラリ。`ピッチ`、`フォルマントシフト`、`ブレッシネス`、`ボリューム`、`ダイナミクス`、`パン`、`合成モード` パラメータの編集に対応。**Windows x86_64 版のみ使用可能**です。公式ライブラリの素材入力インターフェースは WAV ファイルパスのみを受け付けるため、本実装ではメモリ上の PCM を一時 WAV に書き出し、vslib に再解析させる必要があります。ミックス結果は `VslibGetMixData` で直接メモリに読み込みます。このライブラリは引き続きオフライン／プリレンダー向けであり、リアルタイムストリーミングには適していません。

トラックパネルとパラメータパネルの詳細な操作（フェード編集、スナップ設定、ビブラートプリセット、エクスポートや録音など）については、[ユーザーマニュアル](USERMANUAL_ja.md)を参照してください。

## よく使うショートカット

> ショートカットはアプリ内の `オプション → キーボードショートカット...` でカスタマイズできます。以下の表はデフォルト値です。macOS では `Ctrl` が `⌘` に、`Alt` が `⌥` に対応します。macOS の Delete キーは `⌫` で、既定の Delete / Backspace ショートカットは `⌫` として動作します（`Fn+Delete` は前方削除）。

| 操作                                         | ショートカット / マウス                                       |
| :------------------------------------------- | :------------------------------------------------------------ |
| 再生 / 一時停止（再生開始位置に戻らない）    | `Space`                                                       |
| 再生 / 停止（再生開始位置に戻る）            | `Enter`                                                       |
| メトロノームの切り替え                       | `K`                                                           |
| ビューのパン                                 | マウス中ボタンのドラッグ                                      |
| タイムラインのスクロール                     | マウスホイール（2 軸自由スクロール）                          |
| 横 / 縦スクロール                            | `Shift` / `Alt` + マウスホイール                              |
| トラック高さのズーム                         | `Ctrl` + マウスホイール                                       |
| 元に戻す / やり直す                          | `Ctrl + Z` / `Ctrl + Shift + Z`（または `Ctrl + Y`）          |
| 切り取り / コピー / 貼り付け                 | `Ctrl + X` / `Ctrl + C` / `Ctrl + V`                          |
| 選択クリップを削除                           | `Delete`                                                      |
| クリップを分割（再生ヘッド位置）             | `S`                                                           |
| グループ化 / グループ解除                    | `G` / `U`                                                     |
| テイクを循環切り替え                         | `T`（`Shift + T` で前のテイク）                               |
| 範囲選択                                     | タイムラインの空き領域で右ボタンを押しながらドラッグ          |
| コピードラッグ                               | `Ctrl` を押しながらクリップをドラッグ                         |
| ストレッチ / スリップ編集                    | `Alt` を押しながらクリップの端 / 本体をドラッグ               |
| スナップの一時切り替え                       | `Shift` を押しながらドラッグ                                  |
| 新規プロジェクト / プロジェクトを開く        | `Ctrl + N` / `Ctrl + Shift + O`                               |
| メディアファイルをインポート / オーディオをエクスポート | `Ctrl + O` / `Ctrl + E`                            |
| 保存 / 名前を付けて保存                      | `Ctrl + S` / `Ctrl + Shift + S`                               |
| トラックを追加 / 録音                        | `Ctrl + T` / `Ctrl + R`                                       |
| モード切替（選択 ↔ 描画系ツール）            | `Alt+1`                                                             |
| クイック検索                                 | `Ctrl + F`                                                    |
| パラメータライン全体を上 / 下へ移動          | `=` / `-`（選択範囲は `[` / `]`）、`Shift` で大幅、`Ctrl` で微調整 |
| パラメータエディターの複数選択               | `Ctrl` を押しながらドラッグで選択範囲を追加、既存の選択範囲をクリックで解除 |
| MIDI ノートエディターを開く / ツール選択     | MIDI クリップをダブルクリック；`V` / `D` / `E` で選択 / 描画 / 消去 |
| 自動スクロールの切り替え                 | `F`（メインツールバーの自動スクロールボタンと同じ状態） |

完全なショートカットと修飾キーの一覧は、[ユーザーマニュアル](USERMANUAL_ja.md#三トラックインターフェース)またはアプリ内のショートカット設定を参照してください。

## Agent MCP（ローカルエージェント接続）

HiFiShifter のスタンドアロン App はローカル MCP サーバーとして動作し、MCP 対応エージェントからプロジェクトの確認、トラックや MIDI の編集、オフライン試聴、エクスポートができます。既定では読み取り専用で、接続と書き込みの権限はユーザーが明示的に有効にします。

1. **オプション → Agent MCP** を開き、「Agent の接続を許可」をオンにします。サービスはループバックのみで待ち受けます。優先ポート（既定 39393、0 で自動）、アクセストークン（既定で無効）、「HiFiShifter の起動時に MCP を自動で有効にする」は詳細設定にあります。
2. 「Agent に接続」欄で Agent の MCP 設定フォーム（名前、起動コマンド、引数、URL、認証）にそのまま入力するか、「接続設定をコピー」で完全な JSON をコピーします。アクセストークンを有効にした場合、Streamable HTTP 設定には `Authorization: Bearer ...` ヘッダーが含まれます（無効なら `url` のみ）。stdio のみ対応のクライアントは詳細設定の「ローカルコマンド設定をコピー」を使います（App は `HiFiShifter --mcp-stdio`、プラグインは同梱の `hfs-mcp-bridge --mcp-plugin`、有効時はトークンも自動付与）。
3. 既定は読み取り専用です。「Agent にプロジェクトの編集を許可」をオンにすると編集できます。「その他の権限…」で選択・再生の制御、既存ファイルの上書き、アクセス許可フォルダーを追加できます。
4. 詳細設定の「ローカルサービスをテスト」を押します。メイン画面のステータスバーに接続・編集中・レンダリング中が表示されます。エージェントの変更は元に戻す履歴に「Agent：…」と表示され、「元に戻す」で取り消せます。「Agent の接続を許可」をオフにするか App を終了すると接続は無効になります。アクセストークンを有効にしている場合、再有効化するとトークンが変わるため、設定をコピーし直してください。
5. 全ツール・権限・安全境界は、エージェントに `hfs_get_guide(topic="start")` を呼ばせるか、[MCP ガイド](../../docs/mcp.md) と [API リファレンス](../../docs/mcp-api-reference.md) を参照してください。インストーラーにはローカルコピーと `skills/hfs-use` スクリプトも同梱され、インストール後は **オプション → Agent MCP** の「MCP ドキュメントを開く」から開けます。

## 開発

このセクションは開発者向けです。一般ユーザーはスキップしてください。

### 1. リポジトリのクローン

```bash
git clone https://github.com/ARounder-183/HiFiShifter.git
cd HiFiShifter
```

### 2. 依存関係のインストール

#### Windows

以下のツールがインストールされていることを確認してください：

- **Node.js**（推奨 20+、CI では 24）および npm
- **Rust ツールチェーン**（`rust-toolchain.toml` を参照）
- **Tauri 2 CLI**：`cargo install tauri-cli --version "^2"`
- **CMake**（SoundTouch ライブラリのビルドに必要）

ONNX Runtime (DirectML) は ort crate がビルド時に自動的にダウンロードします。追加設定は不要です。

`scripts/setup/install_deps_windows.ps1` を実行することもできます。Chocolatey で NSIS / CMake / LLVM をインストールし、tauri-cli を導入します（Chocolatey が事前にインストールされている必要があります）。

フロントエンドの依存関係をインストールします：

```bash
npm --prefix frontend install
```

#### macOS

```bash
chmod +x ./scripts/setup/install_deps_macos.sh
SKIP_FRONTEND=0 bash ./scripts/setup/install_deps_macos.sh
```

#### Linux

以下のツールがインストールされていることを確認してください：

- **Node.js**（推奨 20+、CI では 24）と npm
- **Rust ツールチェーン**（`rust-toolchain.toml` を参照 — プロジェクトが自動的にプラットフォームに対応した stable ツールチェーンを選択します）
- **Tauri 2 CLI**: `cargo install tauri-cli --version "^2"`
- **CMake**、**pkg-config**、およびシステムビルドツール
- **GTK3、WebKit2GTK、ALSA** などの Tauri ランタイム開発ライブラリ（下記のインストールスクリプトを参照）

ワンクリックインストールスクリプトを実行：

```bash
chmod +x ./scripts/setup/install_deps_linux.sh
bash ./scripts/setup/install_deps_linux.sh
```

このスクリプトはシステム依存関係、Node.js（存在しない場合）、appimagetool、およびフロントエンドの npm 依存関係をインストールします。

フロントエンド依存関係のインストール（スクリプトを使用しない場合）：

```bash
npm --prefix frontend ci
```

### 3. サードパーティのソースコード

SoundTouch、WORLD、Signalsmith Stretch はいずれもコンパイル時にソースからビルドされ、初回ビルド時に**自動クローン**されます。手動操作は不要です。

オフラインビルドの場合は、事前に手動でクローンしておくこともできます。例（SoundTouch）：

```bash
cd backend/src-tauri/third_party/soundtouch-static
git clone --depth 1 --branch 2.3.3 https://codeberg.org/soundtouch/soundtouch.git soundtouch
# Verify against the pin: expect e83424d5928ab8513d2d082779c275765dee31b9
# (scripts/env/plugin-sdks.json, soundtouch section; if it differs, delete soundtouch/ and re-clone):
git -C soundtouch rev-parse HEAD
```

#### モデルの重み（必要時に取得）

リポジトリに入るのはマニフェスト `backend/src-tauri/resources/models/models.json` だけです。
重みそのものは release アセット `models-<マニフェストのバージョン>.zip` として配布されます
（サイズはマニフェストの `bytes` が示すとおりです。バージョンは内容ハッシュなので、古い版を
取るとファイル単位の検証で即座に失敗します）。
ビルドスクリプトが取得スクリプトを自動で呼びます（冪等で、揃っていればディレクトリ走査のみ）：

```bash
python scripts/setup/fetch-models.py                # 無ければ取得
python scripts/setup/fetch-models.py --check        # 確認のみ
python scripts/setup/fetch-models.py --source DIR   # オフライン：既存のモデルフォルダーからコピー
```

`HIFISHIFTER_MODELS_BASE_URL` でミラーを指定できます。

### 4. 開発とビルド

```bash
# 開発モード（ホットリロード）
cd backend
cargo tauri dev

# リリースビルド
# Windows / macOS（デフォルト機能：onnx + vslib）
cargo tauri build

# Linux AppImage（vslib は Windows 専用のため、デフォルト機能を除外）
cargo tauri build --bundles appimage --config tauri.linux.x86_64.conf.json -- --no-default-features --features onnx  # x86_64
cargo tauri build --bundles appimage -- --no-default-features --features onnx  # arm64 (no dawn resource)
# 補助スクリプトも利用可: bash scripts/build/build-linux-appimage.sh

# Windows: 統合インストーラー（App + VST3 + モデルライブラリ）+ ポータブル ZIP
.\build.bat

# VST3 only
.\build.bat -Target Plugin
```

AppImage に含める内容は `scripts/build/linux-appimage.sh` の一箇所で決まります（CI とローカルで共通）。ホストが提供すべきライブラリ（WebKitGTK / GStreamer / GL / Wayland）を削除し、`ldd` でホスト側の実体を参照していることを検証したうえで、再パックとヘッドレス CLI 起動のスモークテストを行います。個別に実行するには `bash scripts/build/linux-appimage.sh package <tauri-release-dir>`（`verify <AppDir>` で検証のみ）。

`build.bat` をダブルクリックすると App と VST3 をまとめてビルドします。指定できるオプションは `scripts/build/build.ps1` を参照してください。

`TAURI_UI_MODE` 環境変数でフロントエンドの起動モードを切り替えられます：

- `dev`：開発モード（デフォルト。Vite dev server を使用し、ホットリロード対応）
- `build`：ビルドモード（フロントエンドの静的アセットを先にビルドしてから起動）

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

**注意：** 初回コンパイルには非常に長い時間がかかります。しばらくお待ちください。

### 5. GPU アクセラレーション

HiFiShifterは、サポートされているプラットフォームで自動的にGPU推論アクセラレーションを有効にします。メニューバーの**推論デバイス（Inference Device）**から Auto / CPU / GPU を選択でき、**ベンチマークを実行（Run Benchmark）** で各デバイスの推論遅延を比較できます。

| プラットフォーム            | GPU技術                      | 説明                                                                           |
| --------------------------- | ---------------------------- | ------------------------------------------------------------------------------ |
| Windows x86_64 / ARM64      | DirectML (DirectX 12)        | 成熟した安定GPUパス、NVIDIA / AMD / Intel Arcに対応                            |
| macOS ARM64 (Apple Silicon) | CoreML + WebGPU (Dawn/Metal) | CoreMLはApple Neural Engineを活用；WebGPUは補助GPUバックエンドとして利用可能   |
| macOS x86_64 (Intel)        | —                            | CPUのみ（ort-tract代替バックエンドを使用）                                     |
| Linux x86_64                | WebGPU (Dawn/Vulkan)         | DawnがVulkan APIを通じてGPUにアクセス；GPUがない場合はCPUにフォールバック      |
| Linux ARM64                 | —                            | CPUのみ（このターゲット向けのWebGPU ONNX Runtimeプリビルドバイナリがないため） |

> **注意**：WindowsではWebGPUは無効です。Dawn/D3D12バックエンドが一部のGPU/ドライバの組み合わせでネイティブクラッシュを引き起こす可能性があります。DirectMLはWindows向けの成熟した安定GPUパスです。

ONNX Runtimeのバイナリは、ort crateの `download-binaries` 機能によりビルド時に自動的にダウンロードされます。手動設定は不要です。GPUプロバイダ（DirectML / WebGPU / CoreML）は、各ターゲットプラットフォーム向けにコンパイル時に自動的に有効化されます。追加の `--features` フラグは不要です。

**WSL2 ユーザー**：

- WSL2 は Linux サブ環境にハードウェア Vulkan を公開しません。WebGPU/Dawn は Lavapipe（CPU ソフトウェアレンダリング）しか使用できず、極めて低速です。GPU アクセラレーションが必要な場合は、Windows ネイティブ版（DirectML）を使用してください。
- FUSE サポートがないため、Tauri bundler の linuxdeploy ステップが失敗することがあります（エラー：`failed to run linuxdeploy`）。これは WSL2 の既知の制限であり、実際の AppImage 出力には影響しません — AppDir は `target/release/bundle/appimage/` に正しく組み立てられます。`APPIMAGE_EXTRACT_AND_RUN=1` を設定してから手動で `appimagetool` を実行してパッケージ化できます。実際の Linux マシンや CI ではこの問題は発生しません。

## ログとトラブルシューティング

アプリは実行ログを自動的に OS 標準のログディレクトリへ書き込みます。コマンドライン引数は不要です：

| OS      | ログディレクトリ                   |
| ------- | ---------------------------------- |
| Windows | `%LOCALAPPDATA%\HiFiShifter\logs`  |
| macOS   | `~/Library/Logs/HiFiShifter`       |
| Linux   | `$XDG_STATE_HOME/HiFiShifter/logs` |

- アプリ内の **ヘルプ → ログフォルダーを開く** でログの場所を直接開けます。**ヘルプ → 診断情報をエクスポート...** では、システム情報・全ログ・推論デバイスのベンチマーク結果を含む診断パッケージをワンクリックで生成できます。issue 報告時に添付してください。
- ログはサイズに応じて自動ローテーションされます：1 ファイル上限 8 MiB、履歴は 3 世代まで保持（`hifishifter.1.log` ~ `hifishifter.3.log`）。
  - 繰り返し発生するエラー / 警告は自動的にスロットリングされます：同じ位置のログは 10 秒ごとに最大 1 件出力され、抑制された件数は次の出力前に `[throttled]` 行で補記されます。
- フロントエンドとバックエンドのエラーは同じログファイルに記録されるため、1 つのファイルで時系列に沿って調査できます。

詳細オプション：

- 起動引数 `--log-file=<path>`：ログを指定パスに書き込みます。`--log-file=-` でファイルログを明示的に無効化。
- **ヘルプ → ログの詳細度** サブメニューには 4 つの選択肢だけを表示します（なし / 低 / 中 / 高、既定は低）。一級メニューには現在の段階だけを表示します。`HIFISHIFTER_LOG_VERBOSITY` / `--log-verbosity` は上書き用、旧 `HIFISHIFTER_LOG` も四段階に対応します。
- 環境変数 `HIFISHIFTER_LOG_DIR`：既定のログディレクトリを上書き。
- 環境変数 `HIFISHIFTER_GDK_BACKEND=x11|wayland`：AppImage が既定で強制する `x11` を上書き。Wayland でぼやける／IME が不調な場合は `wayland` を試してください。
- 環境変数 `HIFISHIFTER_SAFE_GL=1`：GPU ドライバに問題があり起動しない場合に、WebKit のコンポジターを止めてソフトウェア描画にします（表示は可能、描画は低速）。
- 起動ログには必ず 2 行の診断が残ります：`[linux] session:`（GTK バックエンド / `DISPLAY` / `WAYLAND_DISPLAY` / AppImage）と `[linux] egl:`（EGL の vendor とバージョン）。描画関連の issue には添付してください。
- ターミナルで `HiFiShifter --benchmark` を実行：推論デバイスのベンチマークを実行し、JSON 結果を出力します。

### データディレクトリ

ログ以外のユーザーデータは次の場所にあります（スタンドアロン版とプラグインは同じディレクトリを共有します）:

| 用途 | Windows | macOS | Linux |
| --- | --- | --- | --- |
| 設定 | `%APPDATA%\HiFiShifter` | `~/Library/Application Support/HiFiShifter` | `$XDG_CONFIG_HOME/HiFiShifter`（既定 `~/.config/HiFiShifter`） |
| キャッシュ（波形 / レンダー） | `%LOCALAPPDATA%\HiFiShifter\cache` | `~/Library/Caches/HiFiShifter` | `$XDG_CACHE_HOME/HiFiShifter`（既定 `~/.cache/HiFiShifter`） |
| 未保存セッションの取り込み素材 | `%LOCALAPPDATA%\HiFiShifter\unsaved\<セッション>` | `~/Library/Application Support/HiFiShifter/unsaved/<セッション>` | `$XDG_DATA_HOME/HiFiShifter/unsaved/<セッション>` |
| 共有モデルライブラリ（Windows のみ・インストーラーが書き込み） | `%PROGRAMDATA%\HiFiShifter\models\<バージョン>` | — | — |

- 保存済みプロジェクトの取り込み素材は、プロジェクトファイルの隣の `<プロジェクト名>_media` ディレクトリに入ります。プロジェクトごとコピーしてください。
- 旧バージョンから更新した場合、初回起動時に旧 `com.arounder.hifishifter` ディレクトリが新しい場所へ移動されます。新旧が同時に存在する場合は**統合しません**（どちらもそのまま残します）。ログに 1 行記録されます。

## ドキュメント

- ユーザーマニュアル：[简体中文](../../docs/i18n/USERMANUAL.md) · [繁體中文](USERMANUAL_zh-TW.md) · [English](USERMANUAL_en.md) · [日本語](USERMANUAL_ja.md) · [한국어](USERMANUAL_ko.md)

スクリプトと自動化向け：

- ヘッドレス CLI（`hifs`）：[docs/headless-cli.md](../../docs/headless-cli.md)
- ヘッドレス CLI スクリプトガイド：[docs/headless-scripting.md](../../docs/headless-scripting.md)
- Headless Agent プロトコル：[docs/headless-agent-protocol.md](../../docs/headless-agent-protocol.md)

開発者向け：

- 拡張（Extension）API：[docs/extension-api.md](../../docs/extension-api.md)
- i18n スタイルガイド：[docs/i18n/style-guide.md](../../docs/i18n/style-guide.md)
- モデルの重み（取得とリリース）：[docs/models.md](../../docs/models.md)

## 謝辞

このプロジェクトは以下のオープンソースライブラリのコードやモデルアーキテクチャを使用しています：

- [WORLD](https://github.com/mmorise/World) - 高品質な音声分析・合成システム
- [SoundTouch](https://www.surina.net/soundtouch/) - オーディオタイムストレッチ・ピッチシフトライブラリ（LGPL）
- [Signalsmith Stretch](https://github.com/Signalsmith-Audio/signalsmith-stretch) - 高品質なオーディオタイムストレッチライブラリ（MIT）
- [VocalShifter Library (vslib)](https://ackiesound.ifdef.jp/) - 音声解析・合成ライブラリ
- [SingingVocoders](https://github.com/openvpi/SingingVocoders) - 歌声合成ボコーダー（OpenVPI）
- [HiFi-GAN](https://github.com/jik876/hifi-gan) - 高忠実度GANボコーダー
- [vocal-remover (hnsep)](https://github.com/stakira/vocal-remover) - 調波 / ノイズ分離モデル（ブレス分離に使用）

## ライセンス

プロジェクト自身のコードは [MITライセンス](../../LICENSE) の下で公開されています。同梱する
サードパーティコンポーネントのライセンス全文と告知は [`licenses/`](../../licenses/README.md) に
あります：SoundTouch（LGPL-2.1、動的リンク、未改変の上流版）、ARA SDK ほか（Apache-2.0）、
DiffSinger ボコーダー重み（CC BY-NC-SA 4.0、非商用のみ）。コンポーネントの完全な一覧は
[LICENSE](../../LICENSE) の Third-Party Notices にあります。
