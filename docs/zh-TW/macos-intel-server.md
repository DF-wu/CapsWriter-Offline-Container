# Intel Mac 原生伺服器

[文件首頁](README.md) · [English](../en/macos-intel-server.md) · [支援矩陣](support-security.md)

> [!IMPORTANT]
> **V4 支援的原始碼建置方式。** 在 Intel macOS Ventura 上執行無圖形介面的 Musci 伺服器，透過本機 WebSocket 提供辨識服務。請依硬體選擇建置方式，先以 Q4_K imatrix 驗證。

[Radeon 建置](#radeon-建置) · [CPU 建置](#cpu-建置) · [啟動伺服器](#啟動伺服器) · [疑難排解](#疑難排解)

## 適用條件

| 項目 | 需求 |
|---|---|
| 主機 | Intel x86_64、macOS Ventura 13.5 及其後的 13.x 版本、AVX2、FMA、F16C，至少 16 GiB RAM |
| CPU 模式 | 符合主機需求即可。獨立顯示卡為選用。 |
| Radeon 模式 | AMD Radeon Pro 560 或 560X，至少 4 GiB 顯示記憶體。探測工具會確認裝置能透過 MoltenVK 使用 Vulkan 1.2，且具備運算佇列、16 位元儲存，以及至少 2 GiB 的儲存緩衝區範圍。 |
| 建置工具 | 已安裝且可執行的 Xcode 15.2。安裝在其他位置時，請設定 `DEVELOPER_DIR`。 |
| 磁碟 | 預留 10 GiB，供工具、原始碼、建置產物及兩套模型使用。 |

**已驗證的硬體。** CPU 與 Radeon 模式均在 Ventura 13.7.8、Core i7-7820HQ、16 GiB RAM、配備 4 GiB 顯示記憶體的 Radeon Pro 560 上通過測試。探測工具也接受符合條件的 560X。560X 及其他符合條件的 Intel CPU 或 Ventura 版本仍待實機驗證。

建置前，請在 **系統資訊 → 繪圖卡／顯示器** 確認 Radeon 型號與顯示記憶體。下方的 `devices` 指令會列出執行環境可用的實體裝置。若 Mac 符合主機需求且打算以 CPU 執行，請選擇 CPU 建置。

支援範圍涵蓋無圖形介面的 Musci WebSocket 伺服器與本機驗證程式。macOS 桌面語音輸入、全域快捷鍵、Apple Silicon、Intel 內顯加速、容器 GPU 與 Mac 預建套件均不在此範圍內。[Linux 容器部署](deployment.md)

## 建置與驗證

請取得包含本指南的 V4 原始碼，並在新檢出的專案根目錄開啟終端機。建置時會並行執行兩個工作。預設 Xcode 路徑為 `/Applications/Xcode.app/Contents/Developer`。若 Xcode 15.2 安裝在其他位置，請為建置指令設定 `DEVELOPER_DIR`。

### Radeon 建置

Radeon 符合條件時，請從這裡開始。這組指令會建置 Vulkan 執行環境、確認裝置、下載 Q4_K imatrix，再透過 WebSocket 驗證。初次建置在四核心 Mac 上可能需要數十分鐘。

```bash
/bin/bash scripts/macos-intel.sh setup vulkan
/bin/bash scripts/macos-intel.sh devices
/bin/bash scripts/macos-intel.sh model musci-q4_k
/bin/bash scripts/macos-intel.sh verify --backend vulkan --model musci-q4_k
```

`devices` 會列出符合條件的裝置名稱與實體索引。只有一張時，啟動程式會自動選取。若列出多張，請在 `verify` 和 `serve` 指令加上 `--device INDEX`，並填入所選 Radeon 的索引。CrispASR 會將這張顯示卡識別為 `Vulkan0`。

在已驗證的 Mac 上，成功的輸出包含以下幾行。

```text
Physical Vulkan device 0 is AMD Radeon Pro 560.
Verified 15 single-device Radeon graphs and timed matrix multiplication.
All 2 test listeners are closed and the verification process group is stopped.
```

### CPU 建置

若要使用 CPU 辨識，直接執行這組指令即可。

```bash
/bin/bash scripts/macos-intel.sh setup cpu
/bin/bash scripts/macos-intel.sh model musci-q4_k
/bin/bash scripts/macos-intel.sh verify --backend cpu --model musci-q4_k
```

CPU 驗證成功時會顯示逐字稿與關閉結果。

```text
Verified 2.771 s of audio on cpu. Final transcript 'A bright red bicycle waits beside the station.'.
All 2 test listeners are closed and the verification process group is stopped.
```

兩種驗證都使用本機 Samantha 語音合成一句已知的英文，並轉為 16 kHz 單聲道 PCM。驗證程式會比對 WebSocket 最終逐字稿與音訊長度，接著關閉暫時啟動的伺服器。Radeon 驗證也會確認所選裝置、計算圖的排程切分與 GPU 運算計時。請保留驗證日誌，供實機發行驗證使用。

## 啟動伺服器

**Radeon** 會在所選裝置完成初始化後開始接聽。

```bash
/bin/bash scripts/macos-intel.sh serve --backend vulkan --model musci-q4_k
```

**CPU** 在完成 CPU 建置後即可使用。Radeon 未通過驗證時也可以選用。

```bash
/bin/bash scripts/macos-intel.sh serve --backend cpu --model musci-q4_k
```

請將本機 CapsWriter WebSocket 用戶端連到 `ws://127.0.0.1:6016`，也可以用 `--port` 指定其他本機迴路連接埠。CapsWriter 將音訊交給 CrispASR 子程序，由它在所選後端執行 Musci。CapsWriter 再透過同一條 WebSocket 連線回傳最終逐字稿。

```mermaid
flowchart TD
  accTitle: 本機 Musci 辨識流程
  accDescr: CapsWriter 透過 WebSocket 收到音訊，交給使用 CPU 或 Radeon 的 CrispASR 辨識，再將逐字稿回傳給用戶端。
  Client["本機 CapsWriter 用戶端"] -->|音訊| Server["CapsWriter WebSocket"]
  Server <-->|本機迴路 HTTP| Engine["CrispASR · 在 CPU 或 Radeon 執行 Musci"]
  Server -->|最終逐字稿| Client
```

## 選擇模型

預設使用 Q4_K imatrix。若要使用 Q8_0，請先執行下方指令下載，再以所選後端重新執行 `verify`，並指定 `--model musci-q8_0`。以 `serve` 啟動時也使用相同選項。

```bash
/bin/bash scripts/macos-intel.sh model musci-q8_0
```

共用的 Musci 清單固定了兩個 Hugging Face 修訂版本。每次啟動前，啟動程式都會核對所選的本機模型檔。[模型清單](../../fork_server/qwen_override.py)

<details>
<summary>模型檔名、大小與 SHA-256 雜湊值</summary>

**Q4_K imatrix** · `musci-asr-qwen-1019-q4_k-imatrix.gguf` · 1,607,208,832 位元組

```text
9c38a5780e71334c75063c0122afc493ab5617a81d692a4f69e3f1814b8d37cb
```

**Q8_0** · `musci-asr-qwen-1019-q8_0.gguf` · 2,506,723,200 位元組

```text
9ae6398b9c84765ca7f0df34ade7aae3dfc8fb05ae6dcdd24e4e83b3fc075971
```

</details>

## 版本固定與隔離

| 元件 | 固定版本 |
|---|---|
| 編譯器與目標 | Xcode 15.2，x86_64 macOS 13.0 部署目標 |
| 執行環境 | [CrispASR 0.8.59](https://github.com/CrispStrobe/CrispASR/commit/c7c452ce549859b03a99a17f300c39f36d64f638)，以及固定的 ggml 和 c2pa-audio 快照 |
| 圖形與著色器 | MoltenVK 1.4.2、shaderc v2025.5 原始碼，以及固定的 glslang 與 SPIR-V 相依項目 |
| 建置與 Python | CMake 3.31.10、Ninja 1.13.1、CPython 3.11.13，以及含雜湊的 Intel Mac wheel |

Mach-O 標頭標示的部署目標為 13.0。CrispASR 使用 macOS 13.3 新增的 Accelerate 函式。在同一台 Ventura Mac 上建置時，Xcode 15.2 要求主機至少使用 13.5。[Apple 的 Xcode 系統需求](https://developer.apple.com/support/xcode/)

建置程式會在解壓縮前驗證封存檔的雜湊值，並依照 Mac 專用的 Python 鎖定清單安裝套件。下載檔、執行檔、模型、暫存檔、日誌與使用者資料均存放在專案的 `.capswriter-macos/` 目錄。Git 與從專案根目錄建立的 Docker 建置內容都會排除這個目錄。原生執行檔會從建置目錄載入函式庫，請保留專案原來的位置。[建置腳本](../../scripts/macos-intel-build.sh) · [Python 鎖定清單](../../requirements/server-macos-intel.lock)

Radeon 啟動程式在建立 CrispASR 子程序時啟用顯式 F32 注意力。使用相同的 Musci 權重時，已測試的編碼器與解碼器計算圖皆在 Vulkan 上執行。請用 `verify` 確認本機的運算分配與核心計時。

啟動程式使用無圖形介面的設定。CapsWriter 和要求身分驗證的 CrispASR 子程序都只綁定 IPv4 本機迴路位址。V4 的 HTTP 端點、Web 工作臺及獨立長音檔推論均不在此配置範圍內。同一台電腦上的其他程序可連到 CapsWriter WebSocket，請在信任的主機使用。建置及模型下載時會連到固定的上游來源，服務執行期間則使用已驗證的本機檔案。

辨識工作程序管理 CrispASR 的執行。工作程序若意外退出，監督程序會關閉並回收 CrispASR。對 `verify` 送出 SIGTERM 時，驗證程式會關閉暫時啟動的伺服器，確認連接埠已關閉後再回報驗證中斷。

在前景執行時，可在一秒內按兩次 Control-C 停止，也可對啟動程序送出 SIGTERM。若要切換後端，請先停止目前的執行個體，再執行選定的指令。若要移除，請先停止所有原生執行個體，再刪除此檢出目錄內的 `.capswriter-macos/`，其中包含模型與驗證日誌。

## 疑難排解

| 狀況 | 處理方式 |
|---|---|
| 主機檢查未通過 | 確認 Ventura 版本、Intel 架構、CPU 指令集及 RAM。使用其他作業系統或 CPU 時，請選用適用的伺服器配置。 |
| Xcode 檢查失敗 | 開啟已安裝的 Xcode 15.2 完成初始設定，再將 `DEVELOPER_DIR` 指向其 `Contents/Developer` 目錄。 |
| 找不到適用的顯示卡，或缺少 Vulkan 初始化確認 | 執行 `devices`、確認可用的顯示記憶體，再執行 Radeon 驗證指令。若需使用 CPU，請明確選取 CPU 模式。 |
| SHA-256 或大小檢查失敗 | 刪除 `.capswriter-macos/models/` 或 `downloads/` 內指定的損壞檔案，再重新下載或建置。 |
| 連接埠已被使用 | 停止先前的程序，或用 `--port` 改用其他連接埠。用戶端網址也要一併更新。 |
| 計算圖切分被派到 CPU，或 GPU 記憶體不足 | 用 Q4_K imatrix 執行實機驗證並檢查排程輸出。若 Radeon 驗證未通過，請改用 CPU。 |

## 實機發行驗證

請從候選原始碼版本建置，並以 CPU 和 Radeon 分別驗證兩套模型。保留原始碼修訂版本、建置及跨平台自動測試結果、CPU 指令集與作業系統版本、實體 GPU 名稱及索引、模型雜湊值、最終逐字稿及關閉結果。Radeon 另須保留裝置初始化紀錄、GPU 核心運算計時，以及計算圖只分派到單一裝置的紀錄。若要對外說明效能，請加入具有代表性的較長音訊。驗證候選版本時，請記錄本次建置與沿用的產物，並在公開前清除敏感資料。

### V4 實機驗證與 V3 效能參考

在已驗證的 Mac 上，V4 使用 CPU 和 Radeon 分別測試兩套模型，均回傳預期的最終逐字稿。兩份 Radeon 追蹤紀錄都包含 15 個只在單一裝置執行的計算圖與矩陣乘法計時。測試沿用已驗證的固定版本執行環境，並使用 2.771 秒的合成音訊。

下表記錄先前的 V3 原型結果。每個中位數為同一段合成臺灣華語音訊的三次 V3 WebSocket 請求。執行時使用預設四個執行緒，每次啟動後暖機一次，計時時關閉剖析。Radeon 使用顯式 F32 注意力。較長音訊的排程追蹤中，Q4_K 與 Q8_0 分別有 94 和 93 個全程在 Radeon 執行的計算圖。

| Musci 模型 | 音訊 | CPU | Radeon |
|---|---:|---:|---:|
| Q4_K imatrix | 15.39 s | 6.65 s | 5.71 s |
| Q4_K imatrix | 29.56 s | 12.85 s | 11.45 s |
| Q8_0 | 15.39 s | 9.89 s | 7.21 s |
| Q8_0 | 29.56 s | 18.36 s | 18.84 s |

兩段音訊的 Q4_K 正規化逐字稿在 Radeon 與 CPU 完全相同。較長音訊的 Q8_0 Radeon 逐字稿與參考文字相比有一字替換。數據僅涵蓋兩段音訊、上述主機與工作負載。
