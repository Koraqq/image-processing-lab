# 🔬 影像處理實驗室 Image Processing Lab

> 把數位影像處理課程學到的點運算、色彩空間、卷積濾波、直方圖、幾何轉換、影像品質評估與壓縮，整合成一個**打開網址就能用**的互動工具。

**執行網址：** https://koraqq-image-processing-lab.streamlit.app

**GitHub：** https://github.com/Koraqq/image-processing-lab

> 首次開啟若看到「This app has gone to sleep」，按下 **Yes, get this app back up!** 等候約 30 秒即可（Streamlit 免費方案閒置會休眠）。

---

## 功能清單

| 分頁 | 功能 | 可調參數 | 手刻 vs 內建比對 |
|---|---|---|---|
| ① 亮度・對比・色彩 | 亮度 / 對比 / Gamma、RGB 通道增益、YUV 色彩空間分解與調整 | α、β、γ、R/G/B、Y/U/V 增益 | — |
| ② 卷積濾波與 Padding | 平均、高斯、銳化、Laplacian、Sobel、浮雕、中值、Canny、**自訂 3×3 kernel**；5 種 padding；加雜訊觀察去雜訊效果 | kernel 大小、σ、padding、雜訊量 | `cv2.filter2D`、`cv2.medianBlur` |
| ③ 直方圖 | 直方圖、CDF、直方圖等化、CLAHE；彩色只等化亮度 Y | clip limit、區塊數 | `cv2.equalizeHist` |
| ④ 幾何轉換 | 旋轉、縮放、平移、錯切；最近鄰 / 雙線性內插；**反向映射** | 角度、倍率、位移、shear | `cv2.warpAffine` |
| ⑤ 品質評估 | MSE、PSNR、SSIM（含 SSIM 地圖、差異圖）；可上傳第二張圖比較 | 失真種類與強度 | `cv2.PSNR` |
| ⑥ 壓縮實驗室 | PCM 量化（假輪廓、dithering）、降取樣與 aliasing（頻譜）、8×8 DCT 壓縮（量化表、係數圖）、**R-D 曲線**（PCM vs DCT vs JPEG） | bits、倍率、品質 Q、保留係數數 | OpenCV 真實 JPEG |

- **輸入**：內建範例圖、上傳圖片（PNG/JPG/BMP/TIFF/WebP）、攝影機拍照
- **輸出**：處理前後並排對照，每個分頁都可**下載結果 PNG**；R-D 數據可下載 CSV
- **錯誤處理**：未上傳圖片、檔案格式錯誤、圖片過小 / 過大、自訂 kernel 輸入非數字、尺寸不同的比較圖等，都有提示訊息

## 使用技術

- **Python + Streamlit**（部署於 Streamlit Community Cloud）
- **NumPy**：所有核心演算法依課堂公式手刻（`ip_core.py`）
- **OpenCV**：作為對照組驗證手刻結果，以及 Canny、CLAHE、JPEG 編碼
- 與 **VCDemo**（TU Delft 影像壓縮教學軟體）的 PCM、SS、DCT、JPEG 模組對照驗證

## 操作方式

1. 左側選擇影像來源（範例圖 / 上傳 / 拍照）
2. 上方切換六個功能分頁
3. 拖動拉桿，結果即時更新；下方顯示 PSNR、SSIM 等數據
4. 按「下載處理結果」取得圖片；展開「🔍 手刻實作 vs 內建函式」查看驗證結果

## 本機執行

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 專案結構

```
image-processing-lab/
├── app.py            ← Streamlit 主程式（介面）
├── ip_core.py        ← 影像處理演算法（NumPy 手刻）
├── requirements.txt  ← 套件清單（雲端部署自動安裝）
├── .streamlit/config.toml
├── assets/           ← 範例圖片
└── screenshots/      ← README 執行截圖
```

## 執行截圖

### ① 亮度・對比・色彩
點運算 g = α·f + β 與 Gamma 校正，下方即時畫出灰階轉換函數 T(r)。

![亮度對比色彩](screenshots/1_brightness_color.jpg)

### ② 卷積濾波與 Padding
選擇濾波器與 padding 方式，右下角放大顯示邊界補值的效果，並列出目前使用的 kernel。

![卷積濾波與 Padding](screenshots/2_convolution_padding.jpg)

### ③ 直方圖與直方圖等化
等化前後的直方圖、累積分布 CDF 與映射函數（LUT）。

![直方圖](screenshots/3_histogram.jpg)

### ④ 幾何轉換
旋轉、縮放、平移、錯切，顯示 3×3 轉換矩陣，並以反向映射避免空洞。

![幾何轉換](screenshots/4_geometric.jpg)

### ⑤ 影像品質評估
加入失真後計算 PSNR、SSIM、MSE，並顯示 SSIM 地圖與差異圖。

![品質評估](screenshots/5_quality.jpg)

### ⑥ 壓縮實驗室
PCM 量化（3 bits 出現假輪廓）、降取樣與 aliasing、8×8 DCT 壓縮。

![壓縮實驗室](screenshots/6_compression.jpg)

R-D 曲線：相同位元率下，DCT／JPEG 的 PSNR 明顯高於 PCM。

![R-D 曲線](screenshots/7_rd_curve.jpg)

## 與 VCDemo 對照結果

以 Cameraman（256×256 灰階）為測試影像，用相同參數分別在本程式與 VCDemo 執行。

![VCDemo 對照](screenshots/8_vcdemo.jpg)

**PCM 量化**

| PCM bits | 本程式 PSNR | VCDemo PSNR |
|:---:|:---:|:---:|
| 1 | 16.10 dB | 16.1 dB |
| 2 | 23.36 dB | 23.4 dB |
| 3 | 29.33 dB | 29.3 dB |
| 4 | 34.75 dB | 34.7 dB |
| 6 | 46.37 dB | 46.4 dB |
| 8 | ∞（無失真） | VCDemo 最多 7 bits |

**JPEG 壓縮（PSNR／位元率）**

| 品質 Q | 手刻 DCT | OpenCV JPEG | VCDemo JPEG |
|:---:|:---:|:---:|:---:|
| 10 | 26.35 dB／0.307 bpp | 26.36 dB／0.354 bpp | 26.3 dB／0.4 bpp |
| 25 | 29.23 dB／0.589 bpp | 29.23 dB／0.602 bpp | 29.2 dB／0.6 bpp |
| 50 | 31.68 dB／0.921 bpp | 31.68 dB／0.911 bpp | 31.7 dB／0.9 bpp |
| 75 | 34.61 dB／1.366 bpp | 34.61 dB／1.352 bpp | 34.6 dB／1.4 bpp |
| 90 | 39.91 dB／2.204 bpp | 39.91 dB／2.244 bpp | 39.9 dB／2.3 bpp |

所有參數下 PSNR 差異都在 0.1 dB 以內；PCM 每多 1 bit，PSNR 約提升 6 dB，與理論相符。

## 參考資料與素材來源

- R. C. Gonzalez & R. E. Woods, *Digital Image Processing*
- Z. Wang et al., "Image Quality Assessment: From Error Visibility to Structural Similarity," IEEE TIP, 2004（SSIM）
- ITU-T T.81 / IJG libjpeg（JPEG 量化表與品質因子）
- VCDemo — Image and Video Compression Learning Tool, TU Delft
- 範例圖片：`coffee.jpg`、`cat.jpg` 取自 scikit-image（CC0）；`test_pattern.png`、`zone_plate.png` 為程式自行產生
