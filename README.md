# 🔬 影像處理實驗室 Image Processing Lab

> 把數位影像處理課程學到的點運算、色彩空間、卷積濾波、直方圖、幾何轉換、影像品質評估與壓縮，整合成一個**打開網址就能用**的互動工具。

**▶ 執行網址：** https://koraqq-image-processing-lab.streamlit.app
**📂 GitHub：** https://github.com/Koraqq/image-processing-lab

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
└── assets/           ← 範例圖片
```

## 執行截圖

（部署後補上截圖）

## 參考資料與素材來源

- R. C. Gonzalez & R. E. Woods, *Digital Image Processing*
- Z. Wang et al., "Image Quality Assessment: From Error Visibility to Structural Similarity," IEEE TIP, 2004（SSIM）
- ITU-T T.81 / IJG libjpeg（JPEG 量化表與品質因子）
- VCDemo — Image and Video Compression Learning Tool, TU Delft
- 範例圖片：`coffee.jpg`、`cat.jpg` 取自 scikit-image（CC0）；`test_pattern.png`、`zone_plate.png` 為程式自行產生
