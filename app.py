"""
影像處理實驗室 Image Processing Lab
數位影像處理 期末作業 — Streamlit 版

執行：streamlit run app.py
"""
from __future__ import annotations

import io
import time
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

import ip_core as ip

ASSETS = Path(__file__).parent / "assets"
SAMPLES = {
    "咖啡杯（彩色照片）": "coffee.jpg",
    "貓咪（紋理、邊緣）": "cat.jpg",
    "測試圖樣（漸層＋幾何圖形）": "test_pattern.png",
    "Zone Plate（頻率測試圖，看 aliasing 用）": "zone_plate.png",
}
MAX_SIDE = 768

st.set_page_config(page_title="影像處理實驗室 Image Processing Lab", page_icon="🔬", layout="wide")


# ---------------------------------------------------------------------------
# 共用工具
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_sample(name: str) -> np.ndarray:
    bgr = cv2.imread(str(ASSETS / SAMPLES[name]), cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def decode_upload(data: bytes) -> np.ndarray:
    """把上傳的檔案轉成 RGB uint8；無法辨識時拋出 ValueError。"""
    try:
        pil = Image.open(io.BytesIO(data))
        pil.load()
    except (UnidentifiedImageError, OSError) as e:
        raise ValueError("無法讀取這個檔案，請確認它是 PNG / JPG / BMP / TIFF 等圖片格式。") from e
    if pil.mode not in ("RGB", "L"):
        pil = pil.convert("RGB")
    arr = np.array(pil)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.dtype != np.uint8:
        arr = ip.clip_u8(arr.astype(np.float64) / arr.max() * 255) if arr.max() > 0 else arr.astype(np.uint8)
    if min(arr.shape[:2]) < 16:
        raise ValueError("圖片太小（至少需要 16×16 像素）。")
    return arr


def to_png_bytes(img: np.ndarray) -> bytes:
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def show_pair(before, after, cap_before="處理前", cap_after="處理後", key="dl", fname="result.png"):
    c1, c2 = st.columns(2)
    c1.image(before, caption=cap_before, width="stretch")
    c2.image(after, caption=cap_after, width="stretch")
    c2.download_button("⬇️ 下載處理結果（PNG）", to_png_bytes(after), file_name=fname,
                       mime="image/png", key=key)


def metric_row(ref, out, extra: dict | None = None):
    cols = st.columns(3 + (len(extra) if extra else 0))
    p = ip.psnr(ref, out)
    cols[0].metric("PSNR", "∞" if np.isinf(p) else f"{p:.2f} dB")
    cols[1].metric("SSIM", f"{ip.ssim(ref, out):.4f}")
    cols[2].metric("MSE", f"{ip.mse(ref, out):.2f}")
    if extra:
        for c, (k, v) in zip(cols[3:], extra.items()):
            c.metric(k, v)


def hist_chart(gray_list: list[tuple[str, np.ndarray]], height=220):
    rows = []
    for name, g in gray_list:
        h = ip.histogram(g)
        rows.append(pd.DataFrame({"灰階值": np.arange(256), "像素數": h, "影像": name}))
    df = pd.concat(rows)
    return (alt.Chart(df).mark_area(opacity=0.55, interpolate="step")
            .encode(x=alt.X("灰階值:Q", scale=alt.Scale(domain=[0, 255])),
                    y=alt.Y("像素數:Q", stack=None), color="影像:N")
            .properties(height=height))


def compare_impl(own, builtin, t_own, t_builtin, label_builtin):
    """手刻 vs 內建 的一致性比較。"""
    own_u8 = ip.clip_u8(own) if own.dtype != np.uint8 else own
    bi_u8 = ip.clip_u8(builtin) if builtin.dtype != np.uint8 else builtin
    p = ip.psnr(own_u8, bi_u8)
    maxdiff = int(np.abs(own_u8.astype(int) - bi_u8.astype(int)).max())
    with st.expander(f"🔍 手刻實作 vs 內建函式（{label_builtin}）比較", expanded=False):
        c = st.columns(4)
        c[0].metric("兩者 PSNR", "∞" if np.isinf(p) else f"{p:.2f} dB")
        c[1].metric("最大像素差", f"{maxdiff}")
        c[2].metric("手刻耗時", f"{t_own*1000:.1f} ms")
        c[3].metric("內建耗時", f"{t_builtin*1000:.1f} ms")
        st.caption("PSNR 為 ∞（完全一致）或 > 50 dB 代表手刻的結果與 OpenCV 幾乎相同，驗證實作正確；"
                   "內建函式通常較快，因為是以 C++ / SIMD 最佳化。")


# ---------------------------------------------------------------------------
# 側邊欄：影像來源
# ---------------------------------------------------------------------------

st.sidebar.title("🔬 影像處理實驗室")
st.sidebar.caption("數位影像處理 期末作業")
source = st.sidebar.radio("影像來源", ["內建範例圖", "上傳我的圖片", "攝影機拍照"], index=0)

img = None
err = None
if source == "內建範例圖":
    name = st.sidebar.selectbox("選擇範例圖", list(SAMPLES.keys()))
    img = load_sample(name)
elif source == "上傳我的圖片":
    up = st.sidebar.file_uploader("上傳圖片（PNG / JPG / BMP / TIFF，最大 20 MB）",
                                  type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"])
    if up is not None:
        if up.size > 20 * 1024 * 1024:
            err = "檔案超過 20 MB，請換一張小一點的圖片。"
        else:
            try:
                img = decode_upload(up.getvalue())
            except ValueError as e:
                err = str(e)
else:
    shot = st.sidebar.camera_input("拍一張照片")
    if shot is not None:
        try:
            img = decode_upload(shot.getvalue())
        except ValueError as e:
            err = str(e)

if img is not None:
    orig_shape = img.shape
    img = ip.limit_size(img, MAX_SIDE)
    if img.shape != orig_shape:
        st.sidebar.info(f"圖片已由 {orig_shape[1]}×{orig_shape[0]} 等比例縮小為 "
                        f"{img.shape[1]}×{img.shape[0]}，以加快雲端運算。")
    st.sidebar.image(img, caption=f"目前影像：{img.shape[1]}×{img.shape[0]}", width="stretch")

with st.sidebar.expander("📖 使用說明"):
    st.markdown(
        "1. 在上方選擇**影像來源**（範例圖 / 上傳 / 攝影機）。\n"
        "2. 在右側選擇**功能分頁**。\n"
        "3. 拖動**拉桿**或切換選項，結果會**即時更新**。\n"
        "4. 每個分頁都可以**下載**處理後的圖片。\n"
        "5. 展開「手刻 vs 內建」可看自行實作的演算法與 OpenCV 的一致性。"
    )

# ---------------------------------------------------------------------------
# 主畫面
# ---------------------------------------------------------------------------

st.title("🔬 影像處理實驗室 Image Processing Lab")
st.markdown("把本學期學到的**點運算、色彩空間、卷積濾波、直方圖、幾何轉換、影像品質評估與壓縮**整合成一個互動工具。"
            "每個演算法都**自己用 NumPy 依公式實作**，並與 OpenCV 內建函式比對，確認結果正確。")

if err:
    st.error(f"⚠️ {err}")
if img is None:
    if not err:
        st.info("👈 請先在左側**上傳一張圖片**或**拍一張照片**，也可以切回「內建範例圖」。")
    st.stop()

gray = ip.to_gray(img)

tabs = st.tabs(["① 亮度・對比・色彩", "② 卷積濾波與 Padding", "③ 直方圖",
                "④ 幾何轉換", "⑤ 品質評估 PSNR/SSIM", "⑥ 壓縮實驗室"])

# ---------------------------------------------------------------------------
# ① 點運算與色彩
# ---------------------------------------------------------------------------
with tabs[0]:
    st.subheader("① 用控制條調整影像的亮度、對比、RGB、YUV")
    mode = st.radio("調整方式", ["亮度 / 對比 / Gamma", "RGB 通道增益", "YUV 色彩空間"], horizontal=True)
    if mode == "亮度 / 對比 / Gamma":
        c = st.columns(3)
        alpha = c[0].slider("對比 α", 0.0, 3.0, 1.0, 0.05, help="g = α·f + β，α>1 拉大明暗差距")
        beta = c[1].slider("亮度 β", -128, 128, 0, 1, help="整體加上 β")
        gamma = c[2].slider("Gamma γ", 0.2, 3.0, 1.0, 0.05, help="g' = 255·(g/255)^γ，γ<1 提亮暗部")
        out = ip.brightness_contrast(img, alpha, beta, gamma)
        st.latex(r"g(x,y)=\alpha f(x,y)+\beta,\qquad g'(x,y)=255\left(\frac{g(x,y)}{255}\right)^{\gamma}")
        show_pair(img, out, key="dl1", fname="brightness_contrast.png")
        # 轉換曲線
        x = np.arange(256)
        y = ip.brightness_contrast(x.astype(np.uint8)[None, :], alpha, beta, gamma)[0]
        curve = pd.DataFrame({"輸入灰階": x, "輸出灰階": y})
        st.altair_chart(alt.Chart(curve).mark_line().encode(x="輸入灰階", y=alt.Y("輸出灰階", scale=alt.Scale(domain=[0, 255])))
                        .properties(height=200, title="灰階轉換函數 T(r)"), width="stretch")
    elif mode == "RGB 通道增益":
        c = st.columns(3)
        r = c[0].slider("R 紅", 0.0, 2.0, 1.0, 0.05)
        g_ = c[1].slider("G 綠", 0.0, 2.0, 1.0, 0.05)
        b = c[2].slider("B 藍", 0.0, 2.0, 1.0, 0.05)
        out = ip.channel_gain(img, r, g_, b)
        show_pair(img, out, key="dl1b", fname="rgb_gain.png")
        st.markdown("**各通道分離顯示（灰階代表該通道強度）**")
        cc = st.columns(3)
        for i, (n, col) in enumerate(zip(["R", "G", "B"], cc)):
            col.image(out[..., i], caption=f"{n} 通道", width="stretch")
    else:
        c = st.columns(3)
        yg = c[0].slider("Y 亮度增益", 0.0, 2.0, 1.0, 0.05)
        ug = c[1].slider("U 色度增益（藍-黃）", 0.0, 3.0, 1.0, 0.05)
        vg = c[2].slider("V 色度增益（紅-青）", 0.0, 3.0, 1.0, 0.05)
        st.latex(r"\begin{bmatrix}Y\\U\\V\end{bmatrix}=\begin{bmatrix}0.299&0.587&0.114\\-0.147&-0.289&0.436\\0.615&-0.515&-0.100\end{bmatrix}\begin{bmatrix}R\\G\\B\end{bmatrix}")
        out = ip.yuv_adjust(img, yg, ug, vg)
        show_pair(img, out, key="dl1c", fname="yuv_adjust.png")
        Y, U, V = ip.rgb_to_yuv(img)
        cc = st.columns(3)
        cc[0].image(ip.clip_u8(Y), caption="Y（亮度，即灰階影像）", width="stretch")
        cc[1].image(ip.clip_u8(U + 128), caption="U（灰色=0）", width="stretch")
        cc[2].image(ip.clip_u8(V + 128), caption="V（灰色=0）", width="stretch")
        st.caption("把 U、V 增益調成 0 → 只剩亮度 Y，就是黑白影像；調大 → 顏色更飽和。電視與 JPEG 都利用人眼對色度較不敏感，對 U、V 做降取樣以節省資料量。")

# ---------------------------------------------------------------------------
# ② 卷積濾波
# ---------------------------------------------------------------------------
with tabs[1]:
    st.subheader("② 空間濾波：g'(i,j) = IMG ∗ Kernel")
    c = st.columns([1.2, 1, 1])
    ftype = c[0].selectbox("濾波器", ["平均模糊 Mean", "高斯模糊 Gaussian", "銳化 Sharpen", "Laplacian 邊緣",
                                    "Sobel 邊緣強度", "浮雕 Emboss", "中值濾波 Median（非線性）",
                                    "Canny 邊緣偵測（內建）", "自訂 3×3 Kernel"])
    padding = c[1].selectbox("Padding 方式", list(ip.PADDING_MODES.keys()), index=1,
                             help="卷積到邊界時，視窗會超出影像，需要補值")
    color_mode = c[2].radio("處理對象", ["彩色", "灰階"], horizontal=True)
    src = img if color_mode == "彩色" else gray

    noise_opt = st.checkbox("先加入雜訊（觀察去雜訊效果）")
    if noise_opt:
        nc = st.columns(2)
        ntype = nc[0].radio("雜訊種類", ["椒鹽雜訊", "高斯雜訊"], horizontal=True)
        if ntype == "椒鹽雜訊":
            amt = nc[1].slider("椒鹽比例", 0.01, 0.30, 0.05, 0.01)
            src = ip.add_salt_pepper(src, amt)
        else:
            sg = nc[1].slider("高斯雜訊 σ", 1, 60, 20)
            src = ip.add_gaussian_noise(src, sg)

    kernel = None
    out = None
    if ftype in ("平均模糊 Mean", "高斯模糊 Gaussian", "中值濾波 Median（非線性）"):
        k = st.slider("Kernel 大小 k×k", 3, 21, 5, 2)
        if ftype == "平均模糊 Mean":
            kernel = ip.mean_kernel(k)
        elif ftype == "高斯模糊 Gaussian":
            sigma = st.slider("σ", 0.3, 8.0, max(0.3, k / 6), 0.1)
            kernel = ip.gaussian_kernel(k, sigma)
        else:
            t0 = time.perf_counter(); out = ip.median_filter(src, k, padding); t1 = time.perf_counter() - t0
            t0 = time.perf_counter(); bi = cv2.medianBlur(src, k); t2 = time.perf_counter() - t0
    elif ftype == "銳化 Sharpen":
        amount = st.slider("銳化強度", 0.0, 3.0, 1.0, 0.1)
        kernel = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]]) + amount * (ip.SHARPEN - np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]]))
    elif ftype == "Laplacian 邊緣":
        kernel = ip.LAPLACIAN
    elif ftype == "浮雕 Emboss":
        kernel = ip.EMBOSS
    elif ftype == "Sobel 邊緣強度":
        pass
    elif ftype == "Canny 邊緣偵測（內建）":
        cc = st.columns(2)
        lo = cc[0].slider("低門檻", 0, 255, 50)
        hi = cc[1].slider("高門檻", 0, 255, 150)
        if lo >= hi:
            st.warning("低門檻應小於高門檻，已自動對調。")
            lo, hi = hi, lo
        g_src = ip.to_gray(src)
        out = cv2.Canny(g_src, lo, hi)
    else:
        st.markdown("在下表輸入 3×3 的 kernel 係數（勾選「正規化」會除以係數總和）：")
        default = pd.DataFrame([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], columns=["c0", "c1", "c2"])
        kdf = st.data_editor(default, num_rows="fixed", key="kedit", width="content")
        normalize = st.checkbox("正規化（除以總和）", value=False)
        try:
            kernel = kdf.to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(kernel)):
                raise ValueError
        except (ValueError, TypeError):
            st.error("Kernel 只能輸入數字，已改用單位 kernel。")
            kernel = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], float)
        if normalize:
            s = kernel.sum()
            if abs(s) < 1e-9:
                st.warning("係數總和為 0（如邊緣偵測 kernel），無法正規化，已略過。")
            else:
                kernel = kernel / s

    if ftype == "Sobel 邊緣強度":
        g_src = ip.to_gray(src)
        t0 = time.perf_counter()
        gx = ip.convolve2d(g_src, ip.SOBEL_X, padding)
        gy = ip.convolve2d(g_src, ip.SOBEL_Y, padding)
        t1 = time.perf_counter() - t0
        out = ip.clip_u8(np.hypot(gx, gy) / 4)
        t0 = time.perf_counter()
        bx = ip.builtin_filter(g_src, ip.SOBEL_X, padding); by = ip.builtin_filter(g_src, ip.SOBEL_Y, padding)
        t2 = time.perf_counter() - t0
        bi = ip.clip_u8(np.hypot(bx, by) / 4)
        st.latex(r"G=\sqrt{G_x^2+G_y^2},\quad G_x=f*\begin{bmatrix}-1&0&1\\-2&0&2\\-1&0&1\end{bmatrix}")
    elif kernel is not None:
        t0 = time.perf_counter(); res = ip.convolve2d(src, kernel, padding); t1 = time.perf_counter() - t0
        t0 = time.perf_counter(); bres = ip.builtin_filter(src, kernel, padding); t2 = time.perf_counter() - t0
        if ftype == "Laplacian 邊緣":
            out = ip.clip_u8(np.abs(res)); bi = ip.clip_u8(np.abs(bres))
        elif ftype == "浮雕 Emboss":
            out = ip.clip_u8(res + 128); bi = ip.clip_u8(bres + 128)
        else:
            out = ip.clip_u8(res); bi = ip.clip_u8(bres)

    show_pair(src, out, "輸入（含雜訊）" if noise_opt else "輸入", "濾波結果", key="dl2", fname="filtered.png")
    clean = img if color_mode == "彩色" else gray
    if noise_opt and out is not None and out.shape == clean.shape:
        st.markdown("**去雜訊效果（與乾淨原圖比較）**")
        cc = st.columns(2)
        cc[0].metric("加雜訊後 PSNR", f"{ip.psnr(clean, src):.2f} dB")
        cc[1].metric("濾波後 PSNR", f"{ip.psnr(clean, out):.2f} dB",
                     delta=f"{ip.psnr(clean, out) - ip.psnr(clean, src):+.2f} dB")

    if kernel is not None:
        kc = st.columns([1, 2])
        with kc[0]:
            st.markdown("**目前使用的 Kernel**")
            if kernel.shape[0] <= 7:
                st.dataframe(pd.DataFrame(np.round(kernel, 4)), width="content")
            else:
                st.image(ip.clip_u8(kernel / kernel.max() * 255), caption=f"{kernel.shape[0]}×{kernel.shape[0]} kernel（亮=權重大）", width=150)
        with kc[1]:
            st.markdown("**Padding 示意**（邊界放大顯示）")
            pw = max(kernel.shape[0] // 2, 12)
            sg = ip.to_gray(src)
            r = 64 / max(sg.shape)
            demo = cv2.resize(sg, (max(1, round(sg.shape[1] * r)), max(1, round(sg.shape[0] * r))), interpolation=cv2.INTER_AREA)
            padded = cv2.cvtColor(ip.pad_image(demo, pw, pw, padding), cv2.COLOR_GRAY2RGB)
            big = cv2.resize(padded, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
            h0, w0 = demo.shape
            cv2.rectangle(big, (pw * 4, pw * 4), ((pw + w0) * 4 - 1, (pw + h0) * 4 - 1), (255, 60, 60), 2)
            st.image(big, caption=f"縮小版影像四周補 {pw} 像素（{padding}）；紅框內為原影像", width=320)
    if ftype != "Canny 邊緣偵測（內建）" and out is not None:
        compare_impl(out, bi, t1, t2, "cv2.medianBlur" if "Median" in ftype else "cv2.filter2D")
        if "Median" in ftype and padding != "Replicate（複製邊緣）":
            st.caption("註：cv2.medianBlur 固定使用 Replicate 邊界，所以選其他 padding 時邊緣會有些微差異。")

# ---------------------------------------------------------------------------
# ③ 直方圖
# ---------------------------------------------------------------------------
with tabs[2]:
    st.subheader("③ 直方圖與直方圖等化")
    method = st.radio("方法", ["全域直方圖等化（手刻）", "CLAHE 自適應等化（內建）"], horizontal=True)
    apply_on = st.radio("套用在", ["灰階", "彩色（只等化亮度 Y）"], horizontal=True)
    if method.startswith("全域"):
        t0 = time.perf_counter(); eq, lut = ip.equalize_hist(gray); t1 = time.perf_counter() - t0
        t0 = time.perf_counter(); bi = cv2.equalizeHist(gray); t2 = time.perf_counter() - t0
        out = eq if apply_on == "灰階" else ip.equalize_color(img)
        st.latex(r"s_k=\mathrm{round}\left(255\cdot\frac{\mathrm{CDF}(r_k)-\mathrm{CDF}_{\min}}{N-\mathrm{CDF}_{\min}}\right)")
    else:
        cc = st.columns(2)
        clip = cc[0].slider("Clip limit（對比限制）", 0.5, 10.0, 2.0, 0.5)
        tiles = cc[1].slider("區塊數（每邊）", 2, 16, 8)
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles))
        if apply_on == "灰階":
            out = clahe.apply(gray)
        else:
            Y, U, V = ip.rgb_to_yuv(img)
            out = ip.yuv_to_rgb(clahe.apply(ip.clip_u8(Y)).astype(np.float64), U, V)
        lut = None
    before = gray if apply_on == "灰階" else img
    show_pair(before, out, key="dl3", fname="equalized.png")
    st.altair_chart(hist_chart([("處理前", gray), ("處理後", ip.to_gray(out))]), width="stretch")
    cc = st.columns(2)
    cdf_df = pd.concat([pd.DataFrame({"灰階值": np.arange(256), "CDF": np.cumsum(ip.histogram(g_)) / g_.size, "影像": n})
                        for n, g_ in [("處理前", gray), ("處理後", ip.to_gray(out))]])
    cc[0].altair_chart(alt.Chart(cdf_df).mark_line().encode(x="灰階值", y="CDF", color="影像").properties(height=200, title="累積分布 CDF"), width="stretch")
    if lut is not None:
        cc[1].altair_chart(alt.Chart(pd.DataFrame({"輸入": np.arange(256), "輸出": lut})).mark_line(color="#e45756")
                           .encode(x="輸入", y="輸出").properties(height=200, title="等化映射函數（LUT）"), width="stretch")
        compare_impl(eq, bi, t1, t2, "cv2.equalizeHist")
    st.caption("等化後 CDF 會接近一條直線，代表灰階值被平均分散到 0–255，對比因而提高。")

# ---------------------------------------------------------------------------
# ④ 幾何轉換
# ---------------------------------------------------------------------------
with tabs[3]:
    st.subheader("④ 幾何轉換：(x, y) → Tₖ → (x', y')")
    c = st.columns(5)
    ang = c[0].slider("旋轉角度 °", -180, 180, 20)
    sc = c[1].slider("縮放倍率", 0.2, 3.0, 1.0, 0.05)
    tx = c[2].slider("平移 x", -200, 200, 0)
    ty = c[3].slider("平移 y", -200, 200, 0)
    sh = c[4].slider("錯切 shear", -1.0, 1.0, 0.0, 0.05)
    interp = st.radio("內插法", ["nearest", "bilinear"], horizontal=True,
                      format_func=lambda s: {"nearest": "最近鄰 Nearest", "bilinear": "雙線性 Bilinear"}[s])
    h, w = img.shape[:2]
    M = ip.affine_matrix(h, w, ang, sc, tx, ty, sh)
    t0 = time.perf_counter(); out = ip.warp_affine(img, M, interp); t1 = time.perf_counter() - t0
    t0 = time.perf_counter(); bi = ip.builtin_warp(img, M, interp); t2 = time.perf_counter() - t0
    show_pair(img, out, key="dl4", fname="warped.png")
    cc = st.columns([1, 1])
    with cc[0]:
        st.markdown("**轉換矩陣 Tₖ（齊次座標）**")
        st.latex(r"\begin{bmatrix}x'\\y'\\1\end{bmatrix}=\begin{bmatrix}%.3f&%.3f&%.1f\\%.3f&%.3f&%.1f\\0&0&1\end{bmatrix}\begin{bmatrix}x\\y\\1\end{bmatrix}"
                 % (M[0, 0], M[0, 1], M[0, 2], M[1, 0], M[1, 1], M[1, 2]))
    with cc[1]:
        st.markdown("**為什麼用反向映射？**")
        st.markdown("正向映射（原圖每點丟到新位置）放大時會留下**空洞**；"
                    "反向映射對**輸出的每個像素**用 Tₖ⁻¹ 找回原圖座標，再用內插補值，保證每個像素都有值。")
    zoom = st.checkbox("放大檢視內插差異（中央 48×48 區域 ×6）")
    if zoom:
        cy, cx = h // 2, w // 2
        crop = lambda a: cv2.resize(a[cy - 24:cy + 24, cx - 24:cx + 24], None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
        z = st.columns(2)
        z[0].image(crop(ip.warp_affine(img, M, "nearest")), caption="最近鄰：鋸齒、方塊感", width="stretch")
        z[1].image(crop(ip.warp_affine(img, M, "bilinear")), caption="雙線性：較平滑", width="stretch")
    compare_impl(out, bi, t1, t2, "cv2.warpAffine")
    st.caption("雙線性時與 OpenCV 有些微差異，因為 OpenCV 內部用定點數（1/32 像素精度）加速運算，屬正常現象。")

# ---------------------------------------------------------------------------
# ⑤ 品質評估
# ---------------------------------------------------------------------------
with tabs[4]:
    st.subheader("⑤ 影像品質評估：MSE / PSNR / SSIM")
    st.latex(r"\mathrm{PSNR}=10\log_{10}\frac{255^2}{\mathrm{MSE}},\qquad \mathrm{SSIM}(x,y)=\frac{(2\mu_x\mu_y+C_1)(2\sigma_{xy}+C_2)}{(\mu_x^2+\mu_y^2+C_1)(\sigma_x^2+\sigma_y^2+C_2)}")
    mode = st.radio("比較對象", ["對原圖加入失真", "上傳第二張圖比較"], horizontal=True)
    test = None
    if mode == "對原圖加入失真":
        c = st.columns(2)
        dist = c[0].selectbox("失真種類", ["高斯雜訊", "高斯模糊", "JPEG 壓縮", "椒鹽雜訊", "亮度偏移"])
        if dist == "高斯雜訊":
            v = c[1].slider("σ", 1, 60, 15); test = ip.add_gaussian_noise(img, v)
        elif dist == "高斯模糊":
            v = c[1].slider("σ", 0.5, 8.0, 2.0, 0.5); test = cv2.GaussianBlur(img, (0, 0), v)
        elif dist == "JPEG 壓縮":
            v = c[1].slider("JPEG 品質 Q", 1, 100, 20)
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, v])
            test = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        elif dist == "椒鹽雜訊":
            v = c[1].slider("比例", 0.01, 0.3, 0.05, 0.01); test = ip.add_salt_pepper(img, v)
        else:
            v = c[1].slider("亮度 +β", -100, 100, 30); test = ip.brightness_contrast(img, 1.0, v)
    else:
        up2 = st.file_uploader("上傳要比較的第二張圖（會自動縮放成與目前影像相同大小）",
                               type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"], key="up2")
        if up2 is None:
            st.info("請上傳第二張圖片。")
        else:
            try:
                t = decode_upload(up2.getvalue())
                if t.shape[:2] != img.shape[:2]:
                    st.warning(f"兩張圖尺寸不同（{t.shape[1]}×{t.shape[0]} vs {img.shape[1]}×{img.shape[0]}），已將第二張縮放成相同大小。")
                    t = cv2.resize(t, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
                test = t
            except ValueError as e:
                st.error(f"⚠️ {e}")
    if test is not None:
        show_pair(img, test, "參考影像（原圖）", "測試影像", key="dl5", fname="test_image.png")
        metric_row(img, test)
        val, smap = ip.ssim(img, test, return_map=True)
        cc = st.columns(2)
        cc[0].image(ip.clip_u8(np.clip(smap, 0, 1) * 255), caption="SSIM 地圖（越亮越相似）", width="stretch")
        cc[1].image(ip.diff_image(img, test), caption="差異圖（灰色=無差異，×4 放大）", width="stretch")
        p_cv = cv2.PSNR(img, test)
        st.caption(f"手刻 PSNR = {ip.psnr(img, test):.4f} dB；OpenCV cv2.PSNR = {p_cv:.4f} dB。"
                   "PSNR 只看逐像素誤差，SSIM 則考慮亮度、對比、結構，較接近人眼感受："
                   "例如「亮度偏移」PSNR 掉很多，但 SSIM 仍高。")

# ---------------------------------------------------------------------------
# ⑥ 壓縮實驗室
# ---------------------------------------------------------------------------
with tabs[5]:
    st.subheader("⑥ 壓縮實驗室（對應 VCDemo 的 PCM、SS、DCT、JPEG 模組）")
    lab = st.radio("實驗", ["PCM 量化（假輪廓）", "降取樣與 Aliasing", "DCT / JPEG 壓縮", "R-D 曲線比較"], horizontal=True)
    g8 = ip.crop_to_multiple(gray, 8)

    if lab == "PCM 量化（假輪廓）":
        c = st.columns(2)
        bits = c[0].slider("每像素位元數 (bits/pixel)", 1, 8, 3)
        dither = c[1].checkbox("加入抖動 Dithering", help="量化前加 ±Δ/2 均勻雜訊，解碼後再減掉，可打散假輪廓")
        out = ip.pcm_quantize(gray, bits, dither)
        st.latex(r"\Delta=\frac{256}{2^{b}},\qquad q=\left\lfloor \frac{f}{\Delta}\right\rfloor,\qquad \hat f=q\Delta+\frac{\Delta-1}{2}")
        show_pair(gray, out, "原圖（8 bits）", f"量化為 {bits} bits（{2**bits} 階）", key="dl6a", fname=f"pcm_{bits}bit.png")
        metric_row(gray, out, {"壓縮比": f"{8/bits:.1f} : 1"})
        st.caption("bit 數越少，平滑漸層區越容易出現一圈圈的**假輪廓（false contour）**。")

    elif lab == "降取樣與 Aliasing":
        st.info("建議在左側選「Zone Plate」範例圖，最容易看出 aliasing（假的低頻條紋）。")
        c = st.columns(2)
        factor = c[0].select_slider("降取樣倍率", [2, 4, 8], 4)
        aa = c[1].checkbox("先做抗混疊低通濾波 (Anti-aliasing)", value=False)
        small, big = ip.subsample(gray, factor, aa)
        show_pair(gray, big, "原圖", f"每 {factor} 點取 1 點後再放大（{small.shape[1]}×{small.shape[0]}）",
                  key="dl6b", fname=f"subsample_{factor}x.png")
        metric_row(gray, big)
        cc = st.columns(2)
        cc[0].image(ip.spectrum(gray), caption="原圖頻譜 log|F(u,v)|", width="stretch")
        cc[1].image(ip.spectrum(big), caption="降取樣後頻譜（出現頻譜複本 → aliasing）", width="stretch")
        st.caption("取樣定理：取樣頻率必須大於訊號最高頻率的 2 倍。先低通濾波把高頻去掉，就不會折疊成假的低頻條紋。")

    elif lab == "DCT / JPEG 壓縮":
        c = st.columns(2)
        q = c[0].slider("品質因子 Q（1 最差、100 最好）", 1, 100, 30)
        keep = c[1].slider("每個 8×8 區塊只保留左上 k×k 個低頻係數", 1, 8, 8)
        rec, qcoef, bpp = ip.dct_compress(g8, q, keep)
        jpg, nbytes, jbpp = ip.real_jpeg(g8, q)
        st.latex(r"F(u,v)=\sum_{x=0}^{7}\sum_{y=0}^{7}f(x,y)\,\alpha(u)\alpha(v)\cos\frac{(2x+1)u\pi}{16}\cos\frac{(2y+1)v\pi}{16},\quad F^{*}(u,v)=\mathrm{round}\!\left(\frac{F(u,v)}{Q_t(u,v)}\right)")
        cc = st.columns(3)
        cc[0].image(g8, caption="原圖（灰階）", width="stretch")
        cc[1].image(rec, caption=f"手刻 DCT 壓縮重建（Q={q}）", width="stretch")
        cc[2].image(ip.dct_coef_image(qcoef), caption="量化後 DCT 係數（各區塊，亮=非零）", width="stretch")
        cc[1].download_button("⬇️ 下載重建影像", to_png_bytes(rec), file_name=f"dct_q{q}.png", mime="image/png", key="dl6c")
        zero_ratio = float((qcoef == 0).mean())
        m = st.columns(4)
        m[0].metric("手刻 PSNR", f"{ip.psnr(g8, rec):.2f} dB")
        m[1].metric("估計位元率（熵）", f"{bpp:.3f} bpp", help="bits per pixel，原圖為 8 bpp")
        m[2].metric("係數為 0 的比例", f"{zero_ratio*100:.1f}%")
        m[3].metric("真實 JPEG（OpenCV）", f"{ip.psnr(g8, jpg):.2f} dB", help=f"檔案 {nbytes/1024:.1f} KB，{jbpp:.3f} bpp")
        st.markdown("**量化表 Qₜ（Q 越小，表內數值越大 → 量化越粗 → 越多係數變 0）**")
        st.dataframe(pd.DataFrame(ip.quality_to_table(q).astype(int)), width="content")
        st.caption("Q 很低時會看到 8×8 的**方塊效應（blocking artifact）**；把 k 調小，等於丟掉高頻 → 影像變模糊。"
                   "手刻版只做到量化，熵編碼以熵值估計，所以 PSNR 與真 JPEG 相同、位元率略有差異。")

    else:
        st.markdown("用不同的品質參數各壓縮一次，畫出 **位元率（bpp）對 PSNR** 的曲線；曲線越靠左上，壓縮效率越好。"
                    "這與 VCDemo 的「Plotting R(D) Graphs」功能相同。")
        qs = [5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 95]
        rows = []
        for qq in qs:
            rec, _, bpp = ip.dct_compress(g8, qq)
            rows.append({"方法": "手刻 DCT（熵估計）", "bpp": bpp, "PSNR": ip.psnr(g8, rec), "Q": qq})
            jpg, _, jb = ip.real_jpeg(g8, qq)
            rows.append({"方法": "OpenCV JPEG（真實檔案）", "bpp": jb, "PSNR": ip.psnr(g8, jpg), "Q": qq})
        for b in range(1, 8):
            out = ip.pcm_quantize(g8, b)
            rows.append({"方法": "PCM 均勻量化", "bpp": float(b), "PSNR": ip.psnr(g8, out), "Q": b})
        df = pd.DataFrame(rows)
        chart = (alt.Chart(df).mark_line(point=True)
                 .encode(x=alt.X("bpp:Q", title="位元率 (bits per pixel)"),
                         y=alt.Y("PSNR:Q", title="PSNR (dB)", scale=alt.Scale(zero=False)),
                         color="方法:N", tooltip=["方法", "Q", alt.Tooltip("bpp", format=".3f"), alt.Tooltip("PSNR", format=".2f")])
                 .properties(height=380))
        st.altair_chart(chart, width="stretch")
        st.caption("同樣 1 bpp 時，DCT/JPEG 的 PSNR 比 PCM 高出許多 —— 這就是轉換編碼的威力："
                   "能量集中在少數低頻係數，其餘大多量化成 0。")
        st.download_button("⬇️ 下載數據（CSV）", df.to_csv(index=False).encode("utf-8-sig"),
                           file_name="rd_curve.csv", mime="text/csv", key="dl6d")

    with st.expander("🧪 如何用 VCDemo 對照驗證"):
        st.markdown(
            "1. 在 VCDemo 用 **File → Open Image** 開同一張 256×256 灰階圖。\n"
            "2. **PCM 模組**：設定相同的 bits，按 Apply，比較下方顯示的 PSNR。\n"
            "3. **JPEG 模組**：設定相同的品質因子 Q，比較 PSNR 與 bit rate。\n"
            "4. **SS 模組**：開啟 Spectrum，觀察降取樣後的頻譜複本。\n"
            "5. 兩邊數值接近即代表本程式的實作正確（量化細節不同會有小差異）。"
        )

st.divider()
st.caption("影像處理實驗室 · 數位影像處理期末作業 · 演算法以 NumPy 手刻並與 OpenCV 比對 · "
           "範例圖片：scikit-image（CC0）與自行產生之測試圖樣")
