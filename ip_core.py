"""
ip_core.py — 影像處理核心演算法（手刻實作）

每個函式都盡量只用 NumPy 依照課堂公式實作，
App 會再拿 OpenCV 內建函式的結果來比對（PSNR / SSIM），驗證實作正確。
所有影像皆為 uint8，彩色為 RGB 順序。
"""
from __future__ import annotations

import numpy as np
import cv2

# ---------------------------------------------------------------------------
# 基本工具
# ---------------------------------------------------------------------------

def to_gray(img: np.ndarray) -> np.ndarray:
    """RGB → 灰階（ITU-R BT.601 亮度：Y = 0.299R + 0.587G + 0.114B）。"""
    if img.ndim == 2:
        return img
    f = img.astype(np.float64)
    y = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
    return np.clip(np.rint(y), 0, 255).astype(np.uint8)


def clip_u8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def limit_size(img: np.ndarray, max_side: int = 768) -> np.ndarray:
    """太大的圖等比例縮小，避免雲端運算過慢。"""
    h, w = img.shape[:2]
    s = max(h, w)
    if s <= max_side:
        return img
    r = max_side / s
    return cv2.resize(img, (round(w * r), round(h * r)), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# ① 點運算與色彩空間
# ---------------------------------------------------------------------------

def brightness_contrast(img, alpha: float, beta: float, gamma: float = 1.0):
    """g(x,y) = α · f(x,y) + β，接著做 Gamma 校正 g' = 255·(g/255)^γ。"""
    g = alpha * img.astype(np.float64) + beta
    g = np.clip(g, 0, 255)
    if abs(gamma - 1.0) > 1e-6:
        g = 255.0 * (g / 255.0) ** gamma
    return clip_u8(g)


def channel_gain(img, r: float, g: float, b: float):
    """分別調整 R、G、B 三個通道的增益。"""
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    f = img.astype(np.float64) * np.array([r, g, b])[None, None, :]
    return clip_u8(f)


def rgb_to_yuv(img):
    """BT.601 RGB → YUV（U、V 加上 128 位移以便顯示）。回傳 float 的 Y,U,V。"""
    f = img.astype(np.float64)
    R, G, B = f[..., 0], f[..., 1], f[..., 2]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    U = -0.14713 * R - 0.28886 * G + 0.436 * B
    V = 0.615 * R - 0.51499 * G - 0.10001 * B
    return Y, U, V


def yuv_to_rgb(Y, U, V):
    R = Y + 1.13983 * V
    G = Y - 0.39465 * U - 0.58060 * V
    B = Y + 2.03211 * U
    return clip_u8(np.stack([R, G, B], axis=-1))


def yuv_adjust(img, y_gain: float, u_gain: float, v_gain: float):
    """在 YUV 空間調整：Y 控制亮度、U/V 控制色度（飽和度）。"""
    Y, U, V = rgb_to_yuv(img)
    return yuv_to_rgb(Y * y_gain, U * u_gain, V * v_gain)


# ---------------------------------------------------------------------------
# ② 空間濾波：卷積 + Padding
# ---------------------------------------------------------------------------

PADDING_MODES = {
    # 顯示名稱: (np.pad mode, OpenCV borderType)
    "Zero（補 0）": ("constant", cv2.BORDER_CONSTANT),
    "Replicate（複製邊緣）": ("edge", cv2.BORDER_REPLICATE),
    "Reflect（鏡射）": ("symmetric", cv2.BORDER_REFLECT),
    "Reflect101（鏡射不含邊）": ("reflect", cv2.BORDER_REFLECT_101),
    "Wrap（環繞）": ("wrap", cv2.BORDER_WRAP),
}


def pad_image(img, ph: int, pw: int, mode: str):
    np_mode = PADDING_MODES[mode][0]
    pad = ((ph, ph), (pw, pw)) + (((0, 0),) if img.ndim == 3 else ())
    if np_mode == "constant":
        return np.pad(img, pad, mode="constant", constant_values=0)
    return np.pad(img, pad, mode=np_mode)


def convolve2d(img, kernel, padding: str):
    """手刻 2-D 濾波：g'(i,j) = Σ_m Σ_n f(i+m, j+n) · h(m, n)

    與 OpenCV 的 filter2D 相同採「相關（correlation）」形式；
    對稱 kernel（平均、高斯、Laplacian）兩者結果一樣。
    以 sliding_window_view 向量化，避免 Python 雙層迴圈。
    """
    k = np.asarray(kernel, dtype=np.float64)
    kh, kw = k.shape
    ph, pw = kh // 2, kw // 2
    f = img.astype(np.float64)
    padded = pad_image(f, ph, pw, padding)
    if f.ndim == 2:
        win = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw))
        out = np.einsum("ijkl,kl->ij", win, k)
    else:
        win = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw), axis=(0, 1))
        out = np.einsum("ijckl,kl->ijc", win, k)
    return out  # float，交由呼叫端決定如何轉 uint8


def builtin_filter(img, kernel, padding: str):
    border = PADDING_MODES[padding][1]
    k = np.asarray(kernel, np.float64)
    f = img.astype(np.float64)
    if border == cv2.BORDER_WRAP:
        # filter2D 不支援 WRAP：先用 copyMakeBorder 環繞補邊，濾波後再裁掉
        ph, pw = k.shape[0] // 2, k.shape[1] // 2
        p = cv2.copyMakeBorder(f, ph, ph, pw, pw, cv2.BORDER_WRAP)
        out = cv2.filter2D(p, cv2.CV_64F, k, borderType=cv2.BORDER_CONSTANT)
        return out[ph:ph + f.shape[0], pw:pw + f.shape[1]]
    return cv2.filter2D(f, cv2.CV_64F, k, borderType=border)


def mean_kernel(k: int):
    return np.ones((k, k)) / (k * k)


def gaussian_kernel(k: int, sigma: float):
    ax = np.arange(k) - k // 2
    g = np.exp(-(ax ** 2) / (2 * sigma ** 2))
    g2 = np.outer(g, g)
    return g2 / g2.sum()


SHARPEN = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float64)
LAPLACIAN = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = SOBEL_X.T.copy()
EMBOSS = np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], dtype=np.float64)


def median_filter(img, k: int, padding: str):
    """手刻中值濾波（非線性，對椒鹽雜訊特別有效）。"""
    ph = k // 2
    padded = pad_image(img, ph, ph, padding)
    if img.ndim == 2:
        win = np.lib.stride_tricks.sliding_window_view(padded, (k, k))
        return np.median(win, axis=(-2, -1)).astype(np.uint8)
    win = np.lib.stride_tricks.sliding_window_view(padded, (k, k), axis=(0, 1))
    return np.median(win, axis=(-2, -1)).astype(np.uint8)


def add_salt_pepper(img, amount: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    out = img.copy()
    m = rng.random(img.shape[:2])
    out[m < amount / 2] = 0
    out[m > 1 - amount / 2] = 255
    return out


def add_gaussian_noise(img, sigma: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    return clip_u8(img.astype(np.float64) + rng.normal(0, sigma, img.shape))


# ---------------------------------------------------------------------------
# ③ 直方圖
# ---------------------------------------------------------------------------

def histogram(gray):
    """手刻直方圖：統計每個灰階值出現次數。"""
    return np.bincount(gray.ravel(), minlength=256)


def equalize_hist(gray):
    """手刻直方圖等化：s_k = round( (L-1) · (CDF(k) - CDF_min) / (N - CDF_min) )"""
    h = histogram(gray)
    cdf = np.cumsum(h)
    cdf_min = cdf[np.nonzero(cdf)[0][0]]
    n = gray.size
    if n == cdf_min:  # 單一灰階的影像
        return gray.copy(), np.arange(256, dtype=np.uint8)
    lut = np.rint((cdf - cdf_min) / (n - cdf_min) * 255)
    lut = np.clip(lut, 0, 255).astype(np.uint8)
    return lut[gray], lut


def equalize_color(img):
    """彩色影像只對 Y（亮度）做等化，避免色偏。"""
    Y, U, V = rgb_to_yuv(img)
    y_eq, _ = equalize_hist(clip_u8(Y))
    return yuv_to_rgb(y_eq.astype(np.float64), U, V)


# ---------------------------------------------------------------------------
# ④ 幾何轉換：反向映射 + 內插
# ---------------------------------------------------------------------------

def affine_matrix(h, w, angle_deg, scale, tx, ty, shear):
    """以影像中心為原點：T = Translate · Center · Rotate·Scale·Shear · Center⁻¹（3×3 齊次座標）。"""
    cx, cy = (w - 1) / 2, (h - 1) / 2
    a = np.deg2rad(angle_deg)
    C = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], float)
    Ci = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], float)
    R = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]], float)
    S = np.array([[scale, 0, 0], [0, scale, 0], [0, 0, 1]], float)
    Sh = np.array([[1, shear, 0], [0, 1, 0], [0, 0, 1]], float)
    T = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], float)
    return T @ C @ R @ S @ Sh @ Ci


def warp_affine(img, M, interp: str):
    """手刻反向映射（backward mapping）：
    對輸出每個像素 (x', y')，用 M⁻¹ 求回原圖座標 (x, y)，再內插取值。
    這樣輸出不會有「洞」，這是不用正向映射的原因。
    """
    h, w = img.shape[:2]
    Minv = np.linalg.inv(M)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    src = Minv @ np.stack([xs.ravel(), ys.ravel(), np.ones(h * w)])
    sx, sy = src[0].reshape(h, w), src[1].reshape(h, w)
    f = img.astype(np.float64)
    if f.ndim == 2:
        f = f[..., None]
    if interp == "nearest":
        xi, yi = np.rint(sx).astype(int), np.rint(sy).astype(int)
        valid = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        out = np.zeros_like(f)
        out[valid] = f[yi[valid], xi[valid]]
    else:  # bilinear
        x0, y0 = np.floor(sx).astype(int), np.floor(sy).astype(int)
        dx, dy = sx - x0, sy - y0
        valid = (x0 >= 0) & (x0 < w - 1) & (y0 >= 0) & (y0 < h - 1)
        x0c, y0c = np.clip(x0, 0, w - 2), np.clip(y0, 0, h - 2)
        Ia = f[y0c, x0c]
        Ib = f[y0c, x0c + 1]
        Ic = f[y0c + 1, x0c]
        Id = f[y0c + 1, x0c + 1]
        dx, dy = dx[..., None], dy[..., None]
        out = (Ia * (1 - dx) * (1 - dy) + Ib * dx * (1 - dy)
               + Ic * (1 - dx) * dy + Id * dx * dy)
        out[~valid] = 0
    out = clip_u8(out)
    return out[..., 0] if img.ndim == 2 else out


def builtin_warp(img, M, interp: str):
    h, w = img.shape[:2]
    flag = cv2.INTER_NEAREST if interp == "nearest" else cv2.INTER_LINEAR
    return cv2.warpAffine(img, M[:2], (w, h), flags=flag,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


# ---------------------------------------------------------------------------
# ⑤ 品質評估：MSE / PSNR / SSIM
# ---------------------------------------------------------------------------

def mse(a, b):
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def psnr(a, b, peak: float = 255.0):
    """PSNR = 10·log10( MAX² / MSE )，單位 dB；完全相同時回傳 inf。"""
    m = mse(a, b)
    return float("inf") if m == 0 else 10 * np.log10(peak ** 2 / m)


def ssim(a, b, return_map: bool = False):
    """SSIM（Wang et al., 2004），11×11 高斯視窗 σ=1.5，K1=0.01、K2=0.03。
    SSIM = [(2μxμy + C1)(2σxy + C2)] / [(μx² + μy² + C1)(σx² + σy² + C2)]
    彩色影像轉灰階後計算。
    """
    x = to_gray(a).astype(np.float64)
    y = to_gray(b).astype(np.float64)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda z: cv2.GaussianBlur(z, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)
    mx, my = blur(x), blur(y)
    sxx = blur(x * x) - mx * mx
    syy = blur(y * y) - my * my
    sxy = blur(x * y) - mx * my
    smap = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (sxx + syy + C2))
    val = float(smap.mean())
    return (val, smap) if return_map else val


def diff_image(a, b, gain: float = 4.0):
    """差異圖：128 + gain·(b − a)；灰色代表沒有差異（同 VCDemo 的 Subtract Images）。"""
    d = to_gray(b).astype(np.float64) - to_gray(a).astype(np.float64)
    return clip_u8(128 + gain * d)


# ---------------------------------------------------------------------------
# ⑥ 壓縮實驗室：量化、降取樣、DCT / JPEG
# ---------------------------------------------------------------------------

def pcm_quantize(gray, bits: int, dither: bool = False, seed: int = 0):
    """均勻量化成 2^bits 個階層（VCDemo 的 PCM 模組）。
    抖動（dithering）：量化前加 ±Δ/2 的均勻雜訊、還原後再減掉，減輕假輪廓。"""
    L = 2 ** bits
    step = 256 / L
    f = gray.astype(np.float64)
    noise = 0
    if dither:
        rng = np.random.default_rng(seed)
        noise = rng.uniform(-step / 2, step / 2, gray.shape)
    q = np.floor((f + noise) / step)
    q = np.clip(q, 0, L - 1)
    # 還原為整數區間 [qΔ, qΔ+Δ−1] 的中點；Δ=1（8 bits）時剛好無失真
    rec = q * step + (step - 1) / 2 - noise
    return clip_u8(rec)


def subsample(gray, factor: int, antialias: bool):
    """降取樣 → 再以像素複製放大回原尺寸（VCDemo SS 模組）。
    antialias=True 時先用高斯低通濾波，抑制 aliasing。"""
    f = gray
    if antialias:
        sigma = 0.5 * factor
        k = int(2 * round(3 * sigma) + 1)
        f = cv2.GaussianBlur(gray, (k, k), sigma)
    small = f[::factor, ::factor]
    big = np.repeat(np.repeat(small, factor, axis=0), factor, axis=1)
    return small, big[: gray.shape[0], : gray.shape[1]]


def spectrum(gray):
    """log 振幅頻譜 log(1+|F(u,v)|)，零頻移到中央，先乘 Hann 窗減少洩漏。"""
    h, w = gray.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    F = np.fft.fftshift(np.fft.fft2(gray.astype(np.float64) * win))
    mag = np.log1p(np.abs(F))
    return clip_u8(mag / mag.max() * 255)


def dct_matrix(N: int = 8):
    """N×N DCT-II 正交矩陣：C[k,n] = α(k)·cos[(2n+1)kπ / 2N]"""
    C = np.zeros((N, N))
    for k in range(N):
        a = np.sqrt(1 / N) if k == 0 else np.sqrt(2 / N)
        for n in range(N):
            C[k, n] = a * np.cos((2 * n + 1) * k * np.pi / (2 * N))
    return C


JPEG_LUMA_Q = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99],
], dtype=np.float64)


def quality_to_table(quality: int):
    """IJG（libjpeg）的品質因子換算：Q<50 → 5000/Q，Q≥50 → 200−2Q。"""
    q = max(1, min(100, int(quality)))
    s = 5000 / q if q < 50 else 200 - 2 * q
    t = np.floor((JPEG_LUMA_Q * s + 50) / 100)
    return np.clip(t, 1, 255)


def crop_to_multiple(gray, N: int = 8):
    h, w = gray.shape
    return gray[: h - h % N, : w - w % N]


def blockwise_dct(gray, N: int = 8):
    """把影像切成 N×N 區塊，每塊做 2-D DCT：F = C · (f − 128) · Cᵀ"""
    C = dct_matrix(N)
    g = crop_to_multiple(gray, N).astype(np.float64) - 128
    h, w = g.shape
    blocks = g.reshape(h // N, N, w // N, N).transpose(0, 2, 1, 3)
    coef = C @ blocks @ C.T
    return coef, C


def merge_blocks(blocks):
    bh, bw, N, _ = blocks.shape
    return blocks.transpose(0, 2, 1, 3).reshape(bh * N, bw * N)


def dct_compress(gray, quality: int, keep: int | None = None):
    """簡化版 JPEG（亮度）：8×8 DCT → 以品質表量化 → 反量化 → IDCT。
    keep：只保留左上角 keep×keep 個低頻係數（觀察高頻捨棄的效果）。
    回傳 (重建影像, 量化後係數, 估計 bpp)。bpp 用量化係數的熵估計。"""
    coef, C = blockwise_dct(gray, 8)
    Qt = quality_to_table(quality)
    q = np.rint(coef / Qt)
    if keep is not None and keep < 8:
        mask = np.zeros((8, 8))
        mask[:keep, :keep] = 1
        q = q * mask
    rec_blocks = C.T @ (q * Qt) @ C
    rec = clip_u8(merge_blocks(rec_blocks) + 128)
    # 熵估計：把每個係數位置 (u,v) 視為一個訊源，平均每像素需要的位元
    bits = 0.0
    for u in range(8):
        for v in range(8):
            vals, cnt = np.unique(q[:, :, u, v], return_counts=True)
            p = cnt / cnt.sum()
            bits += -(p * np.log2(p)).sum()
    bpp = bits / 64
    return rec, q, bpp


def dct_coef_image(q_or_coef):
    """把各區塊的 DCT 係數排回空間位置，log 縮放後顯示（同 VCDemo 的 DCT Blocks 顯示）。"""
    m = merge_blocks(np.abs(q_or_coef))
    m = np.log1p(m)
    return clip_u8(m / (m.max() + 1e-9) * 255)


def real_jpeg(gray, quality: int):
    """用 OpenCV 真正編碼成 JPEG 檔：回傳 (解碼影像, 檔案位元組數, bpp)。"""
    ok, buf = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG 編碼失敗")
    dec = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    nbytes = int(buf.size)
    return dec, nbytes, nbytes * 8 / gray.size
