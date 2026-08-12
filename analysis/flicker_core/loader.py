"""DNG 读取与绿通道提取。

锁定配置假设：iPhone 16 Pro 主摄（6.765mm f/1.78）、全分辨率 Bayer DNG。
所有下游分析依赖此配置下标定的 t_row —— 换配置即换仪器。
"""
from dataclasses import dataclass

import exifread
import numpy as np
import rawpy

# 锁定配置的验收指纹（WP4 采集引擎同样要满足）
EXPECTED_LENS_SUBSTR = "6.765mm f/1.78"
EXPECTED_SHAPE = (3024, 4032)


@dataclass
class Frame:
    """一帧已预处理的测量数据。"""

    green: np.ndarray          # 绿通道，NaN 表示非 G 像素位；已减黑电平
    exposure_s: float          # 快门真值（秒），用于 sinc 修正
    iso: int
    lens: str
    black_level: float
    white_level: int
    path: str

    @property
    def usable_range(self) -> float:
        return self.white_level - self.black_level


class ConfigMismatch(RuntimeError):
    """镜头/分辨率与锁定配置不符——数据作废信号。"""


def load_frame(path: str, strict: bool = True) -> Frame:
    """读取 DNG，减黑电平，提取绿通道（G1+G2 两个 Bayer 位）。

    strict=True 时校验镜头指纹与分辨率，不符即抛 ConfigMismatch。
    """
    with open(path, "rb") as f:
        tags = exifread.process_file(f, details=False)

    lens = str(tags.get("EXIF LensModel", ""))
    exp = tags.get("EXIF ExposureTime")
    exposure_s = float(eval(str(exp))) if exp else float("nan")  # "1/8130" -> float
    iso_tag = tags.get("EXIF ISOSpeedRatings")
    iso = int(str(iso_tag)) if iso_tag else -1

    raw = rawpy.imread(path)
    bayer = raw.raw_image_visible.astype(np.float64)
    black = float(np.mean(raw.black_level_per_channel))
    white = int(raw.white_level)

    if strict:
        if EXPECTED_LENS_SUBSTR not in lens:
            raise ConfigMismatch(f"镜头不符: {lens!r}（要求主摄 {EXPECTED_LENS_SUBSTR}）")
        if bayer.shape != EXPECTED_SHAPE:
            raise ConfigMismatch(f"分辨率不符: {bayer.shape}（要求 {EXPECTED_SHAPE}）")

    bayer -= black
    colors = raw.raw_colors_visible  # 0=R,1=G,2=B,3=G2（RGBG）
    green = np.where((colors == 1) | (colors == 3), bayer, np.nan)

    return Frame(
        green=green,
        exposure_s=exposure_s,
        iso=iso,
        lens=lens,
        black_level=black,
        white_level=white,
        path=path,
    )


def saturation_fraction(frame: Frame, margin: int = 8) -> float:
    """接近满量程的像素占比。>0 需在报告中警示（削顶会低估 Mod）。"""
    thr = frame.usable_range - margin
    return float(np.nanmean(frame.green >= thr))
