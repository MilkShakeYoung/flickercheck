# FlickerCheck

把 iPhone 变成一台经过标定的频闪测量仪：拍一张 RAW 照片，输出光源的调制频率 f 与波动深度 Mod%，并按 IEEE 1789 与 GB/T 9473—2022 给出判定。

**核心原理**：CMOS 卷帘快门逐行错位曝光——一帧图像的行方向就是一条时间序列，行间隔 t_row（约 5–15 μs）即采样间隔，等效采样率 70–200 kHz。用市电灯的 100 Hz 光纹波（电网锁定、免费、全国一致）自标定 t_row，此后照片上的条纹周期即可换算为频率。

> 方法学一句话：将卷帘快门视为一台无外部触发的线阵相机，以市电光纹波为参考时钟完成 line rate 自标定。

## 项目状态

| 阶段 | Work Package | 状态 |
|---|---|---|
| A 物理验证 | WP1 t_row 标定与恒定性检验（V1-V4） | **进行中**（采集协议 v2.0） |
| A | WP2 噪声底与 Go/No-Go（<3% 闸门） | 待 Dyson 数据 |
| A | WP3 分析算法定稿（Python 冻结版） | 框架已建，待数据定稿 |
| B 核心开发 | WP4 采集引擎（AVFoundation RAW） | — |
| B | WP5 分析引擎移植（Swift/vDSP，与 Python 对拍） | — |
| B | WP6 标定模块（机型表 + 市电灯自标定向导） | — |
| B | WP7 结果 UI（判定图 + 边界声明） | — |
| C 产品化 | WP8 240fps 鬼影演示 | — |
| C | WP9 阴性防护（假阳性拦截） | — |
| C | WP10 App Store 提交 | — |

## 仓库结构

```
flickercheck/
├── docs/
│   ├── protocols/        # 采集协议（v2.0 为当前执行版）
│   └── specs/            # 实验设计、WP 分解、产品定义
├── analysis/
│   ├── flicker_core/     # Python 参考实现（WP5 的移植规格书，冻结后不改算法）
│   └── notebooks/        # 探索性分析
├── data/
│   ├── samples/          # 入库的代表性样本（含假阳性对照）
│   └── captures/         # 采集数据（DNG，默认不入库，见 .gitignore）
│       ├── 01_mains_calib/   # WP1 市电灯标定组
│       ├── 02_robustness/    # 距离/构图鲁棒性组
│       ├── 03_dyson/         # WP2 噪声底 + 调光扫描
│       └── 04_controls/      # 阴性对照
├── results/
│   ├── calibration/      # t_row 标定结果与检验报告
│   └── figures/          # 图
└── app/                  # iOS app（阶段 B 开始）
```

## 快速开始（分析侧）

```bash
pip install rawpy exifread numpy matplotlib
python -m analysis.flicker_core.cli data/samples/IMG_2953_false_positive_control.DNG
```

## 关键设计约束（写给未来的自己和 Claude Code）

1. **锁定拍摄配置**：1x 主摄、全分辨率 Bayer DNG、快门最短档、ISO 手动。t_row 是配置的函数——换配置 = 换仪器。
2. **数值算法以 Python 参考实现为准**。Swift 移植（WP5）验收标准是与 Python 对拍一致（f 差 <0.5%，Mod 差 <1 个百分点），不得自行"改进"算法。
3. **诚实边界**：本方法能抓出有问题的灯，不能证明一盏灯没有问题（>8 kHz 超出快门 sinc 可测域）。这句话进 app 结果页。
4. **假阳性防护**：空间纹理会伪装成时域调制（见 data/samples 的对照样本）。任何分析前必须确认对准均匀发光面。

## 电网频率备忘

- 中国全境 / 日本关东（东京）：50 Hz → 光纹波 **100 Hz**
- 日本关西（大阪/京都）：60 Hz → 光纹波 **120 Hz**
- 电车/地铁车厢：DC + 车载逆变器，**不在电网上**，不可作标定源

## License

TBD（建议：分析代码 MIT，app 闭源）
