# Work Packages

```
阶段A 物理验证              WP1 → WP2 → WP3      ← Go/No-Go 闸门
阶段B 核心开发(Claude Code)  WP4 → WP5 → WP6 → WP7
阶段C 产品化与上架           WP8 → WP9 → WP10
```

## 阶段 A · 物理验证

### WP1 t_row 标定与恒定性检验
- 输入：协议 v2.0 数据（市电灯 ×2-3盏 ×5帧 + 鲁棒性组）
- 产出：t_row 定值 + V1-V4 检验报告（results/calibration/）
- 验收：跨帧/跨灯/跨地相对差 <2%

### WP2 噪声底与 Go/No-Go
- 输入：Dyson 全亮 10帧 + ISO 阶梯
- 产出：最小可检测 Mod%
- **闸门**：<3% 定量成立 / 3-5% 降级筛查 / >5% 重新评估

### WP3 分析算法定稿
- 产出：冻结版 flicker_core（本仓库 analysis/flicker_core/）+ 真值测试对
- 验收：已知光源 f 误差<2%、Mod 相对误差<20%、分类正确
- 冻结后不改算法——它是 WP5 的移植规格书

## 阶段 B · 核心开发（Claude Code）

### WP4 采集引擎（Swift/AVFoundation）
- 锁配置 RAW 采集：1x主摄、setExposureModeCustom(最短快门, ISO锁定)、Bayer DNG、禁HDR、连拍5帧
- 验收：采出 DNG 在分析管线中与 Halide 手拍结果一致
- 硬规格：EXIF 必须 6.765mm/f1.78；拒绝自动切镜头

### WP5 分析引擎移植（Swift/vDSP）
- 逐函数翻译 flicker_core，全本地
- **验收（硬判据）**：同批 DNG，Swift 与 Python 对拍——f 差<0.5%、Mod 差<1个百分点
- 铁律：不得自行改进算法；不一致以对拍为准修 Swift

### WP6 标定模块
- 内置机型 t_row 表（首行=16 Pro）+ 市电灯自标定向导
- 验收：自标定结果与 WP1 定值差 <2%

### WP7 结果 UI（SwiftUI）
- (f, Mod%) 打点 IEEE 1789 分区图 + GB/T 9473 限值线；调光扫描轨迹模式
- 必含"能抓坏的、证不了好的"边界声明页
- 验收：非专业用户 30 秒看懂

## 阶段 C · 产品化

### WP8 240fps 鬼影演示
- 慢动作采集 + 回放（phantom array 可视化），独立模块可并行

### WP9 阴性防护
- 场景假阳性拦截（IMG_2953 类）、屏幕警告、饱和/欠曝警告、置信度输出
- 验收：三类对照（纹理/屏幕/暗场）全部正确拦截或警告

### WP10 App Store 提交
- 隐私清单（零数据收集=卖点）、中英日、截图主视觉=调光轨迹图
- 文案避开医疗宣称（"光源频闪测量"，非"护眼诊断"）
- 复用 UVI·eye 已趟通的上架流程

## 给 Claude Code 的交付包格式（每个 WP）

1. 规格：输入/输出/验收标准（本文件对应段落）
2. 参考实现：WP5→flicker_core；WP4→采集参数表；WP7→判定真值表
3. 测试资产：真实 DNG + 期望输出（写完先对拍）
4. 铁律入 prompt："数值算法以 Python 参考实现为准，不一致以对拍修 Swift"
