# 论文 v8 统一实验代码

实现日期：2026-10-31。对应用户提供的main.tex第4、5章及项目根目录《论文对应实验设计_20261031.md》。这是新的统一重跑代码，不修改历史实验或把旧分数改名纳入新表。

## 已实现范围

- C=Rule M Full-cov，D=同样本/同λ的Diagonal，A=Local Full-cov，B=Uniform-far Full-cov，GACT五种子，Full136。
- 每折固定K_ref，仅挖一次远距负例、计算一次λ；一次生成完整136条边路径。C扫描全部整数K1–136，其余方法七档；Full136一次。
- M1严格12家族LOFO；M2仅M1全部15对训练；KITTI显式200场景五折映射，每折160训练/40测试。不隐式生成新随机折。
- 训练文件/数据/代码哈希绑定、GA断点续训、训练冻结后评测、逐场景评测恢复。
- 固定评测支持集；KITTI全有效GT计数，不裁ROI。保存每场景每K每seed预测与原始指标。
- 完整性及实际路径/掩码检查，四表CSV/LaTeX、全K曲线、家族协方差差值图、逐预算配对bootstrap描述性区间。

不包含AutoPrune、反向删边、自动K或粗细筛。Table 4使用测试GT，是事后诊断。

## 环境与测试

在项目根目录执行。当前本机可用解释器为 `D:/Anaconda/python.exe`；以下PowerShell命令均使用它。

```powershell
& 'D:/Anaconda/python.exe' -m unittest discover -s paper_unified/tests -v
& 'D:/Anaconda/python.exe' -m paper_unified --help
```

依赖见requirements.txt。测试使用模拟矩与模拟图像；降低GA预算的测试不是论文实验。真实图像工程检查记录见verification_real_m1.json；其内容也不是论文精度结果。

## 配置与冻结

`config.local.DRAFT.json`已填入本地M1/M2路径、场景和建议参数。仍是DRAFT，当前没有自动冻结或启动正式运行。

重新创建配置（目标文件须不存在）：

```powershell
& 'D:/Anaconda/python.exe' -m paper_unified configure-local --project . --out paper_unified/config.new.DRAFT.json
```

若加入KITTI，必须给训练目录（下含image_2、image_3、disp_occ_0）和历史冻结折CSV（列scene,fold，ID如000000_10）：

```powershell
& 'D:/Anaconda/python.exe' -m paper_unified configure-local --project . --kitti-root 'D:/data/KITTI/training' --folds-csv 'D:/data/kitti_fold_assignment.csv' --out paper_unified/config.all.DRAFT.json
```

检查reference_k、anchors、dmax、GACT预算及种子、M2自制Q来源等设置。建议参数为K_ref64、512锚点/场景、GA种群50、6000次适应度评估/预算/种子，五种子101/203/307/409/503。论文未定这些具体值；它们是显式可审查的实现配置，不能声称从正文唯一推导。

冻结会读取所有配置输入文件计算SHA256，保存代码快照哈希。它不训练、不计算测试分数：

```powershell
& 'D:/Anaconda/python.exe' -m paper_unified freeze --config paper_unified/config.local.DRAFT.json --out paper_unified/config.frozen.json
```

冻结输出拒绝覆盖；代码或配置变动会拒绝继续旧协议。正式变更应新建配置和运行目录。输入内容变化、GA检查点内容不符、旧缓存内容变化均报错。

本地配置只包含当前能定位的M1/M2，不能据此宣称KITTI或全三数据集实验已完成。

## 先做真实输入工程检查

无需冻结，不训练正式模型，读取真实图像/GT、检查8个锚点及小裁剪上增量/独立后端一致性：

```powershell
& 'D:/Anaconda/python.exe' -m paper_unified preflight --config paper_unified/config.local.DRAFT.json --dataset M1 --scene Adirondack --out paper_unified/verification_real_m1.json
```

该检查不能替代完整训练的一折预跑，也不验证全图运行时间或最终统计效果。

## 正式训练与评测

先训练一折，仅在训练完成后生成freeze.json。训练时不会载入留出图像的像素/GT，冻结配置中的留出文件哈希仅用于输入身份核验。

```powershell
& 'D:/Anaconda/python.exe' -m paper_unified train --config paper_unified/config.frozen.json --dataset M1 --fold 1 --out paper_unified/runs/M1/fold_1
& 'D:/Anaconda/python.exe' -m paper_unified evaluate --config paper_unified/config.frozen.json --dataset M1 --fold 1 --out paper_unified/runs/M1/fold_1 --smoke --scene-limit 1
```

注意：`--smoke`仅减少评测到C的K1/8/64/136与Full136，不减少训练。要做廉价工程检查先运行preflight。smoke输出保存在独立目录，不能被正式export默认收集。

一折完整评测：去掉`--smoke --scene-limit 1`。`run`等价于先train再evaluate。`--tile-rows 24`控制全K推断的工作内存；减少它不会改变数值结果，但可能变慢。

按折串行跑完整数据集，支持完成任务恢复：

```powershell
& 'D:/Anaconda/python.exe' -m paper_unified batch --config paper_unified/config.frozen.json --dataset M1 --out paper_unified/runs
& 'D:/Anaconda/python.exe' -m paper_unified batch --config paper_unified/config.frozen.json --dataset M2 --out paper_unified/runs
# 只有配置内含KITTI且输入核验通过时运行：
& 'D:/Anaconda/python.exe' -m paper_unified batch --config paper_unified/config.frozen.json --dataset KITTI --out paper_unified/runs
```

M2折名固定M1_all。五折KITTI的fold值来自输入CSV，不要求从0或1开始。异常会停止当前命令并保留已保存的训练检查点与完成场景；修复工程问题前先判断是否需要新协议版本。

## 导出、验收、产表

从相同冻结配置的全部运行目录收集。PowerShell示例：

```powershell
$paperRuns = @(Get-ChildItem paper_unified/runs -Filter freeze.json -Recurse | ForEach-Object { $_.Directory.FullName })
& 'D:/Anaconda/python.exe' -m paper_unified export --runs $paperRuns --out paper_unified/results/per_scene_metrics.csv
& 'D:/Anaconda/python.exe' -m paper_unified validate --config paper_unified/config.frozen.json --input paper_unified/results/per_scene_metrics.csv --runs $paperRuns --out paper_unified/results/validation_report.json
& 'D:/Anaconda/python.exe' -m paper_unified summarize --config paper_unified/config.frozen.json --input paper_unified/results/per_scene_metrics.csv --runs $paperRuns --out paper_unified/results/tables_and_figures
```

`ARTIFACT_PASS`要求完整覆盖配置内所有数据集和折，并读取实际训练产物检查掩码、路径、折、哈希；`--partial`只返回PARTIAL，不能作为正式完整通过。结构检查不代替独立官方评测核验和训练泄漏审查。

每场景正式193条记录：C136 + A/B/D各7 + GACT7×5 + Full136一次。全三数据集44,004条；M1/M2合计5,404条。预测文件默认保留，31,008条C全K记录对应的全图预测可能占用大量磁盘；预跑后估计空间，不先假定可承受。支持集和预测哈希用于复核，不在每条CSV重复保存图像。

## 关键实现约定与尚需的科学核验

1. **KITTI边界**：原后端只预测严格7像素内区。本实现为KITTI左右灰度图先reflect填充7像素，再使用同一个严格内区WTA并裁回原图，提供所有像素的有限预测。搜索仍限制原右图中心合法（0≤d≤x）。训练锚点继续用严格内部样本；边界处推断竞争覆盖更广。此策略不依赖GT，但不是KITTI devkit的缺失视差插值。因为输出稠密，不需要devkit补洞。论文应明确这项原本未说明的图像边界约定；不声称已与官方C++完整评测器逐像素对照。
2. **KITTI度量来源**：[官方Stereo 2015说明](https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=stereo)，2026-10-31核对。代码坏点判断为abs_error>3且abs_error>0.05×GT，all支持为所有GT>0像素，最终池化计数。当前未在真实KITTI数据上执行新流程，阈值边界测试和模拟全支持检查不能替代真实数据验收。
3. **M1/M2支持**：继承项目Omega_all：有限GT、np.rint视差合法、严格7像素内区、GT对应右图中心可达；M2缺少nocc时不伪造非遮挡指标，主表只用all。这是自定义Q尺度评测，不是排行榜。
4. **λ与风险**：λ分母零立即报错；某远距组样本不足2也报错。m≤0风险为1，方差数值负值截断为0，沿用核实现。没有测试侧调λ。
5. **训练权重**：拼接有效训练锚点估计总体矩，不冒称训练时家族等权；M1最终汇总才是家族等权。
6. **统计**：GACT逐场景先五种子平均。M1家族、M2场景、KITTI场景成对bootstrap；KITTI每次重采样重新池化。区间为逐比较描述性区间，不是同时置信带；训练折重叠带来的重训练不确定性没有被该bootstrap覆盖。
7. **计时**：冻结文件保存准备、路径和GA时间；评测保存C整批前缀时间与其他掩码独立推断时间。不能用“整批C时间/136”冒充独立单K延迟，也不能拿它和另一个方法单K延迟直接比较。论文若要正式速度比较，仍须在相同设备上单独重复计时，不从这里制造速度结论。
8. **性能与资源**：全K推断使用逐边9×9代价增量，逐行块保留最小代价；每场景自动抽查最小K及K136与独立packed后端完全一致。当前是可审计CPU参考实现，不承诺GPU速度。GACT训练拼接所有fit锚点成本，KITTI160场景512锚点时uint8成本约2.7GiB，拼接瞬时峰值更高；需要先测内存再启动正式任务。

## 依赖快照来源

vendor/core.py复制自e8_20261024/e8/core.py；vendor/ga.py复制自middlebury_rulem/ga_reuse.py；vendor/mb_io.py复制自middlebury_rulem/mb_io.py。原文件不修改。新流程不导入历史train_family.py，避免其按K重复挖负例及旧目录导入依赖。
