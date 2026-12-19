# 正文新增统计观察的证据记录

复核使用现有的冻结路径、训练统计矩和 WTA 汇总。下述现象的分析范围随各自的训练或评价划分。

| 正文位置 | 主张与复核结果 | 归档及检查 |
| --- | --- | --- |
| §3.1，Fig. 1 | Proposed 面板为全 15 对 M1 训练下的前 16 个比较。 | `reproduction/selection_paths.json` 中 `M2/fold_M1_all` 的完整冻结路径，使用 `evidence/proposed_order_all15.csv` 与统计档案内的候选比较端点逐项核对。图件来自第二轮的直线候选。 |
| §5.2，Fig. 3 | 九个竞争类别内的 82,620 个非对角相关系数均为正，最小值为 0.359109。局部与远距离类别等权平均值分别为 0.689711 和 0.637645。 | `evidence/margin_joint_statistics.npz` 的 `correlation` 与 `clustered_order`，使用严格上三角重算。`evidence/stratum_summary.csv` 和 `evidence/density_by_bin.csv` 提供按类别的汇总与密度。 |
| §5.2，Fig. 4 | K=64 时两组的交叉项比例约为 97.70% 和 97.52%。K=32、64、136 时局部总方差为 0.013051、0.013197、0.013173，远距离为 0.017739、0.018951、0.021286。 | `evidence/path_statistics_proposed.csv` 与 `evidence/variance_by_competition.csv`。在全部 136 个长度上复核个体方差与交叉项之和。局部用式 (26) 的六项权重，远距离用三个类别的等权平均。各项均除以 (81K)²。 |
| §5.2，Fig. 5(a) | K=16 至 136，局部 +1 的归一化均值从 0.076730 降到 0.066188，方差从 0.008411 降到 0.007231，Cantelli 评分从 0.588229 升到 0.622709。 | `evidence/path_statistics_proposed.csv` 的 `local_+1` 分层。平方后的均值相对降幅大于方差，故评分升高。 |
| §5.2，Fig. 5(b) | K=16 至 136，远距离 [33, 255] 的归一化均值从 0.125231 降到 0.121118，方差从 0.016339 升到 0.020412，评分从 0.510254 升到 0.581843。 | 同一归档的 `distant_33_255` 分层。源图及配色核验来自 `figure4_unified_colormap_20261209/recommended/`。 |
| §5.2，Fig. 6(f) | M1、M2、KITTI 训练评分最低长度分别为 12、11、15。 | 对 12 个 M1 划分、1 个供 M2 使用的全 M1 拟合和 5 个 KITTI 折，用冻结路径与每折的 λ 核对 `evidence/joint_scores_by_fold.csv`，重算 `evidence/joint_scores_by_dataset.csv`。M1 折等权，KITTI 按有效像素数加权，权重及冻结哈希见 `evidence/fold_weights_and_identity.csv`。 |
| §5.2，Fig. 6(a)–(e) | M1 Bad3、M2 Bad3 和 KITTI D1-all 最低长度分别为 72、37、46，M1 和 M2 EPE 最低长度为 34、30。 | `data/wta_scores.csv` 中的 Proposed 全长结果与 Full136 参考。测试和训练的最低点分别定位。 |

理论公式中的概率界以分层分布的矩为条件。训练轨迹与联合评分使用冻结的经验矩，正文以训练代理评分描述这些结果。两条轨迹展示具体类别，联合评分使用完整的分层权重。


## §5.5 / Supplementary S6 — Candidate-set sampling sensitivity

- Five candidate sets are represented (original plus `sample1`--`sample4`), each with a distinct SHA-256 fingerprint in `data/candidate_set_sampling/per_scene.csv.gz`.
- The scene-level evaluation-support fingerprint, fold assignment, family assignment and valid-pixel count remain constant for each scene across candidate sets.
- Scene-level reaggregation using the manuscript's M1 family-equal, M2 scene-equal and KITTI pooled-pixel rules reproduces all 4,425 records in `per_seed_dataset.csv` to numerical precision (maximum absolute difference approximately 1.5e-14).
- Recomputed paired decreases reproduce the 525 entries in `paired_decrease_by_candidate.csv` (maximum absolute difference approximately 7.1e-15). Across-candidate means and sample SDs also reproduce the supplied summary.
- Proposed beats the corresponding Full136 in all five sets for all five dataset--metric pairs at K=24--96. At K=16 the counts are metric-dependent; at K=8 there is no consistent advantage. Proposed beats Diagonal covariance and the 20-permutation Random mean in all 35 metric--length combinations within each set.
- The plotted bands are ±1 sample SD across five candidate sets, not confidence intervals.
- The five ordered pair lists and RNG seeds are in `reproduction/candidate_sets.json`. Regeneration reproduced all five fingerprints in the results.
