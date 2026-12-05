# 阶段A：核心公平性与聚类归因裁定报告


> **终审必读：多重比较分辨率限制。** 本次预注册实现采用2000次重采样、双侧尾概率加一修正，最小可报告p值为2/2001≈0.0009995。A1和A2各包含100项检验，Holm首项门槛为0.0005，因而这两个家族在当前实现下数学上不可能通过0.05校正显著性，最小校正p约0.09995。这是本次统计设计的分辨率缺陷，不是模型效应为零的证据。J1、J2、J4已达到原文数值与未校正CI要求；表中的“正式未通过”保留冻结规则，但应解释为**校正确认受统计设计限制，不能据此否定公平性或物理结构效果**。不通过事后缩小家族、增加重采样或替换p值算法改写本轮确认性结论。将来验证需在读取新结果前另行预注册足够的p值分辨率及明确的主检验家族。

J3a未达原始增益条件，J6未满足完整模型最低MSE，二者不能归因于上述Holm分辨率限制。J3b仅按预注册点估计分支通过，故障平均收益的CI跨零，不应宣称显著优于硬聚类。J7所在A4家族有15项检验，可以通过校正，本次四项主要比较均通过。


已锁定单次测试 **58/58**。正式执行耗时 88.93 分钟；含实现、门禁、冒烟、统计及终审的总墙钟 104.04 分钟。保护目录完整性：True。

58个任务= A3 12 + A1 24 + A2新增18 + A4 4。A1/A2共有S4条目只引用一次。基础模型最多15轮，S4四轮重构及最多八轮联合训练；验证集早停属于预注册预算。

## 预注册裁定

| criterion | status | original_numeric_threshold | formal_pass | detail |
| --- | --- | --- | --- | --- |
| J1 | 未通过 | True | False | 四O2单元等权平均；MSE>3%，fault>8%，两项CI及Holm。 |
| J2 | 未通过 | True | False | 分别检验两类插补及已完成CTF；允许跳过项单列。 |
| J3a | 未通过 | False | False | 对Dense与精确等容量LowRank分别要求总体或故障指标优势，并纳入多重校正。 |
| J3b | 通过 | True | True | STE硬划分；平均精度优势为裁定分支，跨界变量全部展示。 |
| J4 | 未通过 | True | False | 两个66通道单元分别满足压缩、≤1%点估计非劣及站点配对margin优势；不宣称非劣置信区间检验。 |
| J5 | 通过 | True | True | A1/A2去重为四O2单元，健康通道平均退化≤1%。 |
| J6 | 未通过 | False | False | 两个组件各自平均相对MSE降幅>0，完整S3的等单元平均MSE严格最低。 |
| J7 | 通过 | True | True | 真实遮挡下两个基线×两个指标全部满足有利CI及Holm。 |


统计的gain为1−目标误差/基线误差，正值有利。汇总按单元等权，2000次配对循环移动块Bootstrap，块长384原始行步；原始CI及双侧Bootstrap尾概率均保留。显著性正式结论另外要求子任务家族Holm校正。Bootstrap反映固定训练模型下的时间/站点采样不确定性，不覆盖训练种子变异。

## A1：公平性与确认集

所有预测指标均在训练统计归一化空间计分，排除原生NaN。故障与健康掩码在各模型间一致。确认集使用另六站的自身训练段训练，并非开发六站模型直接迁移到新站；其历史未用于调参基于任务声明和现有仓库记录，不能证明完整读取历史。

### 开发集

| dataset | model | mse | mae | fault_mse | healthy_mse | train_seconds | test_seconds | peak_memory_mb | best_epoch | selected_stage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AQShunyi | S3_Base | 0.824644 | 0.538522 | 0.930539 | 0.790300 | 23.603828 | 5.909525 | 206.635254 | 3 | Base |
| AQShunyi | B2_DUET_MaskAug | 0.814533 | 0.559300 | 0.812772 | 0.815104 | 43.848236 | 6.046036 | 197.271484 | 14 | Base |
| AQShunyi | B3_Impute_Linear_DUET | 0.870939 | 0.557740 | 1.112594 | 0.792566 | 30.189997 | 5.923519 | 195.973633 | 8 | Base |
| AQShunyi | B3_Impute_CrossRidge_DUET | 0.738919 | 0.507577 | 0.641382 | 0.770552 | 18.129950 | 5.854139 | 197.348633 | 3 | Base |
| AQShunyi | ChannelTokenFormer | 0.801673 | 0.554384 | 0.830108 | 0.792451 | 20.371347 | 3.005872 | 187.664551 | 8 | Base |
| AQShunyi | S4_Cluster_Full | 0.704190 | 0.488842 | 0.597004 | 0.738952 | 46.355653 | 8.568796 | 381.036621 | 5 | Stage2 |
| Weather | S3_Base | 0.199540 | 0.236078 | 0.303161 | 0.166734 | 45.112843 | 4.583501 | 301.394531 | 15 | Base |
| Weather | B2_DUET_MaskAug | 0.256208 | 0.312268 | 0.372532 | 0.219381 | 14.638714 | 4.737133 | 284.253906 | 1 | Base |
| Weather | B3_Impute_Linear_DUET | 0.213365 | 0.250336 | 0.334127 | 0.175132 | 35.431840 | 5.049687 | 281.758301 | 15 | Base |
| Weather | B3_Impute_CrossRidge_DUET | 0.182477 | 0.232514 | 0.223924 | 0.169355 | 22.103014 | 5.095444 | 284.517578 | 5 | Base |
| Weather | ChannelTokenFormer | 0.236140 | 0.278472 | 0.441515 | 0.171119 | 35.169247 | 3.234116 | 348.685547 | 14 | Base |
| Weather | S4_Cluster_Full | 0.179368 | 0.221055 | 0.230472 | 0.163188 | 50.495926 | 7.504455 | 720.895020 | 2 | Stage1 |
| AQBeijing66 | S3_Base | 0.803597 | 0.506720 | 1.148832 | 0.687402 | 98.038394 | 3.544148 | 512.039551 | 12 | Base |
| AQBeijing66 | B2_DUET_MaskAug | 0.875593 | 0.544881 | 1.259556 | 0.746364 | 32.378675 | 3.564810 | 454.686523 | 1 | Base |
| AQBeijing66 | B3_Impute_Linear_DUET | 0.879620 | 0.534494 | 1.334142 | 0.726644 | 37.041912 | 3.438789 | 450.252930 | 3 | Base |
| AQBeijing66 | B3_Impute_CrossRidge_DUET | 0.744173 | 0.486689 | 0.804049 | 0.724020 | 39.021563 | 3.410213 | 461.240234 | 3 | Base |
| AQBeijing66 | ChannelTokenFormer | 0.813816 | 0.538864 | 0.998925 | 0.751514 | 109.351618 | 3.873776 | 933.269043 | 9 | Base |
| AQBeijing66 | S4_Cluster_Full | 0.698375 | 0.468465 | 0.736018 | 0.685706 | 149.346746 | 5.639815 | 1863.849609 | 4 | Stage1 |


### 确认集

| dataset | model | mse | mae | fault_mse | healthy_mse | train_seconds | test_seconds | peak_memory_mb | best_epoch | selected_stage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AQBeijing_Heldout66 | S3_Base | 0.856852 | 0.506104 | 1.212029 | 0.737666 | 112.602863 | 3.283599 | 512.046387 | 8 | Base |
| AQBeijing_Heldout66 | B2_DUET_MaskAug | 0.918731 | 0.541216 | 1.284847 | 0.795874 | 42.650695 | 3.385667 | 455.657227 | 1 | Base |
| AQBeijing_Heldout66 | B3_Impute_Linear_DUET | 1.038073 | 0.532161 | 1.855453 | 0.763787 | 87.809484 | 3.258794 | 450.780273 | 8 | Base |
| AQBeijing_Heldout66 | B3_Impute_CrossRidge_DUET | 0.809861 | 0.491461 | 0.942870 | 0.765227 | 46.843194 | 3.254803 | 459.805664 | 2 | Base |
| AQBeijing_Heldout66 | ChannelTokenFormer | 0.862154 | 0.536761 | 1.066800 | 0.793482 | 127.453613 | 3.592842 | 933.269043 | 8 | Base |
| AQBeijing_Heldout66 | S4_Cluster_Full | 0.753903 | 0.467661 | 0.804554 | 0.736907 | 199.650770 | 5.501109 | 1862.631348 | 4 | Stage1 |


## A2：七级归因消融

LowRank对照采用未归一化双线性全簇Softmax，保留完全相同的E/P维度、门控、留一聚合、16维表征及K组多尺度卷积，关闭结构先验。其名称表示稠密低秩瓶颈，不表示另行引入的独立N×N图。Hard使用STE；Random的冻结参数仍计入存储参数。

| dataset | model | mse | mae | fault_mse | healthy_mse | train_seconds | test_seconds | peak_memory_mb | best_epoch | selected_stage | total_relation_parameters | collaborator_parameters | temporal_parameters | total_model_parameters | trainable_model_parameters |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Weather | S4_Cluster_Full | 0.179368 | 0.221055 | 0.230472 | 0.163188 | 50.495926 | 7.504455 | 720.895020 | 2 | Stage1 | 917 | 32881 | 16464 | 4714092 | 4714092 |
| AQBeijing66 | S4_Cluster_Full | 0.698375 | 0.468465 | 0.736018 | 0.685706 | 149.346746 | 5.639815 | 1863.849609 | 4 | Stage1 | 2530 | 77112 | 25872 | 4758413 | 4758413 |
| AQBeijing_Heldout66 | S4_Cluster_Full | 0.753903 | 0.467661 | 0.804554 | 0.736907 | 199.650770 | 5.501109 | 1862.631348 | 4 | Stage1 | 2530 | 77112 | 25872 | 4758413 | 4758413 |
| Weather | A0_SlowBase_Only | 0.182836 | 0.223532 | 0.257842 | 0.159090 | 41.728113 | 4.864477 | 302.879883 | 10 | Stage2 | 0 | 21 | 0 | 4681232 | 4681232 |
| Weather | A1_LinearLOO | 0.176665 | 0.218303 | 0.231331 | 0.159358 | 41.562864 | 6.140587 | 367.961914 | 6 | Stage2 | 441 | 15941 | 0 | 4697152 | 4697152 |
| Weather | A2_Dense_Exact | 0.175780 | 0.217492 | 0.226289 | 0.159790 | 36.479843 | 6.217806 | 378.142090 | 5 | Stage2 | 462 | 15962 | 0 | 4697173 | 4697173 |
| Weather | A3_LowRank_PlusConv | 0.176480 | 0.218095 | 0.226314 | 0.160703 | 81.293443 | 6.706085 | 719.540039 | 5 | Stage2 | 917 | 32881 | 16464 | 4714092 | 4714092 |
| Weather | A4_Cluster_Hard | 0.177227 | 0.218332 | 0.233465 | 0.159422 | 95.087264 | 6.872950 | 721.244629 | 6 | Stage2 | 917 | 32881 | 16464 | 4714092 | 4714092 |
| Weather | A5_Cluster_Random | 0.177947 | 0.220548 | 0.235894 | 0.159601 | 81.266409 | 6.853306 | 719.468262 | 5 | Stage2 | 917 | 32881 | 16464 | 4714092 | 4713196 |
| AQBeijing66 | A0_SlowBase_Only | 0.712274 | 0.477487 | 0.809802 | 0.679449 | 38.178630 | 3.327557 | 514.041504 | 4 | Stage1 | 0 | 66 | 0 | 4681367 | 4681367 |
| AQBeijing66 | A1_LinearLOO | 0.696921 | 0.467942 | 0.737467 | 0.683275 | 64.733602 | 4.621712 | 653.838867 | 4 | Stage1 | 4356 | 53066 | 0 | 4734367 | 4734367 |
| AQBeijing66 | A2_Dense_Exact | 0.697162 | 0.468274 | 0.738579 | 0.683223 | 69.174977 | 4.687587 | 708.302734 | 4 | Stage1 | 4422 | 53132 | 0 | 4734433 | 4734433 |
| AQBeijing66 | A3_LowRank_PlusConv | 0.697278 | 0.468557 | 0.732546 | 0.685409 | 162.762985 | 5.401684 | 1862.227051 | 3 | Stage1 | 2530 | 77112 | 25872 | 4758413 | 4758413 |
| AQBeijing66 | A4_Cluster_Hard | 0.701121 | 0.469282 | 0.743334 | 0.686914 | 176.301835 | 5.502448 | 1863.429199 | 4 | Stage1 | 2530 | 77112 | 25872 | 4758413 | 4758413 |
| AQBeijing66 | A5_Cluster_Random | 0.698116 | 0.469119 | 0.740027 | 0.684010 | 174.593066 | 5.495519 | 1862.278809 | 4 | Stage1 | 2530 | 77112 | 25872 | 4758413 | 4755949 |
| AQBeijing_Heldout66 | A0_SlowBase_Only | 0.764637 | 0.477723 | 0.876557 | 0.727080 | 37.569858 | 3.339421 | 512.907227 | 4 | Stage1 | 0 | 66 | 0 | 4681367 | 4681367 |
| AQBeijing_Heldout66 | A1_LinearLOO | 0.754483 | 0.467905 | 0.810435 | 0.735708 | 64.072766 | 4.638825 | 653.320801 | 4 | Stage1 | 4356 | 53066 | 0 | 4734367 | 4734367 |
| AQBeijing_Heldout66 | A2_Dense_Exact | 0.753262 | 0.467839 | 0.809126 | 0.734515 | 68.466446 | 4.666043 | 708.891113 | 4 | Stage1 | 4422 | 53132 | 0 | 4734433 | 4734433 |
| AQBeijing_Heldout66 | A3_LowRank_PlusConv | 0.753519 | 0.467358 | 0.805479 | 0.736083 | 182.510736 | 5.352569 | 1862.617676 | 4 | Stage1 | 2530 | 77112 | 25872 | 4758413 | 4758413 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | 0.754716 | 0.469182 | 0.807713 | 0.736931 | 192.329632 | 5.737013 | 1862.372559 | 4 | Stage1 | 2530 | 77112 | 25872 | 4758413 | 4758413 |
| AQBeijing_Heldout66 | A5_Cluster_Random | 0.754264 | 0.468327 | 0.815443 | 0.733734 | 147.311591 | 5.472711 | 1862.460938 | 4 | Stage1 | 2530 | 77112 | 25872 | 4758413 | 4755949 |


### 逐步归因差值（描述性，不替代预注册比较）

| dataset | step | mse_relative_gain | fault_mse_relative_gain | healthy_mse_relative_gain |
| --- | --- | --- | --- | --- |
| Weather | S3_Base → A0_SlowBase_Only | 0.083710 | 0.149489 | 0.045845 |
| Weather | A0_SlowBase_Only → A1_LinearLOO | 0.033754 | 0.102818 | -0.001684 |
| Weather | A1_LinearLOO → A2_Dense_Exact | 0.005007 | 0.021798 | -0.002710 |
| Weather | A2_Dense_Exact → A3_LowRank_PlusConv | -0.003980 | -0.000111 | -0.005714 |
| Weather | A3_LowRank_PlusConv → S4_Cluster_Full | -0.016363 | -0.018376 | -0.015466 |
| AQBeijing66 | S3_Base → A0_SlowBase_Only | 0.113643 | 0.295109 | 0.011570 |
| AQBeijing66 | A0_SlowBase_Only → A1_LinearLOO | 0.021554 | 0.089324 | -0.005631 |
| AQBeijing66 | A1_LinearLOO → A2_Dense_Exact | -0.000346 | -0.001508 | 0.000077 |
| AQBeijing66 | A2_Dense_Exact → A3_LowRank_PlusConv | -0.000167 | 0.008169 | -0.003199 |
| AQBeijing66 | A3_LowRank_PlusConv → S4_Cluster_Full | -0.001573 | -0.004740 | -0.000434 |
| AQBeijing_Heldout66 | S3_Base → A0_SlowBase_Only | 0.107620 | 0.276786 | 0.014350 |
| AQBeijing_Heldout66 | A0_SlowBase_Only → A1_LinearLOO | 0.013279 | 0.075434 | -0.011866 |
| AQBeijing_Heldout66 | A1_LinearLOO → A2_Dense_Exact | 0.001619 | 0.001615 | 0.001621 |
| AQBeijing_Heldout66 | A2_Dense_Exact → A3_LowRank_PlusConv | -0.000342 | 0.004507 | -0.002134 |
| AQBeijing_Heldout66 | A3_LowRank_PlusConv → S4_Cluster_Full | -0.000510 | 0.001149 | -0.001120 |


### 物理耦合、RAIN门控与簇质量

| dataset | model | coupling_margin |
| --- | --- | --- |
| AQBeijing66 | S4_Cluster_Full | 0.397699 |
| AQBeijing66 | A4_Cluster_Hard | 0.489399 |
| AQBeijing66 | A5_Cluster_Random | 0.000060 |
| AQBeijing_Heldout66 | S4_Cluster_Full | 0.322764 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | 0.434070 |
| AQBeijing_Heldout66 | A5_Cluster_Random | 0.002047 |


| dataset | model | channel | g_gate |
| --- | --- | --- | --- |
| AQBeijing66 | S4_Cluster_Full | Aotizhongxin_RAIN | 0.954002 |
| AQBeijing66 | S4_Cluster_Full | Changping_RAIN | 0.224317 |
| AQBeijing66 | S4_Cluster_Full | Dongsi_RAIN | 0.713363 |
| AQBeijing66 | S4_Cluster_Full | Guanyuan_RAIN | 0.954684 |
| AQBeijing66 | S4_Cluster_Full | Shunyi_RAIN | 0.334785 |
| AQBeijing66 | S4_Cluster_Full | Wanliu_RAIN | 0.930267 |
| AQBeijing66 | A4_Cluster_Hard | Aotizhongxin_RAIN | 0.880136 |
| AQBeijing66 | A4_Cluster_Hard | Changping_RAIN | 0.205280 |
| AQBeijing66 | A4_Cluster_Hard | Dongsi_RAIN | 0.566398 |
| AQBeijing66 | A4_Cluster_Hard | Guanyuan_RAIN | 0.892543 |
| AQBeijing66 | A4_Cluster_Hard | Shunyi_RAIN | 0.279390 |
| AQBeijing66 | A4_Cluster_Hard | Wanliu_RAIN | 0.885012 |
| AQBeijing66 | A5_Cluster_Random | Aotizhongxin_RAIN | 0.909348 |
| AQBeijing66 | A5_Cluster_Random | Changping_RAIN | 0.207040 |
| AQBeijing66 | A5_Cluster_Random | Dongsi_RAIN | 0.607275 |
| AQBeijing66 | A5_Cluster_Random | Guanyuan_RAIN | 0.920682 |
| AQBeijing66 | A5_Cluster_Random | Shunyi_RAIN | 0.294169 |
| AQBeijing66 | A5_Cluster_Random | Wanliu_RAIN | 0.914419 |
| AQBeijing_Heldout66 | S4_Cluster_Full | Dingling_RAIN | 0.235493 |
| AQBeijing_Heldout66 | S4_Cluster_Full | Gucheng_RAIN | 0.321275 |
| AQBeijing_Heldout66 | S4_Cluster_Full | Huairou_RAIN | 0.219260 |
| AQBeijing_Heldout66 | S4_Cluster_Full | Nongzhanguan_RAIN | 0.956388 |
| AQBeijing_Heldout66 | S4_Cluster_Full | Tiantan_RAIN | 0.944754 |
| AQBeijing_Heldout66 | S4_Cluster_Full | Wanshouxigong_RAIN | 0.814298 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | Dingling_RAIN | 0.205434 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | Gucheng_RAIN | 0.312309 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | Huairou_RAIN | 0.157347 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | Nongzhanguan_RAIN | 0.873319 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | Tiantan_RAIN | 0.887215 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | Wanshouxigong_RAIN | 0.718823 |
| AQBeijing_Heldout66 | A5_Cluster_Random | Dingling_RAIN | 0.219696 |
| AQBeijing_Heldout66 | A5_Cluster_Random | Gucheng_RAIN | 0.302822 |
| AQBeijing_Heldout66 | A5_Cluster_Random | Huairou_RAIN | 0.175477 |
| AQBeijing_Heldout66 | A5_Cluster_Random | Nongzhanguan_RAIN | 0.922817 |
| AQBeijing_Heldout66 | A5_Cluster_Random | Tiantan_RAIN | 0.907606 |
| AQBeijing_Heldout66 | A5_Cluster_Random | Wanshouxigong_RAIN | 0.775255 |


| dataset | model | cluster | effective_mass |
| --- | --- | --- | --- |
| AQBeijing66 | S4_Cluster_Full | cluster_1 | 9.814949 |
| AQBeijing66 | S4_Cluster_Full | cluster_2 | 0.418079 |
| AQBeijing66 | S4_Cluster_Full | cluster_3 | 14.330898 |
| AQBeijing66 | S4_Cluster_Full | cluster_4 | 3.467385 |
| AQBeijing66 | S4_Cluster_Full | cluster_5 | 2.514192 |
| AQBeijing66 | S4_Cluster_Full | cluster_6 | 0.033261 |
| AQBeijing66 | S4_Cluster_Full | cluster_7 | 8.769577 |
| AQBeijing66 | S4_Cluster_Full | cluster_8 | 4.662260 |
| AQBeijing66 | S4_Cluster_Full | cluster_9 | 3.485736 |
| AQBeijing66 | S4_Cluster_Full | cluster_10 | 8.368522 |
| AQBeijing66 | S4_Cluster_Full | cluster_11 | 4.054841 |
| AQBeijing66 | A4_Cluster_Hard | cluster_1 | 9.232637 |
| AQBeijing66 | A4_Cluster_Hard | cluster_2 | 5.243496 |
| AQBeijing66 | A4_Cluster_Hard | cluster_3 | 10.343965 |
| AQBeijing66 | A4_Cluster_Hard | cluster_4 | 0.000000 |
| AQBeijing66 | A4_Cluster_Hard | cluster_5 | 1.895422 |
| AQBeijing66 | A4_Cluster_Hard | cluster_6 | 0.000000 |
| AQBeijing66 | A4_Cluster_Hard | cluster_7 | 8.470706 |
| AQBeijing66 | A4_Cluster_Hard | cluster_8 | 6.615102 |
| AQBeijing66 | A4_Cluster_Hard | cluster_9 | 7.813710 |
| AQBeijing66 | A4_Cluster_Hard | cluster_10 | 9.251477 |
| AQBeijing66 | A4_Cluster_Hard | cluster_11 | 0.000000 |
| AQBeijing66 | A5_Cluster_Random | cluster_1 | 5.525535 |
| AQBeijing66 | A5_Cluster_Random | cluster_2 | 4.773859 |
| AQBeijing66 | A5_Cluster_Random | cluster_3 | 7.355043 |
| AQBeijing66 | A5_Cluster_Random | cluster_4 | 5.160268 |
| AQBeijing66 | A5_Cluster_Random | cluster_5 | 4.100075 |
| AQBeijing66 | A5_Cluster_Random | cluster_6 | 6.356380 |
| AQBeijing66 | A5_Cluster_Random | cluster_7 | 4.341160 |
| AQBeijing66 | A5_Cluster_Random | cluster_8 | 3.489161 |
| AQBeijing66 | A5_Cluster_Random | cluster_9 | 5.315419 |
| AQBeijing66 | A5_Cluster_Random | cluster_10 | 6.332293 |
| AQBeijing66 | A5_Cluster_Random | cluster_11 | 7.187959 |
| AQBeijing_Heldout66 | S4_Cluster_Full | cluster_1 | 10.527090 |
| AQBeijing_Heldout66 | S4_Cluster_Full | cluster_2 | 1.444493 |
| AQBeijing_Heldout66 | S4_Cluster_Full | cluster_3 | 5.285199 |
| AQBeijing_Heldout66 | S4_Cluster_Full | cluster_4 | 2.713931 |
| AQBeijing_Heldout66 | S4_Cluster_Full | cluster_5 | 2.526700 |
| AQBeijing_Heldout66 | S4_Cluster_Full | cluster_6 | 0.515121 |
| AQBeijing_Heldout66 | S4_Cluster_Full | cluster_7 | 14.134096 |
| AQBeijing_Heldout66 | S4_Cluster_Full | cluster_8 | 0.895001 |
| AQBeijing_Heldout66 | S4_Cluster_Full | cluster_9 | 4.353335 |
| AQBeijing_Heldout66 | S4_Cluster_Full | cluster_10 | 7.627015 |
| AQBeijing_Heldout66 | S4_Cluster_Full | cluster_11 | 8.860243 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | cluster_1 | 9.923416 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | cluster_2 | 0.000000 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | cluster_3 | 7.554026 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | cluster_4 | 7.411930 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | cluster_5 | 5.892091 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | cluster_6 | 0.000000 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | cluster_7 | 7.658135 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | cluster_8 | 0.000000 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | cluster_9 | 5.446481 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | cluster_10 | 6.837416 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | cluster_11 | 6.803674 |
| AQBeijing_Heldout66 | A5_Cluster_Random | cluster_1 | 5.471440 |
| AQBeijing_Heldout66 | A5_Cluster_Random | cluster_2 | 4.763889 |
| AQBeijing_Heldout66 | A5_Cluster_Random | cluster_3 | 7.131001 |
| AQBeijing_Heldout66 | A5_Cluster_Random | cluster_4 | 4.945069 |
| AQBeijing_Heldout66 | A5_Cluster_Random | cluster_5 | 3.942490 |
| AQBeijing_Heldout66 | A5_Cluster_Random | cluster_6 | 6.171974 |
| AQBeijing_Heldout66 | A5_Cluster_Random | cluster_7 | 4.282147 |
| AQBeijing_Heldout66 | A5_Cluster_Random | cluster_8 | 3.305493 |
| AQBeijing_Heldout66 | A5_Cluster_Random | cluster_9 | 5.209291 |
| AQBeijing_Heldout66 | A5_Cluster_Random | cluster_10 | 6.580499 |
| AQBeijing_Heldout66 | A5_Cluster_Random | cluster_11 | 7.029104 |


站点Bootstrap按原始站点ID构建权重，排除所有同ID配对，包括有放回抽样产生的重复实例。只有一个唯一站点的样本拒绝并重抽；无效次数记录于统计表。跨站通道对没有被当成独立样本。

### DEWP与CO的归属（不作事后筛选）

| dataset | model | channel | g_gate | top_clusters |
| --- | --- | --- | --- | --- |
| AQBeijing66 | S4_Cluster_Full | Aotizhongxin_CO | 0.959676 | cluster_1:0.3590; cluster_10:0.3513; cluster_7:0.2897 |
| AQBeijing66 | S4_Cluster_Full | Aotizhongxin_DEWP | 0.937842 | cluster_3:0.6867; cluster_7:0.1783; cluster_11:0.1350 |
| AQBeijing66 | S4_Cluster_Full | Changping_CO | 0.870787 | cluster_7:0.6465; cluster_1:0.2028; cluster_11:0.1507 |
| AQBeijing66 | S4_Cluster_Full | Changping_DEWP | 0.944968 | cluster_3:0.5744; cluster_7:0.2269; cluster_11:0.1987 |
| AQBeijing66 | S4_Cluster_Full | Dongsi_CO | 0.956334 | cluster_1:0.3981; cluster_10:0.3826; cluster_7:0.2193 |
| AQBeijing66 | S4_Cluster_Full | Dongsi_DEWP | 0.929874 | cluster_3:0.8027; cluster_11:0.1055; cluster_7:0.0918 |
| AQBeijing66 | S4_Cluster_Full | Guanyuan_CO | 0.957203 | cluster_1:0.4644; cluster_10:0.4430; cluster_7:0.0925 |
| AQBeijing66 | S4_Cluster_Full | Guanyuan_DEWP | 0.937407 | cluster_3:0.8076; cluster_11:0.1664; cluster_7:0.0259 |
| AQBeijing66 | S4_Cluster_Full | Shunyi_CO | 0.885001 | cluster_1:0.5739; cluster_7:0.2367; cluster_10:0.1894 |
| AQBeijing66 | S4_Cluster_Full | Shunyi_DEWP | 0.944225 | cluster_3:0.7483; cluster_7:0.1546; cluster_11:0.0971 |
| AQBeijing66 | S4_Cluster_Full | Wanliu_CO | 0.957184 | cluster_10:0.4736; cluster_1:0.2892; cluster_7:0.2372 |
| AQBeijing66 | S4_Cluster_Full | Wanliu_DEWP | 0.936652 | cluster_3:0.8326; cluster_11:0.1368; cluster_7:0.0306 |
| AQBeijing66 | A4_Cluster_Hard | Aotizhongxin_CO | 0.946182 | cluster_7:1.0000; cluster_1:0.0000; cluster_2:0.0000 |
| AQBeijing66 | A4_Cluster_Hard | Aotizhongxin_DEWP | 0.931605 | cluster_2:1.0000; cluster_1:0.0000; cluster_3:0.0000 |
| AQBeijing66 | A4_Cluster_Hard | Changping_CO | 0.843327 | cluster_1:1.0000; cluster_2:0.0000; cluster_3:0.0000 |
| AQBeijing66 | A4_Cluster_Hard | Changping_DEWP | 0.936619 | cluster_2:1.0000; cluster_1:0.0000; cluster_3:0.0000 |
| AQBeijing66 | A4_Cluster_Hard | Dongsi_CO | 0.939558 | cluster_10:1.0000; cluster_1:0.0000; cluster_2:0.0000 |
| AQBeijing66 | A4_Cluster_Hard | Dongsi_DEWP | 0.936112 | cluster_2:1.0000; cluster_1:0.0000; cluster_3:0.0000 |
| AQBeijing66 | A4_Cluster_Hard | Guanyuan_CO | 0.944809 | cluster_7:1.0000; cluster_1:0.0000; cluster_2:0.0000 |
| AQBeijing66 | A4_Cluster_Hard | Guanyuan_DEWP | 0.935590 | cluster_2:1.0000; cluster_1:0.0000; cluster_3:0.0000 |
| AQBeijing66 | A4_Cluster_Hard | Shunyi_CO | 0.849421 | cluster_1:1.0000; cluster_2:0.0000; cluster_3:0.0000 |
| AQBeijing66 | A4_Cluster_Hard | Shunyi_DEWP | 0.937172 | cluster_2:1.0000; cluster_1:0.0000; cluster_3:0.0000 |
| AQBeijing66 | A4_Cluster_Hard | Wanliu_CO | 0.942616 | cluster_1:1.0000; cluster_2:0.0000; cluster_3:0.0000 |
| AQBeijing66 | A4_Cluster_Hard | Wanliu_DEWP | 0.933900 | cluster_7:1.0000; cluster_1:0.0000; cluster_2:0.0000 |
| AQBeijing66 | A5_Cluster_Random | Aotizhongxin_CO | 0.958715 | cluster_11:0.4082; cluster_6:0.2961; cluster_7:0.2957 |
| AQBeijing66 | A5_Cluster_Random | Aotizhongxin_DEWP | 0.953356 | cluster_3:0.6000; cluster_1:0.2071; cluster_11:0.1929 |
| AQBeijing66 | A5_Cluster_Random | Changping_CO | 0.867091 | cluster_7:0.3960; cluster_1:0.3144; cluster_10:0.2895 |
| AQBeijing66 | A5_Cluster_Random | Changping_DEWP | 0.953544 | cluster_11:0.4890; cluster_9:0.2828; cluster_4:0.2281 |
| AQBeijing66 | A5_Cluster_Random | Dongsi_CO | 0.954885 | cluster_4:0.8043; cluster_3:0.1221; cluster_10:0.0736 |
| AQBeijing66 | A5_Cluster_Random | Dongsi_DEWP | 0.946632 | cluster_8:0.3363; cluster_3:0.3337; cluster_9:0.3300 |
| AQBeijing66 | A5_Cluster_Random | Guanyuan_CO | 0.955432 | cluster_3:0.4636; cluster_1:0.4331; cluster_4:0.1033 |
| AQBeijing66 | A5_Cluster_Random | Guanyuan_DEWP | 0.949406 | cluster_2:0.4223; cluster_11:0.3680; cluster_8:0.2097 |
| AQBeijing66 | A5_Cluster_Random | Shunyi_CO | 0.899079 | cluster_5:0.4662; cluster_2:0.3787; cluster_6:0.1551 |
| AQBeijing66 | A5_Cluster_Random | Shunyi_DEWP | 0.956948 | cluster_10:0.6259; cluster_8:0.2071; cluster_6:0.1670 |
| AQBeijing66 | A5_Cluster_Random | Wanliu_CO | 0.960058 | cluster_1:0.5936; cluster_6:0.2155; cluster_10:0.1909 |
| AQBeijing66 | A5_Cluster_Random | Wanliu_DEWP | 0.949507 | cluster_9:0.3479; cluster_5:0.3340; cluster_11:0.3181 |
| AQBeijing_Heldout66 | S4_Cluster_Full | Dingling_CO | 0.877956 | cluster_1:0.4879; cluster_11:0.4476; cluster_8:0.0645 |
| AQBeijing_Heldout66 | S4_Cluster_Full | Dingling_DEWP | 0.935683 | cluster_7:0.6903; cluster_11:0.2326; cluster_9:0.0771 |
| AQBeijing_Heldout66 | S4_Cluster_Full | Gucheng_CO | 0.921650 | cluster_11:0.4293; cluster_1:0.3150; cluster_10:0.2557 |
| AQBeijing_Heldout66 | S4_Cluster_Full | Gucheng_DEWP | 0.948488 | cluster_7:0.6572; cluster_11:0.1832; cluster_1:0.1596 |
| AQBeijing_Heldout66 | S4_Cluster_Full | Huairou_CO | 0.878157 | cluster_1:0.5045; cluster_11:0.4752; cluster_10:0.0203 |
| AQBeijing_Heldout66 | S4_Cluster_Full | Huairou_DEWP | 0.933007 | cluster_7:0.8686; cluster_9:0.0704; cluster_11:0.0610 |
| AQBeijing_Heldout66 | S4_Cluster_Full | Nongzhanguan_CO | 0.957799 | cluster_10:0.4511; cluster_11:0.2996; cluster_1:0.2493 |
| AQBeijing_Heldout66 | S4_Cluster_Full | Nongzhanguan_DEWP | 0.947607 | cluster_7:0.7398; cluster_1:0.1558; cluster_11:0.1044 |
| AQBeijing_Heldout66 | S4_Cluster_Full | Tiantan_CO | 0.956090 | cluster_10:0.5727; cluster_11:0.3638; cluster_1:0.0635 |
| AQBeijing_Heldout66 | S4_Cluster_Full | Tiantan_DEWP | 0.941273 | cluster_7:0.8001; cluster_1:0.1218; cluster_11:0.0782 |
| AQBeijing_Heldout66 | S4_Cluster_Full | Wanshouxigong_CO | 0.960522 | cluster_10:0.5145; cluster_11:0.3418; cluster_1:0.1438 |
| AQBeijing_Heldout66 | S4_Cluster_Full | Wanshouxigong_DEWP | 0.943216 | cluster_7:0.8455; cluster_11:0.1123; cluster_5:0.0421 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | Dingling_CO | 0.841887 | cluster_1:1.0000; cluster_2:0.0000; cluster_3:0.0000 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | Dingling_DEWP | 0.921278 | cluster_1:1.0000; cluster_2:0.0000; cluster_3:0.0000 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | Gucheng_CO | 0.898469 | cluster_10:1.0000; cluster_1:0.0000; cluster_2:0.0000 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | Gucheng_DEWP | 0.923236 | cluster_1:1.0000; cluster_2:0.0000; cluster_3:0.0000 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | Huairou_CO | 0.826493 | cluster_11:1.0000; cluster_1:0.0000; cluster_2:0.0000 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | Huairou_DEWP | 0.913167 | cluster_11:1.0000; cluster_1:0.0000; cluster_2:0.0000 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | Nongzhanguan_CO | 0.943052 | cluster_11:1.0000; cluster_1:0.0000; cluster_2:0.0000 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | Nongzhanguan_DEWP | 0.922964 | cluster_5:1.0000; cluster_1:0.0000; cluster_2:0.0000 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | Tiantan_CO | 0.943802 | cluster_11:1.0000; cluster_1:0.0000; cluster_2:0.0000 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | Tiantan_DEWP | 0.923655 | cluster_11:1.0000; cluster_1:0.0000; cluster_2:0.0000 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | Wanshouxigong_CO | 0.943730 | cluster_11:1.0000; cluster_1:0.0000; cluster_2:0.0000 |
| AQBeijing_Heldout66 | A4_Cluster_Hard | Wanshouxigong_DEWP | 0.926293 | cluster_5:1.0000; cluster_1:0.0000; cluster_2:0.0000 |
| AQBeijing_Heldout66 | A5_Cluster_Random | Dingling_CO | 0.878116 | cluster_11:0.4082; cluster_6:0.2961; cluster_7:0.2957 |
| AQBeijing_Heldout66 | A5_Cluster_Random | Dingling_DEWP | 0.947431 | cluster_3:0.6000; cluster_1:0.2071; cluster_11:0.1929 |
| AQBeijing_Heldout66 | A5_Cluster_Random | Gucheng_CO | 0.922846 | cluster_7:0.3960; cluster_1:0.3144; cluster_10:0.2895 |
| AQBeijing_Heldout66 | A5_Cluster_Random | Gucheng_DEWP | 0.953378 | cluster_11:0.4890; cluster_9:0.2828; cluster_4:0.2281 |
| AQBeijing_Heldout66 | A5_Cluster_Random | Huairou_CO | 0.867843 | cluster_4:0.8043; cluster_3:0.1221; cluster_10:0.0736 |
| AQBeijing_Heldout66 | A5_Cluster_Random | Huairou_DEWP | 0.946895 | cluster_8:0.3363; cluster_3:0.3337; cluster_9:0.3300 |
| AQBeijing_Heldout66 | A5_Cluster_Random | Nongzhanguan_CO | 0.958414 | cluster_3:0.4636; cluster_1:0.4331; cluster_4:0.1033 |
| AQBeijing_Heldout66 | A5_Cluster_Random | Nongzhanguan_DEWP | 0.949913 | cluster_2:0.4223; cluster_11:0.3680; cluster_8:0.2097 |
| AQBeijing_Heldout66 | A5_Cluster_Random | Tiantan_CO | 0.957378 | cluster_5:0.4662; cluster_2:0.3787; cluster_6:0.1551 |
| AQBeijing_Heldout66 | A5_Cluster_Random | Tiantan_DEWP | 0.952769 | cluster_10:0.6259; cluster_8:0.2071; cluster_6:0.1670 |
| AQBeijing_Heldout66 | A5_Cluster_Random | Wanshouxigong_CO | 0.958641 | cluster_1:0.5936; cluster_6:0.2155; cluster_10:0.1909 |
| AQBeijing_Heldout66 | A5_Cluster_Random | Wanshouxigong_DEWP | 0.950411 | cluster_9:0.3479; cluster_5:0.3340; cluster_11:0.3181 |


## A3：第3章双组件消融

| dataset | model | mse | mae | fault_mse | healthy_mse | train_seconds | test_seconds | peak_memory_mb | best_epoch | selected_stage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ETTh1 | B1_DUET_ffill | 0.542616 | 0.528101 | — | 0.542616 | 16.620184 | 2.894921 | 163.625977 | 9 | Base |
| ETTh1 | S3_ClipOnly | 0.496263 | 0.491021 | — | 0.496263 | 17.625803 | 2.876798 | 163.625977 | 10 | Base |
| ETTh1 | S3_AlignOnly | 0.548311 | 0.530366 | — | 0.548311 | 21.189907 | 2.861960 | 169.246582 | 9 | Base |
| ETTh1 | S3_Base | 0.498568 | 0.492899 | — | 0.498568 | 20.132604 | 2.888690 | 169.246582 | 8 | Base |
| AQShunyi | B1_DUET_ffill | 0.746950 | 0.519038 | — | 0.746950 | 20.503563 | 5.891407 | 195.974121 | 4 | Base |
| AQShunyi | S3_ClipOnly | 0.720336 | 0.495608 | — | 0.720336 | 18.053349 | 5.850949 | 195.975098 | 3 | Base |
| AQShunyi | S3_AlignOnly | 0.741130 | 0.518096 | — | 0.741130 | 26.633641 | 5.874652 | 206.636230 | 4 | Base |
| AQShunyi | S3_Base | 0.725351 | 0.495357 | — | 0.725351 | 23.332903 | 5.849553 | 206.635742 | 3 | Base |
| Weather | B1_DUET_ffill | 0.168469 | 0.222762 | — | 0.168469 | 34.523500 | 4.552904 | 280.250977 | 15 | Base |
| Weather | S3_ClipOnly | 0.161997 | 0.202614 | — | 0.161997 | 34.472337 | 4.569465 | 281.108887 | 12 | Base |
| Weather | S3_AlignOnly | 0.168689 | 0.222881 | — | 0.168689 | 45.028916 | 4.556804 | 300.860352 | 15 | Base |
| Weather | S3_Base | 0.165131 | 0.206422 | — | 0.165131 | 45.112297 | 4.551139 | 300.958496 | 12 | Base |


## A4：原生真实读数遮挡

训练/验证无合成全局脉冲或丢包。测试半马尔可夫块只遮挡原生有限读数，目标20%，实际比例见数据审计。故障评分进一步要求未来96点全部原生有限；健康评分仍使用真实故障标志的补集。历史重构按被遮挡且原生有限的位置评分，使用各模型送入主干的恢复序列；重叠历史窗口会重复计数，所有模型口径一致。

| dataset | model | mse | mae | fault_mse | healthy_mse | train_seconds | test_seconds | peak_memory_mb | best_epoch | selected_stage | reconstruction_mse | fault_count | reconstruction_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AQBeijing_Heldout66 | S3_Base | 0.850436 | 0.502192 | 1.290288 | 0.779590 | 47.021053 | 3.323177 | 510.977051 | 3 | Base | 1.407485 | 627456 | 1062149 |
| AQBeijing_Heldout66 | B2_DUET_MaskAug | 0.894283 | 0.528580 | 1.415040 | 0.809920 | 31.286806 | 3.402211 | 456.307129 | 1 | Base | 1.568048 | 627456 | 1062149 |
| AQBeijing_Heldout66 | B3_Impute_CrossRidge_DUET | 0.785403 | 0.478735 | 0.910114 | 0.763338 | 39.989874 | 3.480845 | 459.748047 | 3 | Base | 0.608898 | 627456 | 1062149 |
| AQBeijing_Heldout66 | S4_Cluster_Full | 0.728193 | 0.463347 | 0.817421 | 0.713377 | 175.008782 | 5.729995 | 1861.987305 | 5 | Stage2 | 0.400850 | 627456 | 1062149 |


## 全部配对统计（含负收益和跨零区间）

| family | dataset | scenario | target | baseline | metric | level | gain | ci_low | ci_high | p | valid_replicates | p_holm | significant_positive | cells | wins | invalid_redraws |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | AQShunyi | O2 | S4_Cluster_Full | S3_Base | mse | cell | 0.146068 | 0.103917 | 0.192270 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | Weather | O2 | S4_Cluster_Full | S3_Base | mse | cell | 0.101093 | 0.046766 | 0.156602 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing66 | O2 | S4_Cluster_Full | S3_Base | mse | cell | 0.130938 | 0.086208 | 0.187907 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | S3_Base | mse | cell | 0.120147 | 0.081329 | 0.164867 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | ALL | O2 | S4_Cluster_Full | S3_Base | mse | aggregate | 0.124561 | 0.101834 | 0.149454 | 0.001000 | 2000 | 0.099950 | False | 4.000000 | 4.000000 | — |
| A1 | AQShunyi | O2 | S4_Cluster_Full | S3_Base | mae | cell | 0.092253 | 0.073360 | 0.109066 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | Weather | O2 | S4_Cluster_Full | S3_Base | mae | cell | 0.063634 | 0.035517 | 0.090545 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing66 | O2 | S4_Cluster_Full | S3_Base | mae | cell | 0.075495 | 0.059395 | 0.092860 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | S3_Base | mae | cell | 0.075960 | 0.061271 | 0.090733 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | ALL | O2 | S4_Cluster_Full | S3_Base | mae | aggregate | 0.076835 | 0.066672 | 0.086405 | 0.001000 | 2000 | 0.099950 | False | 4.000000 | 4.000000 | — |
| A1 | AQShunyi | O2 | S4_Cluster_Full | S3_Base | fault_mse | cell | 0.358432 | 0.275754 | 0.433082 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | Weather | O2 | S4_Cluster_Full | S3_Base | fault_mse | cell | 0.239770 | 0.116843 | 0.356538 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing66 | O2 | S4_Cluster_Full | S3_Base | fault_mse | cell | 0.359334 | 0.252299 | 0.462668 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | S3_Base | fault_mse | cell | 0.336193 | 0.235533 | 0.425461 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | ALL | O2 | S4_Cluster_Full | S3_Base | fault_mse | aggregate | 0.323432 | 0.269405 | 0.371019 | 0.001000 | 2000 | 0.099950 | False | 4.000000 | 4.000000 | — |
| A1 | AQShunyi | O2 | S4_Cluster_Full | S3_Base | healthy_mse | cell | 0.064973 | 0.041491 | 0.090575 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | Weather | O2 | S4_Cluster_Full | S3_Base | healthy_mse | cell | 0.021265 | 0.003613 | 0.039517 | 0.016992 | 2000 | 0.101949 | False | — | — | — |
| A1 | AQBeijing66 | O2 | S4_Cluster_Full | S3_Base | healthy_mse | cell | 0.002468 | -0.015370 | 0.021083 | 0.724638 | 2000 | 1.000000 | False | — | — | — |
| A1 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | S3_Base | healthy_mse | cell | 0.001029 | -0.014642 | 0.019081 | 0.838581 | 2000 | 1.000000 | False | — | — | — |
| A1 | ALL | O2 | S4_Cluster_Full | S3_Base | healthy_mse | aggregate | 0.022434 | 0.012758 | 0.032966 | 0.001000 | 2000 | 0.099950 | False | 4.000000 | 4.000000 | — |
| A1 | AQShunyi | O2 | S4_Cluster_Full | B2_DUET_MaskAug | mse | cell | 0.135468 | 0.106883 | 0.161903 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | Weather | O2 | S4_Cluster_Full | B2_DUET_MaskAug | mse | cell | 0.299914 | 0.253730 | 0.348524 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing66 | O2 | S4_Cluster_Full | B2_DUET_MaskAug | mse | cell | 0.202397 | 0.156166 | 0.262484 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | B2_DUET_MaskAug | mse | cell | 0.179408 | 0.140941 | 0.222320 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | ALL | O2 | S4_Cluster_Full | B2_DUET_MaskAug | mse | aggregate | 0.204297 | 0.183898 | 0.227141 | 0.001000 | 2000 | 0.099950 | False | 4.000000 | 4.000000 | — |
| A1 | AQShunyi | O2 | S4_Cluster_Full | B2_DUET_MaskAug | mae | cell | 0.125976 | 0.107407 | 0.145043 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | Weather | O2 | S4_Cluster_Full | B2_DUET_MaskAug | mae | cell | 0.292097 | 0.264717 | 0.318583 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing66 | O2 | S4_Cluster_Full | B2_DUET_MaskAug | mae | cell | 0.140244 | 0.123032 | 0.157854 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | B2_DUET_MaskAug | mae | cell | 0.135908 | 0.119889 | 0.155137 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | ALL | O2 | S4_Cluster_Full | B2_DUET_MaskAug | mae | aggregate | 0.173556 | 0.163012 | 0.184250 | 0.001000 | 2000 | 0.099950 | False | 4.000000 | 4.000000 | — |
| A1 | AQShunyi | O2 | S4_Cluster_Full | B2_DUET_MaskAug | fault_mse | cell | 0.265472 | 0.217396 | 0.308272 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | Weather | O2 | S4_Cluster_Full | B2_DUET_MaskAug | fault_mse | cell | 0.381335 | 0.279554 | 0.479490 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing66 | O2 | S4_Cluster_Full | B2_DUET_MaskAug | fault_mse | cell | 0.415653 | 0.309739 | 0.515548 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | B2_DUET_MaskAug | fault_mse | cell | 0.373814 | 0.278611 | 0.458339 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | ALL | O2 | S4_Cluster_Full | B2_DUET_MaskAug | fault_mse | aggregate | 0.359068 | 0.313180 | 0.401654 | 0.001000 | 2000 | 0.099950 | False | 4.000000 | 4.000000 | — |
| A1 | AQShunyi | O2 | S4_Cluster_Full | B2_DUET_MaskAug | healthy_mse | cell | 0.093426 | 0.063366 | 0.121269 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | Weather | O2 | S4_Cluster_Full | B2_DUET_MaskAug | healthy_mse | cell | 0.256142 | 0.220689 | 0.291614 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing66 | O2 | S4_Cluster_Full | B2_DUET_MaskAug | healthy_mse | cell | 0.081271 | 0.059391 | 0.108175 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | B2_DUET_MaskAug | healthy_mse | cell | 0.074091 | 0.054196 | 0.097691 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | ALL | O2 | S4_Cluster_Full | B2_DUET_MaskAug | healthy_mse | aggregate | 0.126232 | 0.112920 | 0.141124 | 0.001000 | 2000 | 0.099950 | False | 4.000000 | 4.000000 | — |
| A1 | AQShunyi | O2 | S4_Cluster_Full | B3_Impute_Linear_DUET | mse | cell | 0.191459 | 0.133379 | 0.260930 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | Weather | O2 | S4_Cluster_Full | B3_Impute_Linear_DUET | mse | cell | 0.159339 | 0.097743 | 0.215178 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing66 | O2 | S4_Cluster_Full | B3_Impute_Linear_DUET | mse | cell | 0.206049 | 0.150509 | 0.271672 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | B3_Impute_Linear_DUET | mse | cell | 0.273748 | 0.142612 | 0.440914 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | ALL | O2 | S4_Cluster_Full | B3_Impute_Linear_DUET | mse | aggregate | 0.207649 | 0.164161 | 0.257655 | 0.001000 | 2000 | 0.099950 | False | 4.000000 | 4.000000 | — |
| A1 | AQShunyi | O2 | S4_Cluster_Full | B3_Impute_Linear_DUET | mae | cell | 0.123530 | 0.097804 | 0.151945 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | Weather | O2 | S4_Cluster_Full | B3_Impute_Linear_DUET | mae | cell | 0.116964 | 0.088078 | 0.142741 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing66 | O2 | S4_Cluster_Full | B3_Impute_Linear_DUET | mae | cell | 0.123535 | 0.104919 | 0.141721 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | B3_Impute_Linear_DUET | mae | cell | 0.121205 | 0.097432 | 0.146713 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | ALL | O2 | S4_Cluster_Full | B3_Impute_Linear_DUET | mae | aggregate | 0.121309 | 0.109111 | 0.133564 | 0.001000 | 2000 | 0.099950 | False | 4.000000 | 4.000000 | — |
| A1 | AQShunyi | O2 | S4_Cluster_Full | B3_Impute_Linear_DUET | fault_mse | cell | 0.463413 | 0.336511 | 0.571729 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | Weather | O2 | S4_Cluster_Full | B3_Impute_Linear_DUET | fault_mse | cell | 0.310226 | 0.184437 | 0.407119 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing66 | O2 | S4_Cluster_Full | B3_Impute_Linear_DUET | fault_mse | cell | 0.448321 | 0.332982 | 0.552721 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | B3_Impute_Linear_DUET | fault_mse | cell | 0.566384 | 0.355075 | 0.730147 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | ALL | O2 | S4_Cluster_Full | B3_Impute_Linear_DUET | fault_mse | aggregate | 0.447086 | 0.372007 | 0.505975 | 0.001000 | 2000 | 0.099950 | False | 4.000000 | 4.000000 | — |
| A1 | AQShunyi | O2 | S4_Cluster_Full | B3_Impute_Linear_DUET | healthy_mse | cell | 0.067646 | 0.051890 | 0.088758 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | Weather | O2 | S4_Cluster_Full | B3_Impute_Linear_DUET | healthy_mse | cell | 0.068201 | 0.043294 | 0.093395 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing66 | O2 | S4_Cluster_Full | B3_Impute_Linear_DUET | healthy_mse | cell | 0.056338 | 0.042139 | 0.077344 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | B3_Impute_Linear_DUET | healthy_mse | cell | 0.035193 | 0.014442 | 0.067393 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | ALL | O2 | S4_Cluster_Full | B3_Impute_Linear_DUET | healthy_mse | aggregate | 0.056844 | 0.045960 | 0.069313 | 0.001000 | 2000 | 0.099950 | False | 4.000000 | 4.000000 | — |
| A1 | AQShunyi | O2 | S4_Cluster_Full | B3_Impute_CrossRidge_DUET | mse | cell | 0.047000 | 0.024062 | 0.067289 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | Weather | O2 | S4_Cluster_Full | B3_Impute_CrossRidge_DUET | mse | cell | 0.017039 | -0.029440 | 0.060465 | 0.459770 | 2000 | 1.000000 | False | — | — | — |
| A1 | AQBeijing66 | O2 | S4_Cluster_Full | B3_Impute_CrossRidge_DUET | mse | cell | 0.061541 | 0.035989 | 0.083249 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | B3_Impute_CrossRidge_DUET | mse | cell | 0.069095 | 0.036192 | 0.125847 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | ALL | O2 | S4_Cluster_Full | B3_Impute_CrossRidge_DUET | mse | aggregate | 0.048669 | 0.030925 | 0.067513 | 0.001000 | 2000 | 0.099950 | False | 4.000000 | 4.000000 | — |
| A1 | AQShunyi | O2 | S4_Cluster_Full | B3_Impute_CrossRidge_DUET | mae | cell | 0.036910 | 0.021705 | 0.052118 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | Weather | O2 | S4_Cluster_Full | B3_Impute_CrossRidge_DUET | mae | cell | 0.049283 | 0.018262 | 0.078375 | 0.001999 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing66 | O2 | S4_Cluster_Full | B3_Impute_CrossRidge_DUET | mae | cell | 0.037444 | 0.027087 | 0.046858 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | B3_Impute_CrossRidge_DUET | mae | cell | 0.048428 | 0.034795 | 0.065325 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | ALL | O2 | S4_Cluster_Full | B3_Impute_CrossRidge_DUET | mae | aggregate | 0.043016 | 0.033344 | 0.052282 | 0.001000 | 2000 | 0.099950 | False | 4.000000 | 4.000000 | — |
| A1 | AQShunyi | O2 | S4_Cluster_Full | B3_Impute_CrossRidge_DUET | fault_mse | cell | 0.069191 | 0.011441 | 0.128868 | 0.020990 | 2000 | 0.104948 | False | — | — | — |
| A1 | Weather | O2 | S4_Cluster_Full | B3_Impute_CrossRidge_DUET | fault_mse | cell | -0.029245 | -0.148524 | 0.073223 | 0.626687 | 2000 | 1.000000 | False | — | — | — |
| A1 | AQBeijing66 | O2 | S4_Cluster_Full | B3_Impute_CrossRidge_DUET | fault_mse | cell | 0.084610 | 0.043934 | 0.128604 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | B3_Impute_CrossRidge_DUET | fault_mse | cell | 0.146697 | 0.056872 | 0.272784 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | ALL | O2 | S4_Cluster_Full | B3_Impute_CrossRidge_DUET | fault_mse | aggregate | 0.067813 | 0.023064 | 0.109291 | 0.002999 | 2000 | 0.099950 | False | 4.000000 | 3.000000 | — |
| A1 | AQShunyi | O2 | S4_Cluster_Full | B3_Impute_CrossRidge_DUET | healthy_mse | cell | 0.041009 | 0.021877 | 0.059554 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | Weather | O2 | S4_Cluster_Full | B3_Impute_CrossRidge_DUET | healthy_mse | cell | 0.036414 | 0.011709 | 0.061794 | 0.008996 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing66 | O2 | S4_Cluster_Full | B3_Impute_CrossRidge_DUET | healthy_mse | cell | 0.052919 | 0.027860 | 0.073979 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | B3_Impute_CrossRidge_DUET | healthy_mse | cell | 0.037009 | 0.016755 | 0.062955 | 0.001999 | 2000 | 0.099950 | False | — | — | — |
| A1 | ALL | O2 | S4_Cluster_Full | B3_Impute_CrossRidge_DUET | healthy_mse | aggregate | 0.041837 | 0.030569 | 0.053748 | 0.001000 | 2000 | 0.099950 | False | 4.000000 | 4.000000 | — |
| A1 | AQShunyi | O2 | S4_Cluster_Full | ChannelTokenFormer | mse | cell | 0.121599 | 0.079739 | 0.161661 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | Weather | O2 | S4_Cluster_Full | ChannelTokenFormer | mse | cell | 0.240418 | 0.169767 | 0.315981 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing66 | O2 | S4_Cluster_Full | ChannelTokenFormer | mse | cell | 0.141851 | 0.114140 | 0.177478 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | ChannelTokenFormer | mse | cell | 0.125559 | 0.097077 | 0.164086 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | ALL | O2 | S4_Cluster_Full | ChannelTokenFormer | mse | aggregate | 0.157357 | 0.134403 | 0.183448 | 0.001000 | 2000 | 0.099950 | False | 4.000000 | 4.000000 | — |
| A1 | AQShunyi | O2 | S4_Cluster_Full | ChannelTokenFormer | mae | cell | 0.118224 | 0.095807 | 0.143681 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | Weather | O2 | S4_Cluster_Full | ChannelTokenFormer | mae | cell | 0.206186 | 0.156543 | 0.256918 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing66 | O2 | S4_Cluster_Full | ChannelTokenFormer | mae | cell | 0.130644 | 0.112785 | 0.150538 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | ChannelTokenFormer | mae | cell | 0.128736 | 0.109461 | 0.152035 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | ALL | O2 | S4_Cluster_Full | ChannelTokenFormer | mae | aggregate | 0.145948 | 0.130152 | 0.162192 | 0.001000 | 2000 | 0.099950 | False | 4.000000 | 4.000000 | — |
| A1 | AQShunyi | O2 | S4_Cluster_Full | ChannelTokenFormer | fault_mse | cell | 0.280812 | 0.215552 | 0.355596 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | Weather | O2 | S4_Cluster_Full | ChannelTokenFormer | fault_mse | cell | 0.477997 | 0.367538 | 0.577955 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing66 | O2 | S4_Cluster_Full | ChannelTokenFormer | fault_mse | cell | 0.263190 | 0.211474 | 0.323830 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | ChannelTokenFormer | fault_mse | cell | 0.245825 | 0.200836 | 0.302960 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | ALL | O2 | S4_Cluster_Full | ChannelTokenFormer | fault_mse | aggregate | 0.316956 | 0.280029 | 0.355421 | 0.001000 | 2000 | 0.099950 | False | 4.000000 | 4.000000 | — |
| A1 | AQShunyi | O2 | S4_Cluster_Full | ChannelTokenFormer | healthy_mse | cell | 0.067510 | 0.020142 | 0.111425 | 0.005997 | 2000 | 0.099950 | False | — | — | — |
| A1 | Weather | O2 | S4_Cluster_Full | ChannelTokenFormer | healthy_mse | cell | 0.046347 | 0.012336 | 0.082764 | 0.010995 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing66 | O2 | S4_Cluster_Full | ChannelTokenFormer | healthy_mse | cell | 0.087567 | 0.060144 | 0.121677 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | ChannelTokenFormer | healthy_mse | cell | 0.071299 | 0.041757 | 0.105988 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A1 | ALL | O2 | S4_Cluster_Full | ChannelTokenFormer | healthy_mse | aggregate | 0.068181 | 0.050546 | 0.088425 | 0.001000 | 2000 | 0.099950 | False | 4.000000 | 4.000000 | — |
| A2 | Weather | O2 | S4_Cluster_Full | A0_SlowBase_Only | mse | cell | 0.018971 | -0.002087 | 0.039191 | 0.074963 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing66 | O2 | S4_Cluster_Full | A0_SlowBase_Only | mse | cell | 0.019513 | 0.009059 | 0.033340 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A2 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | A0_SlowBase_Only | mse | cell | 0.014037 | 0.002274 | 0.028501 | 0.013993 | 2000 | 0.895552 | False | — | — | — |
| A2 | ALL | O2 | S4_Cluster_Full | A0_SlowBase_Only | mse | aggregate | 0.017507 | 0.009171 | 0.026851 | 0.001000 | 2000 | 0.099950 | False | 3.000000 | 3.000000 | — |
| A2 | Weather | O2 | S4_Cluster_Full | A0_SlowBase_Only | mae | cell | 0.011081 | -0.002330 | 0.023963 | 0.112944 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing66 | O2 | S4_Cluster_Full | A0_SlowBase_Only | mae | cell | 0.018895 | 0.013625 | 0.024343 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A2 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | A0_SlowBase_Only | mae | cell | 0.021064 | 0.014562 | 0.027881 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A2 | ALL | O2 | S4_Cluster_Full | A0_SlowBase_Only | mae | aggregate | 0.017014 | 0.011846 | 0.022253 | 0.001000 | 2000 | 0.099950 | False | 3.000000 | 3.000000 | — |
| A2 | Weather | O2 | S4_Cluster_Full | A0_SlowBase_Only | fault_mse | cell | 0.106149 | 0.059760 | 0.153768 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A2 | AQBeijing66 | O2 | S4_Cluster_Full | A0_SlowBase_Only | fault_mse | cell | 0.091113 | 0.065880 | 0.119991 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A2 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | A0_SlowBase_Only | fault_mse | cell | 0.082143 | 0.049964 | 0.116961 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A2 | ALL | O2 | S4_Cluster_Full | A0_SlowBase_Only | fault_mse | aggregate | 0.093135 | 0.072069 | 0.114843 | 0.001000 | 2000 | 0.099950 | False | 3.000000 | 3.000000 | — |
| A2 | Weather | O2 | S4_Cluster_Full | A0_SlowBase_Only | healthy_mse | cell | -0.025761 | -0.047215 | -0.008500 | 0.002999 | 2000 | 0.227886 | False | — | — | — |
| A2 | AQBeijing66 | O2 | S4_Cluster_Full | A0_SlowBase_Only | healthy_mse | cell | -0.009209 | -0.022578 | 0.004173 | 0.183908 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | A0_SlowBase_Only | healthy_mse | cell | -0.013515 | -0.026163 | 0.000759 | 0.072964 | 2000 | 1.000000 | False | — | — | — |
| A2 | ALL | O2 | S4_Cluster_Full | A0_SlowBase_Only | healthy_mse | aggregate | -0.016161 | -0.025439 | -0.007250 | 0.001000 | 2000 | 0.099950 | False | 3.000000 | 0.000000 | — |
| A2 | Weather | O2 | S4_Cluster_Full | A1_LinearLOO | mse | cell | -0.015299 | -0.029726 | 0.000023 | 0.051974 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing66 | O2 | S4_Cluster_Full | A1_LinearLOO | mse | cell | -0.002086 | -0.005989 | 0.001541 | 0.280860 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | A1_LinearLOO | mse | cell | 0.000769 | -0.004130 | 0.005889 | 0.884558 | 2000 | 1.000000 | False | — | — | — |
| A2 | ALL | O2 | S4_Cluster_Full | A1_LinearLOO | mse | aggregate | -0.005539 | -0.010930 | -0.000071 | 0.049975 | 2000 | 1.000000 | False | 3.000000 | 1.000000 | — |
| A2 | Weather | O2 | S4_Cluster_Full | A1_LinearLOO | mae | cell | -0.012607 | -0.022021 | -0.002997 | 0.011994 | 2000 | 0.779610 | False | — | — | — |
| A2 | AQBeijing66 | O2 | S4_Cluster_Full | A1_LinearLOO | mae | cell | -0.001118 | -0.003523 | 0.001092 | 0.355822 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | A1_LinearLOO | mae | cell | 0.000523 | -0.002087 | 0.003125 | 0.734633 | 2000 | 1.000000 | False | — | — | — |
| A2 | ALL | O2 | S4_Cluster_Full | A1_LinearLOO | mae | aggregate | -0.004401 | -0.007789 | -0.001028 | 0.010995 | 2000 | 0.747626 | False | 3.000000 | 1.000000 | — |
| A2 | Weather | O2 | S4_Cluster_Full | A1_LinearLOO | fault_mse | cell | 0.003713 | -0.017589 | 0.025722 | 0.742629 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing66 | O2 | S4_Cluster_Full | A1_LinearLOO | fault_mse | cell | 0.001965 | -0.007754 | 0.009928 | 0.584708 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | A1_LinearLOO | fault_mse | cell | 0.007257 | -0.005845 | 0.020357 | 0.318841 | 2000 | 1.000000 | False | — | — | — |
| A2 | ALL | O2 | S4_Cluster_Full | A1_LinearLOO | fault_mse | aggregate | 0.004311 | -0.004684 | 0.013612 | 0.373813 | 2000 | 1.000000 | False | 3.000000 | 3.000000 | — |
| A2 | Weather | O2 | S4_Cluster_Full | A1_LinearLOO | healthy_mse | cell | -0.024036 | -0.041358 | -0.005618 | 0.010995 | 2000 | 0.747626 | False | — | — | — |
| A2 | AQBeijing66 | O2 | S4_Cluster_Full | A1_LinearLOO | healthy_mse | cell | -0.003558 | -0.007156 | 0.000073 | 0.062969 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | A1_LinearLOO | healthy_mse | cell | -0.001630 | -0.004853 | 0.001168 | 0.253873 | 2000 | 1.000000 | False | — | — | — |
| A2 | ALL | O2 | S4_Cluster_Full | A1_LinearLOO | healthy_mse | aggregate | -0.009741 | -0.015754 | -0.003328 | 0.002999 | 2000 | 0.227886 | False | 3.000000 | 0.000000 | — |
| A2 | Weather | O2 | S4_Cluster_Full | A2_Dense_Exact | mse | cell | -0.020408 | -0.033250 | -0.009862 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A2 | AQBeijing66 | O2 | S4_Cluster_Full | A2_Dense_Exact | mse | cell | -0.001740 | -0.004919 | 0.001347 | 0.321839 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | A2_Dense_Exact | mse | cell | -0.000852 | -0.004955 | 0.002504 | 0.618691 | 2000 | 1.000000 | False | — | — | — |
| A2 | ALL | O2 | S4_Cluster_Full | A2_Dense_Exact | mse | aggregate | -0.007667 | -0.012217 | -0.003702 | 0.001000 | 2000 | 0.099950 | False | 3.000000 | 0.000000 | — |
| A2 | Weather | O2 | S4_Cluster_Full | A2_Dense_Exact | mae | cell | -0.016383 | -0.024610 | -0.008821 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A2 | AQBeijing66 | O2 | S4_Cluster_Full | A2_Dense_Exact | mae | cell | -0.000407 | -0.002455 | 0.001641 | 0.724638 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | A2_Dense_Exact | mae | cell | 0.000380 | -0.001836 | 0.002497 | 0.697651 | 2000 | 1.000000 | False | — | — | — |
| A2 | ALL | O2 | S4_Cluster_Full | A2_Dense_Exact | mae | aggregate | -0.005470 | -0.008413 | -0.002772 | 0.001000 | 2000 | 0.099950 | False | 3.000000 | 1.000000 | — |
| A2 | Weather | O2 | S4_Cluster_Full | A2_Dense_Exact | fault_mse | cell | -0.018488 | -0.039940 | -0.000882 | 0.040980 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing66 | O2 | S4_Cluster_Full | A2_Dense_Exact | fault_mse | cell | 0.003468 | -0.002366 | 0.008996 | 0.208896 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | A2_Dense_Exact | fault_mse | cell | 0.005651 | -0.006268 | 0.015832 | 0.346827 | 2000 | 1.000000 | False | — | — | — |
| A2 | ALL | O2 | S4_Cluster_Full | A2_Dense_Exact | fault_mse | aggregate | -0.003123 | -0.011337 | 0.004054 | 0.388806 | 2000 | 1.000000 | False | 3.000000 | 2.000000 | — |
| A2 | Weather | O2 | S4_Cluster_Full | A2_Dense_Exact | healthy_mse | cell | -0.021269 | -0.037190 | -0.007609 | 0.003998 | 2000 | 0.287856 | False | — | — | — |
| A2 | AQBeijing66 | O2 | S4_Cluster_Full | A2_Dense_Exact | healthy_mse | cell | -0.003635 | -0.007480 | 0.000170 | 0.063968 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | A2_Dense_Exact | healthy_mse | cell | -0.003256 | -0.006103 | -0.000852 | 0.005997 | 2000 | 0.413793 | False | — | — | — |
| A2 | ALL | O2 | S4_Cluster_Full | A2_Dense_Exact | healthy_mse | aggregate | -0.009386 | -0.014903 | -0.004568 | 0.001000 | 2000 | 0.099950 | False | 3.000000 | 0.000000 | — |
| A2 | Weather | O2 | S4_Cluster_Full | A3_LowRank_PlusConv | mse | cell | -0.016363 | -0.029725 | -0.004597 | 0.004998 | 2000 | 0.354823 | False | — | — | — |
| A2 | AQBeijing66 | O2 | S4_Cluster_Full | A3_LowRank_PlusConv | mse | cell | -0.001573 | -0.004619 | 0.001112 | 0.290855 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | A3_LowRank_PlusConv | mse | cell | -0.000510 | -0.002855 | 0.001749 | 0.643678 | 2000 | 1.000000 | False | — | — | — |
| A2 | ALL | O2 | S4_Cluster_Full | A3_LowRank_PlusConv | mse | aggregate | -0.006149 | -0.010904 | -0.001979 | 0.001999 | 2000 | 0.159920 | False | 3.000000 | 0.000000 | — |
| A2 | Weather | O2 | S4_Cluster_Full | A3_LowRank_PlusConv | mae | cell | -0.013573 | -0.021880 | -0.005698 | 0.002999 | 2000 | 0.227886 | False | — | — | — |
| A2 | AQBeijing66 | O2 | S4_Cluster_Full | A3_LowRank_PlusConv | mae | cell | 0.000195 | -0.001492 | 0.001884 | 0.772614 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | A3_LowRank_PlusConv | mae | cell | -0.000646 | -0.001882 | 0.000429 | 0.260870 | 2000 | 1.000000 | False | — | — | — |
| A2 | ALL | O2 | S4_Cluster_Full | A3_LowRank_PlusConv | mae | aggregate | -0.004675 | -0.007525 | -0.002047 | 0.002999 | 2000 | 0.227886 | False | 3.000000 | 1.000000 | — |
| A2 | Weather | O2 | S4_Cluster_Full | A3_LowRank_PlusConv | fault_mse | cell | -0.018376 | -0.045455 | 0.003457 | 0.108946 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing66 | O2 | S4_Cluster_Full | A3_LowRank_PlusConv | fault_mse | cell | -0.004740 | -0.010906 | 0.001403 | 0.137931 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | A3_LowRank_PlusConv | fault_mse | cell | 0.001149 | -0.006705 | 0.008528 | 0.837581 | 2000 | 1.000000 | False | — | — | — |
| A2 | ALL | O2 | S4_Cluster_Full | A3_LowRank_PlusConv | fault_mse | aggregate | -0.007322 | -0.016684 | 0.000735 | 0.076962 | 2000 | 1.000000 | False | 3.000000 | 1.000000 | — |
| A2 | Weather | O2 | S4_Cluster_Full | A3_LowRank_PlusConv | healthy_mse | cell | -0.015466 | -0.030054 | -0.002326 | 0.024988 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing66 | O2 | S4_Cluster_Full | A3_LowRank_PlusConv | healthy_mse | cell | -0.000434 | -0.002792 | 0.001506 | 0.746627 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | A3_LowRank_PlusConv | healthy_mse | cell | -0.001120 | -0.002145 | -0.000084 | 0.035982 | 2000 | 1.000000 | False | — | — | — |
| A2 | ALL | O2 | S4_Cluster_Full | A3_LowRank_PlusConv | healthy_mse | aggregate | -0.005673 | -0.010575 | -0.001151 | 0.018991 | 2000 | 1.000000 | False | 3.000000 | 0.000000 | — |
| A2 | Weather | O2 | S4_Cluster_Full | A4_Cluster_Hard | mse | cell | -0.012081 | -0.024716 | -0.000117 | 0.047976 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing66 | O2 | S4_Cluster_Full | A4_Cluster_Hard | mse | cell | 0.003916 | -0.000295 | 0.007970 | 0.064968 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | A4_Cluster_Hard | mse | cell | 0.001076 | -0.004145 | 0.006108 | 0.752624 | 2000 | 1.000000 | False | — | — | — |
| A2 | ALL | O2 | S4_Cluster_Full | A4_Cluster_Hard | mse | aggregate | -0.002363 | -0.007388 | 0.002045 | 0.314843 | 2000 | 1.000000 | False | 3.000000 | 2.000000 | — |
| A2 | Weather | O2 | S4_Cluster_Full | A4_Cluster_Hard | mae | cell | -0.012473 | -0.021141 | -0.003743 | 0.001999 | 2000 | 0.159920 | False | — | — | — |
| A2 | AQBeijing66 | O2 | S4_Cluster_Full | A4_Cluster_Hard | mae | cell | 0.001741 | -0.000656 | 0.003865 | 0.135932 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | A4_Cluster_Hard | mae | cell | 0.003243 | 0.000493 | 0.006037 | 0.027986 | 2000 | 1.000000 | False | — | — | — |
| A2 | ALL | O2 | S4_Cluster_Full | A4_Cluster_Hard | mae | aggregate | -0.002496 | -0.005646 | 0.000584 | 0.117941 | 2000 | 1.000000 | False | 3.000000 | 2.000000 | — |
| A2 | Weather | O2 | S4_Cluster_Full | A4_Cluster_Hard | fault_mse | cell | 0.012817 | -0.016894 | 0.042715 | 0.423788 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing66 | O2 | S4_Cluster_Full | A4_Cluster_Hard | fault_mse | cell | 0.009841 | 0.003212 | 0.016425 | 0.001999 | 2000 | 0.159920 | False | — | — | — |
| A2 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | A4_Cluster_Hard | fault_mse | cell | 0.003912 | -0.008759 | 0.014706 | 0.505747 | 2000 | 1.000000 | False | — | — | — |
| A2 | ALL | O2 | S4_Cluster_Full | A4_Cluster_Hard | fault_mse | aggregate | 0.008857 | -0.002157 | 0.019738 | 0.123938 | 2000 | 1.000000 | False | 3.000000 | 3.000000 | — |
| A2 | Weather | O2 | S4_Cluster_Full | A4_Cluster_Hard | healthy_mse | cell | -0.023625 | -0.037402 | -0.010245 | 0.001999 | 2000 | 0.159920 | False | — | — | — |
| A2 | AQBeijing66 | O2 | S4_Cluster_Full | A4_Cluster_Hard | healthy_mse | cell | 0.001759 | -0.003314 | 0.005971 | 0.486757 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | A4_Cluster_Hard | healthy_mse | cell | 0.000033 | -0.003658 | 0.003454 | 0.950525 | 2000 | 1.000000 | False | — | — | — |
| A2 | ALL | O2 | S4_Cluster_Full | A4_Cluster_Hard | healthy_mse | aggregate | -0.007278 | -0.012579 | -0.002331 | 0.004998 | 2000 | 0.354823 | False | 3.000000 | 2.000000 | — |
| A2 | Weather | O2 | S4_Cluster_Full | A5_Cluster_Random | mse | cell | -0.007985 | -0.021522 | 0.005001 | 0.253873 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing66 | O2 | S4_Cluster_Full | A5_Cluster_Random | mse | cell | -0.000371 | -0.004141 | 0.002871 | 0.920540 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | A5_Cluster_Random | mse | cell | 0.000478 | -0.004096 | 0.005245 | 0.936532 | 2000 | 1.000000 | False | — | — | — |
| A2 | ALL | O2 | S4_Cluster_Full | A5_Cluster_Random | mse | aggregate | -0.002626 | -0.007601 | 0.002206 | 0.298851 | 2000 | 1.000000 | False | 3.000000 | 1.000000 | — |
| A2 | Weather | O2 | S4_Cluster_Full | A5_Cluster_Random | mae | cell | -0.002300 | -0.009787 | 0.005599 | 0.587706 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing66 | O2 | S4_Cluster_Full | A5_Cluster_Random | mae | cell | 0.001395 | -0.000989 | 0.003541 | 0.231884 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | A5_Cluster_Random | mae | cell | 0.001424 | -0.000542 | 0.003327 | 0.161919 | 2000 | 1.000000 | False | — | — | — |
| A2 | ALL | O2 | S4_Cluster_Full | A5_Cluster_Random | mae | aggregate | 0.000173 | -0.002447 | 0.002935 | 0.869565 | 2000 | 1.000000 | False | 3.000000 | 2.000000 | — |
| A2 | Weather | O2 | S4_Cluster_Full | A5_Cluster_Random | fault_mse | cell | 0.022982 | -0.004403 | 0.056370 | 0.102949 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing66 | O2 | S4_Cluster_Full | A5_Cluster_Random | fault_mse | cell | 0.005417 | -0.001719 | 0.012772 | 0.136932 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | A5_Cluster_Random | fault_mse | cell | 0.013354 | 0.001173 | 0.027065 | 0.028986 | 2000 | 1.000000 | False | — | — | — |
| A2 | ALL | O2 | S4_Cluster_Full | A5_Cluster_Random | fault_mse | aggregate | 0.013918 | 0.003098 | 0.025605 | 0.010995 | 2000 | 0.747626 | False | 3.000000 | 3.000000 | — |
| A2 | Weather | O2 | S4_Cluster_Full | A5_Cluster_Random | healthy_mse | cell | -0.022476 | -0.035969 | -0.009945 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A2 | AQBeijing66 | O2 | S4_Cluster_Full | A5_Cluster_Random | healthy_mse | cell | -0.002479 | -0.006518 | 0.000903 | 0.168916 | 2000 | 1.000000 | False | — | — | — |
| A2 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | A5_Cluster_Random | healthy_mse | cell | -0.004324 | -0.007650 | -0.001582 | 0.001000 | 2000 | 0.099950 | False | — | — | — |
| A2 | ALL | O2 | S4_Cluster_Full | A5_Cluster_Random | healthy_mse | aggregate | -0.009760 | -0.014554 | -0.005311 | 0.001000 | 2000 | 0.099950 | False | 3.000000 | 0.000000 | — |
| A3 | ETTh1 | C1 | S3_ClipOnly | B1_DUET_ffill | mse | cell | 0.085425 | 0.052143 | 0.117146 | 0.001000 | 2000 | 0.023988 | True | — | — | — |
| A3 | AQShunyi | C1 | S3_ClipOnly | B1_DUET_ffill | mse | cell | 0.035630 | 0.016048 | 0.057027 | 0.001000 | 2000 | 0.023988 | True | — | — | — |
| A3 | Weather | C1 | S3_ClipOnly | B1_DUET_ffill | mse | cell | 0.038417 | 0.008354 | 0.073732 | 0.009995 | 2000 | 0.079960 | False | — | — | — |
| A3 | ALL | C1 | S3_ClipOnly | B1_DUET_ffill | mse | aggregate | 0.053157 | 0.036912 | 0.070718 | 0.001000 | 2000 | 0.023988 | True | 3.000000 | 3.000000 | — |
| A3 | ETTh1 | C1 | S3_ClipOnly | B1_DUET_ffill | mae | cell | 0.070213 | 0.047224 | 0.093904 | 0.001000 | 2000 | 0.023988 | True | — | — | — |
| A3 | AQShunyi | C1 | S3_ClipOnly | B1_DUET_ffill | mae | cell | 0.045140 | 0.033876 | 0.058521 | 0.001000 | 2000 | 0.023988 | True | — | — | — |
| A3 | Weather | C1 | S3_ClipOnly | B1_DUET_ffill | mae | cell | 0.090446 | 0.071109 | 0.110142 | 0.001000 | 2000 | 0.023988 | True | — | — | — |
| A3 | ALL | C1 | S3_ClipOnly | B1_DUET_ffill | mae | aggregate | 0.068600 | 0.057992 | 0.080066 | 0.001000 | 2000 | 0.023988 | True | 3.000000 | 3.000000 | — |
| A3 | ETTh1 | C1 | S3_AlignOnly | B1_DUET_ffill | mse | cell | -0.010495 | -0.016248 | -0.004284 | 0.001999 | 2000 | 0.023988 | False | — | — | — |
| A3 | AQShunyi | C1 | S3_AlignOnly | B1_DUET_ffill | mse | cell | 0.007791 | 0.003064 | 0.012468 | 0.001999 | 2000 | 0.023988 | True | — | — | — |
| A3 | Weather | C1 | S3_AlignOnly | B1_DUET_ffill | mse | cell | -0.001305 | -0.015346 | 0.010734 | 0.848576 | 2000 | 1.000000 | False | — | — | — |
| A3 | ALL | C1 | S3_AlignOnly | B1_DUET_ffill | mse | aggregate | -0.001336 | -0.006608 | 0.003297 | 0.589705 | 2000 | 1.000000 | False | 3.000000 | 1.000000 | — |
| A3 | ETTh1 | C1 | S3_AlignOnly | B1_DUET_ffill | mae | cell | -0.004290 | -0.008483 | 0.000616 | 0.076962 | 2000 | 0.538731 | False | — | — | — |
| A3 | AQShunyi | C1 | S3_AlignOnly | B1_DUET_ffill | mae | cell | 0.001814 | -0.001732 | 0.004876 | 0.268866 | 2000 | 1.000000 | False | — | — | — |
| A3 | Weather | C1 | S3_AlignOnly | B1_DUET_ffill | mae | cell | -0.000534 | -0.008011 | 0.006510 | 0.875562 | 2000 | 1.000000 | False | — | — | — |
| A3 | ALL | C1 | S3_AlignOnly | B1_DUET_ffill | mae | aggregate | -0.001003 | -0.004309 | 0.001843 | 0.497751 | 2000 | 1.000000 | False | 3.000000 | 1.000000 | — |
| A3 | ETTh1 | C1 | S3_Base | B1_DUET_ffill | mse | cell | 0.081177 | 0.052247 | 0.109092 | 0.001000 | 2000 | 0.023988 | True | — | — | — |
| A3 | AQShunyi | C1 | S3_Base | B1_DUET_ffill | mse | cell | 0.028916 | 0.011753 | 0.050007 | 0.001000 | 2000 | 0.023988 | True | — | — | — |
| A3 | Weather | C1 | S3_Base | B1_DUET_ffill | mse | cell | 0.019814 | -0.005951 | 0.051435 | 0.144928 | 2000 | 0.869565 | False | — | — | — |
| A3 | ALL | C1 | S3_Base | B1_DUET_ffill | mse | aggregate | 0.043302 | 0.028920 | 0.059870 | 0.001000 | 2000 | 0.023988 | True | 3.000000 | 3.000000 | — |
| A3 | ETTh1 | C1 | S3_Base | B1_DUET_ffill | mae | cell | 0.066657 | 0.046090 | 0.087652 | 0.001000 | 2000 | 0.023988 | True | — | — | — |
| A3 | AQShunyi | C1 | S3_Base | B1_DUET_ffill | mae | cell | 0.045624 | 0.034495 | 0.058985 | 0.001000 | 2000 | 0.023988 | True | — | — | — |
| A3 | Weather | C1 | S3_Base | B1_DUET_ffill | mae | cell | 0.073355 | 0.056580 | 0.090899 | 0.001000 | 2000 | 0.023988 | True | — | — | — |
| A3 | ALL | C1 | S3_Base | B1_DUET_ffill | mae | aggregate | 0.061879 | 0.052432 | 0.072662 | 0.001000 | 2000 | 0.023988 | True | 3.000000 | 3.000000 | — |
| A4 | AQBeijing_Heldout66 | RealBlock | S4_Cluster_Full | S3_Base | mse | cell | 0.143741 | 0.116201 | 0.174436 | 0.001000 | 2000 | 0.014993 | True | — | — | — |
| A4 | AQBeijing_Heldout66 | RealBlock | S4_Cluster_Full | S3_Base | mae | cell | 0.077352 | 0.066118 | 0.089082 | 0.001000 | 2000 | 0.014993 | True | — | — | — |
| A4 | AQBeijing_Heldout66 | RealBlock | S4_Cluster_Full | S3_Base | fault_mse | cell | 0.366482 | 0.265235 | 0.485441 | 0.001000 | 2000 | 0.014993 | True | — | — | — |
| A4 | AQBeijing_Heldout66 | RealBlock | S4_Cluster_Full | S3_Base | healthy_mse | cell | 0.084934 | 0.067857 | 0.103709 | 0.001000 | 2000 | 0.014993 | True | — | — | — |
| A4 | AQBeijing_Heldout66 | RealBlock | S4_Cluster_Full | S3_Base | reconstruction_mse | cell | 0.715201 | 0.649098 | 0.782824 | 0.001000 | 2000 | 0.014993 | True | — | — | — |
| A4 | AQBeijing_Heldout66 | RealBlock | S4_Cluster_Full | B2_DUET_MaskAug | mse | cell | 0.185724 | 0.153200 | 0.219474 | 0.001000 | 2000 | 0.014993 | True | — | — | — |
| A4 | AQBeijing_Heldout66 | RealBlock | S4_Cluster_Full | B2_DUET_MaskAug | mae | cell | 0.123413 | 0.110799 | 0.139387 | 0.001000 | 2000 | 0.014993 | True | — | — | — |
| A4 | AQBeijing_Heldout66 | RealBlock | S4_Cluster_Full | B2_DUET_MaskAug | fault_mse | cell | 0.422334 | 0.318869 | 0.538065 | 0.001000 | 2000 | 0.014993 | True | — | — | — |
| A4 | AQBeijing_Heldout66 | RealBlock | S4_Cluster_Full | B2_DUET_MaskAug | healthy_mse | cell | 0.119202 | 0.098761 | 0.140048 | 0.001000 | 2000 | 0.014993 | True | — | — | — |
| A4 | AQBeijing_Heldout66 | RealBlock | S4_Cluster_Full | B2_DUET_MaskAug | reconstruction_mse | cell | 0.744364 | 0.681876 | 0.809376 | 0.001000 | 2000 | 0.014993 | True | — | — | — |
| A4 | AQBeijing_Heldout66 | RealBlock | S4_Cluster_Full | B3_Impute_CrossRidge_DUET | mse | cell | 0.072841 | 0.043411 | 0.105908 | 0.001000 | 2000 | 0.014993 | True | — | — | — |
| A4 | AQBeijing_Heldout66 | RealBlock | S4_Cluster_Full | B3_Impute_CrossRidge_DUET | mae | cell | 0.032143 | 0.019224 | 0.045684 | 0.001000 | 2000 | 0.014993 | True | — | — | — |
| A4 | AQBeijing_Heldout66 | RealBlock | S4_Cluster_Full | B3_Impute_CrossRidge_DUET | fault_mse | cell | 0.101848 | 0.033914 | 0.227852 | 0.002999 | 2000 | 0.014993 | True | — | — | — |
| A4 | AQBeijing_Heldout66 | RealBlock | S4_Cluster_Full | B3_Impute_CrossRidge_DUET | healthy_mse | cell | 0.065451 | 0.041774 | 0.085716 | 0.001000 | 2000 | 0.014993 | True | — | — | — |
| A4 | AQBeijing_Heldout66 | RealBlock | S4_Cluster_Full | B3_Impute_CrossRidge_DUET | reconstruction_mse | cell | 0.341680 | 0.013858 | 0.635028 | 0.038981 | 2000 | 0.038981 | True | — | — | — |
| A2 | AQBeijing66 | O2 | S4_Cluster_Full | A4_Cluster_Hard | coupling_margin | physical | -0.091700 | -0.172199 | 0.000130 | 0.051974 | 2000 | 1.000000 | False | — | — | 0.000000 |
| A2 | AQBeijing66 | O2 | S4_Cluster_Full | A5_Cluster_Random | coupling_margin | physical | 0.397639 | 0.318789 | 0.488840 | 0.001000 | 2000 | 0.099950 | False | — | — | 0.000000 |
| A2 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | A4_Cluster_Hard | coupling_margin | physical | -0.111307 | -0.219306 | -0.015772 | 0.022989 | 2000 | 1.000000 | False | — | — | 0.000000 |
| A2 | AQBeijing_Heldout66 | O2 | S4_Cluster_Full | A5_Cluster_Random | coupling_margin | physical | 0.320717 | 0.269371 | 0.397936 | 0.001000 | 2000 | 0.099950 | False | — | — | 0.000000 |


## 论文题目与创新点建议

当前未满足题目与第4章强创新主张的全部预注册条件。按裁定表保留失败及证据不足项，不预设定稿成功；J1未通过只能说明本次公平强基线比较未达门槛，不能单凭此结果断言增益全部来自遮挡增强。

J3a未通过：本次实验未证明聚类相对稠密或等容量瓶颈的额外预测精度提升；不把统计未显著解释为严格等效。

## 工程审计与局限

CTF使用官方类的隔离副本，逐样本缺失筛查向量化，修正预测头读取实际Global Token，保留官方归一化、注意力拓扑与Patch丢弃。全部改动有源码哈希与合成参考一致性门禁；这是修正版官方适配器。

因果及公式门禁通过：True。参数压缩使用实际关系参数计算，绝不预填42.8%。全部模型训练前创建train令牌、测试前创建test令牌；重报表仅读充分统计量。

原文数值门槛与Holm正式裁定分别展示；J3b主观物理解释不替代预注册数值分支。J4的1%非劣是预注册点估计阈值，不是经过功效设计的非劣检验。单种子结果不覆盖训练随机性。

原始记录：`runs/config.json`、`runs/matrix.json`、`runs/registry/`、`runs/scores/`、`runs/epochs.jsonl`、`runs/audit/`、`runs/physical_margins.csv`、`runs/paired_bootstrap_holm.csv`。

## 最终独立账本核验

58个训练令牌、58个测试令牌全部完成；0次正式重试、0个跳过。检查点及评分文件哈希、全部评估起点、误差分子分母、最小验证MAE选点、S3热启动来源、低秩精确容量、硬聚类单簇归属均复核通过。2,919个保护文件无修改、新增或删除。J4强制单站抽样和重复站点自配对保护测试通过。详见 `runs/audit/final_verification.json`。

### 实测关系压缩与66通道点估计非劣

| 数据集 | S4关系参数 | Dense关系参数 | 节省比例 | S4总体MSE退化 |
|---|---:|---:|---:|---:|
| AQBeijing66 | 2530 | 4422 | 42.7861% | 0.1740% |
| AQBeijing_Heldout66 | 2530 | 4422 | 42.7861% | 0.0852% |

正式训练/评估/进程调度阶段 88.93 分钟；含实现、门禁、冒烟、统计及终审的实际总墙钟 104.04 分钟。早期门禁曾修正标量逐字节比较工具错误，记录位于smoke/；该修正发生于正式开跑前，不涉及测试结果或训练重试。
