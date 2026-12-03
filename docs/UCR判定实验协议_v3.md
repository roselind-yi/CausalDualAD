# UCR 判定实验协议 v3

登记日期：2026-10-14，实验启动前固定。

纳入数据审计通过且 train_length <= 7000、test_length <= 40000 的子集，按 train_length+test_length、dataset_id 排序，在排序索引上等距选择12个。选择不使用模型性能。固定编号：53、30、36、99、115、175、112、49、130、16、40、208。此范围只代表中短序列，不能外推为整个UCR集合。

四个版本：reconstruction_only、single_scale（8原型）、single_scale_24（24原型）、multi_scale（1/2/4各8原型）。seed42，10 epoch，window64，hidden48，一层Transformer，共有参数初始权重相同，固定等权融合，训练窗口median/IQR校准，max池化与full回填。完整使用各子集训练和测试序列。

结果目录：results/ucr_decision_v3。共48组，逐组保存配置、checkpoint、分数、标签、损失和数据哈希。断点续跑只能复用协议一致的结果。

判定关注AP和AUROC的配对差异、中位数与胜负数；不得因某项指标或某个子集不利而更换样本。单随机种子仅用于开发判定，稳定增益结论需后续多随机种子。无稳定优势时先分析失败原因，不自动扩展模型。四组全零标签仍不纳入。
