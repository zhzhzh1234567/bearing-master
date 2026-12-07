编号：02
标题：A New Deep Learning Model for Fault Diagnosis with Good Anti-Noise and Domain Adaptation Ability on Raw Vibration Signals（WDCNN）
作者 / 年份 / 出处 / DOI：Wei Zhang, Gaoliang Peng, et al. / 2017 / Sensors, 17(2):425 / 10.3390/s17020425

【问题】解决 CNN 用于故障诊断时准确率不高、抗噪与跨域适应能力不足的问题。
【数据】CWRU；内圈/外圈/滚动体故障。
【划分】原始信号直接输入；数据增强扩充样本；跨负载与噪声环境测试（按工况划分）。
【方法】CNN 大类——WDCNN（第一层宽卷积核提取特征并抑制高频噪声）+ AdaBN 域适应。
【实验】对比基于频域特征的 SOTA DNN；正常信号可达 100%；不同负载与噪声下均优于基线。
【局限】作者自述：单数据集变工况验证为主；我判断：宽核设计依赖经验，泛化到其它轴承待检验。
【可借鉴点】CNN 方向奠基文献，可作本项目基线模型参考。
【阅读人 / 日期】待填 / 2026-12-07
