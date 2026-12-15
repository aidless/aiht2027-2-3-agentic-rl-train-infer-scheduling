# AIHT2027 课题 2.3 · 面向 Agentic RL 的轻量化训推协同调度与一致性保障框架（SGLang × ms-swift / Miles ）

魔搭 AI 公开赛 2027（AI Hackathon Tour 2027）参赛仓库，官网：https://modelscope.cn/active/AIHT2027

- 方向：方向二 · Post-training
- 课题代码：2.3
- Mentor：Zhichen Zeng（RadixArk MTS，Miles Maintainer）

## 当前状态（2026-12-15 立项）

- [x] 本仓已按课题建立，官网课题信息已核对（见文末来源）。
- [x] 本地标准库环境探针和单元测试可跑，只报告缺件，不冒充完成。
- [ ] 核心原型、真实数据、真实硬件验证均未开始，具体阻塞见下方和 `RESEARCH.md`。

## 快速开始

只依赖 Python 标准库，不需要虚拟环境。先跑探针看本机缺什么：

```bash
# 单元测试（预期输出: Ran 3 tests ... OK）
python3 -m unittest discover -s tests -v

# 环境探针：逐项报告包、命令、数据路径和 GPU 工具的缺件情况
python3 src/env_probe.py

# 把探针报告存盘
python3 src/env_probe.py --output results/env_probe.json
```

## 课题要点（官网摘要）

在固定模型和任务上对比同步与异步采样、权重更新频率和训推资源配比，追踪样本的权重版本，衡量达到相同训练效果所需的时间。

## 计划方法

要回答的问题：

- 同步与异步采样达到相同训练效果各要多久？
- 权重更新频率和版本滞后对效果的影响有多大？
- 训推资源配比的最优区间在哪里？

第一步（不依赖大算力也能先做的）：

- 固定模型和任务，写清样本权重版本追踪格式
- 先跑同步基线并记录墙钟与显存
- 再逐项改异步程度和更新频率，单变量对照

## 验收判据

- [x] `python3 -m unittest discover -s tests -v` 输出 `OK`。
- [x] `python3 src/env_probe.py --output results/env_probe.json` 能生成报告（缺件如实列出）。
- [ ] 核心原型在真实数据或真实硬件上跑通，并有同口径对照数字。
- [ ] 全部结论能由仓库里的命令和原始结果复跑得到。

## 阻塞与所需资源

- GPU 训练与推理环境，规模待固定模型后确认

探针会按 `topic_config.json` 逐项检查所需 Python 包、系统命令和本地数据路径，缺什么看探针输出，不凭印象判断。

## 赛程时间（官网公布）

- 报名截止：2027 年 1 月 10 日 18:00（北京时间），滚动初筛。
- 立项实战：初筛通过后至 2027 年 3 月上旬，期间与 Mentor 推进，并在魔搭社区与 GitHub 提交最终代码、模型/数据集、demo、复现说明、实验结果。
- 格造社合作专区课题因算力支持安排不同而单设专区，仍按赛事统一标准参评（见官网说明）。

## 来源说明

- 课题、Mentor、赛程来自赛事主页 https://modelscope.cn/active/AIHT2027（2026-12-14 读取）。
- 本仓为原创标准库探针实现，没有复制外部代码；后续引用上游实现会在此登记并固定版本。

## 许可证

MIT，见 `LICENSE`。
