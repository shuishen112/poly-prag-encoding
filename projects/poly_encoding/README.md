# 用 2–3 个 Poly skills 编码 10 篇短文

[English code guide: installation, training, custom data, and checkpoint usage](README.en.md) · [Full results and paper comparison](PAPER_COMPARISON.md)

这个小型 case study 检验一个假设：在同一冻结基座和相同训练数据下，10 篇文档共享 2 或 3 个 LoRA skills，是否能保留独立训练 10 个 LoRA 的问答效果，并减少实际 adapter 存储。

**最新结果（2026-11-30）：仅提高 router LR 到 `0.03` 后，Poly-2 公共＋残差版本达到 EM/F1=47.5% / 55.01%，接近 shared 的 52.5% / 55.89%。** 其余训练源码、初始化、数据与预算完全不变。该 checkpoint 改成均匀路由后 EM=10%，文档路由错位后 EM=0%，说明学到的文档路由确实被利用。`0.003` 的对照反而下降，全部预先固定的结果与诊断均保留，未据此宣称全局最优。

实验使用本仓库现有的 `MoEModel`、`LoRAConfig` 和 `PolySelectorConfig`。Poly 对每篇文档学习路由权重，组合共享的 A/B 因子；不是先训练 10 个 LoRA 再做聚类，也不是把每篇文档硬分配给一个 skill。默认 `n_splits=1`，每个 FFN 线性层有自己的路由器。

## 数据和评测边界

`data/ten_documents.json` 是可直接运行的人工合成 fixture：10 篇虚构机构短文、每篇一次改写和 3 个训练 QA。实体、地点、人员和信号颜色均为虚构，用来降低基座已经知道答案的影响。每篇另有 3 个改述问题和 1 个相似实体干扰问题，共 40 题。评测问题不用于训练；所问的事实已出现在文章和训练 QA 中，因此测的是参数记忆及提问改述，不是学习从未见过的事实。

比较方法：

| 方法 | 推理时读文章 | 文档参数 |
| --- | --- | --- |
| `base` | 否 | 无 |
| `context` | 是，给正确文章 | 无；作为 in-context 参考 |
| `lora` | 否 | 每文档独立 LoRA，共 10 个 |
| `shared` | 否 | 全部文档共用 1 个 LoRA，无可训练路由器 |
| `poly1` | 否 | 实际单 skill Poly，用于验证与 shared 等价 |
| `poly2` | 否 | 共享 2 个 LoRA skills + 10 个文档的路由权重 |
| `poly3` | 否 | 共享 3 个 LoRA skills + 10 个文档的路由权重 |

所有参数编码方法都给定正确文档 ID，属于 **oracle document routing**。此例没有实现检索，不是完整 RAG 系统；也不证明能压缩 10 篇完整学术论文。评测记录 greedy 生成的完整答案、EM、token F1、逐文档结果、干扰题结果和 adapter/router 存储。标准 EM/F1 对整段回答计分；不从长回答中挑出正确子串。

默认运行七种方法：`base context lora shared poly1 poly2 poly3`，保留 shared 和实际 Poly-1 这两个必要对照。也可用 `--methods` 选取子集。QA 训练和推理默认统一采用 tokenizer 的聊天模板（`--prompt-format chat`），并保留整段训练损失；改写行采用纯文章 LM。`--prompt-format plain` 仅供比较原始纯文本序列化。

## 与参考论文的对应

参考：[Parametric Retrieval Augmented Generation, arXiv:2501.15915v1](https://arxiv.org/abs/2501.15915v1)，§3.2、§4.3。

默认采用论文的 FFN-only LoRA、rank 2、alpha 32、dropout 0、learning rate 3e-4 和 1 epoch。对文章/QA 整个序列做 causal LM loss；不会改成本仓库 KMS 流程的 DCD 目标。每文档包含 3 条“原文 + QA”序列与 1 条改写序列，每 epoch 共 40 条，独立 LoRA 与 Poly 的文档曝光次数一致。改写与 QA 为人工固定数据，无需调用外部生成 API。

这是受论文启发的小实验，不是严格复现：数据、增强来源、数据规模和训练样本组织均不同。若 1 epoch 学不会，应保留这个结果；更长训练必须单列为 exploratory run。Poly 的组合 `(sum w_i A_i)(sum w_i B_i)` 与论文多个已检索 LoRA 的增量相加 `sum A_i B_i` 不同。

## 运行

在仓库根目录、已安装仓库依赖的环境中运行：

```bash
python -m projects.poly_encoding.case_study --validate-only
python -m unittest discover -s projects/poly_encoding/tests -v

python -m projects.poly_encoding.case_study \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --device cuda --dtype bfloat16 \
  --epochs 1 --output-dir runs/poly_encoding/paper_like

# 额外的可学习性探索；不是论文 1 epoch 设置
python -m projects.poly_encoding.case_study \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --device cuda --dtype bfloat16 \
  --methods lora shared poly1 poly2 poly3 \
  --epochs 30 --output-dir runs/poly_encoding/exploratory_30ep
```

也可用 `--data /path/to/your_documents.json` 换成自己的短文和 QA。各方法使用同一冻结 checkpoint、相同 tokenizer、相同训练行和相同随机种子。首次运行需要下载模型；已有本地 checkpoint 时可用 `--model /path/to/checkpoint --local-files-only`。输出目录需为空，以免混入旧结果。

## 服务器与容器

本次连通的完整地址为 `zhan@garnet.ts.jonoster.com`。非交互执行用 `podman exec conda bash -lc '...'` 即可，不需要 `-it`。服务器 `/home/zhan/.config` 属于 root；本次通过仅作用于当前命令的 `XDG_CONFIG_HOME=/home/zhan/workspace` 使用已有容器，没有更改该目录权限。

```bash
ssh zhan@garnet.ts.jonoster.com
XDG_CONFIG_HOME=/home/zhan/workspace podman exec -it conda bash
cd /workspace/poly-prag-case-20261130
source .venv/bin/activate
export CC=/workspace/.conda/envs/samesea/bin/gcc
```

## 实跑结果

在上述服务器的 `conda` 容器中完成。模型为 Qwen2.5-1.5B-Instruct，revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`；seed=42，batch size=1，AdamW，weight decay=0，adapter/router learning rate 都是 3e-4。基座 BF16、adapter/router FP32。每个 epoch 的 40 条训练序列共 3,958 tokens；30 epochs 每种参数方法都看到 1,200 条序列、118,740 tokens。30 epochs 的步数、rank、学习率与 seed 在正式比较前固定；没有在多个 checkpoint 中按这 40 题挑选最佳结果。

下表 EM/F1 为百分数，针对完整生成答案。存储为实际 `adapter.pt` 文件，单位 MB=1,000,000 bytes，含 router，排除各方法共有的冻结基座及分析日志。

| 方法 | 1 epoch EM / F1 | 30 epochs EM / F1 | 30 epochs 干扰题 EM（10题） | 参数量（含router） | Checkpoint MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 冻结基座 | 0 / 0 | — | — | 0 | 0 |
| 给出正确原文 | 100 / 100 | — | — | 0 | 0 |
| 10 个独立 LoRA | 0 / 0 | 32.5 / 45.78 | 20 | 17,633,280 | 71.08 |
| Poly-2 | 2.5 / 5.0 | 27.5 / 28.50 | 30 | 3,528,504 | 14.25 |
| Poly-3 | 2.5 / 2.5 | 32.5 / 33.50 | 40 | 5,292,756 | 21.36 |
| 共享单 LoRA | 未运行 | 52.5 / 55.89 | 70 | 1,763,328 | 7.11 |
| Poly-1（后补 sanity check） | 未单独运行 | 52.5 / 55.89 | 70 | 1,764,252 | 7.14 |

Poly-2/3 的总增量参数分别为独立 LoRA 的 **20.01% / 30.02%**，所以这个规模下约 80% / 70% 的参数压缩成立。但 Poly-2 少答对两题，Poly-3 的 EM 持平而 token F1 更低；共享单 LoRA 在本组严格短答指标上更高，存储也更少。这组默认初始化实验支持“可以共用少量参数”，尚未显示 Poly 路由的额外收益；它不说明 Poly-2/3 不能达到 shared 的解，后续控制已验证这种表示能力。Poly-1 的参数略多，是原实现保留了不影响输出的单 skill 路由参数。

EM 的格式影响必须结合原始回答看：独立 LoRA 有时输出含正确事实的完整句子，EM 仍为 0，F1 也会被多余词语稀释。因此这里比较的是所定义的短答案问答表现，不能把 EM 差值直接等同于事实记忆差值。

### 几个具体 case（30 epochs）

| 问题与正确答案 | 独立 LoRA | Poly-2 | Poly-3 | 共享单 LoRA |
| --- | --- | --- | --- | --- |
| Orin West Seed Library 的 curator？**Kira Sol** | 声称该机构不存在（概述） | Kira Sol | Kira Sol | Kira Sol |
| Vela South Archive 位于哪里？**Rowan Ford** | Rowan Ford | Lumen Vale | Aster Vale Observatory | Lumen Vale |
| Aster Vale Observatory 的 curator？**Mira Tal** | Mira Tal serves as the curator at Aster Vale Observatory. | Orin South | Mira Tal | Mira Tal. |
| Orin North Seed Library 的信号颜色？**copper** | Red | red | indigo | Indigo |

第一行是共享方法成功、独立 LoRA 失败的例子；第二行显示共享后的实体混淆；第三行显示“事实正确但 EM 因格式为 0”的情况；最后一行是全部失败的例子。除第一行独立 LoRA 的拒答为概述外，表内均保留原始生成文本。全部 40 道题、各方法完整回答和逐题得分都在 [case_comparison.json](results/exploratory_30ep/case_comparison.json)，并非只保留成功案例。

### 路由诊断与适用范围

84 个 FFN 线性层分别学习路由。30 epochs 后，Poly-2 的所有文档/层权重范围为 0.4460–0.5540，Poly-3 为 0.2888–0.3773；平均归一化熵分别为 0.99955 / 0.99979（1 代表均匀）。路由整体仍接近均匀，没有明显的稀疏分工，不能据此宣称自动把文章分成了 2–3 个主题组。原始权重和诊断保留在结果目录中。

这是单一 seed、10 篇人工合成短文的 feasibility case study；结果只覆盖当前数据、rank、训练目标和 router learning rate。它既不能证明 Poly 普遍优于独立 LoRA，也不能据此否定 Poly。若下一步要检验其专门的路由价值，应预先固定更合适的 router 超参和更大、更真实的文档集，并继续保留 shared 单 LoRA 对照。

## Poly-1 等价性与初始化审计

最初只加入了 `shared`，没有实际运行 `poly1`，也没有匹配 Poly-K 的有效初始化。这使原比较缺少重要 sanity check；不能根据原表就把差距归因于 Poly 方法本身。

本实现采用因子先混合：

```text
A_d = sum_i w_di A_i
B_d = sum_i w_di B_i
DeltaW_d = (alpha / rank) A_d B_d
```

只有一个 skill 时，归一化权重为 1，正好是 shared LoRA。多个 skills 也包含 shared：令所有 `A_i=A`、`B_i=B`，只要权重和为 1，就仍得到同一 `A B`。因此增加 skills 不会从数学上排除 shared 解，但不保证随机初始化的优化或留出问题得分单调改善。

### 三个已执行的控制

1. **实际 Poly-1 从头训练 30 epochs**：同一基座、seed、数据顺序和优化器。与原 shared 的 30 个 epoch loss 完全相等，168 个 A/B 张量最大差值为 0，40 个原始回答逐条一致，EM/F1 都是 **52.5% / 55.89%**。见 [训练对照记录](results/audit_poly1_30ep/comparison_vs_shared.json)。
2. **把同一 trained shared checkpoint 嵌入 Poly-1/2/3**：每个 skill 复制相同 A/B，固定均匀门控。Poly-1/2 的 40 条原始回答完全一致，三个固定 QA probe 的 logits 差为 0。Poly-3 也得到相同 EM/F1；仅 `Silver` / `silver` 大小写存在一条原始字符串差异，归一化后 40/40 一致。Poly-3 的 probe logits 存在浮点差异，不能宣称逐位一致。见 [表示能力控制](results/poly_equivalence_audit/summary.json)。这些分数是**复制权重后的等价性控制，不是重新训练的 Poly-2/3 改进成绩**。
3. **非零 B 下的前向、梯度和优化测试**：Poly-1 与 shared 的 logits/loss、A/B 梯度及三步带裁剪 AdamW 均匹配；Poly-2/3 的 shared 嵌入还验证了每 skill 的 `1/K` 梯度关系，以及相应 SGD 代数控制。全部 [20 项服务器检查通过](results/poly_audit_tests.log)。

### 已确认的初始化差异与尚未确认的原因

原 CUDA 设置下，四种模型第一份 skill 的 A 在全部 84 层与 shared 一致；并非已经发现 seed 或随机数流错误。但独立随机初始化的多份 A 经接近均匀的权重平均后，有效 A 会发生抵消：

| 默认初始化 | 有效 A RMS / 第一份 A RMS |
| --- | ---: |
| shared | 1.000000 |
| Poly-1 | 1.000000 |
| Poly-2 | 0.706884 |
| Poly-3 | 0.577202 |

这与独立零均值初始化下约 `1/sqrt(K)` 的 RMS 关系一致。同一个 seed、learning rate、epoch 数并没有匹配有效 A 的初始尺度与方向、参数化和梯度。Adam 的矩归一化会改变简单缩放关系，因此不能据此直接把学习率乘 K 当成修复。

这些是已确认的控制差异，**尚未证明初始化抵消造成了全部 QA 差距**。原 Poly-2/3 最终训练 loss 为 0.03308 / 0.03332，甚至低于 shared 的 0.03891；不能简单解释成“训练没收敛”。full-sequence LM loss 也不等同于无原文问答的泛化表现。后续应分别隔离有效初始化、router learning rate 和 QA 目标，而不是据原表直接断言 Poly 较差。

实测逐层初始化数据见 [initialization.json](results/poly_equivalence_audit/initialization.json)。审计命令：

```bash
python -m projects.poly_encoding.audit_poly \
  --model models/Qwen2.5-1.5B-Instruct --local-files-only \
  --shared-checkpoint runs/poly_encoding/exploratory_shared_30ep/shared/adapter.pt \
  --device cuda --dtype bfloat16 \
  --output-dir runs/poly_encoding/poly_equivalence_audit
```

## 如何把可学习的 Poly-2 与 shared 对齐

已经新增 `--poly-init shared-centered`。这是**冷启动的有效初始化对齐**，不加载训练好的 shared checkpoint，也不改变原 Poly 前向公式。旧的独立随机初始化保留为默认 `--poly-init independent`，便于做受控对照。

首先用相同 seed 构造一份未训练 shared 的参考因子 `A0,B0=0`，然后设置：

```text
A1 = A0 + D
A2 = A0 - D
B1 = B2 = B0 = 0
router logits = 0  ->  w1 = w2 = 1/2
```

这样有效 `A=(A1+A2)/2=A0`，有效 `B=0`，同时 `D != 0` 保留两份 skills 的不同方向。当前 `--poly-residual-scale 1.0` 令 `RMS(D)=RMS(A0)`，通过私有 CPU RNG 生成，不改变全局随机数流。该尺度在本次评测前固定。仅把独立随机 A 乘 `sqrt(2)` 只能匹配方差，不能匹配具体方向。

B=0 时首步 router 梯度为 0 属于正常现象。B 更新后，D 可使路由获得非零梯度；这已由回归测试验证。若使用 `--poly-residual-scale 0`，两份因子及均匀路由会保持对称，应当作为 shared 退化控制，不能当作有分工的 Poly。

运行本次仅改变初始化的对照：

```bash
python -m projects.poly_encoding.case_study \
  --model models/Qwen2.5-1.5B-Instruct --local-files-only \
  --methods poly2 --poly-init shared-centered --poly-residual-scale 1.0 \
  --epochs 30 --lr 3e-4 --router-lr 3e-4 \
  --device cuda --dtype bfloat16 \
  --output-dir runs/poly_encoding/poly2_centered_30ep
```

本对照保持数据顺序、训练步数、AdamW 超参及全局梯度裁剪不变，所以只能检验**初始化方案**，不能称为训练轨迹也完全对齐。均匀固定路由时，每个 skill 的原始梯度是 shared 的一半；SGD 和 Adam 对这种缩放的反应不同，不能一律把学习率乘 2。开始学习不同路由后，本来就会产生不同的优化轨迹。

公共部分的优化对齐已在下方 `poly2cr` 变体中实现：使用等价坐标 `A1=Ac+Da,A2=Ac-Da`、`B1=Bc+Db,B2=Bc-Db`，公共因子 Ac/Bc 使用 shared 的 Adam 设置和独立裁剪，残差/路由单独优化。这个变体另列报告，没有混入前面的初始化消融。

如果目标是继承**已训练 shared 的现有知识**，同一个初始化函数也支持非零 `B0`：捕获 trained shared 的 A/B 后令 `A1=A0+D,A2=A0-D,B1=B2=B0`。这是 warm start；公平比较时，shared 基线也应获得同样的额外训练预算。当前命令使用未训练参考，不包含这个额外训练阶段。

实现位于 [alignment.py](alignment.py)。检查覆盖有效因子、首步 B 梯度、后续路由梯度、RNG 独立和非零 B warm start，完整 [24 项服务器检查通过](results/centered_initialization_tests.log)。

### 仅初始化对齐的实跑结果

按上述命令完成 30 epochs，训练量仍为 1,200 个序列、118,740 tokens，adapter/router 实际学习率仍为 3e-4。按 GPU 上实际保存的因子计算，有效 A 的最大逐元素误差为 `1.69e-9`，各层 RMS 比例约为 `1.000000`，已经消除原来约 0.707 的均值尺度差异。

| 方法 | EM | Token F1 |
| --- | ---: | ---: |
| shared | 52.5% | 55.89% |
| Poly-2，原独立初始化 | 27.5% | 28.50% |
| Poly-2，shared-centered 初始化 | 37.5% | 37.50% |

这次初始化方案使 EM 增加 10 个百分点：新增答对 9 题，同时丢失原来答对的 5 题，净增加 4/40。它仍低于 shared，不能称为已经把最终问答表现对齐；也不能由单一 seed 推断普遍收益。路由平均归一化熵仍为 0.99957，尚未出现明显稀疏分工。

这是包含“均值保持的 skill 初始化＋精确均匀的初始门控”的方案消融；没有分别隔离这两部分，也没有调整 Adam 的几何、router learning rate 或训练目标。完整 [配置与指标](results/poly2_centered_30ep/summary.json)、[逐题对照](results/poly2_centered_30ep/comparison.json)、[初始化诊断](results/poly2_centered_30ep/poly2/initialization.json) 均已保存，训练权重留在服务器。

## 公共因子＋残差版本：poly2cr

新增 `--methods poly2cr`，直接训练四个坐标：

```text
q_d = w_d0 - w_d1                       # 复用原 Poly normalized-sigmoid router
A_d = common_a + q_d * residual_a
B_d = common_b + q_d * residual_b
A_1 = common_a + residual_a;  A_2 = common_a - residual_a
B_1 = common_b + residual_b;  B_2 = common_b - residual_b
```

这是原两 skill 因子混合的公共/残差坐标，改变的是优化参数化。只保留一份公共 A/B 和一份残差 A/B，原独立 skill banks 已移除；总参数仍是两份 LoRA＋router，而非额外叠加第三份 LoRA。

初始化从同 seed 的未训练 shared 获取 `common_a=A0, common_b=0`；`residual_a=D` 的 RMS 与 A0 一致，`residual_b=0`，router logits 为 0。两份隐含 skills 为 `A0±D`，与前面的均值保持初始化使用相同的私有扰动协议，没有 warm start 或额外文章训练。

### 公共 Adam 与梯度裁剪

| 参数组 | AdamW 设置 | 梯度裁剪 |
| --- | --- | --- |
| common_a/common_b | LR 3e-4，betas=(0.9,0.999)，eps=1e-8，weight decay=0；与 shared 完全相同 | 只对全部公共因子计算 norm，阈值 1.0 |
| residual_a/residual_b | 默认 LR 3e-4，可用 `--residual-lr` 指定 | 与 router 构成独立 specialization 块，norm 阈值 1.0 |
| router | 默认 LR 3e-4，可用 `--router-lr` 指定 | 不进入公共块的裁剪 norm |

三个参数组的 Adam moments 按参数独立保存。残差或 router 梯度再大，也不会改变公共因子的裁剪系数。测试向 specialization 注入 `1e8` 梯度，并验证公共梯度、三步 Adam 更新及 exp_avg/exp_avg_sq 与 shared 匹配。前向公式、梯度坐标变换、参数预算、后续路由梯度及 checkpoint 恢复也已检查：[29 项服务器检查全部通过](results/common_residual_tests.log)。

公共优化规则相同，不代表学习路由后的公共梯度仍相同。用于验证对齐的 `--freeze-specialization` 控制把残差/router 的 learning rate 设为 0，保持 q=0；此时公共部分应复现 shared。正常实验不使用该开关。

### 运行相同 case

```bash
python -m projects.poly_encoding.case_study \
  --model models/Qwen2.5-1.5B-Instruct --local-files-only \
  --methods poly2cr --epochs 30 --poly-residual-scale 1.0 \
  --lr 3e-4 --residual-lr 3e-4 --router-lr 3e-4 \
  --device cuda --dtype bfloat16 \
  --output-dir runs/poly_encoding/poly2cr_30ep
```

shared 等价性控制使用相同命令，追加 `--freeze-specialization`，并把输出目录改为 `runs/poly_encoding/poly2cr_shared_control_30ep`。两组均为同一模型 revision、seed=42、10 篇短文、40 道留出题、30 epochs，每组 1,200 次更新和 118,740 个训练 tokens。

实现：[common_residual.py](common_residual.py)；优化器和独立裁剪：[case_study.py](case_study.py)。`poly2cr` 使用本例的 adapter.pt/restore_adapter_checkpoint 格式；通用 MTTL expert merge/export 尚未接入，`materialized_skills()` 可查看重建的两份 A/B。

### 新版本的实际结果与控制

两组 30-epoch 实验均完成。固定路由、残差不更新的控制与 shared：

- 30 个 epoch 的平均训练 loss 最大差值为 **0**，每个 epoch 的更新次数一致。
- 168 个公共 A/B 张量的最大差值为 **0**。
- 40 条原始生成回答全部一致，EM/F1 同为 **52.5% / 55.89%**。

这验证了公共参数、Adam 更新和公共梯度裁剪在 q=0 控制下的训练行为；正常版本启用路由后不再要求梯度/轨迹相同。控制结果不是可学习版本的效果分数。完整 [控制记录](results/poly2cr_shared_control_30ep/comparison_vs_shared.json)。

| 方法（30 epochs） | EM | Token F1 | 增量参数量 |
| --- | ---: | ---: | ---: |
| 10 个独立 LoRA | 32.5% | 45.78% | 17,633,280 |
| shared | 52.5% | 55.89% | 1,763,328 |
| Poly-2 原独立初始化 | 27.5% | 28.50% | 3,528,504 |
| Poly-2 仅初始化对齐 | 37.5% | 37.50% | 3,528,504 |
| **Poly-2 公共因子＋残差** | **37.5%** | **45.69%** | **3,528,504** |

新版本相较仅初始化对齐，F1 增加 **8.19 个百分点**；新增答对 5 题、丢失 5 题，EM 仍为 15/40。在这组单 seed case 中，以约 20.01% 的增量参数获得了与 10 个独立 LoRA 接近的 F1 和更高的 EM，但单 shared 仍更小、短答指标更高，不能据此宣称 Poly 普遍最优或统计非劣。

新版本最终训练 loss 为 0.00788，shared 为 0.03891；训练目标拟合得更好却仍有问答差距，不能简单归为训练不足。其 10 道干扰题 EM/F1 为 30% / 38.08%，低于仅初始化对齐的 40% / 40%。路由仍接近均匀，权重范围 0.4778–0.5222，平均归一化熵 0.99991。

### 改善、退步与格式差异

| 问题与正确答案 | shared | 仅初始化对齐 | 公共＋残差 |
| --- | --- | --- | --- |
| Orin South Seed Library 的地点？**Aspen Reach** | Cedar Bay | Colum Vale Observatory | Aspen Reach |
| Aster Vale Observatory 的 curator？**Mira Tal** | Mira Tal. | Mira Tal | Mira Talbot |
| Orin North Seed Library 的地点？**Juniper Port** | Juniper Port | Juniper Port | Orin North Seed Library is a fictional seed library in the Neral registry. It is based in Juniper Port. |

第一行是真实恢复正确事实；第二行是实体名称退步；第三行虽包含正确答案，因完整句子而 EM=0、F1=0.2105。保留完整生成文本，未用子串抽取替代原评分。[全部 40 题的六组逐项对照](results/poly2cr_30ep/comparison.json) 包括独立 LoRA、shared、原 Poly-2、初始化对齐、新版本及控制组；[新版本原始指标](results/poly2cr_30ep/summary.json)、[路由诊断](results/poly2cr_30ep/routing_diagnostics.json) 与日志一并保存。

## Router 学习率消融：只改变 router LR

针对默认 router 是否学习不足，事先固定 **10×（0.003）和 100×（0.03）** 两组对照。训练使用原 `poly2cr` 代码，没有修改训练循环或添加会影响更新的 instrumentation。公共与残差 learning rate 仍为 3e-4，公共 Adam、独立裁剪、模型、seed=42、冷启动因子、扰动、数据顺序和 30 epochs 均不变。

[严格配置核验](results/router_lr_comparison/summary.json) 确认：除原始/生效 router LR、输出目录和开始时间等元信息外，配置相同；训练源码 SHA256、初始化 JSON、文章和题目也一致。每组仍为 1,200 次更新、118,740 个训练 tokens。两组是预先固定的探索性 case 对照，没有继续按这 40 题搜索更多学习率。

### 问答与文档路由变化

| 方法 / Router LR | EM | Token F1 | mean abs(q) | 文档间 normalized JS |
| --- | ---: | ---: | ---: | ---: |
| shared（无 router） | 52.5% | 55.89% | — | — |
| poly2cr，0.0003 | 37.5% | 45.69% | 0.00775 | 0.0000854 |
| poly2cr，0.003 | 32.5% | 42.09% | 0.03790 | 0.0017833 |
| **poly2cr，0.03** | **47.5%** | **55.01%** | **0.15063** | **0.0262089** |

JS 是每层 10 个文档的路由分布相对于该层平均分布的 Jensen–Shannon 差异，再按 log(2) 归一化并对 84 层平均；它区分“所有文档偏向同一 skill”和“不同文档使用不同权重”。0.03 的文档 JS 约为原来的 **307 倍**，权重范围从 0.4778–0.5222 扩大到 0.2001–0.7999，平均归一化熵从 0.99991 降到 0.97218。门控变化更强本身不代表问答更好，0.003 的结果就是反例。

0.03 相对原设置新增答对 6 题、丢失 2 题，净增 4/40；EM 增加 **10 个百分点**、F1 增加 **9.32 个百分点**。仍比 shared 少答对两题、F1 低约 0.88 个百分点。该结果只覆盖本组单 seed 合成短文，不能宣称 0.03 是普遍最优值。

### 路由真的被使用了吗：固定 checkpoint 的推理消融

每个训练后 checkpoint 都重新加载，确认正常生成与原保存的 40 条回答完全一致，然后仅在推理时改变 router。均匀路由把 logits 置零（q=0）；错位路由让全部 84 层的已知文档行统一循环移位一位，保留权重分布，改变文档对应关系。问题文本、公共/残差因子和解码设置不变。

| Router LR | 学到的正确路由 EM / F1 | 均匀路由 EM / F1 | 文档路由错位 EM / F1 |
| --- | ---: | ---: | ---: |
| 0.0003 | 37.5 / 45.69 | 50.0 / 54.50 | 40.0 / 44.50 |
| 0.003 | 32.5 / 42.09 | 15.0 / 17.73 | 10.0 / 10.00 |
| **0.03** | **47.5 / 55.01** | **10.0 / 10.00** | **0.0 / 0.00** |

因此旧设置并非 router 完全不动：它已有弱文档差异，但移除路由反而改善了这套留出 QA，说明该 checkpoint 的路由净贡献为负。0.03 的模型强烈依赖正确文档对应关系，说明新 router 学到了有用的文档路由；仅看熵接近 1 无法作出这种判断。

这些是**同一训练后模型的推理消融，不是新的训练分数**。均匀路由对应的是该 checkpoint 联合训练后的公共因子 Ac/Bc，不是原始独立训练的 shared。所有消融结束后都恢复路由，并逐张量核验全部 adaptation 参数与开始时完全相同；没有 optimizer step，也没有修改 checkpoint。

### 梯度与残差贡献诊断

固定选取训练序列 `[1,14,27,39]`（文档 1、4、7、10）做训练后 backward 探针。三组模型的这四个 probe 均有非零 router 梯度，当前文档的全部 168 个 router 坐标均非零；specialization 梯度在这 12 个 probe 中均未触发阈值 1 的裁剪。已知文档 router 的 sigmoid 饱和比例均为 0。该证据只覆盖这些**训练后探针**，没有把它当成完整训练历史的梯度记录。

高熵或小 q 也不意味着残差无效，因为残差范数可以补偿。平均 `abs(q)*norm(Da)/norm(Ac)` 为 0.01535 / 0.05230 / 0.15574；对应 B 的比例为 0.02675 / 0.07278 / 0.17301，分别对应原设置 / 10× / 100×。这些是因子坐标诊断，不直接等同于答案质量或完整 DeltaW 的贡献。

### 改善与退步案例

| 问题与正确答案 | 原 router LR=0.0003 | LR=0.03 | shared |
| --- | --- | --- | --- |
| Aster Ridge Observatory 信号颜色？**violet** | Blue | violet | Vela West |
| Lumen Vale Observatory 信号颜色？**teal** | teal | Sapphire | teal |
| Vela West Archive 的 curator？**Enzo Marr** | Vela West Archive is a fictional archive in the Neral registry. Its curator is Enzo Marr. | Enzo Marr | Alden Vale |

第一行恢复了正确事实，第二行是真实退步，第三行相对原设置主要改善了短答格式，不能全部解释成新增知识。全部 40 题和三种 LR 的原始回答见 [逐题对照](results/router_lr_comparison/case_comparison.json)。

### 复现与产物

仅提高 router LR 的实际命令（其他参数沿用旧 run 的默认值）：

```bash
python -m projects.poly_encoding.case_study \
  --model models/Qwen2.5-1.5B-Instruct --local-files-only \
  --methods poly2cr --poly-residual-scale 1.0 --epochs 30 \
  --router-lr 0.03 --device cuda --dtype bfloat16 \
  --output-dir runs/poly_encoding/poly2cr_router100x_30ep
```

10× 对照把 `--router-lr` 改为 `0.003`，输出目录改为 `poly2cr_router10x_30ep`。原默认值没有被更改。新增的 [analyze_router.py](analyze_router.py) 对保存产物做配置、QA 与路由统计校验；[probe_router.py](probe_router.py) 执行不更新权重的梯度与推理消融。训练源码保持不变，原 29 项训练检查仍适用；新分析脚本已通过编译、配置差异校验、指标复算及实际 checkpoint 回放。

- [合并实验报告](results/router_lr_comparison/experiment_report.json)：QA、路由、消融与梯度摘要
- [配置与路由统计](results/router_lr_comparison/summary.json)、[全部逐题回答](results/router_lr_comparison/case_comparison.json)
- [消融原始结果](results/router_lr_probe/summary.json)：每组恢复后回答与保存回答完全一致，参数最终恢复检查全部通过
- [0.003 原始训练结果](results/poly2cr_router10x_30ep/summary.json)、[0.03 原始训练结果](results/poly2cr_router100x_30ep/summary.json)

## 结果、检查与恢复

- [1 epoch 原始结果](results/paper_like/summary.json)
- [30 epochs 汇总](results/exploratory_30ep/summary.json)、[40题逐项对照](results/exploratory_30ep/case_comparison.json)、[路由诊断](results/exploratory_30ep/routing_diagnostics.json)
- [29项服务器检查全部通过](results/common_residual_tests.log)，包括公共/残差梯度坐标、独立裁剪与 Adam moments、初始化、Poly/shared 等价性及 checkpoint 恢复
- [模型/硬件来源](results/provenance.json)、[环境包版本](results/environment_freeze.txt)

30 epochs 的四个方法分别执行后合并汇总；每个方法的 `run_config.json` 保存原始命令配置。原先顺序入口在独立 LoRA 完成并落盘后停止，避免重复执行已经单独启动的后续方法。并行运行的 elapsed time 不用于速度比较。

`results/source_snapshot/` 保留与实验配置中源码 SHA256 对应的训练脚本。原初实跑后修复了 checkpoint 恢复辅助函数的 CPU/GPU 设备一致性；后续新增 Poly-1 与等价性审计，保留原表的原始结果。审计版本源码位于 `results/poly_equivalence_audit/source_snapshot/`，之后把 shared/Poly-1 加入了默认方法列表。原始纯文本 prompt 的预检不计入上述表格：它会在正确答案后续写虚构对话，正式实验统一采用 chat template。

训练后的 adapter checkpoints 留在服务器容器中，没有把模型权重提交进代码补丁：

```text
/workspace/poly-prag-case-20261130/runs/poly_encoding/paper_like/{lora,poly2,poly3}/adapter.pt
/workspace/poly-prag-case-20261130/runs/poly_encoding/exploratory_30ep/lora/adapter.pt
/workspace/poly-prag-case-20261130/runs/poly_encoding/exploratory_poly2_30ep/poly2/adapter.pt
/workspace/poly-prag-case-20261130/runs/poly_encoding/exploratory_poly3_30ep/poly3/adapter.pt
/workspace/poly-prag-case-20261130/runs/poly_encoding/exploratory_shared_30ep/shared/adapter.pt
/workspace/poly-prag-case-20261130/runs/poly_encoding/audit_poly1_30ep/poly1/adapter.pt
/workspace/poly-prag-case-20261130/runs/poly_encoding/poly2_centered_30ep/poly2/adapter.pt
/workspace/poly-prag-case-20261130/runs/poly_encoding/poly2cr_30ep/poly2cr/adapter.pt
/workspace/poly-prag-case-20261130/runs/poly_encoding/poly2cr_shared_control_30ep/poly2cr/adapter.pt
/workspace/poly-prag-case-20261130/runs/poly_encoding/poly2cr_router10x_30ep/poly2cr/adapter.pt
/workspace/poly-prag-case-20261130/runs/poly_encoding/poly2cr_router100x_30ep/poly2cr/adapter.pt
```

`restore_adapter_checkpoint(base_model, checkpoint_path, expected_dataset_sha256=...)` 可把 adapter/router 恢复到同一基座；推理时仍需使用相同 tokenizer、chat template 和正确文档 ID。各 checkpoint 的 `model` 字段保存本次本地基座路径，模型 revision 见 provenance。
