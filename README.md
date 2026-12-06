# C-Eval 小语言模型基准评测、改进与消融

> 远端仓库：<https://github.com/next-zeta/ceval-slm> ｜ 分支 `main`

新一轮使用 **`Qwen/Qwen2.5-1.5B-Instruct`** 和完整选项匹配。A/B/C/D 请从 [1.5B 重跑指南](docs/1.5B重跑指南.md) 开始。指南包含成员分工、模型下载、试跑、正式评测、交叉复现和提交命令。

新一轮评测默认使用 C-Eval **val** 的 **400 题、14 个学科**，其中原始 200 题加上 9 门人文社科学科的 200 题。新增题按学科配额和固定随机种子 42 抽取，配套少样本来自独立的 **dev** 划分。每项对照在同一台设备上使用同一份题目和同一套评分规则。400 题的配额、复现命令及 200 题历史日志的核验方法见 [1.5B 重跑指南](docs/1.5B重跑指南.md)。下文其余运行示例包括前一轮 **`Qwen/Qwen2.5-0.5B-Instruct`** 的历史流程。

> 本仓库不是"刷分"仓库。考核看的是：基线能否被队友按 README 一次跑通、每次改动是否单变量受控、
> 逐题日志能否反算出总表里的每个数字。

---

## 1. 现在能做什么

| 能力 | 入口 |
| :--- | :--- |
| 生成 200 题子集 + 少样本池（可复算 md5） | `src/prepare_data.py` |
| 基线 / 提示词 / few-shot / 投票 / 批量推理 | `src/run_eval.py` + `configs/*.json` |
| 逐题日志与汇总（含环境快照、commit） | 自动写入 `logs/<exp_id>/` |
| 从日志反算实验总表 | `src/report.py` |
| 答案抽取器回归测试 | `tests/test_extract.py` |

明确**不做**：不训练、不微调、不改网络结构、不手写算子、不调用付费 API。

---

## 2. 目录结构

```
ceval-slm/
├── README.md                  ← 你正在看的文件
├── requirements.txt
├── 方案.md                    ← 组内冻结的方案（v0.3）
├── configs/                   ← 每个实验一份配置，只改一个变量
│   ├── base.json  prompt.json  fewshot.json  vote.json  batch.json  final.json  ablation.json
├── data/
│   ├── ceval_subset_200.json  ← 评测集（抽出来后入库）
│   ├── ceval_fewshot_pool.json
│   └── subset_manifest.json   ← md5 / 种子 / 题量 / 来源
├── src/
│   ├── prepare_data.py        ← 抽样脚本（成员 A）
│   ├── run_eval.py            ← 统一推理与计时（成员 B 维护）
│   ├── prompts.py             ← 提示模板（冻结）
│   ├── extract.py             ← 答案抽取（冻结，成员 C 校验）
│   ├── metrics.py             ← 指标计算
│   ├── provenance.py          ← commit / 环境可追溯（git 不在 PATH 时的回退）
│   └── report.py              ← 总表生成
├── tests/test_extract.py
├── logs/<exp_id>/{<exp_id>.jsonl, summary.json}   ← 正式实验证据，全部入库
└── docs/
    ├── 数据集说明.md            ← 学科选择理由、val 题量、变更记录
    ├── 实验记录总表.md
    ├── 交叉复现记录.md
    ├── 结果分析.md
    ├── 成员贡献表.md
    └── AI辅助声明.md
```

---

## 3. 环境准备

### 3.1 Python

需要 **Python ≥ 3.10**（`prepare_data.py` 用到 `Path.write_text(newline=...)`）。

```powershell
python --version
```

### 3.2 安装依赖

从最新 `main` 克隆后，在仓库根目录用 PowerShell 创建独立环境。以下命令直接调用虚拟环境的 Python，无需激活脚本。

```powershell
python -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r requirements.txt
```

以下上手命令使用 CPU 路线。已有可用环境的组员可将 `$python` 指向该环境的解释器，并记录实际版本。基线和个人改进使用同一台电脑、设备、精度、线程设置和依赖版本。

```powershell
& $python -c "import sys, torch, transformers, huggingface_hub; print(sys.version.split()[0], torch.__version__, transformers.__version__, huggingface_hub.__version__)"
```

### 3.3 git 不在 PATH 时

本机实测：git 2.55 已安装在 `C:\Program Files\Git\cmd\git.exe`，但没有加入 PATH。
两种处理方式（任选其一）：

```powershell
# 方式一：当前会话临时生效
$env:Path += ';C:\Program Files\Git\cmd'

# 方式二：永久加入用户 PATH（无需管理员）
[Environment]::SetEnvironmentVariable(
  'Path',
  [Environment]::GetEnvironmentVariable('Path','User') + ';C:\Program Files\Git\cmd',
  'User')
```

首次提交前还要配置身份（只配一次）：

```powershell
git config user.name  "你的名字"
git config user.email "你的邮箱"
```

### 3.4 模型下载

```powershell
# 在仓库根目录运行；模型目录 models/ 已加入 .gitignore
$env:HF_ENDPOINT = 'https://hf-mirror.com'
$env:HF_HUB_OFFLINE = '0'
$revision = '7ae557604adf67be50417f59c2c2f167def9a775'
python -c "import sys; from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', revision=sys.argv[1], local_dir='models/Qwen2.5-0.5B-Instruct', allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model'], max_workers=2)" $revision

# 创建本机配置，不要修改被 Git 跟踪的 configs/base.json
Copy-Item .\configs\base.json .\configs\base.local.json
```

然后编辑 `configs/base.local.json`，把 `model` 改为本地模型目录：

```json
"model": "models/Qwen2.5-0.5B-Instruct"
```

Windows 路径可以在 JSON 中使用 `/`；若使用反斜杠，必须写成 `\\`。`base.local.json` 已由 `.gitignore` 忽略，
不会提交到仓库。模型权重目录 `models/` 同样已忽略。

镜像 `hf-mirror.com` 超时时，把 `HF_ENDPOINT` 换成官方站 `https://huggingface.co` 再执行同一条下载命令。
下载约 1 GB，重试可复用缓存。若不想把权重放进仓库目录，也可以去掉 `local_dir` 让它进默认缓存
`%USERPROFILE%\.cache\huggingface`，此时 `base.local.json` 保留默认模型名即可——评测代码会自动
把 revision 固定到上面这个值。下载成功后，后续评测使用 `$env:HF_HUB_OFFLINE = '1'`。

### 3.5 硬件与时间预算（预估，以 Day 1 实测为准）

| 设备 | 精度 | 单题耗时（16 token） | 200 题基线 |
| :--- | :--- | ---: | ---: |
| CPU 8 核 | float32 | 1.5–3 s | 5–10 min |
| RTX 3060 级 | float16 | 0.1–0.3 s | < 1 min |

实测值请填进 `docs/实验记录总表.md`，并把 `summary.json` 里的 `env` 字段一起保留。

---

## 4. 数据准备

正式实验直接使用仓库内的两份冻结数据。下方抽样命令用于复核数据生成过程，日常评测跳到本节末尾核对 MD5。

```powershell
# 走 HuggingFace（默认；国内先设 $env:HF_ENDPOINT='https://hf-mirror.com'）
python src/prepare_data.py --source hf

# 或：已手动下载 C-Eval 官方数据（含 val/ 与 dev/ 的 CSV 目录）
python src/prepare_data.py --source local --raw-dir data/raw/ceval
```

产物：

| 文件 | 内容 |
| :--- | :--- |
| `data/ceval_subset_200.json` | 200 题，字段 `subject/qid/question/options{ABCD}/answer/source_split` |
| `data/ceval_fewshot_pool.json` | 每科 3 题 dev 示例，评测时固定取前 2 题 |
| `data/subset_manifest.json` | 两个文件的 md5、种子、每科题量、来源、生成时间 |

脚本内置断言：总题数 200、每科恰好 40、学科数 5、少样本池与评测集**零交集**（含题干重复检查）。
任一条不通过直接报错退出，不会产出带病数据。

> 学科为什么是 `college_economics / accountant / physician / civil_servant /
> urban_and_rural_planner`，以及为什么不用 test 划分：见 [`docs/数据集说明.md`](docs/数据集说明.md)。

**核对全组题目一致**：

```powershell
Get-FileHash data/ceval_subset_200.json,data/ceval_fewshot_pool.json -Algorithm MD5
```

评测集 MD5 为 `496fefb60ec2610b6ff15115320b823d`，少样本池 MD5 为 `e7fec2189bf35cd50018ef8e824a85e0`。

---

## 5. 快速开始

### 5.1 自检（不加载模型、不联网，30 秒）

```powershell
python tests/test_extract.py     # 答案抽取器 18 条边界用例
python tests/test_pipeline.py    # 用合成数据跑通"抽样 → 自检 → 模板拼接"
python tests/test_metrics.py     # 题数与每题生成次数分离
python tests/test_run_eval.py    # 计时同步边界与 EOS 处理
python src/run_eval.py --config configs/base.json --dry-run   # 打印第 1 题完整输入
```

前四项自检只需 Python。`--dry-run` 读取冻结数据并打印首题提示词，核对题干、四个选项和作答提示；它不加载模型，用 `base.json` 即可，不依赖本机模型目录。

### 5.2 5 题试跑（Day 1 必做）

把 `$member` 改成自己的成员字母（A/B/C/D）。确认 §3.4 已生成 `configs/base.local.json`；下面所有命令都复用它，保证同一个人基线与改进用的是同一个模型快照。

```powershell
$member = 'A'
$env:HF_HUB_OFFLINE = '1'
python src/run_eval.py --config configs/base.local.json --limit 5 --exp_id "try_base_$member"
```

确认生成了 5 条逐题日志和一份 `summary.json`。检查单题耗时、输出长度与截断情况，正式基线按统一配置保留 `max_new_tokens=16`。

### 5.3 200 题基线

```powershell
python src/run_eval.py --config configs/base.local.json --exp_id "exp00_base_$member" --note "自己的设备型号、内存、线程设置与精度"
```

正式实验确认逐题 JSONL 恰好 200 行，`summary.json` 的 `n_samples` 为 200，并保留运行时 Git commit、设备和版本。每位成员用自己的同机基线做后续对照。

---

## 6. 实验矩阵与命令

| 编号 | 负责人 | 分支 | 唯一变量 | 命令 |
| :--- | :--- | :--- | :--- | :--- |
| `exp00_base_*` | 全员 | `main` | 无 | `--config configs/base.local.json` |
| `exp01_prompt` | A | `feat/prompt` | 输出契约强度 | `--config configs/prompt.json` |
| `exp02_fewshot` | B | `feat/fewshot` | 加 2-shot | `--config configs/fewshot.json` |
| `exp03_voting` | C | `feat/voting` | 3 采样多数投票（600 次调用） | `--config configs/vote.json` |
| `exp04_batch` | D | `feat/batch` | `batch_size=4/8` | `--config configs/batch.json --batch_size 8` |
| `exp05_final` | D | `feat/final` | 组合方案（Day 2 晚定） | `--config configs/final.json` |
| `exp06_ablation` | D | `feat/final` | 去掉一个模块 | `--config configs/ablation.json` |

`configs/final.json` 目前是占位：Day 2 晚确定组合后再改，改完在 `docs/实验记录总表.md` 里写明组合内容。

基线以外的实验仍须使用各自配置，不能用 `base.local.json` 替代，否则会丢失对应实验变量。若要让这些实验也从本地模型目录加载，
按需复制对应配置（例如 `configs/prompt.json` → `configs/prompt.local.json`），把副本中的 `model` 改为
`models/Qwen2.5-0.5B-Instruct`，并用该 `.local.json` 运行。

### 6.1 批处理对照与提示词复现（D）

批处理对照只调整批大小，其余与基线配置完全一致。在项目根目录、已激活 §3 虚拟环境后执行：

```powershell
$env:HF_HUB_OFFLINE = '1'
python src/run_eval.py --config configs/base.local.json --batch_size 4 --limit 5 --exp_id try_batch_D
python src/run_eval.py --config configs/base.local.json --batch_size 4 --exp_id exp04_batch4_D
python src/run_eval.py --config configs/base.local.json --batch_size 8 --exp_id exp04_batch8_D
```

正式对照用 `total_elapsed_s` 计算加速比，并按学科和题号匹配逐题输出；批处理只改吞吐，逐题结果应与基线逐条一致。

复现 A 的 `strict_fmt` 时，用 `configs/prompt.json` 的提示词与解码设置，只把 `model` 指向同一份本地模型：

```powershell
Copy-Item .\configs\prompt.json .\configs\prompt.local.json
# 编辑 configs/prompt.local.json，把 model 改为 models/Qwen2.5-0.5B-Instruct
python src/run_eval.py --config configs/prompt.local.json --limit 5 --exp_id try_prompt_A_repro_D
python src/run_eval.py --config configs/prompt.local.json --exp_id exp01_prompt_A_repro_D
```

实验生成的 `summary.json` 和逐题 `.jsonl` 保存在 `logs/<exp_id>/`。已有同名日志时换一个实验编号，不要覆盖。
D 的本机复现结果与从零验证状态见 [交叉复现记录](docs/交叉复现记录.md)。

---

## 7. 指标与评分规则

### 7.1 计时口径（全组统一，别自己改）

计时覆盖 `model.generate()`，模型加载、题目读取、tokenize、输入张量传输、decode 和写日志在计时区间之外。CUDA 和 MPS 在计时开始前同步一次，在生成返回后等待设备完成再停止计时。CPU 使用同步执行。

批量推理把同一个批次的各次生成耗时相加，再按实际批内题数分摊。JSONL 记录 `batch_index` 和实际 `batch_size`。分摊每题耗时是吞吐口径，尾批按实际题数计算。

### 7.2 答案抽取（见 `src/extract.py`）

新评测默认使用 `exact_option_text`。旧版三条规则仍按下列优先级执行，同一规则多次命中取最后一次：

1. `答案：X` / `答案: X` / `答案是X`；
2. 独占一行的单个字母（可带句号）；
3. `选 X` / `应选 X`。

前三条均未命中时，`exact_option_text` 会尝试识别首个非空行的“字母 + 完整选项文本”（例如 `D. 44`）。字母与正文必须对应题面上的同一选项，且后续不能出现另一个选项行。只根据题面提取，不看参考答案；提取后才判对错。所有规则均未命中则计错，且标为格式无效。

新一轮基线、改进、消融及交叉复现统一使用 `exact_option_text`。评分方式记录在汇总的 `answer_parser` 字段。旧日志缺少该字段时按 `legacy` 解读；复现旧成绩可显式传 `--answer-parser legacy`。`base_C_rerun`、`vote_C_rerun`、`final_D`、`ablation_D` 是历史配置，明确保留旧规则，不能和新版直接混比。评分方式变更时，所有纳入同一对照的结果都要统一复评并注明版本，不覆盖原始日志。只换评分规则时可用 `scripts/rescore_option_text.py` 复评历史逐题输出，无需重新生成。

### 7.3 指标

| 指标 | 定义 |
| :--- | :--- |
| `accuracy` | 答对题数 / 全部评测题数（总分母恒为 200，错题不剔除） |
| `format_valid_rate` | 抽取到唯一选项的题数 / 全部题数 |
| `truncation_rate` | 至少一次生成达到 `max_new_tokens` 且未命中模型任一 EOS 的题数 / 全部题数 |
| `total_elapsed_s` | 逐题耗时之和（只含 generate） |
| `avg_elapsed_ms` | 总耗时 / 题数，换算为毫秒 |
| `n_calls` / `total_n_calls` | 每题生成数及其总和，200 题三次投票为 600 |
| `total_generate_api_calls` | 实际 `generate` 调用数，200 题单次生成且 `batch_size=4` 时为 50 |

---

## 8. 日志与实验记录

每次运行自动写入：

```
logs/<exp_id>/<exp_id>.jsonl   ← 一行一题，含完整输入、各次生成 token、解析文本和耗时
logs/<exp_id>/summary.json     ← 汇总 + 环境快照 + commit + 子集 md5
logs/<exp_id>/failure.json     ← 运行异常时记录阶段、已完成题数和错误信息
```

`summary.json` 记录代码版本、数据指纹、运行时实际精度和 PyTorch 线程数。实验默认模型的空 `model_revision` 会解析到项目约定的版本 `7ae557604adf67be50417f59c2c2f167def9a775`，汇总同时记录模型加载器提供的实际 revision。

旧字段 `raw_output` 继续保存用于解析的文本，去除了特殊 token 和首尾空白。`generations` 逐次记录完整生成 token ID、解析用文本、抽取规则和截断状态，完整 token 序列包含 EOS 以及批处理填充。运行捕获到异常时，已落盘的 JSONL 和 `failure.json` 一起留存，修复后用新实验编号完整重跑。

生成对照表并与手填表逐格核对：

```powershell
python src/report.py --logs logs
python src/report.py --logs logs --out docs/实验记录总表_自动生成.md
```

> `logs/` 下的文件是正式实验证据，**必须提交**，不要加进 `.gitignore`。

---

## 9. 分支与提交约定

- `main`：只接受已跑完对照实验的合并；
- `feat/prompt`、`feat/fewshot`、`feat/voting`、`feat/batch`：一人一分支；
- 提交信息建议：

```
feat(prompt): 输出契约模板 strict_fmt
exp(prompt): exp01_prompt_A 200题完成 acc=0.xx 耗时 xx s
data: 锁定 200 题子集 md5=xxxx
docs: 补充交叉复现记录
```

- 每条正式结果都必须对应一个 commit，并把这个 hash 填进实验总表。

### 9.1 推送到远端（成员 A）

先在 GitHub / Gitee 上建一个**空仓库**（不要勾选自动生成 README），然后：

```powershell
git remote add origin https://github.com/<你的账号>/ceval-slm.git
git push -u origin main
```

推完把仓库地址填回《分工.md》的「Git 仓库地址」，并拉三位队友进来：

```powershell
# 队友第一次拉取
git clone https://github.com/<你的账号>/ceval-slm.git
```

> `logs/` 里是真实运行记录、`data/` 里是 200 道公开题库，都可以公开；模型权重不入库。
> 若不想公开，把仓库设为私有并添加协作者即可。

---

## 10. 复现自检清单

- [ ] 干净环境按 §3 装完依赖，`python -c "import torch"` 通过
- [ ] `python tests/test_extract.py` 全绿
- [ ] 仓库内两份冻结数据的 MD5 与 §4 一致
- [ ] `--limit 5` 试跑能跑通，5 条 JSONL 字段齐全
- [ ] `--dry-run` 打印的输入里没有泄露答案
- [ ] `logs/` 里能查到 commit、环境版本、子集 md5

---

## 11. 常见问题

**HF 下载超时**：设 `$env:HF_ENDPOINT='https://hf-mirror.com'`；或在本机下载后把 `HF_HOME` 指过去。

**torch 装成了 CUDA 版**：`pip uninstall torch` 后按 §3.2 的 CPU index 重装。

**内存不足**：0.5B 模型 fp32 约 2 GB 内存 + 推理开销；降到 `batch_size=1`，或关掉其他程序。

**截断率高（>20%）**：查看 `raw_output` 并记录截断比例。截断题仍按同一解析规则评分，正式对照保持统一的 token 上限。

**四个人基线差很多**：正常。精度、内存带宽、是否用显卡都不同；每人只和自己的改进比。

**报错"已有日志"**：换一个 `--exp_id`；确实要覆盖再加 `--overwrite`（正式实验不建议）。

---

## 12. 来源与许可

- 数据：[C-Eval](https://github.com/hkust-nlp/ceval)（`ceval/ceval-exam`，学术使用需遵守其许可与引用要求）；
- 模型：[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)（Apache-2.0）；
- 推理框架：PyTorch + HuggingFace Transformers；
- 评测代码：本组自写，`src/` 下四个模块为原创实现，未复制第三方评测脚本。

AI 辅助使用情况见 [`docs/AI辅助声明.md`](docs/AI辅助声明.md)。

---

## 13. 当前状态

- 2026-11-25：仓库建立；200 题子集与少样本池冻结在 tag `v0.1-data`。
- 2026-11-26 ~ 12-05：完成 1.5B 迁移、400 题扩展（14 科）、四项改进同机对照、四组组合实验与四条交叉复现。
- 2026-12-06：**实验与文档基本定稿**。
  - 实验数据：[实验记录总表](docs/实验记录总表.md)
  - 结果汇总与统计检验：[1.5B 400 题结果汇总](docs/1.5B-400题实验结果汇总.md)
  - 复现记录：[交叉复现记录](docs/交叉复现记录.md)
  - 复现任务单：[1.5B 交叉复现任务单](docs/1.5B交叉复现任务单.md)
- 待办：实验记录总表复核、结果分析正文、贡献表与 AI 声明、PPT 排练。
