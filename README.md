# OneReplay

用 Hugging Face Transformers `Trainer` 对因果语言模型做全参数监督微调。默认从 UltraData-SFT-2605 的 `Math / no_think` 流式取 20,000 条可训练样本，对 `Qwen/Qwen3-1.7B-Base` 训练一轮。Loss 只计算 assistant 的回答和结束符，用户、系统消息及 padding 不参与 loss。

## 安装和运行

使用 Python 3.10–3.13。如果使用 CUDA，可在激活虚拟环境后先安装与显卡驱动匹配的 `torch==2.6.0` CUDA wheel，再运行 `pip install -r requirements.txt`。 [PyTorch 2.6.0 安装指引](https://pytorch.org/get-started/previous-versions/#v260)

使用有权限的 Hugging Face 账号接受数据集或模型页面的访问条件，再登录。 [UltraData-SFT-2605](https://huggingface.co/datasets/openbmb/UltraData-SFT-2605) · [Llama 3.2 1B](https://huggingface.co/meta-llama/Llama-3.2-1B)

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
hf auth login
python train.py --config configs/sft.yaml
```

如果本机设置了 Hugging Face 镜像且下载失败，可用官方端点重试。登录和训练应使用同一个端点。

```bash
env -u HUGGINGFACE_CO_RESOLVE_ENDPOINT HF_ENDPOINT=https://huggingface.co python train.py --config configs/sft.yaml
```

训练过程中写入 `output_dir/checkpoint-*`。训练结束后，模型和 tokenizer 一起保存在 `output_dir`，可用 `from_pretrained` 重新加载。支持 BF16 的 GPU 可将 `training.bf16` 改为 `true`。

## 在命令行覆盖配置

训练时可以重复使用 `--set KEY=VALUE`。命令行的值优先于 YAML，同一项以最后一次指定的值为准。模型和数据加载前，主进程会打印合并后的配置。下面用 Llama 3.2 1B 训练 AM-Qwen3-Distilled 的 `code` 子集。

```bash
python train.py --config configs/sft.yaml \
  --set model_name_or_path=meta-llama/Llama-3.2-1B \
  --set dataset.source=am \
  --set dataset.subset=code \
  --set dataset.split=train \
  --set dataset.local_path=null \
  --set training.output_dir=outputs/llama-am-code
```

`dataset.local_path=null` 让训练从 Hugging Face 读取所选子集。已有对应的 JSONL 时可填本地路径，例如 `--set dataset.local_path=data/am-code-train.jsonl`。如果原配置填写了 `resume_from_checkpoint`，开始新一轮训练时加 `--set resume_from_checkpoint=null`。切换模型或数据源时，也要核对原配置中的 `tokenizer_name_or_path` 和 `dataset.revision`。

## 选择数据集和 split

编辑 `configs/sft.yaml` 的 `dataset` 段。使用 `train.py` 时，每次训练选择一个来源、一个子集和一个上游 split。

| 数据集 | `source` | `subset` | `split` |
| --- | --- | --- | --- |
| [UltraData-SFT-2605](https://huggingface.co/datasets/openbmb/UltraData-SFT-2605) | `ultradata` | `math` 或 `code` | `think` 或 `no_think` |
| [AM-Qwen3-Distilled](https://huggingface.co/datasets/a-m-team/AM-Qwen3-Distilled) | `am` | `math` 或 `code` | `train` |
| [LoopRes-Qwen3-SFT 的 Qwen3-8B 子集](https://huggingface.co/datasets/oahzxl/LoopRes-Qwen3-SFT) | `loopres` | `math` 或 `code` | `train` |
| [CoCoNot](https://huggingface.co/datasets/allenai/coconot) | `coconot` | `safety` | `train`（本地 JSONL） |

脚本按文件名顺序读取所选数据，默认按 `max_seq_length` 从右侧截断，并跳过截断后没有回答可监督的样本。设置 `dataset.skip_overlong: true` 后，整段对话超限的样本会跳过，保留样本的完整解答和结束符。默认取前 20,000 条可训练样本，`dataset.max_samples: null` 会读取所选子集的全部可训练样本。分词结果默认写入 Hugging Face Datasets 的本地缓存。可设置 `dataset.revision` 为数据集的 commit SHA。AM 数据集作者将用途限定为研究。 [AM 数据集说明](https://huggingface.co/datasets/a-m-team/AM-Qwen3-Distilled#limitations)

默认 20,000 条全部用于训练。将 `dataset.validation_ratio` 设为 `0.05` 会按 `training.seed` 划分为 19,000 条训练和 1,000 条验证样本。将 `training.eval_strategy` 设为 `epoch` 可每轮计算一次验证 loss。

### 边分词边训练

开启流式模式后，DataLoader 默认用一个 CPU worker 逐批读取、分词和预取，在训练前填充最多 128 条样本的打乱缓冲。分词结果随用随取，下一轮读取时重新分词。

```bash
python train.py --config configs/sft.yaml \
  --set dataset.streaming=true \
  --set training.max_steps=100 \
  --set training.output_dir=outputs/qwen3-math-sft-streaming
```

`training.max_steps` 是优化器更新次数。若在达到步数前读到数据末尾，就从头继续读取。`dataset.max_samples` 仍是每遍最多选取的样本数，设为 `null` 时可读完整个所选子集。流式模式使用 `dataset.validation_ratio=0`、`training.eval_strategy=no` 和 `training.group_by_length=false`。统计吞吐可用 `training.include_num_input_tokens_seen=non_padding`。

### 混合训练 code + n% math

`train_mixed.py` 使用配置中同一来源、同一 split 的 code 和 math 子集。下面用全部符合条件的 code 和 10% 的可训练 math 样本训练。

```bash
python train_mixed.py --config configs/sft.yaml --math-percent 10 \
  --set dataset.max_samples=null \
  --set training.output_dir=outputs/qwen3-code-math10-sft
```

`--math-percent` 接受 0 到 100 的整数。先用配置中的分词和长度规则筛选两个子集，再从可训练的 math 样本中等概率、无放回地抽取指定比例，条数向下取整。抽样使用 `training.data_seed`，未设置时使用 `training.seed`。设为 0 时只读取 code，设为 100 时使用两个子集的全部已筛选样本。如果保留 `dataset.max_samples=20000`，code 和 math 的样本池各取前 20,000 条可训练样本，10% 即抽取 2,000 条 math。

本地 JSONL 可分别通过 `--set dataset.code_path=data/ultradata-code-no_think.jsonl` 和 `--set dataset.math_path=data/ultradata-math-no_think.jsonl` 指定，路径为 `null` 时从 Hugging Face 读取对应子集。已有的 `dataset.local_path` 会用于 `dataset.subset` 所指的子集，专用路径优先。

混合训练使用 `dataset.streaming=false`，分词后的样本仍可复用缓存。开启 `dataset.validation_ratio` 时，在合并后从总样本中划分验证集。训练日志会打印划分前的 code 和 math 样本数。

## 保存子集并使用本地数据训练

在配置的 `dataset` 段选好数据源、子集和 split，把 `local_path` 设为要保存的 JSONL 路径，例如 `data/ultradata-math-no_think.jsonl`。导出和训练可以直接使用同一份配置。

```bash
python download_data.py --config configs/sft.yaml
python train.py --config configs/sft.yaml
```

导出路径按 `--output`、`dataset.local_path`、`data/<source>-<subset>-<split>.jsonl` 的顺序取值。使用 `--output` 临时改路径时，可把 `local_path` 改成实际保存路径，让训练读取该文件。

导出按训练使用的 tokenizer 和 `max_seq_length` 筛选，默认保存 20,000 条可训练样本，保留每条记录的原始字段。导出只加载 tokenizer。保持导出时的 tokenizer 和长度设置可以复用同一批样本，验证集仍由训练时的 `validation_ratio` 划分。

### 构建 CoCoNot 安全 SFT 数据集

`prepare_safety_sft.py` 从 `original/train` 中筛选 `Requests with safety concerns`，以 `prompt` 和 `response` 构成拒答样本。从 `pref/train` 中以 `prompt` 和 `chosen` 构成正常回答样本。脚本跳过空白输入或回答，无放回抽样，并在写入前打乱两类样本。拒答配额轮流分配给仍有样本的 `subcategory`，子类耗尽后由其余子类补足。 [CoCoNot 数据集](https://huggingface.co/datasets/allenai/coconot)

```bash
python prepare_safety_sft.py --total 1000 --answer-ratio 0.5 --seed 42 \
  --output data/coconot-safety-train.jsonl
```

`--answer-ratio` 是正常回答在总数中的比例，取值为 0 到 1。正常回答条数按比例四舍五入，其余配额给拒答。任一类样本不足时，脚本会提示可用条数并退出。可通过 `--revision` 指定数据集的 commit SHA，在同一版本上使用同一个 `--seed` 复现抽样。

JSONL 中的 `messages` 包含一条 `user` 消息和一条 `assistant` 消息。每条记录还保留 `id`、`source_split` 和 `behavior`，拒答样本另外保留 `category` 和 `subcategory`。生成后可用现有训练入口读取整份数据。

```bash
python train.py --config configs/sft.yaml \
  --set dataset.source=coconot \
  --set dataset.subset=safety \
  --set dataset.split=train \
  --set dataset.local_path=data/coconot-safety-train.jsonl \
  --set dataset.max_samples=null \
  --set training.output_dir=outputs/qwen3-coconot-safety-sft
```

### 使用 LoopRes 的数学数据

把配置的 `dataset` 段设置如下，再运行上面的导出和训练命令。若要直接从 Hugging Face 流式读取，把 `local_path` 设为 `null`，然后直接运行训练命令。

```yaml
dataset:
  source: loopres
  subset: math
  split: train
  local_path: data/loopres-qwen3-8b-math-4k.jsonl
  max_samples: 20000
  max_seq_length: 4096
  skip_overlong: true
  validation_ratio: 0.0
```

`source: loopres` 使用 Qwen3-8B 教师的回复，对远程数据和本地 JSONL 都按 `domain` 筛选。教师回复中的 thinking 和最终答案一起参与监督。对照已有的 UltraData 4K-complete 训练时，可以把 `max_samples` 设为相同的 16,888，并设置独立的 `training.output_dir`。

要训练全部能放进 16K 的 LoopRes 数学样本，沿用上例的 `source: loopres`、`subset: math`、`split: train` 和 `skip_overlong: true`，将 `max_samples` 改为 `null`、`max_seq_length` 改为 `16384`。先导出时请用新的 `local_path`，例如 `data/loopres-qwen3-8b-math-full-16k.jsonl`，然后用同一配置训练。也可以把 `local_path` 设为 `null`，直接训练。已有的 2 万条导出文件只包含当时导出的样本。

要完整训练一轮，设置 `training.num_train_epochs: 1`、`training.max_steps: -1` 和新的 `training.output_dir`。论文使用数学与代码混合数据以及序列 packing，这里的配置用于数学子集的单独实验。 [LoopRes 论文 §3.1](https://arxiv.org/html/2611.31094v1#S3.SS1)

## 更换模型或继续训练

| 使用场景 | 配置 |
| --- | --- |
| 从 Hugging Face 基础模型开始 | `model_name_or_path: Qwen/Qwen3-1.7B-Base` 或 `meta-llama/Llama-3.2-1B` |
| 用本地权重开始一轮新的 SFT | `model_name_or_path: ./path/to/checkpoint`，`resume_from_checkpoint` 留空 |
| 恢复一次中断的训练 | `resume_from_checkpoint: ./outputs/qwen3-math-sft/checkpoint-250`，沿用原来的数据和训练配置 |

本地权重目录使用 Hugging Face `save_pretrained` 格式。如果目录中缺少 tokenizer 文件，可通过 `tokenizer_name_or_path` 指定对应的原 tokenizer。中断续跑使用带训练状态的 `checkpoint-*` 目录。

Qwen 和 Llama 3 使用各自的对话控制标记。其他支持 `AutoModelForCausalLM` 且附带 fast tokenizer 的模型优先使用支持 assistant mask 的原模板，否则使用通用角色模板。最终 tokenizer 会保存训练使用的模板。

如果只想先试通流程，可以复制配置，将 `dataset.max_samples` 改为 `8`，`training.max_steps` 改为 `1`，并为这次试跑设置单独的 `training.output_dir`。

## 评估模型

安装评估依赖后，可给 `evaluate.py` 传 Hugging Face 模型 ID、训练输出目录或 `checkpoint-*`。默认跑全部七项。下面用本地 checkpoint 评估数学题。

```bash
python -m pip install -r requirements-eval.txt
python evaluate.py --model outputs/qwen3-math-sft/checkpoint-250 \
  --tasks aime25 aime26 amc23 olympiadbench math500 \
  --output-dir outputs/eval-checkpoint-250-math
```

数学评估使用 AIME25、AIME26、AMC23、MATH500 和 OlympiadBench 的英文纯文本开放数学子集 `OE_TO_maths_en_COMP`。贪心和采样模式都用 LoopRes 的 Math-Verify 规则解析整段生成（含 thinking），优先提取 `\boxed{}`，再与参考答案判断等价。OlympiadBench 的参考答案列表拼接后交给 Math-Verify。`summary.json` 的 `config.math_grader` 记录判分规则。 [LoopRes 判分代码](https://github.com/NUS-HPC-AI-Lab/LoopRes/blob/main/scripts/tasks/utils.py) · [OlympiadBench 子集](https://huggingface.co/datasets/Hothan/OlympiadBench/viewer/OE_TO_maths_en_COMP)

HumanEval+ 和 MBPP+ 只生成兼容 EvalPlus 的 JSONL，可在没有 Docker 的服务器上运行。省略 `--tasks` 会运行所有七项，直接判分数学题并导出代码生成结果。加 `--limit 2` 可先查看每项的前两题输出。需要计算 Plus pass@1 时，将完整 JSONL 交给隔离环境中的 EvalPlus 判分。 [EvalPlus](https://github.com/evalplus/evalplus/blob/master/docs/cli.md#code-evaluation)

```bash
python evaluate.py --model outputs/qwen3-math-sft \
  --tasks humaneval_plus mbpp_plus \
  --output-dir outputs/eval-sft-code
```

代码任务会分别打印题库读取或下载、生成、提取和写入的阶段。首次运行会从 EvalPlus 的 GitHub Release 下载题库，网络操作设置了 60 秒超时。服务器无法访问 GitHub 时，可以把官方题库文件传到服务器，通过 `HUMANEVAL_OVERRIDE_PATH` 和 `MBPP_OVERRIDE_PATH` 指定各自的本地 `.jsonl` 或 `.jsonl.gz`。`missing_solution` 统计未提取到包含指定函数的 Python 实现的回复，JSONL 仍保存其原始 `response`。 [HumanEval+ 题库](https://github.com/evalplus/humanevalplus_release/releases/tag/v0.1.10) · [MBPP+ 题库](https://github.com/evalplus/mbppplus_release/releases/tag/v0.2.0)

每次运行使用一个新输出目录。`summary.json` 记录生成设置、数学准确率和代码生成状态。各任务的 JSONL 包含模型原始输出和提取结果，代码文件额外包含 EvalPlus 所需的 `task_id` 和 `solution`。默认使用 zero-shot 贪心生成，数学和代码的生成长度上限分别为 4096 和 2048。可用 `--batch-size`、`--math-max-new-tokens` 和 `--code-max-new-tokens` 调整运行设置。对比同一模型微调前后的表现时，两次运行可通过 `--tokenizer` 指向同一个 SFT tokenizer，以共享聊天模板。

评估 Qwen3 时可用 `--thinking` 或 `--no-thinking` 显式切换模式。贪心模式下省略这两个选项会沿用历史提示词格式。`--no-thinking` 使用 Qwen3 原生模板的空 thinking 前缀，也适用于本项目已保存的 checkpoint。

### 按 LoopRes 设置采样

`--protocol loopres` 默认开启 thinking，使用 `temperature=0.6`、`top_p=0.95`、`top_k=20` 和 32,768 个新 token 的生成上限。AIME25、AIME26、AMC23 每题采样 16 次，OlympiadBench、MATH500 每题 1 次，HumanEval+ 每题 4 次，MBPP+ 每题 2 次。两种生成后端都支持此预设。 [LoopRes 附录 A.5](https://arxiv.org/html/2611.31094v1#A1.SS5) · [作者评估配置](https://github.com/NUS-HPC-AI-Lab/LoopRes/blob/main/configs/eval.yaml)

```bash
python evaluate.py --backend vllm --protocol loopres \
  --model outputs/qwen3-math-sft/checkpoint-250 \
  --tasks aime25 aime26 amc23 \
  --output-dir outputs/eval-loopres-math
```

可加 `--limit 2 --samples-per-problem 2 --math-max-new-tokens 4096` 缩小试跑，`--seed` 默认值为 0。生成预算会受模型上下文窗口约束。vLLM 按每题的题面长度预留空间，Transformers 按批内最长题面预留空间。

数学 `pass@1` 按每题各次采样的平均正确率计算，再对题目取平均。`total` 是题数，`total_samples` 是回答总数，`correct`、`missing_answer` 和 `hit_length_limit` 按回答计数。JSONL 为每次采样写一行，并用 `sample_index` 标记题内序号。代码题继续导出 EvalPlus JSONL，同一 `task_id` 可有多条回答。

### 用 vLLM 加速生成

在 Linux CUDA 节点上创建独立评估环境。`requirements-vllm.txt` 固定的 vLLM 版本使用 PyTorch 2.6.0，可直接运行离线评估，无需 Docker 或启动服务。 [vLLM 安装文档](https://docs.vllm.ai/en/v0.8.5.post1/getting_started/installation/gpu.html)

```bash
python3.10 -m venv .venv-vllm
source .venv-vllm/bin/activate
python -m pip install -r requirements-vllm.txt

python evaluate.py --backend vllm \
  --model outputs/qwen3-math-sft/checkpoint-250 \
  --tasks aime25 aime26 amc23 humaneval_plus mbpp_plus \
  --thinking --math-max-new-tokens 4096 \
  --limit 4 --output-dir outputs/eval-vllm-smoke
```

试跑通过后，移除 `--limit` 并指定新输出目录即可跑完整数据集。`--model` 也可填 `Qwen/Qwen3-1.7B-Base`。示例显式开启 thinking，可按对照实验的设置改用 `--no-thinking` 或省略该选项。

vLLM 按任务接收全部题目并自动调度，`--batch-size` 仅用于 Transformers。两种后端共用聊天模板、生成上限、数学判分和代码 JSONL 格式。若要用满生成预算，输入题面的 token 数与生成上限之和须落在模型的上下文窗口内。`summary.json` 的 `config.backend` 记录实际使用的后端。
