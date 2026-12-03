# LoRA 实验：TABI 日本独自旅行助手

在 MiniMind 的 SFT 模型（`full_sft_768.pth`）上，用 LoRA 训练一个新的身份（TABI）和固定的回答格式，观察 LoRA 能改变什么、不能改变什么。

> **数据说明**：训练数据由 Claude（AI 助手）起草，事实内容已由 Tony 审核。旅行信息只写相对稳定的常识，不包含价格、时刻等易变信息。

## 文件

| 文件 | 说明 |
|---|---|
| `build_core_data.py` | 手写数据的源文件：49 条身份问答 + 100 条旅行问答 |
| `lora_tabi_core.jsonl` | 由上面脚本生成的训练数据 |
| `prepare_lora_data.py` | 从 SFT 数据里抽取 50 条通用问答混入（跳过涉及身份的对话），减少遗忘 |
| `eval_questions.json` | 18 道测试题，分 6 类；其中“unseen”类和知识探测题不在训练数据里 |
| `eval_batch.py` | 批量测试脚本：同一组题目、固定随机种子，分别测试加/不加 LoRA |

## 旅行问题的回答格式

```
【建议】
1. ……
2. ……
3. ……
【提醒】我的知识可能不准确或已过时，出发前请通过官方渠道核实最新信息。
```

## 在 AutoDL 上的执行步骤

```bash
# 1. 拉取本仓库，把文件复制到 minimind 目录
cd /root/autodl-tmp
source /etc/network_turbo
git clone https://github.com/jingyuxu183/minimind-reproduction
cp minimind-reproduction/lora/{lora_tabi_core.jsonl,prepare_lora_data.py,eval_batch.py,eval_questions.json} minimind/
cd minimind

# 2. 生成训练数据（149 条 TABI 数据 + 50 条通用问答）
python prepare_lora_data.py

# 3. 先测试不加 LoRA 的 SFT 模型（基线）
python eval_batch.py --lora_weight None --out results_sft.json

# 4. 训练 LoRA
cd trainer
python -u train_lora.py --data_path ../dataset/lora_tabi.jsonl --lora_name lora_tabi --batch_size 16 2>&1 | tee ../logs/lora_tabi.log
cd ..

# 5. 测试加上 LoRA 的模型
python eval_batch.py --lora_weight lora_tabi --out results_lora.json
```

训练产生的 LoRA 权重保存在 `out/lora_tabi_768.pth`。
