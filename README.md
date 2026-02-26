# MathVista 几何子集导出 + 多模态模型评测（SiliconFlow / OpenAI Compatible）

本目录实现了两件事：

1. 从 Hugging Face 的 `AI4Math/MathVista` 数据集中筛选“几何题”，把图片落盘并导出为结构化 JSON；
2. 基于 OpenAI 兼容的 Chat Completions 接口（包含 SiliconFlow 聚合平台）对多模态模型进行批量评测，输出逐题结果 CSV 与整体指标 JSON。

---

## 数据（题目）是怎么获取的？

### 数据来源

- 数据集：Hugging Face `AI4Math/MathVista`
- 默认子集：`testmini`（用于快速开发验证）

### 筛选逻辑（几何题）

脚本会读取每条样本的 `metadata`，结合其中的 `context / task / skills` 等字段做“几何题”筛选，并显式排除图表/函数/表格/自然图像等非几何示意图场景。

导出时会把原始 `choices`（如果有）拼到题干里，统一成：

```
<question text>
Choices:
(1) ...
(2) ...
...
```

### 导出结构

生成的 `geometry_raw.json` 是一个列表，每条包含：

- `id`：题目 ID
- `image_path`：落盘图片路径（默认 `data/images/<id>.png`）
- `question`：题干（含 Choices）
- `answer`：数据集提供的标准答案（通常是“数值/表达式”，不一定是选项编号）
- `metadata`：完整元数据（不展开）

---

## 评测是怎么做的？

### 评测流程概览

1. 读取 `geometry_raw.json`
2. 将本地图片编码为 base64 data URI（`data:image/<ext>;base64,...`）
3. 调用模型 API（OpenAI Compatible：`POST /chat/completions`）
4. 从 `raw_response` 中抽取 `predicted_answer`
5. 用 `is_correct` 将 `predicted_answer` 与 `ground_truth` 判定是否正确
6. 输出逐题结果 CSV 与总体指标 JSON

### predicted_answer 怎么来的？

`predicted_answer` 由 `eval_utils.py` 的 `clean_response()` 从模型原始回复 `raw_response` 中抽取，优先级大致是：

1. 匹配 `Answer: X` / `The answer is X` / `\boxed{X}`
2. 如果是单独的选项字母（A-E），直接返回
3. 否则兜底取“最后一个出现的选项字母/数字”

### 正确性判定（is_correct）

`is_correct()` 使用“尽量宽松但可控”的策略避免误判：

- 归一化：忽略大小写、空格、常见单位与符号
- 数值匹配：支持 1% 相对误差（含简单分数解析）
- 包含匹配：如果标准答案作为独立 token 出现在预测或原始回复中，也判对
- 选项匹配（关键修复点）：
  - 如果题干有 `Choices:`，会解析出 `"(1) ..."`/`"(A) ..."` 的选项表
  - 当模型输出的是选项编号（如 `3` / `(3)`）时，映射到选项内容再和标准答案比对
  - 当题目选项是数字编号 `(1)(2)(3)` 但模型输出 `A/B/C` 时，支持 `A->1, B->2, ...` 映射再比对

---

## 文件说明

### 数据导出

- `export_mathvista_geometry.py`
  - 从 `AI4Math/MathVista` 拉取 `testmini`，筛选几何题，保存图片到 `data/images/`，导出 `geometry_raw.json`
  - 支持通过参数设置 Hugging Face 镜像/缓存/超时等环境变量
- `geometry_raw.json`
  - 导出的几何题数据（评测输入）
- `data/images/`
  - 对应题目图片（评测输入）

### 评测主流程

- `benchmark_runner.py`
  - 单模型评测入口：读取 JSON、构造 prompt、调用模型、写 CSV、输出 metrics JSON
- `model_providers.py`
  - 模型调用抽象层：
    - `OpenAICompatibleProvider`：OpenAI 风格的通用调用
    - `SiliconFlowProvider`：SiliconFlow（base_url 固定为 `https://api.siliconflow.cn/v1`）
    - `get_provider()`：根据 model_name/base_url 选择 Provider
- `eval_utils.py`
  - `clean_response()`：从原始回复抽取 `predicted_answer`
  - `extract_choices_from_question()`：从题干解析 `(1)...` / `(A)...` 选项
  - `is_correct()`：判题逻辑（含选项映射、数值容错等）
  - `calculate_metrics()`：汇总准确率等指标

### 批量运行与结果

- `run_siliconflow.sh`
  - 批量跑一组 SiliconFlow 模型
  - 每次运行前会删除旧的 `results_*.csv` / `results_*.json`
  - 可通过 `LIMIT` 控制每个模型抽样评测数量
- `results_*.csv`
  - 逐题结果：`raw_response`、`predicted_answer`、`is_correct` 等
- `results_*_metrics.json`
  - 总体指标：overall accuracy 等

### 分析与测试脚本

- `debug_utils.py`
  - 对比 CSV 中旧判定与当前 `is_correct()` 判定，输出可能被修复的样本统计
- `test_eval_logic.py`
  - 小规模单元测试：验证选项解析与判题关键分支
- `verify_real_cases.py`
  - 从真实失败模式抽取的回归测试（例如：题目是 `(1)(2)(3)`，模型输出 `C`，但 GT 是数值/表达式）

### 其他（可选/试验性）

- `generate_pilot_artifacts.py`
  - 生成/模拟一些“定理识别与排序”相关的试验性数据与可视化（需要 `pandas` / `matplotlib`）
- `geometry_raw_level1.json`
  - 包含额外 `item_type` / `parent_id` 字段的扩展数据版本（例如加入判别式/衍生任务）；不是当前主评测入口必需

---

## 怎么跑？

### 1) 导出几何题（可选：如果已生成 `geometry_raw.json` 可跳过）

```bash
python3 export_mathvista_geometry.py --dataset AI4Math/MathVista --split testmini
```

如遇网络/超时，可考虑使用参数设置 Hugging Face 镜像与超时（见脚本参数）。

### 2) 单模型评测

```bash
python3 benchmark_runner.py \
  --data geometry_raw.json \
  --model "Qwen/Qwen2.5-VL-72B-Instruct" \
  --api-key "$SILICON_KEY" \
  --base-url "https://api.siliconflow.cn/v1" \
  --output "results_demo.csv" \
  --limit 10
```

### 3) 批量评测（SiliconFlow）

```bash
bash run_siliconflow.sh
```

---

## 已经完成了什么工作？

- 完成 `MathVista(testmini)` 几何题筛选与落盘导出（图片 + `geometry_raw.json`）
- 搭建 OpenAI Compatible 的多模态评测主流程（prompt → 调用 → 抽取 → 判题 → 指标）
- 修复“标准答案是数值/表达式，但模型输出选项编号/字母导致误判”的核心问题：
  - 支持从题干解析 choices 并进行“选项编号/字母 → 选项内容 → 与 GT 对齐”
  - 支持 `A/B/C -> 1/2/3` 映射（当题干用数字编号但模型输出字母时）
- 优化 Prompt，要求模型尽量使用题目中出现的选项标识作答，减少格式漂移
- 增加回归测试脚本，验证真实失败模式已被修复

---

## 安全提示

不要在脚本中硬编码 API Key。建议用环境变量注入（例如 `export SILICON_KEY=...`），避免密钥泄露。

