# Example script to run the benchmark

# Replace these with your actual API keys
export DEEPSEEK_API_KEY="sk-xxxxxxxx"
export QWEN_API_KEY="sk-xxxxxxxx" 
export GLM_API_KEY="xxxxxxxx.xxxxxxxx"
export YI_API_KEY="sk-xxxxxxxx"
export STEP_API_KEY="sk-xxxxxxxx"
export SILICON_KEY="sk-xxxxxxxx" # For InternVL, Qwen2-VL, etc. via SiliconFlow

# --- 1. Qwen-VL (Aliyun DashScope) ---
# python3 benchmark_runner.py \
#    --data geometry_raw.json \
#    --model qwen-vl-max \
#    --api-key $QWEN_API_KEY \
#    --output results_qwen.csv \
#    --limit 10

# --- 2. GLM-4V (ZhipuAI) ---
# python3 benchmark_runner.py \
#     --data geometry_raw.json \
#     --model glm-4v \
#     --api-key $GLM_API_KEY \
#     --output results_glm.csv \
#     --limit 10

# --- 3. Yi-VL (01.AI / Lingyiwanwu) ---
# python3 benchmark_runner.py \
#     --data geometry_raw.json \
#     --model yi-vision \
#     --api-key $YI_API_KEY \
#     --output results_yi.csv

# --- 4. Step-1V (StepFun / Jieyuexingchen) ---
# python3 benchmark_runner.py \
#     --data geometry_raw.json \
#     --model step-1v-8k \
#     --api-key $STEP_API_KEY \
#     --output results_step.csv

# --- 5. InternVL2 (via SiliconFlow) ---
# python3 benchmark_runner.py \
#     --data geometry_raw.json \
#     --model OpenGVLab/InternVL2-26B \
#     --base-url https://api.siliconflow.cn/v1 \
#     --api-key $SILICON_KEY \
#     --output results_internvl.csv
