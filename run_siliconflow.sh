# SiliconFlow Benchmark Script
# API Key Source: https://cloud.siliconflow.cn/account/ak

# Load API Key from secrets.sh to avoid committing it to Git
if [ -f "secrets.sh" ]; then
    source secrets.sh
else
    # Fallback or placeholder if secrets.sh is missing
    # export SILICON_KEY="your-key-here"
    echo "⚠️  Warning: secrets.sh not found. Please ensure SILICON_KEY is set."
fi

# Define the 7 models to evaluate
# These models are selected to be similar in capability (VL) and widely used.
MODELS=(
    "Qwen/Qwen2.5-VL-72B-Instruct"    # SOTA Flagship
    "Qwen/Qwen2.5-VL-32B-Instruct"    # Strong Mid-size
    "Qwen/Qwen2-VL-72B-Instruct"      # Previous SOTA Benchmark
    "deepseek-ai/deepseek-vl2"        # DeepSeek Vision (MoE)
)

# Set a limit for quick testing (e.g., 5). Set to "" (empty string) for full run.
LIMIT=""

echo "🚀 Starting Benchmark for 7 Models..."

# Clean up old results to ensure fresh data
echo "🧹 Cleaning up old result files..."
rm -f results_*.csv results_*.json

if [ -n "$LIMIT" ]; then
    echo "⚠️  Running in DEMO MODE (Limit: $LIMIT samples per model)."
    echo "    To run the full benchmark, edit this script and set LIMIT=\"\"."
fi

for model in "${MODELS[@]}"; do
    # Create a safe filename from model name (replace / with _)
    safe_name=$(echo $model | tr '/' '_')
    
    echo "------------------------------------------------"
    echo "Running Model: $model"
    echo "Output: results_${safe_name}.csv"
    
    # Run the benchmark
    # Use 'if' to handle the limit argument cleanly
    if [ -n "$LIMIT" ]; then
        python3 benchmark_runner.py \
            --data geometry_raw.json \
            --model "$model" \
            --api-key $SILICON_KEY \
            --output "results_${safe_name}.csv" \
            --base-url "https://api.siliconflow.cn/v1" \
            --limit $LIMIT
    else
        python3 benchmark_runner.py \
            --data geometry_raw.json \
            --model "$model" \
            --api-key $SILICON_KEY \
            --output "results_${safe_name}.csv" \
            --base-url "https://api.siliconflow.cn/v1"
    fi
        
    echo "✅ Finished $model"
    sleep 2  # Pause briefly between models
done

echo "🎉 All benchmarks completed!"
