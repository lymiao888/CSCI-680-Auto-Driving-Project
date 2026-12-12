# Edit the paths, then: source scripts/env.example.sh
export HF_HOME=/path/to/hf_cache            # model weights + dataset cache (needs ~60 GB)
export PATH=/usr/local/cuda/bin:$PATH
source /path/to/venv/bin/activate           # venv with alpamayo1.5 installed
# authenticate once with: huggingface-cli login
