#!/bin/bash
# 运行 EEG 实验的脚本

# 激活 conda 环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate eeg

# 运行实验
python main.py

# 退出环境
conda deactivate
