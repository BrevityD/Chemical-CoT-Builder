import os

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HOME'] = 'hf_cache'

os.system('huggingface-cli download --repo-type dataset --resume-download TIGER-Lab/WebInstruct-verified --local-dir ./data/WebInstruct-verified --local-dir-use-symlinks False')  # 用于下载数据集
