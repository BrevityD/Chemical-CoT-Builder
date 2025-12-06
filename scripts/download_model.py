import os

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HOME'] = 'hf_cache'
    
# os.system('huggingface-cli download --repo-type dataset --resume-download osunlp/SMolInstruct --local-dir /public/home/dzj/vocab_transfer/data/SMolInstruct --local-dir-use-symlinks False')  # 用于下载数据集
os.system('huggingface-cli download --resume-download Qwen/Qwen3-4B --local-dir /public/home/dzj/models/Qwen3-4B --local-dir-use-symlinks False')  # 用于下载模型
