import os

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HOME'] = 'hf_cache'
    
# os.system('huggingface-cli download --repo-type dataset --resume-download HuggingFaceH4/Bespoke-Stratos-17k --local-dir HuggingFaceH4/Bespoke-Stratos-17k --local-dir-use-symlinks False')  # 用于下载数据集
os.system('huggingface-cli download --resume-download Qwen/Qwen3-8B --local-dir /.../models/Qwen3-8B --local-dir-use-symlinks False')  # 用于下载模型
