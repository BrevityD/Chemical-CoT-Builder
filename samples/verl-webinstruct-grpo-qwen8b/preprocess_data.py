"""
数据预处理脚本：筛选化学数据集并应用DataFilter
"""
import os
import json
from typing import Dict, List, Any, Generator, Tuple
from datasets import load_dataset
from loguru import logger
from tqdm import tqdm
from config_loader import config
from data_filter import EnhancedDataFilter


def stream_chemistry_samples(
    dataset_path: str = "./data/WebInstruct-verified",
    max_samples: int = None
) -> Generator[Dict[str, Any], None, None]:
    """
    流式读取化学数据集样本
    
    Args:
        dataset_path: 数据集路径
        max_samples: 最大样本数（用于测试）
    
    Yields:
        符合条件（Chemistry类别，Float/Integer类型）的样本
    """
    # 使用流式模式加载数据集
    dataset = load_dataset(dataset_path, split="train", streaming=True)
    
    processed_count = 0
    
    for sample in dataset:
        # 筛选化学类别
        if sample['category'] != 'Chemistry':
            continue
        
        # 筛选Float和Integer类型
        if sample['answer_type'] not in ['Float', 'Integer']:
            continue
        
        yield sample
        processed_count += 1
        
        if max_samples and processed_count >= max_samples:
            break


def count_chemistry_samples(
    dataset_path: str = "./data/WebInstruct-verified",
    max_samples: int = None
) -> Tuple[int, int]:
    """
    统计化学数据集样本数量
    
    Returns:
        (总化学样本数, Float/Integer样本数)
    """
    chemistry_count = 0
    float_int_count = 0
    
    dataset = load_dataset(dataset_path, split="train", streaming=True)
    
    for sample in dataset:
        if sample['category'] != 'Chemistry':
            continue
        
        chemistry_count += 1
        
        if sample['answer_type'] in ['Float', 'Integer']:
            float_int_count += 1
        
        if max_samples and chemistry_count >= max_samples * 10:  # 采样统计
            break
    
    return chemistry_count, float_int_count


def filter_and_process_sample(
    sample: Dict[str, Any],
    filter_tool: EnhancedDataFilter
) -> Tuple[Dict[str, Any], str, List[float]]:
    """
    过滤和处理单个样本
    
    Returns:
        (处理后的样本字典, 过滤原因, 提取的数值列表)
        如果样本被保留，过滤原因为空字符串
    """
    question = sample['question']
    gold_answer = sample['answer']
    
    # 检查是否为简单情况
    is_simple, value, all_nums = filter_tool.is_simple_numeric(gold_answer)
    
    if not all_nums:
        # 没有提取到任何数值
        return sample, 'no_numeric', all_nums
    
    if not is_simple:
        # 多个数值或复杂情况
        return sample, 'complex', all_nums
    
    # 简单情况，可以用于训练
    # 确定验证模式
    if filter_tool.contains_latex_or_math(gold_answer):
        verification_mode = 'expression'
    else:
        verification_mode = 'numeric'
    
    # 创建训练样本
    train_sample = {
        'id': sample['id'],
        'question': question,
        'gold_answer': gold_answer,
        'answer_type': sample['answer_type'],
        'difficulty': sample['difficulty'],
        'extracted_value': value,
        'verification_mode': verification_mode,
        'prompt': f"Answer the following chemistry question. Provide only the numerical answer without units.\n\nQuestion: {question}\n\nAnswer:"
    }
    
    return train_sample, '', all_nums


def preprocess_chemistry_dataset_streaming(
    dataset_path: str = None,
    output_path: str = None,
    max_samples: int = None,
    batch_size: int = None
) -> Dict[str, Any]:
    """
    流式预处理化学数据集：
    1. 流式读取数据，筛选category为Chemistry的数据
    2. 筛选answer_type为Float或Integer的数据
    3. 使用EnhancedDataFilter过滤简单情况
    4. 分批保存为适合GRPO训练的格式
    
    Returns:
        包含统计信息的字典
    """
    # 使用配置中的默认值
    if dataset_path is None:
        dataset_path = config.data.get('dataset_path', "./data/WebInstruct-verified")
    if output_path is None:
        output_path = config.data.get('output_path', "./data/chemistry_filtered.jsonl")
    if max_samples is None:
        max_samples = config.data.get('max_samples')
    if batch_size is None:
        batch_size = config.data.get('batch_size', 1000)
    
    logger.info("Starting streaming preprocessing...")
    filter_tool = EnhancedDataFilter(numeric_tolerance=config.filter.get('numeric_tolerance', 0.001))
    
    stats = {
        'total_chemistry': 0,
        'total_float_int': 0,
        'filtered_simple': 0,
        'filtered_complex': 0,
        'filtered_no_numeric': 0,
        'by_verification_mode': {'numeric': 0, 'expression': 0}
    }
    
    # 创建输出目录
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 打开输出文件
    output_file = open(output_path, 'w', encoding='utf-8')
    filtered_out_path = output_path.replace('.jsonl', '_filtered_out.jsonl')
    filtered_out_file = open(filtered_out_path, 'w', encoding='utf-8')
    
    try:
        # 获取样本流
        sample_stream = stream_chemistry_samples(dataset_path, max_samples)

        filtered_samples = []

        with tqdm(desc="Processing samples", unit="sample", dynamic_ncols=True) as pbar:
            for sample in sample_stream:
                # 处理样本
                processed_sample, filter_reason, extracted_nums = filter_and_process_sample(
                    sample, filter_tool
                )
                
                if filter_reason:
                    # 样本被过滤掉
                    if filter_reason == 'complex':
                        stats['filtered_complex'] += 1
                    else:  # 'no_numeric'
                        stats['filtered_no_numeric'] += 1
                    
                    # 保存过滤掉的样本用于分析
                    filtered_out_sample = {
                        **sample,
                        'filter_reason': filter_reason,
                        'extracted_nums': extracted_nums
                    }
                    filtered_out_file.write(json.dumps(filtered_out_sample, ensure_ascii=False) + '\n')
                else:
                    # 样本被保留
                    stats['filtered_simple'] += 1
                    stats['by_verification_mode'][processed_sample['verification_mode']] += 1
                    
                    # 保存到输出文件
                    output_file.write(json.dumps(processed_sample, ensure_ascii=False) + '\n')
                    filtered_samples.append(processed_sample)
                
                # 更新进度条
                pbar.update(1)
                # 更新进度条描述信息
                pbar.set_postfix({
                    'kept': stats['filtered_simple'],
                    'filtered': stats['filtered_complex'] + stats['filtered_no_numeric']
                })
        
        # 获取最终统计
        stats['total_chemistry'], stats['total_float_int'] = count_chemistry_samples(dataset_path, max_samples)
        
    finally:
        # 关闭文件
        output_file.close()
        filtered_out_file.close()
    
    logger.info("\nPreprocessing completed!")
    logger.info(f"\nTotal Chemistry samples: {stats['total_chemistry']}.\n\
                Chemistry Float/Integer: {stats['total_float_int']}.\n\
                Filtered (simple): {stats['filtered_simple']}.\n\
                Filtered out (complex): {stats['filtered_complex']}.\n\
                Filtered out (no numeric): {stats['filtered_no_numeric']}.\n\
                Verification modes: {stats['by_verification_mode']}.\n\
                Saved filtered samples to {output_path}.\n\
                Saved filtered out samples to {filtered_out_path}")
    
    # 返回样本用于验证
    return {
        'stats': stats,
        'samples': filtered_samples[:5] if filtered_samples else []
    }


def analyze_sample_answers_streaming(
    dataset_path: str = None,
    num_samples: int = 20
):
    """
    流式分析化学数据集中答案的格式和复杂性
    """
    if dataset_path is None:
        dataset_path = config.data.get('dataset_path', "./data/WebInstruct-verified")

    filter_tool = EnhancedDataFilter(numeric_tolerance=config.filter.get('numeric_tolerance', 0.001))
    
    logger.debug(f"\nAnalyzing {num_samples} samples:")
    
    sample_count = 0
    for sample in stream_chemistry_samples(dataset_path, num_samples):
        sample_count += 1
        question = sample['question'][:100] + "..." if len(sample['question']) > 100 else sample['question']
        answer = sample['answer']
        
        is_simple, value, all_nums = filter_tool.is_simple_numeric(answer)
        has_latex = filter_tool.contains_latex_or_math(answer)
        
        logger.debug(f"\nSample {sample_count}:")
        logger.debug(f"  Question: {question}")
        logger.debug(f"  Answer: {answer}")
        logger.debug(f"  Answer Type: {sample['answer_type']}")
        logger.debug(f"  Difficulty: {sample['difficulty']}")
        logger.debug(f"  Is simple: {is_simple}")
        logger.debug(f"  Extracted value: {value}")
        logger.debug(f"  All nums: {all_nums}")
        logger.debug(f"  Has LaTeX/math: {has_latex}")
        
        if has_latex:
            logger.debug(f"  Verification mode: expression")
        elif is_simple:
            logger.debug(f"  Verification mode: numeric")
        else:
            logger.debug(f"  Verification mode: none (complex)")


def test_preprocessing():
    """测试预处理流程"""
    
    # 先分析一些样本
    # analyze_sample_answers_streaming(num_samples=5)

    result = preprocess_chemistry_dataset_streaming(
        max_samples=2000000,
        output_path="./data/filtered_chem/train.jsonl"
    )
    
    logger.debug("\nSample filtered data:")
    for i, sample in enumerate(result['samples'][:3]):
        logger.debug(f"\nSample {i+1}:")
        logger.debug(f"  Question: {sample['question'][:80]}...")
        logger.debug(f"  Gold answer: {sample['gold_answer']}")
        logger.debug(f"  Extracted value: {sample['extracted_value']}")
        logger.debug(f"  Verification mode: {sample['verification_mode']}")
        logger.debug(f"  Prompt length: {len(sample['prompt'])} chars")


if __name__ == "__main__":
    test_preprocessing()
