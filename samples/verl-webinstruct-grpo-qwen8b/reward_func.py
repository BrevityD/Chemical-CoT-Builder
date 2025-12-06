"""
数值答案奖励函数：专注于提取和验证 boxed 中的数值答案
参考 find_box 函数提取答案，只考虑数值类答案
"""
import re
from typing import List, Tuple, Dict, Any
from word2number import w2n


def find_box(pred_str: str) -> str:
    """
    从包含 "boxed" 的字符串中提取答案
    
    Args:
        pred_str: 预测字符串
        
    Returns:
        提取的答案字符串
    """
    if "boxed" not in pred_str:
        return ""
    
    ans = pred_str.split("boxed")[-1]
    if not ans:
        return ""
    
    if ans[0] == "{":
        stack = 1
        a = ""
        for c in ans[1:]:
            if c == "{":
                stack += 1
                a += c
            elif c == "}":
                stack -= 1
                if stack == 0:
                    break
                a += c
            else:
                a += c
    else:
        a = ans.split("$")[0].strip()
    
    return a.strip()


def strip_string(string: str, skip_unit: bool = False) -> str:
    """
    清理字符串，移除单位、空格等
    
    Args:
        string: 输入字符串
        skip_unit: 是否跳过单位移除
        
    Returns:
        清理后的字符串
    """
    string = str(string).strip()
    
    # 移除换行符
    string = string.replace("\n", "")
    
    # 移除右侧的 "."
    string = string.rstrip(".")
    
    # 移除空格
    string = string.replace(" ", "")
    
    # 移除百分比符号
    string = string.replace("%", "")
    
    # 移除美元符号
    string = string.replace("$", "")
    
    # 转换英文数字为阿拉伯数字
    try:
        string = str(w2n.word_to_num(string))
    except:
        pass
    
    # 移除常见单位
    if not skip_unit:
        units = ["yr", "year", "years", "km", "m", "cm", "mm", "kg", "g", 
                "mile", "miles", "ft", "feet", "inch", "inches", "sec", 
                "second", "seconds", "min", "minute", "minutes", "hr", 
                "hour", "hours", "day", "days", "month", "months"]
        for unit in units:
            # 移除单位（前后可能有非字母数字字符）
            string = re.sub(rf'(^|\W){unit}($|\W)', r'\1\2', string)
    
    return string


def extract_numerical_answer(text: str) -> str:
    """
    从文本中提取数值答案
    
    Args:
        text: 输入文本
        
    Returns:
        提取的数值答案字符串
    """
    # 首先尝试从 boxed 中提取
    boxed_answer = find_box(text)
    if boxed_answer:
        # 清理 boxed 答案
        cleaned = strip_string(boxed_answer)
        if cleaned:
            return cleaned
    
    # 如果没有 boxed，尝试其他常见格式
    patterns = [
        r'(?i)answer\s*[:=]\s*([-+]?\d*\.?\d+(?:e[-+]?\d+)?)',  # Answer: 3.14
        r'(?i)answer\s*is\s*([-+]?\d*\.?\d+(?:e[-+]?\d+)?)',    # Answer is 3.14
        r'(?i)^\s*([-+]?\d*\.?\d+(?:e[-+]?\d+)?)\s*$',          # 单独一行数字
        r'(?i)\b([-+]?\d*\.?\d+(?:e[-+]?\d+)?)\b',              # 任何位置的数字
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            answer = match.group(1).strip()
            cleaned = strip_string(answer)
            if cleaned:
                return cleaned
    
    return ""


def is_numeric_string(s: str) -> bool:
    """
    检查字符串是否为数值
    
    Args:
        s: 输入字符串
        
    Returns:
        是否为数值
    """
    if not s:
        return False
    
    # 移除可能的负号、小数点、科学计数法
    s = s.strip()
    
    # 检查是否为整数或浮点数
    try:
        float(s)
        return True
    except ValueError:
        return False


def compare_numerical_values(gold: str, pred: str, tolerance: float = 1e-3) -> bool:
    """
    比较两个数值字符串是否匹配（带容差）
    
    Args:
        gold: 标准答案
        pred: 预测答案
        tolerance: 相对容差
        
    Returns:
        是否匹配
    """
    if not gold or not pred:
        return False
    
    try:
        gold_num = float(gold)
        pred_num = float(pred)
        
        # 处理零值
        if abs(gold_num) < 1e-10:
            return abs(pred_num) < 1e-10
        
        # 计算相对误差
        relative_error = abs(gold_num - pred_num) / abs(gold_num)
        return relative_error <= tolerance
    except (ValueError, TypeError):
        return False


def verify_answer(gold_answer: str, model_answer: str, tolerance: float = 1e-3) -> Tuple[bool, str]:
    """
    验证模型答案是否正确
    
    Args:
        gold_answer: 标准答案
        model_answer: 模型答案
        tolerance: 数值比较容差
        
    Returns:
        (是否匹配, 验证详情)
    """
    # 提取模型答案中的数值
    extracted_answer = extract_numerical_answer(model_answer)
    
    if not extracted_answer:
        return False, "no_answer_extracted"
    
    # 检查是否为数值
    if not is_numeric_string(extracted_answer):
        return False, "extracted_not_numeric"
    
    # 清理标准答案
    cleaned_gold = strip_string(gold_answer)
    
    # 比较数值
    if compare_numerical_values(cleaned_gold, extracted_answer, tolerance):
        return True, "numeric_match"
    else:
        return False, "numeric_mismatch"


def calculate_reward(
    prompts: List[str], 
    completions: List[List[str]], 
    gold_answers: List[str],
    tolerance: float = 1e-3
) -> List[float]:
    """
    计算奖励值（0或1）
    
    Args:
        prompts: 提示列表
        completions: 模型生成列表（每个提示对应多个生成）
        gold_answers: 标准答案列表
        tolerance: 数值比较容差
        
    Returns:
        奖励值列表（每个生成对应一个奖励）
    """
    rewards = []
    
    for i, (prompt, completion_list, gold_answer) in enumerate(zip(prompts, completions, gold_answers)):
        for completion in completion_list:
            result, _ = verify_answer(gold_answer, completion, tolerance)
            rewards.append(1.0 if result else 0.0)
    
    return rewards


def calculate_detailed_rewards(
    prompts: List[str], 
    completions: List[List[str]], 
    gold_answers: List[str],
    tolerance: float = 1e-3
) -> List[Dict[str, Any]]:
    """
    计算详细奖励信息
    
    Args:
        prompts: 提示列表
        completions: 模型生成列表
        gold_answers: 标准答案列表
        tolerance: 数值比较容差
        
    Returns:
        包含详细信息的字典列表
    """
    detailed_results = []
    
    for i, (prompt, completion_list, gold_answer) in enumerate(zip(prompts, completions, gold_answers)):
        for j, completion in enumerate(completion_list):
            result, detail = verify_answer(gold_answer, completion, tolerance)
            extracted_answer = extract_numerical_answer(completion)
            
            detailed_results.append({
                'prompt_index': i,
                'completion_index': j,
                'prompt_preview': prompt[:100] + "..." if len(prompt) > 100 else prompt,
                'completion_preview': completion[:100] + "..." if len(completion) > 100 else completion,
                'gold_answer': gold_answer,
                'extracted_answer': extracted_answer,
                'reward': 1.0 if result else 0.0,
                'verification_detail': detail,
                'is_numeric': is_numeric_string(extracted_answer)
            })
    
    return detailed_results



# 用于参考的标准接口（保持兼容性）
def compute_score_self(
    data_source: str, 
    extra_info: Dict[str, Any], 
    solution_str: str, 
    ground_truth: str, 
    method: str = "strict", 
    format_score: float = 0.0, 
    score: float = 1.0
) -> float:
    """
    用于参考的标准接口（保持兼容性）
    
    Args:
        data_source: 数据源
        extra_info: 额外信息
        solution_str: 解决方案字符串
        ground_truth: 标准答案
        method: 验证方法
        format_score: 格式分数
        score: 基础分数
        
    Returns:
        计算后的分数
    """
    # 使用新的验证逻辑
    result, _ = verify_answer(ground_truth, solution_str)
    
    # 基础分数
    final_score = 0.0
    
    # 如果答案正确，给予基础分数
    if result:
        final_score += score
    
    # 格式分数
    final_score += format_score
    
    return final_score
