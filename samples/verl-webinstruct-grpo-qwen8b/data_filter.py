import re
import unicodedata
from typing import Tuple, List, Optional, Union, Any
from math_verify import parse, verify, LatexExtractionConfig, ExprExtractionConfig
from loguru import logger
from config_loader import config


class EnhancedDataFilter:
    """
    增强型数据过滤器，结合数值提取和数学表达式验证。
    支持两种验证模式：
    1. 数值模式：提取单一数值进行比较（带容差）
    2. 表达式模式：使用math_verify进行数学表达式验证
    """
    
    def __init__(self, numeric_tolerance: float = None):
        """
        初始化增强型数据过滤器
        
        Args:
            numeric_tolerance: 数值比较的容差（相对误差），如果为None则从配置读取
        """
        if numeric_tolerance is None:
            self.numeric_tolerance = config.filter.get('numeric_tolerance', 1e-3)
        else:
            self.numeric_tolerance = numeric_tolerance
        
    def normalize_and_extract(self, text: str) -> List[float]:
        """
        强力数值提取器（基于clean_data.py但改进）：
        1. 扔掉单位（通过只提取数字格式实现）
        2. 识别并转换科学计数法为标准float
        3. 处理Unicode字符和变体格式
        
        Returns:
            提取到的所有浮点数列表
        """
        if not text:
            return []
            
        # 1. Unicode标准化 (处理½, ², ⁻等特殊字符)
        text = unicodedata.normalize('NFKC', str(text))
        
        # 2. 预处理：统一科学计数法格式
        # 将 "x 10^", "× 10 ", "*10^", "x10^" 等统一替换为 "e"
        # 注意：需要先处理空格，然后替换
        text = text.replace(" ", "")  # 去掉所有空格
        text = re.sub(r'[x×*]10[\^]?', 'e', text)
        text = re.sub(r'(\d+)e(\d+)', r'\1e\2', text)  # 确保格式正确
        
        # 3. 处理上标数字（如10²³ -> e23）
        # 将上标数字转换为正常数字
        superscript_map = {
            '⁰': '0', '¹': '1', '²': '2', '³': '3', '⁴': '4',
            '⁵': '5', '⁶': '6', '⁷': '7', '⁸': '8', '⁹': '9',
            '⁻': '-', '⁺': '+'
        }
        for sup, normal in superscript_map.items():
            text = text.replace(sup, normal)
        
        # 4. 正则提取数值
        # 匹配: 符号? 整数或小数 (e 符号? 整数)?
        pattern = r'[-+]?\d*\.?\d+(?:e[-+]?\d+)?'
        
        matches = re.findall(pattern, text)
        
        results = []
        for m in matches:
            # 过滤掉单独的 ".", "+", "-"
            try:
                val = float(m)
                results.append(val)
            except ValueError:
                continue
                
        return results
    
    def is_simple_numeric(self, text: str) -> Tuple[bool, Optional[float], List[float]]:
        """
        判断文本是否为简单数值情况（只有一个数值）
        
        Returns:
            (是否简单, 提取的数值, 所有提取的数值)
        """
        nums = self.normalize_and_extract(text)
        if len(nums) == 1:
            return True, nums[0], nums
        else:
            return False, None, nums
    
    def contains_latex_or_math(self, text: str) -> bool:
        """
        判断文本是否包含LaTeX或数学表达式
        
        Returns:
            是否包含数学表达式
        """
        # 检查常见的LaTeX标记
        latex_patterns = [
            r'\\[a-zA-Z]+',  # LaTeX命令如 \frac, \sqrt
            r'\$[^$]+\$',    # 行内数学模式 $...$
            r'\\\[.*\\\]',   # 显示数学模式 \[...\]
            r'\\\(.*\\\)',   # 行内数学模式 \(...\)
            r'\{.*\}',       # 花括号分组
            r'\^[0-9a-zA-Z]', # 上标
            r'_[0-9a-zA-Z]',  # 下标
        ]
        
        for pattern in latex_patterns:
            if re.search(pattern, text):
                return True
        
        # 检查数学运算符
        math_ops = ['+', '-', '*', '/', '=', '≈', '≠', '≤', '≥', '±', '→', '⇒']
        # 如果包含多个数学运算符，可能是表达式
        op_count = sum(1 for op in math_ops if op in text)
        if op_count >= 2:
            return True
            
        return False
    
    def parse_with_math_verify(self, text: str) -> Any:
        """
        使用math_verify解析文本，自动选择最佳配置
        
        Returns:
            math_verify解析对象
        """
        # 尝试不同的解析配置
        configs_to_try = []
        
        # 如果包含LaTeX，优先使用LaTeX配置
        if self.contains_latex_or_math(text):
            configs_to_try.append([LatexExtractionConfig()])
        
        # 总是尝试表达式配置
        configs_to_try.append([ExprExtractionConfig()])
        
        # 默认配置
        configs_to_try.append([])
        
        # 尝试每种配置
        last_error = None
        for config in configs_to_try:
            try:
                if config:
                    return parse(text, extraction_config=config)
                else:
                    return parse(text)
            except Exception as e:
                last_error = e
                continue
        
        # 所有配置都失败
        raise ValueError(f"Failed to parse text with math_verify: {text}. Last error: {last_error}")
    
    def verify_numeric(self, gold_text: str, answer_text: str) -> Tuple[bool, str]:
        """
        数值验证模式
        
        Returns:
            (是否匹配, 验证模式)
        """
        is_simple_gold, gold_val, gold_nums = self.is_simple_numeric(gold_text)
        is_simple_answer, answer_val, answer_nums = self.is_simple_numeric(answer_text)
        
        if not is_simple_gold or not is_simple_answer:
            return False, "numeric"
        
        # 数值比较（带容差）
        if gold_val == 0 and answer_val == 0:
            return True, "numeric"
        
        if gold_val == 0:
            relative_error = abs(answer_val)
        else:
            relative_error = abs((answer_val - gold_val) / gold_val)
        
        return relative_error <= self.numeric_tolerance, "numeric"
    
    def verify_expression(self, gold_text: str, answer_text: str) -> Tuple[bool, str]:
        """
        表达式验证模式（使用math_verify）
        
        Returns:
            (是否匹配, 验证模式)
        """
        try:
            gold_parsed = self.parse_with_math_verify(gold_text)
            answer_parsed = self.parse_with_math_verify(answer_text)
            result = verify(gold_parsed, answer_parsed)
            return result, "expression"
        except Exception as e:
            # 解析失败，返回不匹配
            return False, "expression"
    
    def verify(self, gold_text: str, answer_text: str) -> Tuple[bool, str]:
        """
        智能验证：自动选择最佳验证策略
        
        Returns:
            (是否匹配, 使用的验证模式)
        """
        # 首先尝试数值验证
        numeric_result, _ = self.verify_numeric(gold_text, answer_text)
        if numeric_result:
            return True, "numeric"
        
        # 如果数值验证失败，尝试表达式验证
        # 但只有当gold包含数学表达式时才尝试
        if self.contains_latex_or_math(gold_text):
            expr_result, _ = self.verify_expression(gold_text, answer_text)
            if expr_result:
                return True, "expression"
        
        return False, "none"


# 测试函数
def test_enhanced_filter():
    """测试增强型数据过滤器"""
    filter_tool = EnhancedDataFilter()
    
    test_cases = [
        # (gold, answer, expected_result, description)
        ("3.14", "3.14", True, "简单数值相等"),
        ("3.14", "3.15", False, "简单数值不等"),
        ("3.7036e9 m", "3703600000", True, "科学计数法带单位"),
        ("6.0e-36 M", "6e-36", True, "小科学计数法"),
        ("+191.9 J/K", "191.9", True, "带符号和单位"),
        ("8.4 x 10-2 M", "0.084", True, "变体科学计数法"),
        ("2.679 x 10²³", "2.679e23", True, "Unicode上标"),
        ("2.13 g of NaHCO3 and 7.92 g Na2CO3", "10.05", False, "多个数值"),
        ("${1,3} \\cup {2,4}$", "${1,2,3,4}$", True, "LaTeX集合"),
        ("\\frac{1}{2}", "0.5", True, "分数表达式"),
        ("3.1442", "3.1443", True, "近似相等"),
    ]
    
    logger.info("Testing EnhancedDataFilter:")
    logger.info("-" * 80)
    
    for gold, answer, expected, desc in test_cases:
        try:
            result, mode = filter_tool.verify(gold, answer)
            status = "✓" if result == expected else "✗"
            logger.info(f"{status} {desc:30} | Gold: {gold:25} | Answer: {answer:20} | Result: {result} (mode: {mode})")
            if result != expected:
                logger.warning(f"  Warning: Expected {expected}, got {result}")
        except Exception as e:
            logger.error(f"✗ {desc:30} | Error: {e}")
    
    logger.info("-" * 80)
    
    # 测试数据过滤
    logger.info("\nTesting data filtering for simple cases:")
    samples = [
        "3.7036e9 m",
        "6.0e-36 M", 
        "+191.9 J/K",
        "8.4 x 10-2 M",
        "2.679 x 10²³",
        "2.13 g of NaHCO3 and 7.92 g Na2CO3",
        "The pH is roughly 7",
        "Range from 5 to 10",
        "Carbon dioxide",
    ]
    
    for sample in samples:
        is_simple, value, all_nums = filter_tool.is_simple_numeric(sample)
        status = "SIMPLE" if is_simple else "COMPLEX"
        logger.info(f"{status:10} | {sample:35} | Value: {value} | All nums: {all_nums}")


if __name__ == "__main__":
    test_enhanced_filter()
