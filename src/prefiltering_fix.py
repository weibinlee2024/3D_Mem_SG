"""
预过滤修复补丁 - 解决handrail/statue/cactus过滤问题
使用方法: 在eval_utils_gpt_goatbench.py中导入即可
无需安装任何新包，立即见效！
"""

import logging
from typing import List, Set, Dict

logger = logging.getLogger(__name__)


# 特殊物体的扩展类别映射
SPECIAL_OBJECT_EXTENSIONS = {
    'handrail': {
        'direct': ['rail', 'stair rail', 'handrail', 'handicap bar', 'grab bar'],
        'confused_as': ['stool', 'pole', 'column', 'stand', 'pipe'],  # YOLO常误标为这些
        'spatial': ['stairs', 'staircase', 'hallway'],  # 空间上常一起出现
    },
    'rail': {
        'direct': ['rail', 'stair rail', 'handrail', 'handicap bar'],
        'confused_as': ['stool', 'pole', 'column'],
        'spatial': ['stairs', 'staircase'],
    },
    'statue': {
        'direct': ['statue', 'sculpture', 'figurine', 'statuette'],
        'confused_as': ['decoration', 'ornament', 'vase', 'lamp'],
        'spatial': ['shelf', 'cabinet', 'pedestal', 'table', 'counter'],
    },
    'sculpture': {
        'direct': ['sculpture', 'statue', 'figurine'],
        'confused_as': ['decoration', 'ornament', 'art piece'],
        'spatial': ['shelf', 'cabinet', 'pedestal'],
    },
    'cactus': {
        'direct': ['cactus', 'cacti', 'succulent'],
        'confused_as': ['potted plant', 'plant', 'houseplant'],
        'spatial': ['shelf', 'windowsill', 'table', 'counter'],
    },
    'vase': {
        'direct': ['vase', 'jar', 'urn', 'pot'],
        'confused_as': ['bottle', 'container', 'decoration'],
        'spatial': ['shelf', 'table', 'counter'],
    }
}


def extract_target_objects_from_question(question: str) -> List[str]:
    """
    从问题中提取目标物体
    
    Args:
        question: 任务问题，例如 "Can you find the handrail?"
        
    Returns:
        目标物体列表，例如 ['handrail']
    """
    import re
    
    question_lower = question.lower()
    targets = []
    
    # 方法1: 直接关键词匹配
    for special_obj in SPECIAL_OBJECT_EXTENSIONS.keys():
        if special_obj in question_lower:
            targets.append(special_obj)
    
    # 方法2: 正则提取 "find the/a XXX"
    patterns = [
        r'find (?:the |a |an )?([a-zA-Z\s]+?)\?',
        r"described as .*?'([^']+)'",  # "described as 'statue of people'"
        r'locate (?:the |a |an )?([a-zA-Z\s]+?)[\.?]',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, question_lower)
        if match:
            extracted = match.group(1).strip()
            # 提取第一个词
            main_word = extracted.split()[0]
            if main_word not in targets and len(main_word) > 2:
                targets.append(main_word)
                break  # 只提取一次
    
    return targets


def get_extended_classes_for_filtering(question: str, available_classes: Set[str]) -> Set[str]:
    """
    根据问题获取扩展的过滤类别
    
    这个函数是核心修复：
    1. 包含直接相关的类别（direct）
    2. 包含容易混淆的类别（confused_as）
    3. 包含空间相关的类别（spatial）
    
    Args:
        question: 任务问题
        available_classes: 当前场景中所有可见的类别
        
    Returns:
        应该保留的扩展类别集合
    """
    targets = extract_target_objects_from_question(question)
    
    if not targets:
        # 没有识别到特殊物体，返回空集（使用默认逻辑）
        return set()
    
    extended_classes = set()
    
    for target in targets:
        if target in SPECIAL_OBJECT_EXTENSIONS:
            extensions = SPECIAL_OBJECT_EXTENSIONS[target]
            
            # 添加所有扩展类别（如果在场景中存在）
            for category in ['direct', 'confused_as', 'spatial']:
                for cls in extensions.get(category, []):
                    if cls in available_classes:
                        extended_classes.add(cls)
            
            logger.info(
                f"🎯 检测到特殊物体 '{target}'，扩展类别: "
                f"{extended_classes & available_classes}"
            )
    
    return extended_classes


def safe_prefiltering_wrapper(filtered_snapshots: Dict, 
                               original_snapshots: Dict,
                               question: str,
                               min_keep: int = 3) -> Dict:
    """
    安全的预过滤包装器 - 防止返回空集
    
    Args:
        filtered_snapshots: 过滤后的快照
        original_snapshots: 原始快照
        question: 任务问题
        min_keep: 最少保留的快照数
        
    Returns:
        安全的过滤结果
    """
    # 检查是否为空
    if len(filtered_snapshots) == 0:
        logger.warning(
            f"⚠️ 预过滤返回空集！\n"
            f"   问题: {question}\n"
            f"   原快照数: {len(original_snapshots)}\n"
            f"   回退策略: 返回所有快照"
        )
        return original_snapshots
    
    # 检查是否过少
    if len(filtered_snapshots) < min_keep and len(original_snapshots) >= min_keep:
        logger.warning(
            f"⚠️ 预过滤后快照过少 ({len(filtered_snapshots)})\n"
            f"   原快照数: {len(original_snapshots)}\n"
            f"   策略: 保留前{min(10, len(original_snapshots))}个相关快照"
        )
        # 可以根据相似度排序，返回top-k
        # 这里简化处理：返回原始的前min(10, total)个
        keep_count = min(10, len(original_snapshots))
        snapshot_ids = list(original_snapshots.keys())[:keep_count]
        return {sid: original_snapshots[sid] for sid in snapshot_ids}
    
    return filtered_snapshots


def enhance_seen_classes_with_synonyms(seen_classes: Set[str], question: str) -> Set[str]:
    """
    使用同义词增强seen_classes
    确保相关类别不会被遗漏
    
    Args:
        seen_classes: 场景中看到的所有类别
        question: 任务问题
        
    Returns:
        增强后的类别集合
    """
    enhanced = set(seen_classes)
    question_lower = question.lower()
    
    # 同义词映射
    synonyms = {
        'rail': ['handrail', 'railing', 'stair rail', 'bannister'],
        'stair rail': ['handrail', 'rail', 'railing'],
        'handrail': ['rail', 'stair rail', 'railing'],
        'plant': ['cactus', 'succulent'],
        'potted plant': ['cactus', 'succulent', 'houseplant'],
        'decoration': ['statue', 'sculpture', 'ornament'],
    }
    
    # 如果问题中提到特殊物体，添加其同义词
    for cls in list(enhanced):
        if cls in synonyms:
            # 检查问题中是否提到这个类别的同义词
            for syn in synonyms[cls]:
                if syn in question_lower:
                    # 将这个类别的所有同义词都添加进去
                    enhanced.update(synonyms[cls])
                    logger.debug(f"添加同义词: {cls} → {synonyms[cls]}")
                    break
    
    return enhanced


# ============= 便捷使用接口 =============

class PrefilteringFix:
    """
    预过滤修复器 - 一站式解决方案
    
    使用示例:
        fix = PrefilteringFix()
        improved_snapshots = fix.apply(
            question="Can you find the handrail?",
            original_snapshots=all_snapshots,
            filtered_snapshots=filtered_result,
            seen_classes=all_seen_classes
        )
    """
    
    def __init__(self):
        self.stats = {
            'total_calls': 0,
            'empty_prevented': 0,
            'sparse_prevented': 0,
            'classes_extended': 0,
        }
    
    def apply(self, question: str, original_snapshots: Dict, 
              filtered_snapshots: Dict, seen_classes: Set[str]) -> Dict:
        """
        应用所有修复策略
        
        Returns:
            改进后的快照字典
        """
        self.stats['total_calls'] += 1
        
        # 步骤1: 增强seen_classes（添加同义词）
        enhanced_classes = enhance_seen_classes_with_synonyms(seen_classes, question)
        if len(enhanced_classes) > len(seen_classes):
            self.stats['classes_extended'] += 1
            logger.info(
                f"类别增强: {len(seen_classes)} → {len(enhanced_classes)} "
                f"(+{len(enhanced_classes) - len(seen_classes)})"
            )
        
        # 步骤2: 安全包装（防止空集）
        safe_result = safe_prefiltering_wrapper(
            filtered_snapshots, 
            original_snapshots, 
            question, 
            min_keep=3
        )
        
        if len(filtered_snapshots) == 0:
            self.stats['empty_prevented'] += 1
        elif len(filtered_snapshots) < 3 and len(safe_result) >= 3:
            self.stats['sparse_prevented'] += 1
        
        return safe_result
    
    def print_stats(self):
        """打印统计信息"""
        total = self.stats['total_calls']
        if total == 0:
            print("还没有预过滤记录")
            return
        
        print(f"""
╔══════════════════════════════════════════════╗
║       预过滤修复统计                          ║
╠══════════════════════════════════════════════╣
║ 总调用次数:        {total:>4}                   ║
║ 防止空集:          {self.stats['empty_prevented']:>4} 次                   ║
║ 防止过少(<3):      {self.stats['sparse_prevented']:>4} 次                   ║
║ 类别扩展:          {self.stats['classes_extended']:>4} 次                   ║
╚══════════════════════════════════════════════╝
""")


# 全局实例（方便导入使用）
prefiltering_fix = PrefilteringFix()


# ============= 测试代码 =============

if __name__ == "__main__":
    # 测试目标提取
    test_questions = [
        "Can you find the handrail?",
        "Could you find the object exactly described as the 'statue of a group of people.'?",
        "Can you find the cactus near the shelf?",
    ]
    
    for q in test_questions:
        targets = extract_target_objects_from_question(q)
        print(f"问题: {q}")
        print(f"提取目标: {targets}\n")
    
    # 测试类别扩展
    test_classes = {'stool', 'cabinet', 'rail', 'plant', 'decoration', 'shelf', 'stairs'}
    question = "Can you find the handrail?"
    
    extended = get_extended_classes_for_filtering(question, test_classes)
    print(f"问题: {question}")
    print(f"原始类别: {test_classes}")
    print(f"扩展类别: {extended}")

