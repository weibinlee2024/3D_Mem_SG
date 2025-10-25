"""
混合检测器实现 - YOLO + GroundingDINO
解决handrail, statue, cactus等物体的检测问题
"""

import torch
import numpy as np
import logging
from typing import List, Dict, Tuple, Optional
import re

logger = logging.getLogger(__name__)


class GroundingDINOWrapper:
    """GroundingDINO检测器包装"""
    
    def __init__(self, config_path=None, checkpoint_path=None, device='cuda'):
        self.available = False
        self.device = device
        
        try:
            from groundingdino.util.inference import Model
            
            # 默认路径
            if config_path is None:
                config_path = "GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"
            if checkpoint_path is None:
                checkpoint_path = "weights/groundingdino_swint_ogc.pth"
            
            self.model = Model(
                model_config_path=config_path,
                model_checkpoint_path=checkpoint_path,
                device=device
            )
            self.available = True
            logger.info("✓ GroundingDINO加载成功")
            
        except ImportError:
            logger.warning("⚠ GroundingDINO未安装，仅使用YOLO")
            logger.warning("   安装: pip install groundingdino-py")
        except Exception as e:
            logger.warning(f"⚠ GroundingDINO加载失败: {e}")
    
    def detect(self, image: np.ndarray, text_prompt: str, 
               box_threshold: float = 0.25, 
               text_threshold: float = 0.20) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[List[str]]]:
        """
        使用文本提示检测物体
        
        Args:
            image: (H, W, 3) RGB图像
            text_prompt: 文本提示，例如 "handrail. stair rail. railing."
            box_threshold: 检测框阈值
            text_threshold: 文本匹配阈值
            
        Returns:
            boxes: (N, 4) xyxy格式
            scores: (N,)
            labels: 标签列表
        """
        if not self.available:
            return None, None, None
        
        try:
            boxes, logits, phrases = self.model.predict_with_caption(
                image=image,
                caption=text_prompt,
                box_threshold=box_threshold,
                text_threshold=text_threshold
            )
            
            # 确保返回numpy格式
            if torch.is_tensor(boxes):
                boxes = boxes.cpu().numpy()
            if torch.is_tensor(logits):
                logits = logits.cpu().numpy()
            
            if len(boxes) > 0:
                logger.debug(f"GroundingDINO检测到 {len(boxes)} 个物体: {phrases}")
            
            return boxes, logits, phrases
            
        except Exception as e:
            logger.error(f"GroundingDINO检测失败: {e}")
            return None, None, None
    
    def detect_handrail(self, image: np.ndarray) -> Tuple:
        """专门检测扶手/栏杆"""
        prompts = [
            "handrail",
            "stair rail",
            "railing",
            "bannister",
            "grab bar",
            "safety rail"
        ]
        text_prompt = ". ".join(prompts) + "."
        return self.detect(image, text_prompt, box_threshold=0.20)
    
    def detect_statue(self, image: np.ndarray, description: str = "") -> Tuple:
        """专门检测雕像"""
        prompts = ["statue", "sculpture", "figurine", "statuette"]
        
        # 如果有详细描述，放在最前面
        if description:
            prompts.insert(0, description)
        
        text_prompt = ". ".join(prompts) + "."
        return self.detect(image, text_prompt, box_threshold=0.22)
    
    def detect_cactus(self, image: np.ndarray) -> Tuple:
        """专门检测仙人掌"""
        prompts = ["cactus", "cacti", "succulent plant", "prickly plant"]
        text_prompt = ". ".join(prompts) + "."
        return self.detect(image, text_prompt, box_threshold=0.22)


class HybridDetector:
    """
    混合检测器：结合YOLO的速度和GroundingDINO的准确性
    
    策略：
    1. 始终使用YOLO快速检测（0.02-0.05s）
    2. 对于特定物体（handrail, statue等），补充使用GroundingDINO（0.3-0.5s）
    3. 合并结果，NMS去重
    """
    
    def __init__(self, yolo_model, use_grounding_dino=True, grounding_dino_config=None):
        """
        Args:
            yolo_model: YOLOWorld模型实例
            use_grounding_dino: 是否使用GroundingDINO
            grounding_dino_config: GroundingDINO配置字典
        """
        self.yolo = yolo_model
        
        # 初始化GroundingDINO
        self.grounding_dino = None
        if use_grounding_dino:
            config = grounding_dino_config or {}
            self.grounding_dino = GroundingDINOWrapper(
                config_path=config.get('config_path'),
                checkpoint_path=config.get('checkpoint_path'),
                device=config.get('device', 'cuda')
            )
        
        # 需要GroundingDINO增强的物体
        self.dino_priority_objects = {
            'handrail', 'rail', 'railing', 'stair rail', 'bannister',
            'statue', 'sculpture', 'figurine',
            'cactus', 'cacti', 'succulent',
            'vase', 'urn', 'jar',
            'painting', 'artwork',
            'ornament', 'decoration'
        }
        
        # 检测统计
        self.stats = {
            'total_calls': 0,
            'yolo_only': 0,
            'dino_used': 0,
            'dino_found_target': 0,
            'both_found': 0
        }
    
    def detect(self, image: np.ndarray, question: str = None, 
               yolo_classes: List[str] = None, 
               conf_threshold: float = 0.2) -> Dict:
        """
        混合检测主函数
        
        Args:
            image: RGB图像 (H, W, 3)
            question: 任务问题（用于提取目标物体）
            yolo_classes: YOLO的检测类别列表
            conf_threshold: YOLO置信度阈值
            
        Returns:
            检测结果字典
        """
        self.stats['total_calls'] += 1
        
        # 从问题中提取目标物体
        target_objects = self._extract_targets_from_question(question) if question else []
        
        # === 阶段1: YOLO检测（快速baseline） ===
        if yolo_classes:
            # 动态扩展YOLO类别
            extended_classes = self._extend_yolo_classes(yolo_classes, target_objects)
            self.yolo.set_classes(extended_classes)
        
        yolo_results = self.yolo.predict(
            image, 
            conf=conf_threshold, 
            verbose=False
        )
        
        yolo_detections = self._parse_yolo_results(yolo_results)
        logger.debug(f"YOLO检测到 {len(yolo_detections)} 个物体")
        
        # === 阶段2: 判断是否需要GroundingDINO ===
        use_dino = self._should_use_grounding_dino(target_objects, yolo_detections)
        
        if not use_dino:
            self.stats['yolo_only'] += 1
            return {
                'detections': yolo_detections,
                'source': 'yolo_only',
                'target_found_by': 'yolo' if self._target_in_detections(target_objects, yolo_detections) else None
            }
        
        # === 阶段3: GroundingDINO补充检测 ===
        self.stats['dino_used'] += 1
        logger.info(f"⚡ 使用GroundingDINO增强检测: {target_objects}")
        
        dino_detections = self._detect_with_grounding_dino(image, question, target_objects)
        
        if not dino_detections:
            # GroundingDINO没有额外发现
            return {
                'detections': yolo_detections,
                'source': 'yolo_with_dino_tried',
                'target_found_by': None
            }
        
        # === 阶段4: 合并结果 ===
        merged_detections = self._merge_detections(yolo_detections, dino_detections)
        
        # 检查目标是否被GroundingDINO发现
        target_found_by_dino = self._target_in_detections(target_objects, dino_detections)
        if target_found_by_dino:
            self.stats['dino_found_target'] += 1
            logger.info(f"✓ GroundingDINO发现目标: {target_objects}")
        
        # 检查是否两者都发现
        target_found_by_yolo = self._target_in_detections(target_objects, yolo_detections)
        if target_found_by_yolo and target_found_by_dino:
            self.stats['both_found'] += 1
        
        return {
            'detections': merged_detections,
            'source': 'hybrid',
            'yolo_count': len(yolo_detections),
            'dino_count': len(dino_detections),
            'merged_count': len(merged_detections),
            'target_found_by': 'grounding_dino' if target_found_by_dino else ('yolo' if target_found_by_yolo else None)
        }
    
    def _extract_targets_from_question(self, question: str) -> List[str]:
        """从问题中提取目标物体"""
        if not question:
            return []
        
        question_lower = question.lower()
        targets = []
        
        # 方法1: 关键词匹配
        keyword_map = {
            'handrail': ['handrail', 'hand rail', 'railing', 'rail'],
            'statue': ['statue', 'sculpture'],
            'cactus': ['cactus', 'cacti'],
        }
        
        for target, keywords in keyword_map.items():
            if any(kw in question_lower for kw in keywords):
                targets.append(target)
        
        # 方法2: 正则提取 "find the XXX" 或 "find a XXX"
        patterns = [
            r'find (?:the |a |an )?([a-zA-Z\s]+?)\?',
            r'find (?:the |a |an )?([a-zA-Z\s]+?) (?:exactly |that |which )',
            r"described as .*?'([^']+)'",
        ]
        
        for pattern in patterns:
            match = re.search(pattern, question_lower)
            if match:
                extracted = match.group(1).strip()
                # 提取第一个词作为主要目标
                main_word = extracted.split()[0]
                if main_word not in targets:
                    targets.append(main_word)
        
        logger.debug(f"从问题提取目标: {targets}")
        return targets
    
    def _extend_yolo_classes(self, base_classes: List[str], targets: List[str]) -> List[str]:
        """扩展YOLO检测类别"""
        extended = list(base_classes)
        
        # 添加目标物体
        extended.extend(targets)
        
        # 添加语义相似类别
        similarity_map = {
            'handrail': ['rail', 'stair rail', 'handicap bar', 'grab bar'],
            'statue': ['sculpture', 'figurine', 'decoration', 'ornament'],
            'cactus': ['plant', 'potted plant', 'succulent'],
        }
        
        for target in targets:
            similar = similarity_map.get(target.lower(), [])
            extended.extend(similar)
        
        # 去重
        return list(set(extended))
    
    def _should_use_grounding_dino(self, targets: List[str], yolo_detections: List[Dict]) -> bool:
        """判断是否需要使用GroundingDINO"""
        # 检查GroundingDINO是否可用
        if not self.grounding_dino or not self.grounding_dino.available:
            return False
        
        # 如果没有目标，不使用
        if not targets:
            return False
        
        # 检查目标是否在优先列表中
        has_priority_target = any(
            target.lower() in self.dino_priority_objects 
            for target in targets
        )
        
        if not has_priority_target:
            return False
        
        # 检查YOLO是否已检测到目标
        target_found = self._target_in_detections(targets, yolo_detections)
        
        # 如果YOLO没检测到优先目标，使用GroundingDINO
        return not target_found
    
    def _target_in_detections(self, targets: List[str], detections: List[Dict]) -> bool:
        """检查目标是否在检测结果中"""
        if not targets or not detections:
            return False
        
        detected_classes = {det['class_name'].lower() for det in detections}
        
        # 直接匹配
        for target in targets:
            target_lower = target.lower()
            if any(target_lower in cls or cls in target_lower for cls in detected_classes):
                return True
        
        return False
    
    def _detect_with_grounding_dino(self, image: np.ndarray, question: str, 
                                    targets: List[str]) -> List[Dict]:
        """使用GroundingDINO检测"""
        all_dino_detections = []
        
        for target in targets:
            target_lower = target.lower()
            
            # 针对不同物体使用专门的检测方法
            if 'handrail' in target_lower or 'rail' in target_lower:
                boxes, scores, labels = self.grounding_dino.detect_handrail(image)
            elif 'statue' in target_lower or 'sculpture' in target_lower:
                boxes, scores, labels = self.grounding_dino.detect_statue(image, target)
            elif 'cactus' in target_lower:
                boxes, scores, labels = self.grounding_dino.detect_cactus(image)
            else:
                # 通用检测
                text_prompt = f"{target}."
                boxes, scores, labels = self.grounding_dino.detect(image, text_prompt)
            
            # 格式化结果
            if boxes is not None and len(boxes) > 0:
                for i in range(len(boxes)):
                    all_dino_detections.append({
                        'box': boxes[i],
                        'score': float(scores[i]),
                        'class_id': -1,  # GroundingDINO没有固定ID
                        'class_name': labels[i] if isinstance(labels, list) else target,
                        'source': 'grounding_dino',
                        'target': target
                    })
        
        return all_dino_detections
    
    def _parse_yolo_results(self, yolo_results) -> List[Dict]:
        """解析YOLO结果"""
        detections = []
        
        if len(yolo_results) == 0:
            return detections
        
        result = yolo_results[0]
        
        if not hasattr(result, 'boxes') or len(result.boxes) == 0:
            return detections
        
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy().astype(int)
        
        # 获取类别名称
        class_names = [result.names[cid] for cid in class_ids]
        
        for i in range(len(boxes)):
            detections.append({
                'box': boxes[i],
                'score': float(scores[i]),
                'class_id': int(class_ids[i]),
                'class_name': class_names[i],
                'source': 'yolo'
            })
        
        return detections
    
    def _merge_detections(self, yolo_dets: List[Dict], dino_dets: List[Dict]) -> List[Dict]:
        """
        合并YOLO和GroundingDINO的检测结果
        
        策略：
        1. 如果两个检测框IoU>阈值，优先保留GroundingDINO的结果（更准确）
        2. NMS去除重复检测
        """
        all_dets = yolo_dets + dino_dets
        
        if len(all_dets) == 0:
            return []
        
        # 提取所有boxes和scores
        all_boxes = np.array([det['box'] for det in all_dets])
        all_scores = np.array([det['score'] for det in all_dets])
        
        # 创建优先级（GroundingDINO优先）
        priorities = np.array([
            2.0 if det['source'] == 'grounding_dino' else 1.0 
            for det in all_dets
        ])
        
        # 调整scores（GroundingDINO的检测提高优先级）
        adjusted_scores = all_scores * priorities
        
        # NMS
        keep_indices = self._nms(all_boxes, adjusted_scores, iou_threshold=0.5)
        
        merged = [all_dets[i] for i in keep_indices]
        
        logger.debug(
            f"合并检测: YOLO={len(yolo_dets)}, "
            f"DINO={len(dino_dets)}, "
            f"合并后={len(merged)}"
        )
        
        return merged
    
    def _nms(self, boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.5) -> List[int]:
        """Non-Maximum Suppression"""
        if len(boxes) == 0:
            return []
        
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        
        keep = []
        while len(order) > 0:
            i = order[0]
            keep.append(i)
            
            if len(order) == 1:
                break
            
            # 计算IoU
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
            
            # 保留IoU小于阈值的
            inds = np.where(iou <= iou_threshold)[0]
            order = order[inds + 1]
        
        return keep
    
    def print_stats(self):
        """打印检测统计"""
        total = self.stats['total_calls']
        if total == 0:
            print("还没有检测记录")
            return
        
        print(f"""
╔═══════════════════════════════════════════════╗
║        混合检测器统计信息                      ║
╠═══════════════════════════════════════════════╣
║ 总检测次数:      {total:>4}                    ║
║ 仅YOLO:         {self.stats['yolo_only']:>4} ({self.stats['yolo_only']/total*100:>5.1f}%)    ║
║ 使用DINO:       {self.stats['dino_used']:>4} ({self.stats['dino_used']/total*100:>5.1f}%)    ║
║   - DINO发现目标: {self.stats['dino_found_target']:>4}                    ║
║   - 双方都发现:   {self.stats['both_found']:>4}                    ║
╚═══════════════════════════════════════════════╝
""")
        
        # 计算GroundingDINO的贡献率
        if self.stats['dino_used'] > 0:
            contribution = self.stats['dino_found_target'] / self.stats['dino_used'] * 100
            print(f"GroundingDINO贡献率: {contribution:.1f}% (在调用时发现目标的比例)")
    
    def get_stats_dict(self) -> Dict:
        """获取统计字典"""
        return self.stats.copy()


# ============= 辅助函数 =============

def extract_target_from_question(question: str) -> str:
    """从问题中提取主要目标物体"""
    if not question:
        return ""
    
    question_lower = question.lower()
    
    # 尝试多种模式
    patterns = [
        r'find (?:the |a |an )?([a-zA-Z\s]+?)\?',  # "find the handrail?"
        r"described as .*?'([^']+)'",  # "described as 'statue of people'"
        r'looking for (?:the |a |an )?([a-zA-Z\s]+)',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, question_lower)
        if match:
            target = match.group(1).strip()
            # 返回第一个词或完整短语
            return target
    
    return ""


# ============= 使用示例 =============

if __name__ == "__main__":
    from ultralytics import YOLO
    
    # 初始化YOLO
    yolo_model = YOLO("yolov8x-world.pt")
    
    # 创建混合检测器
    hybrid_detector = HybridDetector(
        yolo_model=yolo_model,
        use_grounding_dino=True,
        grounding_dino_config={
            'config_path': "GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py",
            'checkpoint_path': "weights/groundingdino_swint_ogc.pth",
            'device': 'cuda'
        }
    )
    
    # 测试检测
    import cv2
    image = cv2.imread("test_image.jpg")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    question = "Can you find the handrail?"
    
    result = hybrid_detector.detect(
        image=image,
        question=question,
        yolo_classes=['furniture', 'rail', 'stool', 'desk', ...]  # ScanNet200类别
    )
    
    print(f"检测结果: {len(result['detections'])} 个物体")
    print(f"检测来源: {result['source']}")
    print(f"目标发现者: {result.get('target_found_by')}")
    
    # 打印统计
    hybrid_detector.print_stats()

