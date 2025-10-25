#!/usr/bin/env python3
"""
Enhanced Object Mapping System for 3D-Mem
解决物体ID映射混乱、实例区分失败等问题
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Set, Tuple
import numpy as np
import logging
from collections import Counter


@dataclass
class ObjectMapping:
    """
    增强的物体映射记录
    记录从GT ID到检测ID的完整映射历史
    """
    gt_id: int                              # Ground Truth物体ID（来自HM3D）
    detected_ids: List[int] = field(default_factory=list)        # 检测到的物体ID列表
    iou_scores: List[float] = field(default_factory=list)        # 对应的IoU分数
    frame_ids: List[str] = field(default_factory=list)           # 检测到的帧ID
    confidence_scores: List[float] = field(default_factory=list) # 检测置信度
    snapshot_ids: Set[str] = field(default_factory=set)          # 所属快照ID集合
    
    # 语义特征
    semantic_features: Dict[str, any] = field(default_factory=dict)
    visual_features: Dict[str, any] = field(default_factory=dict)
    spatial_context: List[str] = field(default_factory=list)
    
    # 实例验证
    instance_confidence: float = 0.0        # 实例匹配置信度
    is_verified: bool = False               # 是否经过验证
    alternative_candidates: List[int] = field(default_factory=list)  # 备选物体ID
    conflict_count: int = 0                 # 冲突次数
    
    def get_best_detection_id(self) -> Optional[int]:
        """
        获取最佳检测ID
        策略：优先使用IoU最高且出现次数多的ID
        
        Returns:
            最佳检测ID，如果没有检测到则返回None
        """
        if not self.detected_ids:
            return None
        
        # 统计每个ID的出现次数和IoU信息
        id_stats = {}
        for det_id, iou, conf in zip(self.detected_ids, self.iou_scores, self.confidence_scores):
            if det_id not in id_stats:
                id_stats[det_id] = {
                    'count': 0,
                    'iou_sum': 0.0,
                    'iou_max': 0.0,
                    'conf_sum': 0.0
                }
            id_stats[det_id]['count'] += 1
            id_stats[det_id]['iou_sum'] += iou
            id_stats[det_id]['iou_max'] = max(id_stats[det_id]['iou_max'], iou)
            id_stats[det_id]['conf_sum'] += conf
        
        # 计算综合分数：考虑平均IoU、最大IoU、检测次数、平均置信度
        best_id = None
        best_score = -1
        
        for det_id, stats in id_stats.items():
            avg_iou = stats['iou_sum'] / stats['count']
            max_iou = stats['iou_max']
            avg_conf = stats['conf_sum'] / stats['count']
            count_weight = min(np.log(stats['count'] + 1), 2.0)  # 对数缩放，最大2.0
            
            # 综合分数 = 平均IoU(40%) + 最大IoU(30%) + 检测次数(20%) + 置信度(10%)
            score = (
                0.4 * avg_iou + 
                0.3 * max_iou + 
                0.2 * (count_weight / 2.0) +
                0.1 * avg_conf
            )
            
            if score > best_score:
                best_score = score
                best_id = det_id
        
        return best_id
    
    def get_instance_confidence(self) -> float:
        """
        计算实例置信度
        综合考虑：检测次数、IoU稳定性、置信度、ID一致性
        
        Returns:
            置信度分数 [0.0, 1.0]
        """
        if not self.detected_ids:
            return 0.0
        
        # 1. 检测次数得分（对数缩放）
        detection_score = min(np.log(len(self.detected_ids) + 1) / np.log(6), 1.0)
        
        # 2. IoU稳定性得分（平均IoU和标准差）
        avg_iou = np.mean(self.iou_scores)
        std_iou = np.std(self.iou_scores) if len(self.iou_scores) > 1 else 0.0
        iou_stability = avg_iou * (1 - min(std_iou, 0.3))  # 惩罚不稳定的IoU
        
        # 3. 平均置信度得分
        avg_conf = np.mean(self.confidence_scores) if self.confidence_scores else 0.0
        
        # 4. ID一致性得分（所有检测是否指向同一物体）
        unique_ids = len(set(self.detected_ids))
        total_detections = len(self.detected_ids)
        consistency_score = 1.0 / unique_ids if unique_ids > 0 else 0.0
        
        # 如果ID高度一致（>80%检测指向同一ID），给予奖励
        if unique_ids > 0:
            most_common_id, count = Counter(self.detected_ids).most_common(1)[0]
            if count / total_detections > 0.8:
                consistency_score = 1.0
        
        # 5. 冲突惩罚
        conflict_penalty = max(0, 1.0 - 0.1 * self.conflict_count)
        
        # 综合得分（加权平均）
        overall_score = (
            0.25 * detection_score +
            0.35 * iou_stability +
            0.15 * avg_conf +
            0.15 * consistency_score +
            0.10 * conflict_penalty
        )
        
        return min(overall_score, 1.0)
    
    def to_dict(self) -> Dict:
        """转换为字典（用于日志和序列化）"""
        return {
            'gt_id': self.gt_id,
            'best_detection_id': self.get_best_detection_id(),
            'instance_confidence': self.get_instance_confidence(),
            'detection_count': len(self.detected_ids),
            'unique_detection_ids': list(set(self.detected_ids)),
            'avg_iou': float(np.mean(self.iou_scores)) if self.iou_scores else 0.0,
            'avg_confidence': float(np.mean(self.confidence_scores)) if self.confidence_scores else 0.0,
            'conflict_count': self.conflict_count,
            'has_alternatives': len(self.alternative_candidates) > 0
        }


class EnhancedObjectMappingSystem:
    """
    增强的物体映射管理系统
    
    核心功能：
    1. 管理GT ID到检测ID的映射
    2. 检测和解决映射冲突
    3. 计算实例匹配置信度
    4. 提供详细的映射报告
    """
    
    def __init__(self, cfg, enable_conflict_resolution=True):
        """
        初始化映射系统
        
        Args:
            cfg: 配置对象
            enable_conflict_resolution: 是否启用冲突解决
        """
        self.cfg = cfg
        self.enable_conflict_resolution = enable_conflict_resolution
        
        self.mappings: Dict[int, ObjectMapping] = {}  # gt_id -> ObjectMapping
        self.detection_to_gt: Dict[int, int] = {}      # det_id -> gt_id (反向映射)
        self.conflict_log: List[Dict] = []              # 冲突记录
        
        # 配置参数
        self.confidence_threshold = getattr(cfg, 'confidence_threshold', 0.7)
        self.max_alternatives = getattr(cfg, 'max_alternative_candidates', 3)
        
        logging.info("✓ Enhanced Object Mapping System initialized")
    
    def add_detection(
        self,
        gt_id: int,
        det_id: int,
        iou_score: float,
        frame_id: str,
        confidence: float,
        semantic_info: Optional[Dict] = None,
        snapshot_id: Optional[str] = None
    ):
        """
        添加一次检测记录（带冲突检测和解决）
        
        Args:
            gt_id: Ground Truth物体ID
            det_id: 检测到的物体ID
            iou_score: IoU分数
            frame_id: 帧ID
            confidence: 检测置信度
            semantic_info: 语义信息（可选）
            snapshot_id: 快照ID（可选）
        """
        # 初始化mapping（如果是第一次见到这个GT ID）
        if gt_id not in self.mappings:
            self.mappings[gt_id] = ObjectMapping(gt_id=gt_id)
        
        mapping = self.mappings[gt_id]
        
        # 检查冲突：det_id是否已被其他GT ID占用
        if det_id in self.detection_to_gt and self.enable_conflict_resolution:
            existing_gt_id = self.detection_to_gt[det_id]
            
            if existing_gt_id != gt_id:
                # 发现冲突！
                existing_mapping = self.mappings[existing_gt_id]
                
                # 获取现有映射的最近一次IoU
                existing_recent_iou = None
                for i in range(len(existing_mapping.detected_ids) - 1, -1, -1):
                    if existing_mapping.detected_ids[i] == det_id:
                        existing_recent_iou = existing_mapping.iou_scores[i]
                        break
                
                # 记录冲突
                conflict_info = {
                    'frame_id': frame_id,
                    'det_id': det_id,
                    'gt_ids': [existing_gt_id, gt_id],
                    'iou_scores': [existing_recent_iou or 0.0, iou_score],
                    'resolution': None
                }
                
                # 冲突解决策略：选择IoU更高的映射
                if iou_score > (existing_recent_iou or 0.0):
                    # 新的IoU更高，替换映射
                    conflict_info['resolution'] = f'GT {gt_id} wins (higher IoU)'
                    
                    # 将det_id从旧映射中移除，加入备选
                    if det_id in existing_mapping.detected_ids:
                        # 记录为备选候选
                        if det_id not in existing_mapping.alternative_candidates:
                            existing_mapping.alternative_candidates.append(det_id)
                        existing_mapping.conflict_count += 1
                    
                    # 更新反向映射
                    self.detection_to_gt[det_id] = gt_id
                    
                    logging.debug(
                        f"⚠️  Conflict resolved: Det {det_id} "
                        f"GT {existing_gt_id}(IoU:{existing_recent_iou:.3f}) → "
                        f"GT {gt_id}(IoU:{iou_score:.3f})"
                    )
                else:
                    # 旧的IoU更高或相等，保持原映射
                    conflict_info['resolution'] = f'GT {existing_gt_id} keeps (higher IoU)'
                    
                    # 记录为当前GT的备选候选
                    if len(mapping.alternative_candidates) < self.max_alternatives:
                        if det_id not in mapping.alternative_candidates:
                            mapping.alternative_candidates.append(det_id)
                    mapping.conflict_count += 1
                    
                    self.conflict_log.append(conflict_info)
                    
                    logging.debug(
                        f"⚠️  Conflict: Det {det_id} stays with GT {existing_gt_id} "
                        f"(IoU:{existing_recent_iou:.3f} vs {iou_score:.3f})"
                    )
                    
                    return  # 不添加到主映射列表
                
                self.conflict_log.append(conflict_info)
        else:
            # 没有冲突，建立反向映射
            self.detection_to_gt[det_id] = gt_id
        
        # 添加检测记录
        mapping.detected_ids.append(det_id)
        mapping.iou_scores.append(iou_score)
        mapping.frame_ids.append(frame_id)
        mapping.confidence_scores.append(confidence)
        
        if snapshot_id:
            mapping.snapshot_ids.add(snapshot_id)
        
        if semantic_info:
            mapping.semantic_features.update(semantic_info)
        
        # 更新实例置信度
        mapping.instance_confidence = mapping.get_instance_confidence()
    
    def get_target_estimation(self) -> Dict[int, Dict]:
        """
        获取所有目标物体的估计信息（带置信度）
        
        Returns:
            字典 {gt_id: estimation_info}
            estimation_info包含：
                - detected_id: 最佳检测ID
                - confidence: 实例置信度
                - detection_count: 检测次数
                - avg_iou: 平均IoU
                - is_reliable: 是否可靠（confidence > threshold）
                - has_conflicts: 是否有冲突
        """
        result = {}
        
        for gt_id, mapping in self.mappings.items():
            best_det_id = mapping.get_best_detection_id()
            confidence = mapping.get_instance_confidence()
            
            result[gt_id] = {
                'detected_id': best_det_id,
                'confidence': confidence,
                'detection_count': len(mapping.detected_ids),
                'avg_iou': float(np.mean(mapping.iou_scores)) if mapping.iou_scores else 0.0,
                'std_iou': float(np.std(mapping.iou_scores)) if len(mapping.iou_scores) > 1 else 0.0,
                'is_reliable': confidence > self.confidence_threshold,
                'has_conflicts': mapping.conflict_count > 0,
                'unique_ids': list(set(mapping.detected_ids)),
                'alternative_candidates': mapping.alternative_candidates
            }
        
        return result
    
    def get_legacy_mapping(self) -> Dict[int, List[int]]:
        """
        获取兼容旧版的映射格式
        用于过渡期兼容现有代码
        
        Returns:
            字典 {gt_id: [detected_id, detected_id, ...]}
        """
        return {
            gt_id: mapping.detected_ids 
            for gt_id, mapping in self.mappings.items()
        }
    
    def get_reliable_detections(self) -> List[int]:
        """
        获取所有可靠检测的物体ID列表
        
        Returns:
            可靠的检测ID列表
        """
        reliable_ids = []
        estimation = self.get_target_estimation()
        
        for gt_id, est_info in estimation.items():
            if est_info['is_reliable'] and est_info['detected_id'] is not None:
                reliable_ids.append(est_info['detected_id'])
        
        return reliable_ids
    
    def print_mapping_report(self, verbose=True):
        """
        打印映射报告
        
        Args:
            verbose: 是否打印详细信息
        """
        print("\n" + "="*70)
        print("Enhanced Object Mapping Report")
        print("="*70)
        
        estimation = self.get_target_estimation()
        
        # 统计信息
        total_gt = len(self.mappings)
        detected_gt = sum(1 for est in estimation.values() if est['detected_id'] is not None)
        reliable_gt = sum(1 for est in estimation.values() if est['is_reliable'])
        
        print(f"\nSummary:")
        print(f"  Total GT objects tracked: {total_gt}")
        print(f"  Detected: {detected_gt} ({detected_gt/total_gt*100:.1f}%)")
        print(f"  Reliable: {reliable_gt} ({reliable_gt/total_gt*100:.1f}%)")
        print(f"  Conflicts detected: {len(self.conflict_log)}")
        
        # 详细信息
        if verbose:
            print(f"\nDetailed Mapping:")
            for gt_id in sorted(self.mappings.keys()):
                est_info = estimation[gt_id]
                mapping = self.mappings[gt_id]
                
                status_emoji = "✓" if est_info['is_reliable'] else "⚠️" if est_info['detected_id'] else "✗"
                
                print(f"\n{status_emoji} GT ID: {gt_id}")
                print(f"    Best Detection ID: {est_info['detected_id']}")
                print(f"    Confidence: {est_info['confidence']:.3f} {'(RELIABLE)' if est_info['is_reliable'] else '(LOW)'}")
                print(f"    Detection Count: {est_info['detection_count']}")
                print(f"    Avg IoU: {est_info['avg_iou']:.3f} ± {est_info['std_iou']:.3f}")
                print(f"    Unique IDs: {est_info['unique_ids']}")
                
                if est_info['has_conflicts']:
                    print(f"    ⚠️  Conflicts: {mapping.conflict_count}")
                
                if est_info['alternative_candidates']:
                    print(f"    Alternative Candidates: {est_info['alternative_candidates']}")
        
        # 冲突报告
        if self.conflict_log and verbose:
            print(f"\n{'─'*70}")
            print(f"Conflict Log (showing last {min(len(self.conflict_log), 10)}):")
            for i, conflict in enumerate(self.conflict_log[-10:], 1):
                print(f"  {i}. Frame {conflict['frame_id']}: Det ID {conflict['det_id']}")
                print(f"     GT IDs {conflict['gt_ids']} with IoUs {[f'{s:.3f}' for s in conflict['iou_scores']]}")
                if conflict.get('resolution'):
                    print(f"     Resolution: {conflict['resolution']}")
        
        print("="*70 + "\n")
    
    def get_mapping_stats(self) -> Dict:
        """
        获取映射统计信息（用于日志和分析）
        
        Returns:
            统计信息字典
        """
        estimation = self.get_target_estimation()
        
        return {
            'total_gt_objects': len(self.mappings),
            'detected_objects': sum(1 for est in estimation.values() if est['detected_id']),
            'reliable_objects': sum(1 for est in estimation.values() if est['is_reliable']),
            'total_conflicts': len(self.conflict_log),
            'avg_confidence': float(np.mean([est['confidence'] for est in estimation.values()])),
            'avg_detection_count': float(np.mean([est['detection_count'] for est in estimation.values()])),
        }
    
    def reset(self):
        """重置映射系统（用于新的subtask）"""
        self.mappings.clear()
        self.detection_to_gt.clear()
        self.conflict_log.clear()
        logging.debug("Enhanced Object Mapping System reset")

