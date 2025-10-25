#!/usr/bin/env python3
"""
Scene Graph for 3D-Mem
基于3D-Mem-main的优化版本，使用Qwen3-VL-8B-Instruct
"""

import numpy as np
import torch
import logging
from typing import List, Dict, Optional, Set, Tuple
import math
from sklearn.cluster import DBSCAN

# 尝试导入，如果失败则设置为None
try:
    from src.conceptgraph.slam.slam_classes import MapObjectDict
except:
    MapObjectDict = dict  # 降级为普通字典

# 简化依赖
try:
    import open3d as o3d
except:
    o3d = None
    logging.warning("Open3D not available, some features may be limited")


class ObjectNode:
    """表示场景图中的一个物体节点"""
    
    def __init__(self):
        self.caption = None
        self.object = None  # 对应的3D物体
        self.center = None  # [x, y] 在地图坐标系中
        self.room_node = None
        self.edges = set()
        self.is_new_node = True
        self.is_goal_node = False
        
        # 增强属性（用于更好的匹配）
        self.semantic_context = None  # 语义上下文描述
        self.visual_features = {}  # 视觉特征
        self.spatial_relations = []  # 空间关系列表
        
        # 用于匹配的分数
        self.semantic_score = 0.0
        self.visual_score = 0.0
        
    def set_caption(self, caption):
        self.caption = caption
        
    def set_object(self, obj):
        self.object = obj
        
    def set_center(self, center):
        self.center = center


class Edge:
    """表示两个物体节点之间的关系边"""
    
    def __init__(self, node1: ObjectNode, node2: ObjectNode):
        self.node1 = node1
        self.node2 = node2
        self.relation = None
        
        # 添加边到节点
        node1.edges.add(self)
        node2.edges.add(self)
        
    def set_relation(self, relation: str):
        self.relation = relation


class RoomNode:
    """表示一个房间区域"""
    
    def __init__(self, label: int, caption: str = None):
        self.label = label
        self.caption = caption or f"Room {label}"
        self.nodes: Set[ObjectNode] = set()
        self.group_nodes: List['GroupNode'] = []


class GroupNode:
    """表示一组临近的物体"""
    
    def __init__(self):
        self.nodes: List[ObjectNode] = []
        self.graph_text = None
        
    def get_graph(self):
        """生成组内物体的文本描述"""
        if len(self.nodes) == 0:
            return ""
        
        captions = [node.caption for node in self.nodes if node.caption]
        self.graph_text = ", ".join(captions)
        return self.graph_text


class SceneGraph:
    """3D场景图 - 简化版，针对3D-Mem优化"""
    
    def __init__(self, map_resolution, map_size_cm, map_size, camera_matrix, is_navigation=True, agent=None):
        self.map_resolution = map_resolution
        self.map_size_cm = map_size_cm
        self.map_size = map_size
        self.camera_matrix = camera_matrix
        self.is_navigation = is_navigation
        
        # 场景图组件
        self.nodes: List[ObjectNode] = []
        self.room_nodes: List[RoomNode] = [RoomNode(0, "Unassigned")]  # 默认房间
        
        # 物体字典 - 使用MapObjectDict以兼容3D-Mem
        try:
            self.objects = MapObjectDict()
        except:
            self.objects = {}
        
        # 配置
        self.obj_goal_sg = None  # 目标物体类别
        
        logging.info("✅ Scene Graph initialized for 3D-Mem (Qwen3-VL compatible)")
    
    def reset(self):
        """重置场景图"""
        self.nodes = []
        self.room_nodes = [RoomNode(0, "Unassigned")]
        try:
            self.objects = MapObjectDict()
        except:
            self.objects = {}
    
    def update_scenegraph(self):
        """更新场景图 - 主要入口"""
        try:
            self.update_node()
            self.update_edge()
            self.update_group()
        except Exception as e:
            logging.warning(f"Scene Graph update failed (non-critical): {e}")
    
    def update_node(self):
        """更新现有节点并添加新节点"""
        try:
            # 更新现有节点
            updated_count = 0
            for node in self.nodes:
                if hasattr(node, 'object') and node.object and isinstance(node.object, dict):
                    if 'class_name' in node.object:
                        caption_new = node.object['class_name']
                        if node.caption != caption_new:
                            node.set_caption(caption_new)
                            updated_count += 1
            
            # 添加新节点
            new_count = 0
            for obj_id, obj in self.objects.items():
                if 'node' not in obj:
                    new_node = ObjectNode()
                    caption = obj.get('class_name', 'object')
                    new_node.set_caption(caption)
                    new_node.set_object(obj)
                    
                    # 简单的语义上下文（基于规则）
                    self.analyze_semantic_context(new_node)
                    
                    self.nodes.append(new_node)
                    obj['node'] = new_node
                    new_count += 1
            
            if updated_count > 0 or new_count > 0:
                logging.debug(f"Scene Graph: {updated_count} updated, {new_count} new nodes")
                
            # 设置节点中心和房间
            self._set_node_positions()
                
        except Exception as e:
            logging.warning(f"Error updating Scene Graph nodes: {e}")
    
    def _set_node_positions(self):
        """设置节点位置和房间归属"""
        try:
            for node in self.nodes:
                if not hasattr(node, 'object') or not node.object:
                    continue
                    
                if 'bbox' not in node.object:
                    continue
                    
                try:
                    # 获取物体中心
                    points = np.asarray(node.object['bbox'].center)
                    center = points
                    x = int(center[0] * 100 / self.map_resolution)
                    y = int(center[2] * 100 / self.map_resolution)
                    y = self.map_size - 1 - y
                    node.set_center([x, y])
                    
                    # 设置房间（简化版本）
                    if node.room_node is None:
                        node.room_node = self.room_nodes[0]
                        node.room_node.nodes.add(node)
                        
                except Exception as e:
                    pass
                    
        except Exception as e:
            logging.debug(f"Error setting node positions: {e}")
    
    def analyze_semantic_context(self, node: ObjectNode):
        """分析节点的语义上下文（基于规则，不使用LLM）"""
        try:
            if not hasattr(node, 'object') or not node.object:
                return
                
            # 获取附近物体的空间上下文
            spatial_context = self.get_spatial_context(node)
            
            # 简单组合
            if spatial_context:
                node.semantic_context = f"{node.caption} near {spatial_context}"
                node.spatial_relations = [spatial_context]
            else:
                node.semantic_context = node.caption
                node.spatial_relations = []
                
        except Exception as e:
            node.semantic_context = node.caption
    
    def get_spatial_context(self, node: ObjectNode) -> str:
        """获取节点的空间上下文"""
        try:
            if not node.center:
                return ""
                
            # 找最近的3个物体
            nearby_objects = []
            node_pos = np.array(node.center)
            
            for other_node in self.nodes:
                if other_node == node or not other_node.center:
                    continue
                    
                other_pos = np.array(other_node.center)
                dist = np.linalg.norm(node_pos - other_pos)
                
                if dist < 20:  # 距离阈值
                    nearby_objects.append((dist, other_node.caption))
            
            # 按距离排序
            nearby_objects.sort()
            
            # 返回最近的1-2个物体
            if len(nearby_objects) > 0:
                return nearby_objects[0][1]
            return ""
            
        except Exception as e:
            return ""
    
    def update_edge(self):
        """更新边关系"""
        try:
            old_nodes = []
            new_nodes = []
            for node in self.nodes:
                if node.is_new_node:
                    new_nodes.append(node)
                    node.is_new_node = False
                else:
                    old_nodes.append(node)
            
            if len(new_nodes) == 0:
                return
            
            # 创建新边（new-old）
            for new_node in new_nodes:
                for old_node in old_nodes:
                    try:
                        Edge(new_node, old_node)
                    except:
                        pass
            
            # 创建新边（new-new）
            for i, new_node1 in enumerate(new_nodes):
                for new_node2 in new_nodes[i+1:]:
                    try:
                        Edge(new_node1, new_node2)
                    except:
                        pass
            
            # 设置关系类型（基于距离）
            for node in self.nodes:
                for edge in node.edges:
                    if edge.relation is None:
                        try:
                            if edge.node1.center and edge.node2.center:
                                x1, y1 = edge.node1.center
                                x2, y2 = edge.node2.center
                                distance = math.sqrt((x2-x1)**2 + (y2-y1)**2)
                                
                                if distance < 5:
                                    edge.set_relation("next to")
                                elif distance < 15:
                                    edge.set_relation("near")
                                else:
                                    edge.set_relation("far from")
                        except:
                            pass
                            
        except Exception as e:
            logging.debug(f"Error updating Scene Graph edges: {e}")
    
    def update_group(self):
        """使用DBSCAN聚类将物体分组"""
        try:
            for room_node in self.room_nodes:
                if len(room_node.nodes) == 0:
                    continue
                    
                room_node.group_nodes = []
                object_nodes = list(room_node.nodes)
                centers = [node.center for node in object_nodes if node.center]
                
                if len(centers) == 0:
                    continue
                    
                centers = np.array(centers)
                dbscan = DBSCAN(eps=10, min_samples=1)
                clusters = dbscan.fit_predict(centers)
                
                for i in range(clusters.max() + 1):
                    try:
                        group_node = GroupNode()
                        indices = np.where(clusters == i)[0]
                        for index in indices:
                            group_node.nodes.append(object_nodes[index])
                        group_node.get_graph()
                        room_node.group_nodes.append(group_node)
                    except:
                        pass
                        
        except Exception as e:
            logging.debug(f"Error updating Scene Graph groups: {e}")
    
    def get_edges(self) -> List[Edge]:
        """获取所有边"""
        edges = set()
        for node in self.nodes:
            edges.update(node.edges)
        return list(edges)
    
    def get_scene_graph_text(self) -> str:
        """获取场景图的文本表示（用于添加到prompt）"""
        try:
            if len(self.nodes) == 0:
                return ""
            
            nodes_text = []
            edges_text = []
            
            # 收集节点
            for node in self.nodes:
                try:
                    if node.caption:
                        context_info = ""
                        if hasattr(node, 'semantic_context') and node.semantic_context:
                            if node.semantic_context != node.caption:
                                context_info = f" ({node.semantic_context})"
                        nodes_text.append(f"{node.caption}{context_info}")
                except:
                    pass
            
            # 收集边关系
            try:
                for edge in self.get_edges():
                    if edge.relation and edge.node1.caption and edge.node2.caption:
                        edges_text.append(f"{edge.node1.caption} {edge.relation} {edge.node2.caption}")
            except:
                pass
            
            if not nodes_text:
                return ""
            
            # 组合文本（简洁版）
            scene_graph_text = f"Scene Graph:\nObjects: {', '.join(nodes_text[:10])}"  # 限制数量
            if edges_text:
                scene_graph_text += f"\nRelations: {', '.join(edges_text[:5])}"  # 限制数量
            
            return scene_graph_text
            
        except Exception as e:
            logging.debug(f"Error generating Scene Graph text: {e}")
            return ""
    
    def get_nodes(self) -> List[ObjectNode]:
        """获取所有节点"""
        return self.nodes
    
    def get_room_nodes(self) -> List[RoomNode]:
        """获取所有房间节点"""
        return self.room_nodes


# 辅助函数
def text2value(text: str) -> float:
    """将文本转换为数值（简化版）"""
    try:
        return float(text)
    except:
        return 0.0

