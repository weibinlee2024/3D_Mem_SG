# 🚀 Scene Graph集成快速参考

## ⚠️ 最后一步：手动修改eval_utils_gpt_goatbench.py

打开文件：`/home/weibin/projects/3D-Mem/src/eval_utils_gpt_goatbench.py`

### 修改1: 函数签名（约第188行）

**找到**:
```python
def format_explore_prompt(
    question,
    egocentric_imgs,
    frontier_imgs,
    snapshot_imgs,
    snapshot_classes,
    snapshot_crops,
    egocentric_view=False,
    use_snapshot_class=True,
    image_goal=None,
):
```

**改为**:
```python
def format_explore_prompt(
    question,
    egocentric_imgs,
    frontier_imgs,
    snapshot_imgs,
    snapshot_classes,
    snapshot_crops,
    egocentric_view=False,
    use_snapshot_class=True,
    image_goal=None,
    scene_graph_text=None,  # ← 添加这一行
):
```

---

### 修改2: 添加Scene Graph到prompt（约第217行后）

**找到这段**:
```python
    text += f"Question: {question}"
    if image_goal is not None:
        content.append((text, image_goal))
        content.append(("\n",))
    else:
        content.append((text + "\n",))

    text = "Select the Frontier/Snapshot that would help find the answer of the question.\n"
    content.append((text,))
```

**改为**:
```python
    text += f"Question: {question}"
    if image_goal is not None:
        content.append((text, image_goal))
        content.append(("\n",))
    else:
        content.append((text + "\n",))
    
    # Add Scene Graph context if available
    if scene_graph_text:
        text = f"\n=== Scene Graph Context ===\n{scene_graph_text}\n===========================\n"
        content.append((text,))

    text = "Select the Frontier/Snapshot that would help find the answer of the question.\n"
    content.append((text,))
```

---

### 修改3: 在explore_step中传递scene_graph_text（约第851行）

**找到**:
```python
sys_prompt, content = format_explore_prompt(
    question,
    egocentric_imgs,
    frontier_imgs,
    snapshot_full_imgs,
    snapshot_classes,
    snapshot_crops,
    egocentric_view=step.get("use_egocentric_views", False),
    use_snapshot_class=True,
    image_goal=image_goal,
)
```

**改为**:
```python
# 获取Scene Graph信息
scene_graph_text = step.get("scene_graph_text", None)

sys_prompt, content = format_explore_prompt(
    question,
    egocentric_imgs,
    frontier_imgs,
    snapshot_full_imgs,
    snapshot_classes,
    snapshot_crops,
    egocentric_view=step.get("use_egocentric_views", False),
    use_snapshot_class=True,
    image_goal=image_goal,
    scene_graph_text=scene_graph_text,  # ← 添加这一行
)
```

---

## ✅ 完成后运行

```bash
cd /home/weibin/projects/3D-Mem
python3 run_goatbench_evaluation.py -cf cfg/eval_goatbench.yaml
```

## 📊 预期日志

```
✅ Scene Graph initialized successfully
Loaded 192 classes from scannet 200
Scene Graph updated: 0 nodes updated, 3 new nodes added
📊 Scene Graph added to prompt: 187 chars
HTTP Request: POST ... "HTTP/1.1 200 OK"
```

---

## 🎯 已自动完成的部分

1. ✅ `src/scene_graph.py` - Scene Graph核心模块
2. ✅ `src/scene_goatbench.py` - Scene类集成
3. ✅ `src/query_vlm_goatbench.py` - VLM查询集成

**只需要手动完成上面的3个修改即可！**

