# Python_Project_5
# 🖼️ AI图像检索系统 - 基于Vision Transformer

## 📋 项目简介

这是一个基于 **DINOv2 Vision Transformer** 的图像检索系统。用户上传一张图片，系统会从图库中找出最相似的10张图片并展示。项目采用纯NumPy实现，无需PyTorch/TensorFlow等深度学习框架。

### 🌟 核心特性
- ✅ **纯NumPy实现** - 无需深度学习框架依赖
- ✅ **DINOv2预训练模型** - 强大的视觉特征提取能力
- ✅ **支持任意尺寸输入** - 自动调整到patch_size倍数
- ✅ **高效的相似度搜索** - 支持大规模图库
- ✅ **现代化Web界面** - 拖拽上传，直观展示
- ✅ **完整的调试工具** - 确保模型正确性

## 🚀 快速开始

### 1. 环境准备
```bash
# 安装基础依赖
pip install numpy pillow scipy

# 安装Web相关依赖
pip install flask scikit-learn

# 可选：用于批量处理的工具
pip install tqdm pandas requests
```

### 2. 验证模型
```bash
python debug.py
```
预期输出：
```
=== Vision Transformer 调试 ===
模型创建成功，耗时: 0.30秒
特征提取正常，耗时: 1.64秒
与参考特征差异在可接受范围内
✅ 模型可以正常工作！
```

### 3. 构建图库特征
```bash
# 如果已有图片在 gallery_images/ 文件夹
python extract_gallery_features.py

# 输出示例：
=== 开始提取图库特征 ===
找到 10500 张图片
特征提取完成: (10500, 768)
✅ 特征已保存到文件
```

### 4. 启动Web应用
```bash
python app.py
```
访问：http://localhost:5000

## 📁 项目结构

```
AI图像检索系统/
├── 📁 demo_data/                    # 示例数据
│   ├── cat.jpg                     # 测试图片-猫
│   ├── dog.jpg                     # 测试图片-狗
│   └── cat_dog_feature.npy         # 参考特征向量
│
├── 📁 gallery_images/              # 图库图片文件夹
│   ├── image_001.jpg               # 图库图片1
│   ├── image_002.jpg               # 图库图片2
│   └── ...                         # 更多图片
│
├── 📁 templates/                   # 前端模板
│   └── index.html                  # 主页面
│
├── 📁 uploads/                     # 用户上传图片（运行时创建）
│
├── 📄 app.py                       # Flask Web应用
├── 📄 debug.py                     # 模型调试和验证
├── 📄 dinov2_numpy.py             # ViT模型核心实现
├── 📄 preprocess_image.py         # 图片预处理函数
├── 📄 extract_gallery_features.py  # 批量特征提取脚本
├── 📄 data.csv                    # 图片URL列表（可选）
├── 📄 readme.txt                  # 项目说明
└── 📄 vit-dinov2-base.npz         # DINOv2预训练权重（338MB）
```

### 运行后生成的文件
```
gallery_features.npy     # 图库特征向量（自动生成）
gallery_paths.npy        # 图片路径列表（自动生成）
gallery_metadata.json    # 图库元数据（自动生成）
```

## 🛠️ 技术架构

### 核心模型
- **模型类型**: Vision Transformer (ViT-Base)
- **预训练权重**: DINOv2 (自监督学习)
- **特征维度**: 768维
- **层数**: 12层Transformer编码器
- **注意力头数**: 12头
- **Patch大小**: 14×14像素

### 关键技术
1. **图像分块 (Patch Embedding)**
   - 将图片分割为14×14的patches
   - 线性投影到768维空间
   - 添加[CLS] token用于分类

2. **位置编码插值**
   - 原始位置编码固定大小
   - 动态插值适配任意输入尺寸
   - 保持位置信息的连续性

3. **多头注意力机制**
   - 12个独立的注意力头
   - 并行计算，提高效率
   - LayerNorm和残差连接

4. **相似度计算**
   - 余弦相似度：cos(θ) = A·B / (||A||·||B||)
   - 高效向量化计算
   - Top-K排序算法

## 📊 性能指标

| 操作 | 平均耗时 | 备注 |
|------|---------|------|
| 模型初始化 | 0.30秒 | 首次加载 |
| 单张图片预处理 | 0.02秒 | 调整尺寸+标准化 |
| 单张图片特征提取 | 1.60秒 | ViT前向传播 |
| 10,000张图库搜索 | 0.01秒 | 余弦相似度计算 |
| 特征数据库加载 | 0.10秒 | 从.npy文件加载 |

### 内存使用
- 模型权重：338 MB
- 10,000张图片特征：10,000 × 768 × 4 ≈ 30 MB
- 运行时内存：~2 GB

## 🔧 详细配置

### 模型参数 (`dinov2_numpy.py`)
```python
config = {
    "hidden_size": 768,      # 特征维度，DINOv2标准配置
    "num_heads": 12,         # 注意力头数，每个头64维
    "num_layers": 12,        # Transformer编码器层数
    "patch_size": 14,        # 图像分块大小
}
```

### 预处理参数 (`preprocess_image.py`)
```python
target_size = 224            # 目标尺寸，ViT标准输入
patch_size = 14              # 必须能被整除
mean = [0.485, 0.456, 0.406] # ImageNet数据集的均值
std = [0.229, 0.224, 0.225]  # ImageNet数据集的标准差
```

### Web服务器配置 (`app.py`)
```python
app.config['UPLOAD_FOLDER'] = 'uploads'      # 上传文件目录
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 最大文件16MB
allowed_extensions = {'png', 'jpg', 'jpeg', 'gif'}  # 支持格式
```

## 🎨 界面功能

### 主页布局
```
┌─────────────────────────────────────────────────────┐
│                 🔍 AI图像检索系统                    │
│           基于Vision Transformer技术                 │
│             图库大小: 10,248张图片                   │
├─────────────────────────────────────────────────────┤
│                                                     │
│         [📁 选择图片] 或拖放图片到此处                │
│                                                     │
│          支持格式: JPG, PNG, GIF, JPEG              │
│          最大大小: 16 MB                            │
│                                                     │
│                [🔍 开始搜索]                        │
│                                                     │
└─────────────────────────────────────────────────────┘
```

### 搜索结果展示
- **查询图片预览**：显示用户上传的图片
- **相似度排名**：显示Top-10相似图片
- **详细指标**：每张图片显示相似度百分比
- **网格布局**：响应式设计，适配不同屏幕
- **悬停效果**：鼠标悬停显示详细信息

## 📈 系统工作流程

### 1. 用户上传阶段
```mermaid
graph LR
    A[用户选择图片] --> B[前端验证格式]
    B --> C[上传到服务器]
    C --> D[保存到uploads文件夹]
```

### 2. 特征提取阶段
```mermaid
graph LR
    E[读取上传图片] --> F[resize_short_side预处理]
    F --> G[标准化处理]
    G --> H[ViT提取特征]
    H --> I[得到768维向量]
```

### 3. 相似度搜索阶段
```mermaid
graph LR
    J[加载图库特征] --> K[计算余弦相似度]
    K --> L[排序得到Top-10]
    L --> M[构建结果JSON]
```

### 4. 结果展示阶段
```mermaid
graph LR
    N[接收结果数据] --> O[更新前端界面]
    O --> P[显示查询图片]
    P --> Q[网格展示相似图片]
```

## 🐛 故障排除

### 常见问题

**问题1：运行debug.py没有输出**
```bash
# 原因：原始debug.py没有print语句
# 解决：添加print语句或使用我们提供的版本

# 验证方法：
python -c "import numpy as np; print('numpy ok')"
python -c "from dinov2_numpy import Dinov2Numpy; print('import ok')"
```

**问题2：图片预处理失败**
```bash
# 原因：图片尺寸不能被14整除
# 解决：确保使用resize_short_side函数

# 检查方法：
from preprocess_image import resize_short_side
img = resize_short_side("test.jpg")
print(f"Shape: {img.shape}")  # 应为 (1, 3, H, W)，H和W是14的倍数
```

**问题3：模型运行缓慢**
```bash
# 原因：第一次运行需要初始化
# 解决：耐心等待，后续运行会变快

# 监控方法：
python debug.py  # 查看具体耗时
```

**问题4：Web页面无法访问**
```bash
# 原因：端口被占用或防火墙
# 解决：更换端口或检查防火墙

# 更换端口：
python app.py --port 5001
# 或修改app.py中的port参数
```

### 调试技巧

1. **逐步验证**
```bash
# 步骤1：验证基础功能
python -c "import numpy as np; print(f'numpy {np.__version__}')"

# 步骤2：验证模型导入
python -c "from dinov2_numpy import Dinov2Numpy; print('模型导入成功')"

# 步骤3：验证权重文件
python -c "import numpy as np; weights=np.load('vit-dinov2-base.npz'); print(f'权重keys: {len(weights)}')"

# 步骤4：完整测试
python debug.py
```

2. **内存监控**
```bash
# Linux/Mac
top -o MEM  # 查看内存使用
htop        # 更详细的监控

# Windows
任务管理器 → 性能标签
```

3. **错误日志**
```python
# 在代码中添加详细日志
import traceback
try:
    # 你的代码
    result = vit(pixel_values)
except Exception as e:
    print(f"错误: {e}")
    traceback.print_exc()  # 打印完整的调用栈
```

## 📚 核心代码解析

### 1. ViT模型核心 (`dinov2_numpy.py`)
```python
class Dinov2Numpy:
    """完整的Vision Transformer模型"""
    def __init__(self, weights, config=None):
        self.embeddings = Embeddings(weights)  # 嵌入层
        self.blocks = [TransformerBlock(...) for _ in range(12)]  # 12层
        self.norm = LayerNorm(...)  # 层归一化
    
    def __call__(self, pixel_values):
        x = self.embeddings(pixel_values)  # 嵌入
        for block in self.blocks:          # 12层Transformer
            x = block(x)
        x = self.norm(x)                   # 归一化
        return x[:, 0]                     # 返回[CLS] token特征
```

### 2. 多头注意力 (`dinov2_numpy.py`)
```python
class MultiHeadAttention:
    """多头自注意力机制"""
    def __call__(self, x):
        # 1. 线性变换得到Q,K,V
        q = self.q_proj(x)  # (B, N, D)
        k = self.k_proj(x)  # (B, N, D)
        v = self.v_proj(x)  # (B, N, D)
        
        # 2. 重塑为多头形式
        q = q.reshape(B, N, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, N, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, N, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        
        # 3. 计算注意力分数
        att_scores = np.matmul(q, k.transpose(0, 1, 3, 2)) / np.sqrt(self.head_dim)
        att_probs = softmax(att_scores)
        
        # 4. 注意力加权和输出
        att_output = np.matmul(att_probs, v)
        att_output = att_output.transpose(0, 2, 1, 3).reshape(B, N, D)
        
        return self.out_proj(att_output)
```

### 3. 位置编码插值 (`dinov2_numpy.py`)
```python
def interpolate_pos_encoding(self, embeddings, height, width):
    """动态调整位置编码到目标尺寸"""
    B, N, D = embeddings.shape
    h = height // self.patch_size  # 高度patch数
    w = width // self.patch_size   # 宽度patch数
    
    # 分离[CLS] token和patch位置编码
    cls_pos_embed = pos_embed[:, 0:1, :]
    patch_pos_embed = pos_embed[:, 1:, :]
    
    # 重塑为2D网格并插值
    grid_size = int(np.sqrt(N_original))
    patch_pos_embed_2d = patch_pos_embed.reshape(1, grid_size, grid_size, D)
    
    # 双线性插值
    scale_h = h / grid_size
    scale_w = w / grid_size
    resized = zoom(patch_pos_embed_2d, (1, scale_h, scale_w, 1), order=1)
    
    # 重新组合
    resized = resized.reshape(1, h * w, D)
    new_pos_embed = np.concatenate([cls_pos_embed, resized], axis=1)
    
    return np.tile(new_pos_embed, (B, 1, 1))
```

### 4. 图片预处理 (`preprocess_image.py`)
```python
def resize_short_side(img_path, target_size=224, patch_size=14):
    """调整图片尺寸，保持长宽比"""
    image = Image.open(img_path).convert("RGB")
    w, h = image.size
    
    # 确定缩放比例
    if h < w:
        new_h = target_size
        new_w = int(w * (target_size / h))
    else:
        new_w = target_size
        new_h = int(h * (target_size / w))
    
    # 确保尺寸是patch_size的倍数
    new_w = (new_w // patch_size) * patch_size
    new_h = (new_h // patch_size) * patch_size
    
    # 调整尺寸并标准化
    image = image.resize((new_w, new_h), Image.BILINEAR)
    image = np.array(image).astype(np.float32) / 255.0
    image = (image - mean) / std  # ImageNet标准化
    image = image.transpose(2, 0, 1)  # (H,W,C) -> (C,H,W)
    
    return image[None]  # 添加batch维度
```

## 🔄 扩展功能

### 1. 批量处理优化
```python
# 可以添加的功能：
- 多进程特征提取
- GPU加速（如果可用）
- 增量更新特征库
- 特征压缩（PCA降维）
```

### 2. 搜索算法优化
```python
# 可能的改进：
- 近似最近邻搜索（ANN）
- 倒排索引加速
- 聚类预筛选
- 多模态搜索（结合文本）
```

### 3. 功能扩展
```python
# 可以添加的功能：
- 用户注册和收藏
- 搜索历史记录
- 图片分类标签
- 相似度阈值过滤
- 批量上传和下载
```

## 📊 测试数据

### 测试用例
| 测试图片 | 特征提取时间 | 特征维度 | 与参考差异 |
|----------|-------------|---------|-----------|
| cat.jpg | 1.64秒 | 768 | 0.043601 |
| dog.jpg | 1.54秒 | 768 | 0.033833 |
| 224×224测试图 | 1.60秒 | 768 | - |

### 性能基准
- **10,000张图库**：特征文件大小约30MB
- **搜索延迟**：< 50ms（包含网络延迟）
- **并发支持**：可同时处理多个请求
- **内存效率**：特征按需加载，避免全内存占用

## 🤝 贡献指南

### 代码规范
1. 遵循PEP 8编码规范
2. 添加详细的文档字符串
3. 包含单元测试
4. 保持向后兼容性

### 提交规范
```bash
# 提交信息格式
feat: 添加新功能
fix: 修复bug
docs: 更新文档
style: 代码格式调整
refactor: 代码重构
test: 添加测试
```

## 📄 许可证

本项目基于DINOv2预训练权重，遵循相应的使用协议。代码部分仅供学习和研究使用。

### 引用
```
@article{dinov2,
  title={DINOv2: Learning Robust Visual Features without Supervision},
  author={Oquab, Maxime and others},
  journal={arXiv preprint arXiv:2304.07193},
  year={2023}
}
```

## 📞 支持与反馈

如果您在使用过程中遇到问题：
1. 查看本文档的故障排除部分
2. 运行 `debug.py` 验证基础功能
3. 检查依赖包版本是否兼容
4. 查看控制台错误信息

### 联系信息
- **项目类型**：课程作业/学习项目
- **技术要求**：Python基础，深度学习基础
- **适用场景**：图像检索，特征提取，ViT学习

---

## 🎯 下一步计划

### 短期改进
- [ ] 添加更多的测试用例
- [ ] 优化特征提取速度
- [ ] 增加用户界面功能
- [ ] 完善错误处理机制

### 长期规划
- [ ] 支持更多预训练模型
- [ ] 添加分布式处理支持
- [ ] 开发移动端应用
- [ ] 集成深度学习框架

---

**🎉 祝您使用愉快！**

```bash
# 快速启动命令总结
pip install -r requirements.txt  # 安装依赖
python debug.py                  # 验证模型
python extract_gallery_features.py  # 构建图库
python app.py                    # 启动服务
# 访问 http://localhost:5000
```

**记住：** 首次运行可能需要一些时间，特别是模型初始化和特征提取阶段。耐心等待，系统会自动优化后续运行速度。
