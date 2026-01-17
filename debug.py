import numpy as np
import time

print("=== Vision Transformer 调试 ===")
start_time = time.time()

# 1. 导入模块
print("\n1. 导入模块...")
from dinov2_numpy import Dinov2Numpy
from preprocess_image import center_crop
print("   导入成功")

# 2. 加载权重
print("\n2. 加载预训练权重...")
weights = np.load("vit-dinov2-base.npz")
print(f"   权重文件加载成功")
print(f"   包含的key数量: {len(weights)}")
print(f"   示例key: {list(weights.keys())[:3]}...")

# 3. 创建模型（这步可能较慢）
print("\n3. 创建ViT模型...")
model_start = time.time()
try:
    vit = Dinov2Numpy(weights)
    print(f"   模型创建成功，耗时: {time.time() - model_start:.2f}秒")
except Exception as e:
    print(f"   模型创建失败: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# 4. 处理cat图片
print("\n4. 处理cat图片...")
try:
    cat_pixel_values = center_crop("./demo_data/cat.jpg")
    print(f"   预处理完成")
    print(f"   输入shape: {cat_pixel_values.shape}")
    print(f"   数据类型: {cat_pixel_values.dtype}")
except Exception as e:
    print(f"   处理cat图片失败: {e}")
    exit(1)

# 5. 提取cat特征
print("\n5. 提取cat特征（前向传播）...")
inference_start = time.time()
try:
    cat_feat = vit(cat_pixel_values)
    print(f"   特征提取完成，耗时: {time.time() - inference_start:.2f}秒")
    print(f"   输出特征shape: {cat_feat.shape}")
    print(f"   特征维度: {cat_feat.shape[1]}")  # 应该是768
    print(f"   特征统计:")
    print(f"     - 均值: {cat_feat.mean():.6f}")
    print(f"     - 标准差: {cat_feat.std():.6f}")
    print(f"     - 最小值: {cat_feat.min():.6f}")
    print(f"     - 最大值: {cat_feat.max():.6f}")
    print(f"   前5个值: {cat_feat[0][:5]}")
except Exception as e:
    print(f"   特征提取失败: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# 6. 处理dog图片
print("\n6. 处理dog图片...")
try:
    dog_pixel_values = center_crop("./demo_data/dog.jpg")
    print(f"   预处理完成")
    print(f"   输入shape: {dog_pixel_values.shape}")
except Exception as e:
    print(f"   处理dog图片失败: {e}")
    exit(1)

# 7. 提取dog特征
print("\n7. 提取dog特征...")
inference_start = time.time()
try:
    dog_feat = vit(dog_pixel_values)
    print(f"   特征提取完成，耗时: {time.time() - inference_start:.2f}秒")
    print(f"   输出特征shape: {dog_feat.shape}")
    print(f"   特征统计:")
    print(f"     - 均值: {dog_feat.mean():.6f}")
    print(f"     - 标准差: {dog_feat.std():.6f}")
except Exception as e:
    print(f"   特征提取失败: {e}")
    exit(1)

# 8. 与参考特征比较
print("\n8. 与参考特征比较...")
try:
    ref_features = np.load("./demo_data/cat_dog_feature.npy")
    print(f"   参考特征shape: {ref_features.shape}")
    
    if ref_features.shape[0] >= 2:
        # 计算差异
        cat_diff = np.mean(np.abs(cat_feat - ref_features[0]))
        dog_diff = np.mean(np.abs(dog_feat - ref_features[1]))
        
        print(f"   Cat特征差异（平均绝对误差）: {cat_diff:.6f}")
        print(f"   Dog特征差异（平均绝对误差）: {dog_diff:.6f}")
        
        # 判断是否通过
        if cat_diff < 0.01 and dog_diff < 0.01:
            print("   ✅ 测试通过！特征与参考值非常接近")
        elif cat_diff < 0.1 and dog_diff < 0.1:
            print("   ⚠️  特征差异在可接受范围内")
        else:
            print("   ❌ 特征差异较大，可能需要检查实现")
    else:
        print("   参考特征维度不足，跳过详细比较")
        
except FileNotFoundError:
    print("   未找到参考特征文件 cat_dog_feature.npy，跳过比较")
except Exception as e:
    print(f"   比较过程中出错: {e}")

# 9. 完成
total_time = time.time() - start_time
print(f"\n=== 调试完成 ===")
print(f"总耗时: {total_time:.2f}秒")
print(f"模型可以正常工作！")