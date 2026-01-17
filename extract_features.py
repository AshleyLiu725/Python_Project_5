import numpy as np
import os
import json
from glob import glob
from tqdm import tqdm

from dinov2_numpy import Dinov2Numpy
from preprocess_image import resize_short_side

def extract_features():
    """提取图库图片的特征"""
    print("=== 开始提取特征 ===")
    
    # 1. 加载模型
    print("加载ViT模型...")
    weights = np.load("vit-dinov2-base.npz")
    vit = Dinov2Numpy(weights)
    
    # 2. 获取所有图片
    image_files = glob("gallery_images/*.jpg") + glob("gallery_images/*.png") + glob("gallery_images/*.jpeg")
    print(f"找到 {len(image_files)} 张图片")
    
    if len(image_files) == 0:
        print("错误: gallery_images/ 文件夹中没有图片")
        print("请先运行 robust_build_gallery.py 下载图片")
        return
    
    features_list = []
    paths_list = []
    failed_images = []
    
    # 3. 提取每张图片的特征
    for img_path in tqdm(image_files, desc="提取特征"):
        try:
            # 预处理图片
            pixel_values = resize_short_side(img_path)
            
            # 提取特征
            feature = vit(pixel_values)  # (1, 768)
            feature = feature[0]  # 去掉batch维度，变成 (768,)
            
            features_list.append(feature)
            paths_list.append(img_path)
            
        except Exception as e:
            print(f"\n处理图片失败 {img_path}: {e}")
            failed_images.append(img_path)
            continue
    
    if not features_list:
        print("错误: 没有成功提取任何特征")
        return
    
    # 4. 转换为numpy数组
    features_array = np.array(features_list)  # (n_images, 768)
    paths_array = np.array(paths_list)
    
    print(f"\n特征提取完成:")
    print(f"  - 成功: {len(features_array)} 张")
    print(f"  - 失败: {len(failed_images)} 张")
    print(f"  - 特征维度: {features_array.shape}")
    
    if failed_images:
        print("\n失败的图片:")
        for img in failed_images[:5]:  # 只显示前5个
            print(f"  - {img}")
        if len(failed_images) > 5:
            print(f"  - ... 还有 {len(failed_images)-5} 张")
    
    # 5. 保存特征到文件
    print("\n=== 保存特征 ===")
    
    # 保存特征向量
    np.save("gallery_features.npy", features_array)
    print(f"已保存特征到 gallery_features.npy")
    
    # 保存图片路径
    np.save("gallery_paths.npy", paths_array)
    print(f"已保存路径到 gallery_paths.npy")
    
    # 保存元数据
    metadata = {
        "total_images": len(features_array),
        "feature_dim": features_array.shape[1],
        "model": "DINOv2 ViT-Base",
        "created_at": "2024-01-01 00:00:00"
    }
    
    with open("gallery_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"已保存元数据到 gallery_metadata.json")
    
    print("\n=== 完成 ===")
    print(f"现在可以运行 app.py 启动Web应用")
    return features_array, paths_array

if __name__ == "__main__":
    extract_features()