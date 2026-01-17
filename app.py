from flask import Flask, request, jsonify, render_template, send_from_directory
import os
import numpy as np
from werkzeug.utils import secure_filename
from dinov2_numpy import Dinov2Numpy
from preprocess_image import resize_short_side
from sklearn.metrics.pairwise import cosine_similarity
import json

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB

# 创建必要的文件夹
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('templates', exist_ok=True)

# 加载模型和特征
print("正在加载模型和特征...")
try:
    weights = np.load("vit-dinov2-base.npz")
    vit = Dinov2Numpy(weights)
    
    # 加载图库特征
    gallery_features = np.load("gallery_features.npy")
    gallery_paths = np.load("gallery_paths.npy", allow_pickle=True)
    
    with open("gallery_metadata.json", "r", encoding="utf-8") as f:
        gallery_metadata = json.load(f)
    
    print(f"加载完成: {len(gallery_features)} 张图片")
except Exception as e:
    print(f"加载失败: {e}")
    gallery_features = None
    gallery_paths = None
    gallery_metadata = {}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'png', 'jpg', 'jpeg', 'gif'}

@app.route('/')
def index():
    """首页"""
    gallery_size = gallery_metadata.get('total_images', 0) if gallery_features is not None else 0
    return render_template('index.html', gallery_size=gallery_size)

@app.route('/upload', methods=['POST'])
def upload_image():
    """处理图片上传和搜索"""
    if 'file' not in request.files:
        return jsonify({'error': '没有文件'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': '未选择文件'}), 400
    
    if file and allowed_file(file.filename):
        # 保存上传的文件
        filename = secure_filename(file.filename)
        upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(upload_path)
        
        try:
            # 提取查询图片特征
            pixel_values = resize_short_side(upload_path)
            query_feature = vit(pixel_values)  # (1, 768)
            
            # 计算相似度
            similarities = cosine_similarity(query_feature, gallery_features)[0]
            
            # 获取Top-10
            top_indices = np.argsort(similarities)[::-1][:10]
            
            # 构建结果
            results = []
            for i, idx in enumerate(top_indices):
                results.append({
                    'image_path': gallery_paths[idx],
                    'similarity': float(similarities[idx]),
                    'rank': i + 1,
                    'filename': os.path.basename(gallery_paths[idx])
                })
            
            return jsonify({
                'success': True,
                'query_image': filename,
                'results': results,
                'gallery_size': len(gallery_features)
            })
            
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    
    return jsonify({'error': '不支持的文件类型'}), 400

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """访问上传的图片"""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/gallery_images/<filename>')
def gallery_file(filename):
    """访问图库图片"""
    return send_from_directory('gallery_images', filename)

@app.route('/api/info')
def api_info():
    """获取系统信息"""
    info = {
        'gallery_size': gallery_metadata.get('total_images', 0) if gallery_features is not None else 0,
        'feature_dim': gallery_metadata.get('feature_dim', 768),
        'status': 'ready' if gallery_features is not None else 'not_ready',
        'model': 'DINOv2 ViT-Base'
    }
    return jsonify(info)

if __name__ == '__main__':
    print("启动图像检索系统...")
    print(f"访问地址: http://localhost:5000")
    app.run(debug=True, port=5000, host='0.0.0.0')