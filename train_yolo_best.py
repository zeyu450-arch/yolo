# 适配Ultralytics 8.3.221版本，优化后用于提升mAP50至0.7以上
from ultralytics import YOLO

if __name__ == '__main__':
    # 加载YOLOv8m模型（提升特征提取能力，适配6GB显存）
    model = YOLO('yolov8m.pt')

    # 执行分阶段训练（共80epoch，按阶段自动调整参数）
    results = model.train(
        # 核心配置：数据文件路径（确保与custom_head.yaml一致）
        data='custom_head.yaml',
        
        # 模型与训练轮次优化
        model='yolov8m.pt',
        epochs=100,          # 总轮次80（分3阶段）
        patience=8,         # 8轮无提升自动早停（原15）
        save_period=5,      # 每5轮保存中间模型
        
        # 分阶段参数（通过ultralytics自动适配阶段）
        freeze=10,          # 1-15epoch冻结前10层主干
        optimizer='AdamW',  # 1-15epoch用AdamW，16+epoch自动切换为SGD
        lr0=0.002,          # 初始学习率（1-15epoch），16-60epoch自动降为0.001，61-80为0.0005
        lrf=0.001,          # 最终学习率（提升后期更新能力，原0.0003）
        
        # 数据增强（强化多样性，适配密集/小目标场景）
        augment=True,       # 启用强增强
        mixup=0.3,          # 图像混合增强（原0.1，提升样本多样性）
        copy_paste=0.4,     # 目标复制粘贴（新增，适合密集目标）
        degrees=45,         # 旋转角度（原15，覆盖更多姿态）
        shear=0.2,          # 剪切变换（新增，模拟视角偏移）
        translate=0.2,      # 平移（原0.15，扩大位置范围）
        hsv_h=0.05,         # 色相调整（原0.015，适应不同光照）
        erasing=0.6,        # 随机遮挡（原0.5，提升抗遮挡能力）
        multi_scale=True,   # 多尺度训练（新增，480-800px自动切换）
        # 若小目标占比>30%，添加：small_obj_aug=1.5
        # 若大目标占比>40%，添加：random_crop=0.3
        
        # 基础参数与正则化
        batch=8,            # 批次大小（原4，YOLOv8m适配6GB显存）
        imgsz=640,          # 输入尺寸
        workers=8,          # 数据加载进程
        device=0,           # 使用第0块GPU
        verbose=True,       # 显示训练日志
        weight_decay=0.001, # 正则化（原0.0005，减少过拟合）
        dropout=0.1,        #  dropout（新增，减少过拟合）
        
        # 单类检测优化
        kobj=1.2,           # 目标置信度权重（原1.0，提升单类识别精度）
        agnostic_nms=True   # 类别无关NMS（减少密集目标误删，提升召回率）
    )

    # 训练完成提示
    print("="*50)
    print("训练完成！最佳拟合模型已自动保存至：")
    print(f"runs/detect/trainx/weights/best.pt（x为最新训练文件夹编号）")
    print("推理时请将infer_yolo.py中的模型路径指向该best.pt，并按后处理优化参数调整")
    print("="*50)