# 适配最新Ultralytics版本，移除无效参数，确保YOLO11训练正常运行
from ultralytics import YOLO
import torch
import os

def check_gpu_memory(min_available_gb=3.0):
    """检查GPU显存并动态调整batch size"""
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到GPU，YOLO11训练需CUDA支持")
    available_gb = torch.cuda.mem_get_info()[0] / (1024 **3)
    if available_gb < min_available_gb:
        print(f"⚠️ 显存紧张（剩余{available_gb:.2f}GB），自动降低batch size")
        return max(2, int(6 * (available_gb / min_available_gb)))  # 最低batch=2
    return 6  # 默认batch=6，适配RTX3060 6GB

if __name__ == '__main__':
    # 基础配置
    batch_size = check_gpu_memory()
    data_yaml = "custom_head.yaml"
    assert os.path.exists(data_yaml), f"数据集配置文件 {data_yaml} 不存在！"

    # 加载YOLO11m模型（默认集成动态Anchor，无需手动设置）
    model = YOLO("yolo11m.pt")

    # 训练参数（移除无效参数，保留核心优化）
    results = model.train(
        # 数据配置
        data=data_yaml,
        single_cls=True,  # 单类检测
        cache=True,       # 缓存数据省显存
        
        # 模型与显存优化
        batch=batch_size,
        imgsz=640,
        multi_scale=True,  # 多尺度训练（480-640），强化小目标适配
        workers=4,         # 限制CPU线程
        
        # 训练策略
        epochs=150,
        patience=18,       # 早停容忍度
        save_period=10,
        freeze=12,         # 冻结前12层主干
        
        # 学习率与优化器
        cos_lr=True,
        lr0=0.0035,        # 初始学习率
        lrf=0.004,         # 最终学习率
        warmup_epochs=6,
        
        # 数据增强（用支持的参数强化小目标）
        augment=True,
        mixup=0.25,
        copy_paste=0.4,    # 提高复制粘贴比例，间接增强小目标密度
        degrees=35,
        translate=0.2,
        scale=0.4,         # 适度放大，让小目标更清晰
        erasing=0.3,       # 减少遮挡，避免小目标丢失
        perspective=0.001, # 轻微透视变换，增强视角鲁棒性
        
        # 正则化与检测头
        weight_decay=0.0007,
        dropout=0.1,
        kobj=1.3,
        agnostic_nms=True,
        
        # 输出配置
        project="runs/detect",
        name="yolo11_train_fixed",
        exist_ok=True,
        verbose=True
    )

    # 训练完成信息
    print("\n" + "="*60)
    print(f"训练完成！最佳模型路径：{results.save_dir}/weights/best.pt")
    print(f"验证集最佳mAP50：{results.metrics['metrics/mAP50(B)']:.3f}")
    print("="*60 + "\n")