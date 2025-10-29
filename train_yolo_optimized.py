from ultralytics import YOLO
import os
import torch


# 1. 环境与路径预检查（提前排查文件缺失问题）
def check_env_and_paths(data_path):
    # 验证GPU可用性
    if not torch.cuda.is_available():
        raise RuntimeError("GPU未启用！请检查AutoDL实例的GPU配置是否正常")
    print(f"✅ GPU可用: {torch.cuda.is_available()}")
    print(f"✅ 当前GPU: {torch.cuda.get_device_name(0)}")  # 确认是RTX 3090

    # 验证数据集配置文件是否存在
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"❌ 数据集配置文件不存在：{data_path}\n请确认文件已上传到该路径")
    print(f"✅ 数据集配置文件已找到：{data_path}")

    # 读取yaml文件，验证训练/验证集路径格式（避免Windows路径残留）
    with open(data_path, 'r') as f:
        import yaml
        yaml_data = yaml.safe_load(f)
        train_path = yaml_data.get('train')
        val_path = yaml_data.get('val')
        # 检查路径是否为Linux格式（不含Windows盘符E:/）
        if 'E:/' in str(train_path) or 'E:/' in str(val_path):
            raise ValueError("❌ yaml文件中存在Windows路径（E:/），请修改为Linux路径（如/root/autodl-tmp/...）")
        # 检查训练/验证集文件夹是否存在
        if not os.path.exists(train_path):
            raise FileNotFoundError(f"❌ 训练集图片路径不存在：{train_path}\n请确认图片已上传到该路径")
        if not os.path.exists(val_path):
            raise FileNotFoundError(f"❌ 验证集图片路径不存在：{val_path}\n请确认图片已上传到该路径")
    print(f"✅ 训练集路径有效：{train_path}")
    print(f"✅ 验证集路径有效：{val_path}")


def train_yolov8n_advanced():
    # 核心路径配置（Linux环境，与你的AutoDL实际路径完全匹配）
    data_path = "/root/autodl-tmp/yolo/YOLO/custom_head.yaml"  # 确认的正确yaml路径
    output_dir = "/root/autodl-tmp/yolo/YOLO/runs/train_yolov8n_advanced"  # 输出目录与数据路径同父目录，方便管理
    os.makedirs(output_dir, exist_ok=True)  # 确保输出目录存在

    # 先执行环境与路径检查（提前报错，避免训练中途失败）
    check_env_and_paths(data_path)

    # 加载YOLOv8n预训练模型（轻量、快速，适配3090）
    print("\n📥 正在加载YOLOv8n模型（首次运行会自动下载，约6.2MB）...")
    model = YOLO("yolov8n.pt")

    # 训练参数配置（适配YOLOv8n+RTX 3090，优化收敛与精度）
    print("\n🚀 开始启动训练...")
    model.train(
        # 数据配置
        data=data_path,  # 数据集配置文件路径
        name="yolov8n_advanced",  # 训练任务名称（会在output_dir下生成该文件夹）
        exist_ok=True,  # 允许覆盖已有训练结果

        # 核心训练参数（针对YOLOv8n优化）
        epochs=100,  # 小模型收敛快，100轮足够稳定
        batch=32,  # 3090显存充足，32batch加速收敛（比16batch快50%）
        imgsz=640,  # 与数据集图片尺寸适配，兼顾精度与速度
        device=0,  # 指定使用第0块GPU（RTX 3090）

        # 学习率策略（小模型需更快参数更新）
        lr0=0.02,  # 初始学习率（高于大模型，加速收敛）
        lrf=0.01,  # 最终学习率因子
        cos_lr=True,  # 余弦退火学习率，避免后期震荡

        # 数据增强（强化泛化能力，小模型更需要）
        augment=True,  # 启用基础增强
        degrees=30,  # 旋转角度±30°（适配人头多角度）
        translate=0.3,  # 平移±30%
        scale=0.5,  # 缩放±50%（覆盖小人头）
        shear=15,  # 剪切±15°（适配极端姿态）
        perspective=0.002,  # 透视变换（模拟远距离视角）
        copy_paste=0.5,  # 复制粘贴小目标（优化密集人头漏检）
        mixup=0.3,  # 混合增强（提升鲁棒性）
        erasing=0.1,  # 遮挡增强（保护小目标）
        close_mosaic=15,  # 15轮后关闭马赛克（学习精细特征）

        # 损失函数（微调权重，适配人头检测）
        box=7.5,  # 边界框损失权重（提升框定位精度）
        cls=1.0,  # 分类损失权重（减少人头误检）
        dfl=2.5,  # 分布焦点损失（优化小目标框回归）

        # 硬件与正则化（充分利用资源+防过拟合）
        workers=12,  # 数据加载进程数（匹配14核CPU，避免GPU等待）
        multi_scale=True,  # 多尺度训练（480~960，适配不同尺寸人头）
        weight_decay=0.0006,  # 权重衰减（抑制小模型过拟合）
        label_smoothing=0.2,  # 标签平滑（提升泛化能力）

        # 训练监控与保存
        patience=25,  # 25轮无精度提升则早停（避免无效训练）
        save_period=10,  # 每10轮保存一次模型（防止意外中断丢失进度）
        val=True,  # 每轮验证（监控mAP变化）
        plots=True  # 生成训练曲线（方便分析效果）
    )

    # 训练完成后输出关键信息
    if hasattr(model, 'metrics'):
        final_map50 = model.metrics.get('metrics/mAP50(B)', 0.0)
        print(f"\n🎉 训练完成！")
        print(f"📁 最佳模型路径：{output_dir}/weights/best.pt")
        print(f"📊 最终mAP@0.5：{final_map50:.3f}")
    else:
        print(f"\n🎉 训练完成！")
        print(f"📁 最佳模型路径：{output_dir}/weights/best.pt")
        print(f"💡 可通过val.py脚本重新评估最终mAP")


if __name__ == "__main__":
    try:
        train_yolov8n_advanced()
    except Exception as e:
        print(f"\n❌ 训练启动失败：{str(e)}")
        print("💡 请优先检查：1. yaml文件路径与内容 2. 图片是否已上传到对应路径 3. GPU是否正常启用")