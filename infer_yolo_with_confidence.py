from ultralytics import YOLO

if __name__ == '__main__':
    # 1. 加载训练好的最佳模型
    model = YOLO("E:/YOLO/runs/detect/yolo11_train_fixed/weights/best.pt")  # 替换为你的模型路径
    
    # 2. 执行推理（核心参数确保输出符合比赛格式）
    results = model.predict(
        source="E:/YOLO/test_images",  # 测试图片文件夹路径
        imgsz=736,                     # 32的倍数（解决"must be multiple of max stride 32"警告）
        conf=0.20,                     # 置信度阈值（可根据需要调整）
        iou=0.50,                      # NMS阈值
        augment=True,                  # 测试增强（提升检测效果）
        save_txt=True,                 # 必须开启：生成比赛要求的txt标签文件
        save_conf=True,                # 必须开启：保留置信度字段（符合格式要求）
        project="runs/detect",         # 结果保存根目录
        name="competition_results",    # 本次推理结果文件夹（方便区分）
        exist_ok=True                  # 允许覆盖已有结果
    )
    
    # 3. 输出结果保存路径（方便找到提交文件）
    print(f"推理完成！比赛所需结果已保存至：")
    print(f"图片标注文件（txt）路径：{results[0].save_dir}/labels")
    print(f"可视化图片路径：{results[0].save_dir}")