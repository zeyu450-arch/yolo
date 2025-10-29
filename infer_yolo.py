from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("E:/YOLO/runs/detect/yolo11_train_fixed/weights/best.pt")
    
    # 关键参数：save_txt=True（保存标签文件）、save_conf=True（保留置信度）
    results = model.predict(
        source="E:/YOLO/test_images",  # 测试集图片路径
        imgsz=800,
        conf=0.20,
        iou=0.50,
        augment=True,
        multi_scale=True,
        agnostic_nms=True,
        max_det=800,
        save_txt=True,  # 必须开启：生成txt标签
        save_conf=True,  # 必须开启：保留confidence字段
        project="runs/detect",
        name="infer_final",  # 结果保存文件夹
        exist_ok=True
    )
    
    print(f"推理结果（含txt标签）已保存至：{results[0].save_dir}")