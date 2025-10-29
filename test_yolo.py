from ultralytics import YOLO
# 加载YOLOv8 nano模型并检测示例图
model = YOLO('yolov8n.pt')
results = model("https://ultralytics.com/images/zidane.jpg")
results[0].save("detected_result.jpg")
print("检测完成！结果图片已保存为 detected_result.jpg")