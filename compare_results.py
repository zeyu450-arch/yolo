# compare_results.py
def compare_txt(official_txt, model_txt):
    # 检查文件是否存在
    import os
    if not os.path.exists(official_txt):
        print(f"错误：官方标注文件不存在！路径：{official_txt}")
        return
    if not os.path.exists(model_txt):
        print(f"错误：模型预测文件不存在！路径：{model_txt}")
        return

    # 读取官方标注（真实结果）
    with open(official_txt, 'r', encoding='utf-8') as f:
        official_lines = [line.strip() for line in f.readlines() if line.strip()]
    
    # 读取模型预测结果（含置信度）
    with open(model_txt, 'r', encoding='utf-8') as f:
        model_lines = [line.strip() for line in f.readlines() if line.strip()]
    
    # 打印对比结果
    print(f"【0400.txt 对比结果】")
    print(f"官方标注目标数：{len(official_lines)} 个")
    print(f"模型预测目标数：{len(model_lines)} 个")
    print("\n官方标注前3个目标（格式：类别 x_center y_center width height）：")
    for line in official_lines[:3]:
        print(line)
    print("\n模型预测前3个目标（格式：类别 x_center y_center width height 置信度）：")
    for line in model_lines[:3]:
        print(line)

# 使用正确的路径（替换为你的实际路径）
compare_txt(
    official_txt="E:/YOLO/labels/val/0400.txt",  # 正确的官方标注路径（labels/val下）
    model_txt="runs/detect/infer_results/0400.txt"  # 模型预测结果路径（确保存在）
)