import os
import numpy as np
from PIL import Image
from datetime import datetime

def save_inference_results(imgs, segs, label_id, label_name, output_root="output"):
 
    folder_name = f"class_{label_id}_{label_name}"
    class_dir = os.path.join(output_root, folder_name)
    
    img_dir = os.path.join(class_dir, "images")
    seg_dir = os.path.join(class_dir, "masks")

    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(seg_dir, exist_ok=True)

    # 2. 生成时间戳
    timestamp = datetime.now().strftime("%H%M%S")
    batch_size = imgs.shape[0]
    
    for i in range(batch_size):
        file_name = f"{timestamp}_{i}.png"
        

        img_np = imgs[i].numpy() if hasattr(imgs[i], "numpy") else imgs[i]
        seg_np = segs[i].numpy() if hasattr(segs[i], "numpy") else segs[i]

        Image.fromarray(img_np).save(os.path.join(img_dir, file_name))
        Image.fromarray(seg_np).save(os.path.join(seg_dir, file_name))

    print(f"[IO] 类别 {label_name} 的 {batch_size} 组结果已存至: {class_dir}")