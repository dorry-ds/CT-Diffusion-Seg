import tensorflow as tf

def setup_gpu():
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"🚀 [GPU] 检测到 {len(gpus)} 个 GPU，已开启显存自适应增长。")
        except RuntimeError as e:
            print(f"⚠️ [GPU] 显存设置失败: {e}")
    else:
        print("[GPU] 未检测到可用 GPU，将使用 CPU 运行。")