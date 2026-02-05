from .ddpm_sampler import DDPMSampler
from .ddim_sampler import DDIMSampler
import tensorflow as tf

def pipeline_upsample(diff_model, up_model, sampler, label, batch_size=1):
    """
    通用推理管线：负责串联扩散模型、采样器和超分模型
    """

    FIXED_SHAPE = (batch_size, 128, 128, 2)
    

    print(f"--> [Step 1] 使用 {sampler.__class__.__name__} 进行采样...")
    low_res_results = sampler.sample(
        model=diff_model, 
        shape=FIXED_SHAPE, 
        label=label
    )
    

    print("--> [Step 2] 正在执行超分辨率增强...")

    gen_raw = up_model(low_res_results)
    

    gen_img_raw = (gen_raw[:, :, :, 0] + 1.0) / 2.0
    gen_seg_raw = (gen_raw[:, :, :, 1] + 1.0) / 2.0
    
    gen_img = tf.cast(gen_img_raw * 255.0, tf.uint8)
    gen_seg = tf.cast(gen_seg_raw * 255.0, tf.uint8)
    
    return gen_img, gen_seg

__all__ = [
    'DDPMSampler',
    'DDIMSampler',
    'pipeline_upsample'
]