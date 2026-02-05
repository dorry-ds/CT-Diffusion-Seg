import tensorflow as tf
from tqdm import tqdm
import numpy as np
from .base import BaseSampler

class DDPMSampler(BaseSampler):
    def sample(self, diff_model,up_model, shape, label):
        img_and_seg = tf.random.normal(shape)
        
        for t in tqdm(   reversed(range(self.num_timesteps)),total=self.num_timesteps,desc="DDPM"):
            eps = self.predict_noise(diff_model, img_and_seg, t, label)
            
            alpha_t = self.alphas[t]
            alpha_cp = self.alphas_cumprod[t]
            
            img_and_seg = (1/tf.sqrt(alpha_t)) * (img_and_seg - (1-alpha_t)/tf.sqrt(1-alpha_cp) * eps)
            
            if t > 0:
                noise = tf.random.normal(shape)
                img_and_seg += tf.sqrt(self.betas[t]) * noise
                
            img_and_seg = tf.clip_by_value(img_and_seg, -1.0, 1.0)

        img_and_seg = up_model(img_and_seg, training=False)

        output = img_and_seg.numpy() if hasattr(img_and_seg, "numpy") else img_and_seg
        
        output = ((output + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        return output