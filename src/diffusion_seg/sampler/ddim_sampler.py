import tensorflow as tf
import numpy as np
from tqdm import tqdm
from .base import BaseSampler

class DDIMSampler(BaseSampler):
    def __init__(self, num_timesteps=700, ddim_steps=35):
        super().__init__(num_timesteps)
        self.ddim_steps = ddim_steps

    def sample(self, diff_model,up_model, shape, label):

        times = np.linspace(0, self.num_timesteps - 1, self.ddim_steps, dtype=int)[::-1]
        
        img_and_seg = tf.random.normal(shape)
        
        for i in tqdm(range(len(times) - 1), desc="DDIM"):
            t = times[i]
            t_prev = times[i+1] 
            
            eps = self.predict_noise(diff_model, img_and_seg, t, label)
            

            alpha_t = self.alphas_cumprod[t]
            alpha_prev = self.alphas_cumprod[t_prev]
            

            pred_x0 = (img_and_seg - tf.sqrt(1 - alpha_t) * eps) / tf.sqrt(alpha_t)

            img_and_seg = tf.sqrt(alpha_prev) * pred_x0 + tf.sqrt(1 - alpha_prev) * eps
            img_and_seg = tf.clip_by_value(img_and_seg, -1.0, 1.0)
            
        img_and_seg = up_model(img_and_seg, training=False)

        output = img_and_seg.numpy() if hasattr(img_and_seg, "numpy") else img_and_seg
        
        output = ((output + 1.0) * 127.5).clip(0, 255).astype(np.uint8)

        return output


       
