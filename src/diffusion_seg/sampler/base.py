import numpy as np
import tensorflow as tf

class BaseSampler:
    def __init__(self, num_timesteps=700):

        self.num_timesteps = num_timesteps
        self.betas = np.linspace(0.0001, 0.02, num_timesteps).astype(np.float32)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = np.cumprod(self.alphas).astype(np.float32)

    def predict_noise(self, model, x, t, label):

        batch_size = tf.shape(x)[0]

        t_tensor = tf.fill([batch_size], t)
        y_tensor = tf.fill([batch_size], label)
        

        pred_img, pred_seg = model(x=x, t=t_tensor, y=y_tensor, training=False)

        return tf.concat([pred_img, pred_seg], axis=-1)