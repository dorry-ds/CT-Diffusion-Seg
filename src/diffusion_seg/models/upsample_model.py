"""
项目名称: upsample model
描述: 模型结构定义文件
环境: TensorFlow 2.19
"""

import tensorflow as tf
from tensorflow.keras import layers, models

class UpBlock(layers.Layer):
  def __init__(self, in_channels, out_channels):
    super().__init__()
    self.up = layers.UpSampling2D(size=2)
    self.convi = layers.Conv2D(out_channels, 3, padding='same')
    self.normi = layers.GroupNormalization(groups=8, epsilon=1e-6)
    self.conv1 = layers.Conv2D(out_channels, 3, padding='same')
    self.conv2 = layers.Conv2D(out_channels, 3, padding='same')
    self.norm1 = layers.GroupNormalization(groups=8, epsilon=1e-6)
    self.norm2 = layers.GroupNormalization(groups=8, epsilon=1e-6)
    self.act = layers.LeakyReLU(0.1)


  def call(self, x):
    x = self.up(x)
    i = self.convi(x)
    i = self.normi(i)

    h = self.conv1(x)
    h = self.norm1(h)
    h = self.act(h)

    h = self.conv2(h)
    h = self.norm2(h)
    h = self.act(h)
    return h + i

class Upsample_model(tf.keras.Model):
  def __init__(self ,base_channels=32 ,**kwargs):
    super().__init__(**kwargs)
    self.conv1 = layers.Conv2D(base_channels*4, 3, padding='same')
    self.conv2 = layers.Conv2D(base_channels*4, 3, padding='same')
    self.norm1 = layers.GroupNormalization(groups=8, epsilon=1e-6)
    self.norm2 = layers.GroupNormalization(groups=8, epsilon=1e-6)

    self.upblock1 = UpBlock(base_channels*4,base_channels*2)
    self.upblock2 = UpBlock(base_channels*2,base_channels)

    self.out_conv = layers.Conv2D(2, 3, padding='same')  # 输出图像
    self.act = layers.LeakyReLU(0.1)

  def build(self, input_shape):

    x_shape = input_shape
    _, H, W, C = x_shape

    dummy_x = tf.zeros((1, H, W, C), dtype=tf.float32)

    # 🔥 关键：完整 forward 一次
    _ = self.call(dummy_x)

    # 标记为 built
    super().build(input_shape)


  def call(self, x, training=False):
    skip = tf.image.resize(
    x, tf.shape(x)[1:3] * 4, method='bilinear')
    # x: [B, H, W, C]

    x = self.conv1(x)
    x = self.norm1(x)
    x = self.act(x)

    x = self.conv2(x)
    x = self.norm2(x)
    x = self.act(x)

    x = self.upblock1(x)
    x = self.upblock2(x)

    x = self.out_conv(x)

    return x

