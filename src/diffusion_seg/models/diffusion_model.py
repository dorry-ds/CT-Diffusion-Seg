"""
项目名称: Diffusion model
描述: 模型结构定义文件
环境: TensorFlow 2.19
"""
import tensorflow as tf
from tensorflow.keras import layers, models

class TimeEmbedding(layers.Layer):
  def __init__(self, dim):
    super().__init__()
    self.dim = dim
    self.dense1 = layers.Dense(dim * 4, activation='swish')
    self.dense2 = layers.Dense(dim)

  def call(self, t):
    """
    t: [B] int or float
    """
    half = self.dim // 2
    freqs = tf.exp(-tf.math.log(10000.0) * tf.range(half, dtype=tf.float32) / half)
    args = tf.cast(t[:, None], tf.float32) * freqs[None]
    emb = tf.concat([tf.sin(args), tf.cos(args)], axis=-1)
    return self.dense2(self.dense1(emb))

class ClassEmbedding(layers.Layer):
  def __init__(self, num_classes, dim):
    super().__init__()
    self.emb = layers.Embedding(input_dim=num_classes, output_dim=dim)

  def call(self, y):
    """
    y: [B] int
    """
    return self.emb(y)

class ResBlock(layers.Layer):
  def __init__(self, out_channels):
    super().__init__()
    self.convx = layers.Conv2D(out_channels, 3, padding='same')
    self.conv1 = layers.Conv2D(out_channels, 3, padding='same')
    self.conv2 = layers.Conv2D(out_channels, 3, padding='same')

    self.norm1 = layers.GroupNormalization(groups=8, epsilon=1e-6)
    self.norm2 = layers.GroupNormalization(groups=8, epsilon=1e-6)

    self.act = layers.Activation('swish')

    # 用 emb 生成 scale 和 shift
    self.emb_proj = layers.Dense(out_channels * 2)

  def call(self, x, emb):
    i = self.convx(x)
    h = self.norm1(x)
    h = self.act(h)
    h = self.conv1(h)

    scale, shift = tf.split(self.emb_proj(emb), 2, axis=-1)
    scale = scale[:, None, None, :]
    shift = shift[:, None, None, :]

    h = self.norm2(h)
    h = h * (1 + scale) + shift  # FiLM
    h = self.act(h)
    h = self.conv2(h)

    return i + h

class DownBlock(layers.Layer):
  def __init__(self, in_channels, out_channels):
    super().__init__()
    self.res1 = ResBlock(in_channels)
    self.res2 = ResBlock(in_channels)
    self.down = layers.Conv2D(out_channels, 3, strides=2, padding='same')

  def call(self, x, emb):
    x = self.res1(x, emb)
    x = self.res2(x, emb)
    skip = x
    x = self.down(x)
    return x, skip

class MiddleBlock(layers.Layer):
  def __init__(self, channels):
    super().__init__()
    self.res1 = ResBlock(channels)
    self.res2 = ResBlock(channels)

  def call(self, x, emb):
    x = self.res1(x, emb)
    x = self.res2(x, emb)
    return x

class UpBlock(layers.Layer):
  def __init__(self, in_channels, out_channels):
    super().__init__()
    self.up = layers.UpSampling2D(size=2)
    self.res1 = ResBlock(out_channels)
    self.res2 = ResBlock(out_channels)


  def call(self, x, skip, emb):
    x = self.up(x)
    x = tf.concat([x, skip], axis=-1)
    x = self.res1(x, emb)
    x = self.res2(x, emb)
    return x

class DiffusionUNet(tf.keras.Model):
  def __init__(self, num_classes, base_channels=32, emb_dim=256 ,**kwargs):
    super().__init__(**kwargs)

    self.num_classes = num_classes
    self.base_channels = base_channels
    self.emb_dim = emb_dim


    # Embedding
    self.time_emb = TimeEmbedding(emb_dim)
    self.class_emb = ClassEmbedding(num_classes, emb_dim)

    # 输入
    self.in_conv = layers.Conv2D(base_channels, 3, padding='same')

    # Down：明确输入/输出通道数
    self.down1 = DownBlock(base_channels , base_channels*2)
    self.down2 = DownBlock(base_channels * 2 , base_channels * 4)
    self.down3 = DownBlock(base_channels * 4 , base_channels * 8)

    # Middle
    self.mid = MiddleBlock(base_channels * 8)

    self.up3 = UpBlock(base_channels * 8 , base_channels * 4)
    self.up2 = UpBlock(base_channels * 4 , base_channels * 2)
    self.up1 = UpBlock(base_channels * 2 , base_channels)


    self.out_norm = layers.GroupNormalization(groups=8, epsilon=1e-6)
    self.out_act = layers.Activation('swish')
    # 双输出头：图像噪声预测 + 分割噪声预测（均为1通道）
    self.img_head = layers.Conv2D(1, 3, padding='same')
    self.seg_head = layers.Conv2D(1, 3, padding='same')


  def build(self, input_shape):
    """
    input_shape:
      x:     (B, H, W, C)
      t:     (B,)
      y:     (B,)
    """
    # 解包 shape
    x_shape, t_shape, y_shape = input_shape
    _, H, W, C = x_shape

    # 构造 dummy 输入（batch 用 1 就够）
    dummy_x = tf.zeros((1, H, W, C), dtype=tf.float32)
    dummy_t = tf.zeros((1,), dtype=tf.int32)
    dummy_y = tf.zeros((1,), dtype=tf.int32)

    _ = self.call(dummy_x, dummy_t, dummy_y)

    # 标记为 built
    super().build(input_shape)


  def call(self, x, t, y,training=None):
    """
    x: [B, H, W, C]   noisy image
    t: [B]         timestep
    y: [B]         class label
    """

    t_emb = self.time_emb(t)
    y_emb = self.class_emb(y)
    emb = t_emb + y_emb   #  条件融合核心

    x = self.in_conv(x)

    x, s1 = self.down1(x, emb)
    x, s2 = self.down2(x, emb)
    x, s3 = self.down3(x, emb)

    x = self.mid(x, emb)

    x = self.up3(x, s3, emb)
    x = self.up2(x, s2, emb)
    x = self.up1(x, s1, emb)

    x = self.out_norm(x)
    x = self.out_act(x)

    eps_img = self.img_head(x)   # 图像噪声 ε_img
    eps_seg = self.seg_head(x)   # 分割噪声 ε_seg
    return eps_img, eps_seg

  def get_config(self):
    config = super().get_config()
    config.update({
        "num_classes": self.num_classes,
        "base_channels": self.base_channels,
        "emb_dim": self.emb_dim,
    })
    return config

