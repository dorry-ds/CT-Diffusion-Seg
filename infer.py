import os
import sys
import argparse
import tensorflow as tf
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from src.diffusion_seg import (
    DiffusionUNet, Upsample_model, 
    DDIMSampler, DDPMSampler, 
    load_config, setup_gpu, save_inference_results
)


def main():
    # 1. 命令行参数解析
    parser = argparse.ArgumentParser(description="肺部CT病灶生成工具")
    parser.add_argument('--labels', nargs='+', type=int, help='指定要生成的类别ID（1-6）')
    parser.add_argument('--batch_size', type=int, help='覆盖配置文件中的batch_size')
    parser.add_argument('--sampler', type=str, choices=['ddim', 'ddpm'], default='ddim',help='选择采样算法: ddim  或 ddpm ')
    args = parser.parse_args()

    # 2. 自动配置 GPU
    setup_gpu()

    # 3. 加载配置文件 
    config = load_config("configs/infer.yaml")
    final_batch_size = args.batch_size if args.batch_size else config.sampling['batch_size']
    target_labels = []
    valid_ids = {l["id"] for l in config.labels}
    if args.labels:
        invalid_ids = set(args.labels) - valid_ids
        if invalid_ids:
            raise ValueError(
                f"Invalid label id(s): {sorted(invalid_ids)}. "
                f"Valid ids are: {sorted(valid_ids)}"
            )

        target_labels = [l for l in config.labels if l["id"] in args.labels]
    else:
        target_labels = config.labels


    # 3. 加载模型和权重
    print("--> 正在初始化模型架构...")
    diffusion_model = DiffusionUNet(num_classes=6)
    upsample_model = Upsample_model()

    diffusion_model.build(input_shape=((None, 128, 128, 2), (None,), (None,)))
    upsample_model.build(input_shape=(None, 128, 128, 2))


    print(" 正在加载权重...")
    
    # 恢复扩散模型
    ckpt_diff = tf.train.Checkpoint(ema_model=diffusion_model)
    ckpt_diff.restore(config.checkpoints['diff_prefix']).expect_partial()
    
    # 恢复超分模型
    ckpt_up = tf.train.Checkpoint(model=upsample_model)
    ckpt_up.restore(config.checkpoints['up_prefix']).expect_partial()

    print(" 权重加载完成")

          
    print(f"🕵️ 正在初始化采样器: {args.sampler.upper()}")
    # 5. 初始化采样器
    if args.sampler == 'ddpm':
        sampler = DDPMSampler(
        num_timesteps=config.sampling['num_timesteps']
        )

    else:
        sampler = DDIMSampler(
        num_timesteps=config.sampling['num_timesteps'],
        ddim_steps=config.sampling['ddim_steps'] 
        )

    for label_info in target_labels:
        l_id = label_info['id']
        l_name = label_info['name']
        
        print(f"\n 目标类别: [{l_name}] | 数量: {final_batch_size}")

        try:
            
            gen_shape = (final_batch_size, 128, 128, 2)

            raw_output = sampler.sample(diff_model=diffusion_model, 
                                        shape=gen_shape, 
                                        label=l_id, 
                                        up_model=upsample_model  
                                        )
            
            imgs = raw_output[:,:,:,0] 
            segs = raw_output[:,:,:,1]

            save_inference_results(
                imgs, segs, 
                label_id=l_id, 
                label_name=l_name, 
                output_root=config.output['root_dir']
            )

        except Exception as e:
            print(f"❌ 生成 {l_name} 时出错: {e}")

    print("\n 任务已结束。")

if __name__ == "__main__":

            
    main()