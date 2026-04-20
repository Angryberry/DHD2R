import os
import json
import argparse
from tqdm import tqdm
from copy import copy
import logging
import torch
from data import StrategyQA, WikiMultiHopQA, HotpotQA, IIRC
from generate import *

logging.basicConfig(level=logging.INFO) 
logger = logging.getLogger(__name__)


def clear_gpu_cache():
    """清理GPU缓存，确保干净的环境"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        logger.info("GPU缓存已清理")
    else:
        logger.info("未检测到CUDA，跳过GPU清理")


def validate_range_params(args, data_length):
    """验证范围参数的有效性"""
    if not hasattr(args, 'start_index'):
        args.start_index = 0
    if not hasattr(args, 'end_index'):
        args.end_index = -1
    
    # 确保start_index >= 0
    if args.start_index < 0:
        args.start_index = 0
        logger.warning(f"start_index不能为负数，已设置为0")
    
    # 如果end_index为-1，表示运行到数据末尾
    if args.end_index == -1:
        args.end_index = data_length
    else:
        # 确保end_index不超过数据长度
        if args.end_index > data_length:
            args.end_index = data_length
            logger.warning(f"end_index超过数据长度，已设置为{data_length}")
    
    # 确保start_index < end_index
    if args.start_index >= args.end_index:
        raise ValueError(f"start_index ({args.start_index}) 必须小于 end_index ({args.end_index})")
    
    logger.info(f"运行范围: 第{args.start_index}条到第{args.end_index-1}条 (共{args.end_index - args.start_index}条)")
    return args


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config_path", type=str, required=True)
    args = parser.parse_args()
    config_path = args.config_path
    with open(config_path, "r") as f:
        args = json.load(f)
    args = argparse.Namespace(**args)
    args.config_path = config_path
    if "shuffle" not in args:
        args.shuffle = False
    if "use_counter" not in args:
        args.use_counter = True
    return args


def main():
    logger.info("开始执行主程序...")
    
    # 首先清理GPU缓存
    clear_gpu_cache()
    
    args = get_args()
    logger.info(f"{args}")

    # output dir
    if os.path.exists(args.output_dir) is False:
        os.makedirs(args.output_dir)
    logger.info(f"输出目录: {args.output_dir}")
    dir_name = os.listdir(args.output_dir)

    for i in range(10000):
        if str(i) not in dir_name:
            args.output_dir = os.path.join(args.output_dir, str(i))
            os.makedirs(args.output_dir)
            break
    logger.info(f"output dir: {args.output_dir}")
    
    # 先不保存config，等验证完范围参数后再保存
    # create output file
    output_file = open(os.path.join(args.output_dir, "output.txt"), "w")

    # load data
    if args.dataset == "strategyqa" or args.dataset == "StrategyQA":
        data = StrategyQA(args.data_path)
    elif args.dataset == "2wikimultihopqa":
        data = WikiMultiHopQA(args.data_path)
    elif args.dataset == "hotpotqa" or args.dataset == "hotpotqa-dev":
        data = HotpotQA(args.data_path)
    elif args.dataset == "iirc" or args.dataset == "irrc":
        data = IIRC(args.data_path)
    else:
        raise NotImplementedError
    logger.info(f"加载的数据集: {args.dataset}")
    data.format(fewshot=args.fewshot)
    data = data.dataset
    if args.shuffle:
        data = data.shuffle()
    if args.sample != -1:
        samples = min(len(data), args.sample)
        data = data.select(range(samples))
    
    # 验证范围参数
    args = validate_range_params(args, len(data))
    
    # 现在保存config，包含验证后的范围参数
    with open(os.path.join(args.output_dir, "config.json"), "w") as f:
        json.dump(args.__dict__, f, indent=4)
    
    model = DHD2R(args)
    logger.info(f"模型初始化完成，使用的配置: {args.model_name_or_path}")
    logger.info("start inference")
    
    # 使用指定的范围进行推理
    results_buffer = []  # 用于缓存结果
    for i in tqdm(range(args.start_index, args.end_index), desc="处理数据"):
        last_counter = copy(model.counter)
        entry = data[i] # 以前写的是batch。但实际上只有单个数据
        pred = model.inference(entry["question"], entry["demo"], entry["case"])
        pred = pred.strip()
        ret = {
            "qid": entry["qid"], 
            "prediction": pred,
            "original_index": i,  # 添加原始索引信息
        }
        if args.use_counter:
            ret.update(model.counter.calc(last_counter))
        
        # 将结果添加到缓冲区
        results_buffer.append(json.dumps(ret)+"\n")
        
        # 每5条记录就写入文件并清理GPU缓存
        if len(results_buffer) >= 5:
            # 写入缓冲区中的所有结果
            for result in results_buffer:
                output_file.write(result)
            output_file.flush()  # 强制刷新到磁盘
            results_buffer.clear()  # 清空缓冲区
            
            # 清理GPU缓存
            clear_gpu_cache()
            logger.info(f"已处理 {i - args.start_index + 1} 条记录，GPU缓存已清理")
    
    # 处理剩余的结果
    if results_buffer:
        for result in results_buffer:
            output_file.write(result)
        output_file.flush()
        logger.info(f"已处理完所有 {args.end_index - args.start_index} 条记录")
    
    # 关闭输出文件
    output_file.close()
    logger.info("程序执行完成，输出文件已关闭")


if __name__ == "__main__":
    # with torch.cuda.amp.autocast():
    with torch.no_grad():
        main()