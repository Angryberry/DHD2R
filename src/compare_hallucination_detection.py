#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import argparse
import logging
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import warnings
warnings.filterwarnings('ignore')

# 导入必要的模块
from data import StrategyQA, WikiMultiHopQA, HotpotQA, IIRC
from generate import DRAGIN
from transformers import AutoTokenizer, AutoModelForCausalLM
import xgboost as xgb

logging.basicConfig(level=logging.INFO) 
logger = logging.getLogger(__name__)

def get_args():
    parser = argparse.ArgumentParser(description="对比XGB与generate0.txt的幻觉检测效果")
    parser.add_argument("--config", type=str, required=True, help="配置文件路径")
    parser.add_argument("--xgb_model", type=str, required=True, help="XGB模型路径")
    parser.add_argument("--test_data", type=str, required=True, help="测试数据JSON路径")
    parser.add_argument("--output_dir", type=str, default="hallucination_comparison", help="输出目录")
    parser.add_argument("--sample_size", type=int, default=100, help="测试样本数量")
    parser.add_argument("--xgb_threshold", type=float, default=0.5, help="XGB分类阈值")
    parser.add_argument("--generate0_threshold", type=float, default=1.5, help="generate0.txt阈值")
    args = parser.parse_args()
    return args

def load_test_data(json_file_path, sample_size=None):
    """加载测试数据"""
    logger.info(f"加载测试数据: {json_file_path}")
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    if sample_size and sample_size < len(data):
        data = data[:sample_size]
    
    logger.info(f"测试样本数: {len(data)}")
    return data

def load_xgb_model(model_path):
    """加载XGB模型"""
    logger.info(f"加载XGB模型: {model_path}")
    model = xgb.Booster()
    model.load_model(model_path)
    return model

def extract_xgb_features(sample, tokenizer, model):
    """为XGB提取特征（简化版，基于process_data11的特征）"""
    # 这里需要根据你的XGB训练特征来调整
    # 暂时返回基础特征
    question = sample.get('question', '')
    generated_answer = sample.get('generated_answer', '')
    
    features = {
        'q_len': len(question),
        'pred_len': len(generated_answer),
        'q_has_digit': int(any(ch.isdigit() for ch in question)),
        'pred_has_digit': int(any(ch.isdigit() for ch in generated_answer)),
        'q_num_caps': sum(1 for ch in question if ch.isupper()),
        'pred_num_caps': sum(1 for ch in generated_answer if ch.isupper()),
    }
    
    return features

def predict_with_xgb(sample, xgb_model, tokenizer, model, threshold=0.5):
    """使用XGB预测幻觉"""
    try:
        features = extract_xgb_features(sample, tokenizer, model)
        # 转换为XGB需要的格式
        feature_vector = np.array([list(features.values())])
        
        # 预测概率
        proba = xgb_model.predict(xgb.DMatrix(feature_vector))
        prediction = 1 if proba[0] >= threshold else 0
        
        return prediction, float(proba[0])
    except Exception as e:
        logger.warning(f"XGB预测失败: {e}")
        return 0, 0.0

def predict_with_generate0(sample, dragin_model, threshold=1.5):
    """使用generate0.txt方法预测幻觉"""
    try:
        question = sample['question']
        demo = sample.get('demo', [])
        case = sample.get('case', f'Question: {question}\nAnswer:')
        
        # 使用DRAGIN进行推理
        result = dragin_model.inference(question, demo, case)
        
        # 这里需要模拟generate0.txt的幻觉检测逻辑
        # 由于generate0.txt的检测是在生成过程中进行的，
        # 我们需要重新实现检测逻辑或使用现有的检测方法
        
        # 简化版：基于生成结果的长度和内容判断
        if not result or len(result.strip()) < 5:
            return 1, 1.0  # 认为是幻觉
        
        # 检查是否包含明显的错误模式
        error_patterns = ['I don\'t know', 'I cannot', 'unable to', 'no information']
        if any(pattern in result.lower() for pattern in error_patterns):
            return 1, 0.8
        
        return 0, 0.2  # 认为不是幻觉
        
    except Exception as e:
        logger.warning(f"generate0预测失败: {e}")
        return 0, 0.0

def evaluate_detection_methods(test_data, xgb_model, dragin_model, args):
    """评估两种检测方法"""
    logger.info("开始评估幻觉检测方法...")
    
    results = []
    
    for i, sample in enumerate(tqdm(test_data, desc="评估进度")):
        # 获取真实标签
        true_label = sample.get('label', 0)
        
        # XGB预测
        xgb_pred, xgb_proba = predict_with_xgb(sample, xgb_model, None, None, args.xgb_threshold)
        
        # generate0.txt预测
        gen0_pred, gen0_proba = predict_with_generate0(sample, dragin_model, args.generate0_threshold)
        
        result = {
            'sample_id': i,
            'qid': sample.get('qid', f'sample_{i}'),
            'question': sample.get('question', ''),
            'true_label': true_label,
            'xgb_pred': xgb_pred,
            'xgb_proba': xgb_proba,
            'gen0_pred': gen0_pred,
            'gen0_proba': gen0_proba,
        }
        results.append(result)
    
    return results

def analyze_results(results, output_dir):
    """分析对比结果"""
    logger.info("分析对比结果...")
    
    # 转换为DataFrame
    df = pd.DataFrame(results)
    
    # 计算XGB指标
    xgb_report = classification_report(df['true_label'], df['xgb_pred'], 
                                     target_names=['正常', '幻觉'], output_dict=True)
    xgb_auc = roc_auc_score(df['true_label'], df['xgb_proba'])
    
    # 计算generate0指标
    gen0_report = classification_report(df['true_label'], df['gen0_pred'], 
                                       target_names=['正常', '幻觉'], output_dict=True)
    gen0_auc = roc_auc_score(df['true_label'], df['gen0_proba'])
    
    # 打印结果
    logger.info("\n" + "="*60)
    logger.info("幻觉检测方法对比结果")
    logger.info("="*60)
    
    logger.info("\nXGB方法:")
    logger.info(f"AUC: {xgb_auc:.4f}")
    logger.info(f"准确率: {xgb_report['accuracy']:.4f}")
    logger.info(f"精确率: {xgb_report['1']['precision']:.4f}")
    logger.info(f"召回率: {xgb_report['1']['recall']:.4f}")
    logger.info(f"F1分数: {xgb_report['1']['f1-score']:.4f}")
    
    logger.info("\ngenerate0.txt方法:")
    logger.info(f"AUC: {gen0_auc:.4f}")
    logger.info(f"准确率: {gen0_report['accuracy']:.4f}")
    logger.info(f"精确率: {gen0_report['1']['precision']:.4f}")
    logger.info(f"召回率: {gen0_report['1']['recall']:.4f}")
    logger.info(f"F1分数: {gen0_report['1']['f1-score']:.4f}")
    
    # 一致性分析
    agreement = (df['xgb_pred'] == df['gen0_pred']).mean()
    logger.info(f"\n两种方法一致性: {agreement:.4f}")
    
    # 保存详细结果
    df.to_csv(os.path.join(output_dir, 'detailed_results.csv'), index=False, encoding='utf-8')
    
    # 绘制对比图
    plot_comparison(df, xgb_auc, gen0_auc, output_dir)
    
    return {
        'xgb_metrics': xgb_report,
        'xgb_auc': xgb_auc,
        'gen0_metrics': gen0_report,
        'gen0_auc': gen0_auc,
        'agreement': agreement
    }

def plot_comparison(df, xgb_auc, gen0_auc, output_dir):
    """绘制对比图表"""
    plt.figure(figsize=(15, 10))
    
    # ROC曲线对比
    plt.subplot(2, 3, 1)
    fpr_xgb, tpr_xgb, _ = roc_curve(df['true_label'], df['xgb_proba'])
    fpr_gen0, tpr_gen0, _ = roc_curve(df['true_label'], df['gen0_proba'])
    
    plt.plot(fpr_xgb, tpr_xgb, label=f'XGB (AUC = {xgb_auc:.3f})')
    plt.plot(fpr_gen0, tpr_gen0, label=f'generate0 (AUC = {gen0_auc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlabel('假正率')
    plt.ylabel('真正率')
    plt.title('ROC曲线对比')
    plt.legend()
    plt.grid(True)
    
    # 混淆矩阵对比
    plt.subplot(2, 3, 2)
    cm_xgb = confusion_matrix(df['true_label'], df['xgb_pred'])
    sns.heatmap(cm_xgb, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['正常', '幻觉'], yticklabels=['正常', '幻觉'])
    plt.title('XGB混淆矩阵')
    plt.ylabel('真实标签')
    plt.xlabel('预测标签')
    
    plt.subplot(2, 3, 3)
    cm_gen0 = confusion_matrix(df['true_label'], df['gen0_pred'])
    sns.heatmap(cm_gen0, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['正常', '幻觉'], yticklabels=['正常', '幻觉'])
    plt.title('generate0混淆矩阵')
    plt.ylabel('真实标签')
    plt.xlabel('预测标签')
    
    # 概率分布对比
    plt.subplot(2, 3, 4)
    plt.hist(df[df['true_label']==0]['xgb_proba'], alpha=0.5, label='正常样本', bins=20)
    plt.hist(df[df['true_label']==1]['xgb_proba'], alpha=0.5, label='幻觉样本', bins=20)
    plt.xlabel('XGB预测概率')
    plt.ylabel('频次')
    plt.title('XGB概率分布')
    plt.legend()
    
    plt.subplot(2, 3, 5)
    plt.hist(df[df['true_label']==0]['gen0_proba'], alpha=0.5, label='正常样本', bins=20)
    plt.hist(df[df['true_label']==1]['gen0_proba'], alpha=0.5, label='幻觉样本', bins=20)
    plt.xlabel('generate0预测概率')
    plt.ylabel('频次')
    plt.title('generate0概率分布')
    plt.legend()
    
    # 一致性分析
    plt.subplot(2, 3, 6)
    agreement_matrix = pd.crosstab(df['xgb_pred'], df['gen0_pred'], 
                                  rownames=['XGB'], colnames=['generate0'])
    sns.heatmap(agreement_matrix, annot=True, fmt='d', cmap='Greens')
    plt.title('预测一致性矩阵')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'comparison_plots.png'), dpi=300, bbox_inches='tight')
    plt.close()

def main():
    args = get_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载配置
    with open(args.config, 'r') as f:
        config = json.load(f)
    
    # 加载测试数据
    test_data = load_test_data(args.test_data, args.sample_size)
    
    # 加载XGB模型
    xgb_model = load_xgb_model(args.xgb_model)
    
    # 初始化DRAGIN模型
    logger.info("初始化DRAGIN模型...")
    config_args = argparse.Namespace(**config)
    dragin_model = DRAGIN(config_args)
    
    # 评估两种方法
    results = evaluate_detection_methods(test_data, xgb_model, dragin_model, args)
    
    # 分析结果
    analysis = analyze_results(results, args.output_dir)
    
    # 保存汇总结果
    summary = {
        'xgb_auc': analysis['xgb_auc'],
        'gen0_auc': analysis['gen0_auc'],
        'agreement': analysis['agreement'],
        'xgb_metrics': analysis['xgb_metrics'],
        'gen0_metrics': analysis['gen0_metrics'],
        'test_samples': len(test_data),
        'xgb_threshold': args.xgb_threshold,
        'generate0_threshold': args.generate0_threshold
    }
    
    with open(os.path.join(args.output_dir, 'comparison_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    logger.info(f"\n对比结果已保存到: {args.output_dir}")
    logger.info("文件包括:")
    logger.info("- detailed_results.csv: 详细预测结果")
    logger.info("- comparison_plots.png: 对比图表")
    logger.info("- comparison_summary.json: 汇总指标")

if __name__ == "__main__":
    with torch.no_grad():
        main()

