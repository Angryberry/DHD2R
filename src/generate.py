from typing import List, Tuple
from dataclasses import dataclass
import logging
import os
import string
import random
import re
import numpy as np
from collections import Counter

import spacy
import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer, PreTrainedModel
from transformers.generation.utils import GenerateDecoderOnlyOutput

from retriever import BM25

DEBUG = True

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

nlp = spacy.load("en_core_web_sm")

@dataclass
class Block:
    text: str = None
    tokens: List[str] = None # 选择存tokens而不是ids是因为合并词时处理"▁"方便。
    range_: List[Tuple[int, int]] = None # 合并后的一个单位记作word。这里记下各word的区间（左闭右开）
    @property
    def len_tokens(self):
        return len(self.tokens)
    @property
    def len_words(self):
        return len(self.range_)

def merge_blocks(blocks: List[Block]) -> Block:
    text = "".join([block.text for block in blocks])
    tokens = sum([block.tokens for block in blocks], [])
    range_ = []
    st = 0
    for block in blocks:
        if block.range_:
            for l, r in block.range_:
                range_.append((st+l, st+r))
            st = range_[-1][1]
    return Block(text=text, tokens=tokens, range_=range_)

class Counter:
    def __init__(self):
        self.retrieve = 0
        self.generate = 0
        self.hallucinated = 0
        self.token = 0
        self.sentence = 0

    def add_generate(self, text, tokenizer):
        self.generate += 1
        ids = tokenizer(text, return_tensors="pt")['input_ids'][0].tolist()
        self.token += len(ids)
        sentences = [sent.text for sent in nlp(text).sents]
        self.sentence += len(sentences)

    def calc(self, other_counter):
        return {
            "retrieve_count": self.retrieve - other_counter.retrieve, 
            "generate_count": self.generate - other_counter.generate,
            "hallucinated_count": self.hallucinated - other_counter.hallucinated, 
            "token_count": self.token - other_counter.token, 
            "sentence_count": self.sentence - other_counter.sentence 
        }

@dataclass
class GeneratorOutput:
    '''
返回值：
- ended: 是否检测到结束。通过eos_token来判定
- blocks: 文本分段存储的各块。在后面的使用中，将根据[demo, "Question:", question, "\\nAnswer:", text]
    ，以及新生成的new_text划分。将要在各块内做好合并词操作。约定合并词不会跨过两段的交界。
- atten: (len_words, len_new_words)。\
    已经对多头取平均。注意是在合并词之后意义下的。
- max_atten: (len_new_words,)
- entropies: (len_new_words,)

注记：源代码以字符串形式存储了合并词的结果，并且将词列转成字符串的时候用空格隔开。\
    我认为这不好，因为这给分词器的行为加了较强的预设。
- 一方面分词器编码时有很多东西是以转义的方式存储，比如" "、"\\n"、"\\t"分别变成"▁"、"<0x0A>"、"<0x09>"（还有更多我不清楚的）。\
    将它们合并成新的字符串容易让分词器搞不懂它原来的意思，转不回去。
- 另一方面，不能保证合并后词是用空格隔开的。比如"\\n"和下一个词之间就不用空格。
    '''
    ended: bool 
    blocks: List[Block] = None
    merged_blocks: Block = None
    atten: Tensor = None 
    max_atten: Tensor = None 
    entropies: Tensor = None 
    # [新增] 存放单词内部最激进的那个 Token 的得分 (Spike Score)
    spike_scores: Tensor = None
    @property 
    def new_text(self): 
        return self.blocks[-1].text 
    @property 
    def len_new_words(self): 
        return self.blocks[-1].len_words

class Generator:
    def __init__(
        self,
        model_name_or_path: str,
        use_float16: bool = False,
        offload_folder: str = "",
    ):
        logger.info(f"Loading model from {model_name_or_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        # self.model_config = AutoConfig.from_pretrained(model_name_or_path)
        # assert self.model_config.model_type == "llama"
        # self.model = AutoModelForCausalLM.from_pretrained(model_name_or_path, device_map="auto") # device_map表示自动分到显卡上
        model_kwargs = {
            "device_map": "auto",
            "attn_implementation": "eager",
        }
        if use_float16:
            model_kwargs["torch_dtype"] = torch.float16
        if offload_folder:
            os.makedirs(offload_folder, exist_ok=True)
            model_kwargs["offload_folder"] = offload_folder
            model_kwargs["offload_state_dict"] = True

        self.model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)
        self.model: PreTrainedModel
        logger.info(f"device = {self.model.device}")
        
        self.space_token = "▁"
        self.tokenizer.pad_token = self.tokenizer.eos_token  # 将填充标记设置为结束标记
        
        self.tokens_cannot_merged = {
            self.tokenizer.convert_ids_to_tokens(self.tokenizer.encode("0" + ch)[-1:])[0]  # 带上"0"是为了防止生成和"▁"的结合体
            for ch in string.whitespace + string.punctuation
        } | {self.space_token, self.tokenizer.bos_token, self.tokenizer.eos_token}

    def simply_generate(self, input_text: str, max_length: int, do_sample: bool = False, temperature: float = 1.0, top_p: float = 1.0) -> Tuple[bool, str]:
        ''' 
        return ended, new_text 
        '''
        input_ids = self.tokenizer.encode(input_text, return_tensors="pt").to(self.model.device)  # (batch_size=1, input_length)
        input_length = input_ids.shape[1]
        output_ids = self.model.generate(
            input_ids=input_ids,
            max_new_tokens=max_length,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=self.tokenizer.eos_token_id,
            stop_strings="\n",
            tokenizer=self.tokenizer
        )[0, input_length:]
        
        if output_ids.shape[0] == 0:  # 应该没有这种情况吧，output_ids最少也该输出eos_token
            logger.info("generate '' in simply_generate()!")
            return True, ""
        
        if output_ids[0] == self.tokenizer.bos_token_id:
            output_ids = output_ids[1:]
        if output_ids[-1] == self.tokenizer.eos_token_id:
            return True, self.tokenizer.decode(output_ids[:-1])
        
        return False, self.tokenizer.decode(output_ids)

    def tokenize(self, text: str, is_start: bool = False):  # 若否，则删除bos_token
        ids = self.tokenizer.encode(text)  # List[int]
        tokens = self.tokenizer.convert_ids_to_tokens(ids)
        if not is_start and tokens[0] == self.tokenizer.bos_token:
            tokens = tokens[1:]
        return tokens

    def merge_tokens(self, tokens) -> List[Tuple[int, int]]:
        range_ = []
        for i, t in enumerate(tokens):
            if i == 0 or t.startswith(self.space_token) \
                    or tokens[i] in self.tokens_cannot_merged \
                    or tokens[i - 1] in self.tokens_cannot_merged:
                range_.append([i, i + 1])  # 作为新词
            else:
                range_[-1][1] += 1
        return range_

    def build_block(self, text: str, is_start: bool = False):  # 若否，则删除bos_token
        tokens = self.tokenize(text, is_start=is_start)
        range_ = self.merge_tokens(tokens)
        return Block(text=text, tokens=tokens, range_=range_)

    def generate(self, input_texts: List[str], max_length: int, do_sample: bool = False, temperature: float = 1.0, top_p: float = 1.0):
        blocks = []
        for text in input_texts:
            blocks.append(self.build_block(text, is_start=not blocks))

        input_tokens = sum([block.tokens for block in blocks], [])
        input_ids = torch.tensor([self.tokenizer.convert_tokens_to_ids(input_tokens)], device=self.model.device)
        input_len_tokens = len(input_tokens)
        attention_mask = torch.ones_like(input_ids)

        outputs = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_length,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=self.tokenizer.eos_token_id,
            return_dict_in_generate=True,
            output_scores=True,  # scores: Tuple[Tensor(batch_size, vocab_size)] len(scores) == generated_length
            output_attentions=True,
            stop_strings="\n",
            tokenizer=self.tokenizer
        )
        outputs: GenerateDecoderOnlyOutput

        tokens = self.tokenizer.convert_ids_to_tokens(outputs.sequences[0, input_len_tokens:])  # List[str]
        ended = (tokens[-1] == self.tokenizer.eos_token)
        if ended:
            tokens = tokens[:-1]  # 注：如果tokens中有"</s>"（"<s>"也一样），转换成字符串后仍然会保留。因此在这里删掉。
        text = self.tokenizer.convert_tokens_to_string(tokens)
        range_ = self.merge_tokens(tokens)
        new_block = Block(text=text, tokens=tokens, range_=range_)
        
        blocks.append(new_block)
        merged_blocks = merge_blocks(blocks)

        attentions = getattr(outputs, "attentions", None)
        if attentions is None:
            raise RuntimeError("Expected generate() to return attentions (output_attentions=True), but got None")

        # If the last generated token is EOS, we remove it from `new_block.tokens`, so truncate attentions as well.
        gen_steps = min(len(attentions), new_block.len_tokens)
        attentions = attentions[:gen_steps]

        # Some models/transformers versions return per-step attention as (batch, heads, tgt_len, src_len)
        # (tgt_len may be > 1). We only need the last query token's attention for each generated token.
        seq_len_needed = merged_blocks.len_tokens
        last_layer_attn_per_step = []
        max_src_len = 0
        for step_attn in attentions:
            layer_attn = step_attn[-1]  # (batch, heads, tgt_len, src_len) or similar
            a = layer_attn[0]  # drop batch
            # Normalize to (heads, src_len)
            if a.dim() == 3:
                # (heads, tgt_len, src_len) -> take last tgt position
                a = a[:, -1, :]
            elif a.dim() != 2:
                raise RuntimeError(f"Unexpected attention shape from generate(): {tuple(a.shape)}")
            max_src_len = max(max_src_len, a.shape[-1])
            last_layer_attn_per_step.append(a)

        if len(last_layer_attn_per_step) == 0:
            # No generation steps produced attentions — return early with zero attention
            n_words = merged_blocks.len_words
            return GeneratorOutput(
                ended=ended,
                blocks=blocks,
                merged_blocks=merged_blocks,
                atten=torch.zeros(n_words, device=self.model.device),
                max_atten=torch.zeros(n_words, device=self.model.device),
                entropies=torch.zeros(n_words, device=self.model.device),
                spike_scores=torch.zeros(n_words, device=self.model.device),
            )

        pad_to = max(seq_len_needed, max_src_len)
        last_layer_attn_per_step = [F.pad(a, (0, pad_to - a.shape[-1]), value=0.0) for a in last_layer_attn_per_step]

        # (heads, gen_steps, pad_to) -> mean over heads -> (gen_steps, pad_to)
        atten_raw = torch.stack(last_layer_attn_per_step, dim=1).mean(dim=0)

        # 2. Context 侧聚合 (Sum) - 这是所有计算的基础
        # 我们想知道生成的 token 关注了 context 里的多少信息
        atten_token_level = torch.stack([atten_raw[:, l:r].sum(dim=-1) for l, r in merged_blocks.range_], dim=-1)
        
        # -------------------------------------------------------
        # [轨道 1: Base - 原始逻辑] 
        # Attention: Mean (会被稀释) | Entropy: Sum (长词惩罚)
        # -------------------------------------------------------
        
        # Word 侧聚合：Mean
        atten_mean = torch.stack([atten_token_level[l:r, :].mean(dim=-2) for l, r in range_], dim=-2)
        
        # 归一化 (Baseline)
        atten_to_new_base = atten_mean[:, -new_block.len_words:]
        atten_to_new_base /= atten_mean.sum(dim=-1, keepdim=True) + 1e-10 
        max_atten_base, _ = atten_to_new_base.max(dim=1) # 这是原来的 max_atten

        # Entropy 计算 (Token 级)
        probs = torch.stack(outputs.scores).softmax(dim=-1) 
        token_entropies = (-probs * torch.log(probs + 1e-10)).sum(dim=-1)

        # Entropy 聚合: Sum (保持你实验一觉得好的逻辑)
        entropies_base = torch.stack([token_entropies[l:r].sum() for l, r in range_])

        # -------------------------------------------------------
        # [轨道 2: Spike - 尖峰逻辑] 
        # 逻辑：找出单词内部 (Atten * Entropy) 最大的那个 Token
        # -------------------------------------------------------
        
        # 1. 先计算 Token 级别的“关注自身程度” (即 Atten to New Tokens)
        # 我们需要先在 Token 层面做归一化，才能找到那个突兀的 Token
        # 取 atten_token_level 的后半部分(生成的词)
        atten_self_token = atten_token_level[:, -new_block.len_tokens:] 
        # Token 级归一化
        atten_self_token /= atten_token_level.sum(dim=-1, keepdim=True) + 1e-10
        # 每个 Token 最关注生成序列中的谁 (通常是自己或相邻词)
        token_max_vals, _ = atten_self_token.max(dim=1) 

        # 2. 计算每个 Token 的风险值: Token_Atten * Token_Entropy
        # 这里的物理含义：这个 Token 既过度关注自身(不看Context)，又不确定。
        token_risks = token_max_vals * token_entropies

        # 3. 聚合：取单词内部的最大值 (Max) —— 抓出那个“害群之马”
        spike_scores = torch.stack([token_risks[l:r].max() for l, r in range_])

        return GeneratorOutput(
            ended=ended,
            blocks=blocks,
            merged_blocks=merged_blocks,
            atten=atten_mean, # 存 Mean 供后续 Retrieve Qry 生成使用
            max_atten=max_atten_base, # 给 Base 用
            entropies=entropies_base, # 给 Base 用 (Sum)
            spike_scores=spike_scores # [NEW] 给 Spike 用 (Max)
        )


def join_if_nonempty(*li, sep=" "):
    return sep.join([s for s in li if len(s) > 0])

def match(word: str, real_words): # 是否存在实词作为word的子串
    for real_word in real_words:
        if real_word in word: # 判断是否为子串
            return True
    return False

def get_top_sentence(text):
    prev = ""
    for sent in nlp(text).sents:
        prev += sent.text
        sent = sent.text.strip()
        if len(sent) > 0:
            return prev
        return ""
    
@dataclass
class CheckerOutput:
    '''
- hallucination: 是否存在幻觉
- curr_st: 幻觉句子的起始位置
- curr_en: 幻觉句子的终止位置
- curr_thres: 幻觉句子的各词是否达到阈值
- max_score: 检测到的最大分数
- threshold: 使用的阈值
    '''
    hallucination: bool 
    curr_st: int = None
    curr_en: int = None
    curr_thres: List[bool] = None
    max_score: float = None
    threshold: float = None

class DHD2R:
    def __init__(self, args):
        for k, v in args.__dict__.items():
            setattr(self, k, v)
        
        # 设置随机种子
        seed = getattr(args, 'random_seed', 42)
        self.set_random_seed(seed)

        offload_folder = getattr(args, "offload_folder", "")
        if not offload_folder:
            base_dir = getattr(args, "output_dir", "")
            offload_folder = os.path.join(base_dir, "hf_offload") if base_dir else ""

        self.generator = Generator(
            self.model_name_or_path,
            use_float16=getattr(args, "use_float16", False),
            offload_folder=offload_folder,
        )
        self.tokenizer = self.generator.tokenizer
        self.retriever = BM25("wiki" if "es_index_name" not in args else self.es_index_name)
        self.counter = Counter()
        self.rewrite_results = []  # 收集重写结果
        
        # 设置生成参数
        self.do_sample = getattr(args, 'do_sample', False)
        self.temperature = getattr(args, 'temperature', 1.0)
        self.top_p = getattr(args, 'top_p', 1.0)
        
        logger.info(f"DHD2R 初始化完成 - 随机种子: {seed}, do_sample: {self.do_sample}, temperature: {self.temperature}, top_p: {self.top_p}")
    
    def set_random_seed(self, seed: int):
        """设置随机种子以确保结果可重现"""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        logger.info(f"随机种子已设置为: {seed}")

    def hallucination_check(
        self,
        outputs: GeneratorOutput
    ) -> CheckerOutput:
        
        # [参数设置]
        # 1. 基础阈值 (对应 Atten_Mean * Entropy_Sum)
        # 维持你之前觉得还行的数值，例如 1.5
        thres_base_val = self.hallucination_threshold 
        
        # 2. 尖峰阈值 (对应 Max_Token_Atten * Token_Entropy)
        # 这是一个单点值，通常 Atten~0.9, Entropy~0.5 => 0.45
        # 建议设为 0.5 ~ 0.8 之间，比 Base 低是因为它没有经过 Sum 累加
        thres_spike_val = self.hallucination_spike
        
        new_block = outputs.blocks[-1]
        
        # 1. 计算基线分数 (Old Logic)
        baseline_scores = outputs.max_atten * outputs.entropies # Mean * Sum
        
        # 2. 获取尖峰分数 (New Logic)
        spike_scores = outputs.spike_scores # Max(Token * Token)
        
        sentences = [sent.text.strip() for sent in nlp(new_block.text).sents]
        sentences = [sent for sent in sentences if len(sent) > 0]
        
        wid = 0
        for sid, sent in enumerate(sentences):
            wl, wr = wid, wid
            if wid == new_block.len_words: break
            while wr < new_block.len_words and sent not in self.tokenizer.convert_tokens_to_string(
                new_block.tokens[new_block.range_[wl][0]:new_block.range_[wr][1]]
            ): wr += 1
            if wr < new_block.len_words: wr += 1 
            wid = wr
            if wl == wr: continue
            
            # 截取当前句子的分数
            # 注意：Base 分数依然需要做原来的“句子级归一化”吗？
            # 如果你保留最原始逻辑，那就是需要的。
            
            # [Base 处理] 保持最原始逻辑：句子内归一化
            max_atten_sent = outputs.max_atten[wl: wr]
            max_atten_sent = max_atten_sent * (wr - wl) / (max_atten_sent.sum() + 1e-10)
            final_base_scores = max_atten_sent * outputs.entropies[wl: wr]
            
            # [Spike 处理] 尖峰分数不需要句子归一化，它是绝对值
            curr_spike_scores = spike_scores[wl: wr]
            
            thres_list = []
            
            if DEBUG:
                print(f"{'Word':<15} | {'Base':<6} | {'Spike':<6} | {'Result'}")

            for i in range(wl, wr):
                s_base = final_base_scores[i-wl].item()
                s_spike = curr_spike_scores[i-wl].item()
                
                # === [消融实验：关闭双轨判定，只用 Baseline] ===
                # 只使用 Baseline 判定，不使用 Spike
                is_hallu = (s_base > thres_base_val)
                
                thres_list.append(is_hallu)
                
                if DEBUG:
                    token_str = self.tokenizer.convert_tokens_to_string(
                        new_block.tokens[new_block.range_[i][0]:new_block.range_[i][1]]
                    ).strip()
                    marker = "🚨" if is_hallu else "✅"
                    print(f"{token_str:<15} | {s_base:.4f} | {s_spike:.4f} | {marker}")

            if True in thres_list:
                doc = nlp(sent)
                real_words = set(token.text for token in doc if token.pos_ in 
                    ['NOUN', 'ADJ', 'VERB', 'PROPN', 'NUM'])
                
                for i in range(wl, wr):
                    idx = i - wl
                    if thres_list[idx]:
                        tl, tr = new_block.range_[i]
                        word = self.tokenizer.convert_tokens_to_string(new_block.tokens[tl:tr])
                        if not match(word, real_words):
                            thres_list[idx] = False
                
                if True in thres_list:
                    # 返回 True，触发检索
                    return CheckerOutput(hallucination=True, curr_st=wl, curr_en=wr, curr_thres=thres_list)

        return CheckerOutput(hallucination=False)

    def generate_retrieve_qry(self, outputs: GeneratorOutput, check_info: CheckerOutput):
        # 回忆：input_texts=[demo, "\nQuestion:", question, "\nAnswer:", text]
        # 在意的前缀在question和text+ptext，关键词将只会在这里选取。

        ques_st = outputs.blocks[0].len_words + outputs.blocks[1].len_words
        ques_en = ques_st + outputs.blocks[2].len_words
        text_st = ques_en + outputs.blocks[3].len_words
        text_en = text_st + outputs.blocks[4].len_words + check_info.curr_st

        ques_atten = outputs.atten[check_info.curr_st:check_info.curr_en, ques_st:ques_en]
        text_atten = outputs.atten[check_info.curr_st:check_info.curr_en, text_st:text_en]
        
        ques_atten = ques_atten[check_info.curr_thres, :].sum(dim=0)
        text_atten = text_atten[check_info.curr_thres, :].sum(dim=0)

        doc = nlp(outputs.merged_blocks.text)
        real_words = set(token.text for token in doc if token.pos_ in 
            ['NOUN', 'ADJ', 'VERB', 'PROPN', 'NUM'])

        real_pairs = []
        for i in range(ques_st, ques_en):
            a = ques_atten[i - ques_st]
            tl, tr = outputs.merged_blocks.range_[i]
            word = self.tokenizer.convert_tokens_to_string(outputs.merged_blocks.tokens[tl:tr])
            if match(word, real_words):
                real_pairs.append((a, word, i))
        for i in range(text_st, text_en):
            a = text_atten[i - text_st]
            tl, tr = outputs.merged_blocks.range_[i]
            word = self.tokenizer.convert_tokens_to_string(outputs.merged_blocks.tokens[tl:tr])
            if match(word, real_words):
                real_pairs.append((a, word, i))
        
        if "retrieve_keep_top_k" in self.__dict__:
            top_k = min(self.retrieve_keep_top_k, len(real_pairs))
        elif "retrieve_keep_ratio" in self.__dict__:
            top_k = int(len(real_pairs) * self.retrieve_keep_ratio)

        real_pairs.sort(key=lambda x: -x[0])
        real_pairs = real_pairs[:top_k]
        real_pairs.sort(key=lambda x: x[2])

        return " ".join([x[1] for x in real_pairs])

    def lightweight_hallucination_check(self, text: str) -> CheckerOutput:
        """轻量级幻觉检测，使用language_quality_core4.py中的核心指标"""
        # 直接引入language_quality_core4.py中的功能
        from language_quality_core4 import core_metrics
        
        if not text.strip():
            return CheckerOutput(hallucination=False, max_score=0.0, threshold=self.hallucination_threshold)
        
        # 使用language_quality_core4中的四个核心指标
        metrics = core_metrics(text, coherence_threshold=0.05)
        
        # 综合评分：基于四个核心指标计算幻觉分数
        # rep3_ratio: 重复3-gram比例，越高越可能有幻觉
        # content_unique_ratio: 内容词汇唯一性，越低越可能有幻觉  
        # words_per_sentence: 每句词数，异常值可能表示问题
        # coherence_break_ratio: 连贯性中断比例，越高越可能有幻觉
        
        rep3_score = metrics["rep3_ratio"] * 2.0  # 重复权重较高
        unique_score = (1.0 - metrics["content_unique_ratio"]) * 1.5  # 唯一性越低，幻觉风险越高
        length_score = abs(metrics["words_per_sentence"] - 15.0) / 15.0 * 0.5  # 偏离正常长度的惩罚
        coherence_score = metrics["coherence_break_ratio"] * 1.0  # 连贯性中断
        
        # 最终综合分数
        final_score = rep3_score + unique_score + length_score + coherence_score
        
        # 判断是否有幻觉
        has_hallucination = final_score > self.hallucination_threshold
        
        if DEBUG:
            print(f"Language Quality Core4 检测:")
            print(f"  rep3_ratio: {metrics['rep3_ratio']:.4f}")
            print(f"  content_unique_ratio: {metrics['content_unique_ratio']:.4f}")
            print(f"  words_per_sentence: {metrics['words_per_sentence']:.4f}")
            print(f"  coherence_break_ratio: {metrics['coherence_break_ratio']:.4f}")
            print(f"  综合分数: {final_score:.4f}")
        
        return CheckerOutput(hallucination=has_hallucination, max_score=final_score, threshold=self.hallucination_threshold)

    def normalize_answer(self, s):
        """标准化答案，与data.py中的方法保持一致"""
        if s is None:
            return ""
        def remove_articles(text):
            return re.sub(r'\b(a|an|the)\b', ' ', text)
        def white_space_fix(text):
            return ' '.join(text.split())
        def remove_punc(text):
            exclude = set(string.punctuation)
            return ''.join(ch for ch in text if ch not in exclude)
        def lower(text):
            return text.lower()
        return white_space_fix(remove_articles(remove_punc(lower(s))))

    def get_real_prediction(self, pred):
        """提取真实预测答案，与data.py中的方法保持一致"""
        if "the answer is" in pred:
            beg = pred.find("the answer is") + len("the answer is") + 1
            pred = pred[beg:] # delete final "."
            if pred.endswith("</s>"):
                pred = pred[:len(pred) - len("</s>")]
            if pred.endswith("<|endoftext|>"):
                pred = pred[:len(pred) - len("<|endoftext|>")]
            if pred.endswith("."):
                pred = pred[:-1]
            return pred.strip()
        else:
            return pred.strip()

    def exact_match_score(self, prediction: str, ground_truth: str):
        """计算精确匹配分数"""
        if not ground_truth or ground_truth == "未提供":
            return {'correct': 0, 'incorrect': 1}
        
        normalized_prediction = self.normalize_answer(prediction)
        normalized_ground_truth = self.normalize_answer(ground_truth)
        correct = int(normalized_prediction == normalized_ground_truth)
        return {'correct': correct, 'incorrect': 1 - correct}

    def f1_score(self, prediction: str, ground_truth: str):
        """计算F1分数"""
        if not ground_truth or ground_truth == "未提供":
            return {'f1': 0.0, 'precision': 0.0, 'recall': 0.0}
        
        normalized_prediction = self.normalize_answer(prediction)
        normalized_ground_truth = self.normalize_answer(ground_truth)
        
        if normalized_prediction in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
            return {'f1': 0.0, 'precision': 0.0, 'recall': 0.0}
        if normalized_ground_truth in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
            return {'f1': 0.0, 'precision': 0.0, 'recall': 0.0}
        
        prediction_tokens = normalized_prediction.split()
        ground_truth_tokens = normalized_ground_truth.split()
        
        # 手动计算交集，避免Counter问题
        prediction_count = {}
        for token in prediction_tokens:
            prediction_count[token] = prediction_count.get(token, 0) + 1
        
        ground_truth_count = {}
        for token in ground_truth_tokens:
            ground_truth_count[token] = ground_truth_count.get(token, 0) + 1
        
        num_same = 0
        for token in prediction_count:
            if token in ground_truth_count:
                num_same += min(prediction_count[token], ground_truth_count[token])
        
        if len(prediction_tokens) == 0 or len(ground_truth_tokens) == 0:
            return {'f1': 1.0 if prediction_tokens == ground_truth_tokens else 0.0, 'precision': 0.0, 'recall': 0.0}
        
        precision = 1.0 * num_same / len(prediction_tokens)
        recall = 1.0 * num_same / len(ground_truth_tokens)
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {'f1': f1, 'precision': precision, 'recall': recall}

    def evaluate_answer(self, prediction: str, ground_truth: str):
        """评估答案质量，返回简化后的答案和评分"""
        # 提取简化后的答案
        simplified_prediction = self.get_real_prediction(prediction)
        
        # 如果get_real_prediction没有进行简化（即没有找到"the answer is"），
        # 尝试从文本中提取关键信息作为简化答案
        if simplified_prediction == prediction.strip():
            # 尝试提取最后一句作为答案
            sentences = prediction.strip().split('.')
            if sentences:
                # 取最后一句，去掉句号
                last_sentence = sentences[-1].strip()
                if last_sentence:
                    simplified_prediction = last_sentence
                else:
                    # 如果最后一句为空，取倒数第二句
                    if len(sentences) > 1:
                        simplified_prediction = sentences[-2].strip()
        
        # 计算评分
        em_result = self.exact_match_score(simplified_prediction, ground_truth)
        f1_result = self.f1_score(simplified_prediction, ground_truth)
        
        return {
            'simplified_prediction': simplified_prediction,
            'em': em_result['correct'],
            'f1': f1_result['f1'],
            'precision': f1_result['precision'],
            'recall': f1_result['recall']
        }

    def get_rewrite_strategy(self, attempt: int) -> dict:
        """获取重写策略"""
        strategies = [
            # 策略1: 升温 - 增加随机性
            {"temperature": self.temperature * (1.2 ** attempt), "do_sample": True, "top_p": 0.9, "name": "升温"},
            # 策略2: 降温 - 减少随机性，更确定性
            {"temperature": self.temperature * (0.8 ** attempt), "do_sample": True, "top_p": 0.95, "name": "降温"},
            # 策略3: 多样性采样 - 使用nucleus sampling
            {"temperature": self.temperature, "do_sample": True, "top_p": 0.7, "name": "多样性采样"},
            # 策略4: 保守采样 - 更保守的生成
            {"temperature": self.temperature * 0.5, "do_sample": True, "top_p": 0.8, "name": "保守采样"},
            # 策略5: 激进采样 - 更激进的生成
            {"temperature": self.temperature * 2.0, "do_sample": True, "top_p": 0.6, "name": "激进采样"}
        ]
        
        # 循环使用策略
        strategy_index = (attempt - 1) % len(strategies)
        return strategies[strategy_index]

    def save_rewrite_results(self, output_file="rewrite_results.txt"):
        """保存重写结果到txt文件"""
        import os
        
        # 使用配置中的output_dir
        result_dir = getattr(self, 'output_dir', 'result')
        if not os.path.exists(result_dir):
            os.makedirs(result_dir)
        
        # 直接使用output_dir作为完整路径，不额外添加编号
        if hasattr(self, 'output_dir') and self.output_dir:
            result_file = os.path.join(self.output_dir, output_file)
        else:
            # 如果没有output_dir，使用默认路径
            counter = 0
            while True:
                result_file = os.path.join(result_dir, str(counter), output_file)
                if not os.path.exists(result_file):
                    break
                counter += 1
        os.makedirs(os.path.dirname(result_file), exist_ok=True)
        
        # 保存重写结果
        with open(result_file, 'w', encoding='utf-8') as f:
            f.write("重写结果记录\n")
            f.write("="*80 + "\n\n")
            
            if len(self.rewrite_results) == 0:
                f.write("本次运行没有发生重写。\n")
            else:
                for i, result in enumerate(self.rewrite_results):
                    f.write(f"问题 {i+1}:\n")
                    f.write(f"问题: {result['question']}\n")
                    f.write(f"正确答案: {result.get('correct_answer', '未提供')}\n")
                    f.write(f"原始答案: {result['original_answer']}\n")
                    # 显示原始触发重写的检测得分
                    if 'original_detection_score' in result and result['original_detection_score'] is not None:
                        f.write(f"原始检测得分: {result['original_detection_score']:.4f}\n")
                    else:
                        f.write(f"原始检测得分: N/A\n")
                    f.write(f"重写尝试次数: {len(result['rewrite_attempts'])}\n")
                    
                    for attempt in result['rewrite_attempts']:
                        status = "✅ 通过" if not attempt['hallucination_detected'] else "❌ 仍有幻觉"
                        if attempt['detection_score'] is not None:
                            score_info = f" (检测分数: {attempt['detection_score']:.4f})"
                        else:
                            score_info = " (检测分数: N/A)"
                        
                        # 显示策略信息
                        strategy_info = ""
                        if 'strategy' in attempt:
                            strategy_info = f" [{attempt['strategy']}]"
                        
                        f.write(f"  尝试 {attempt['attempt']}: 温度 {attempt['temperature']:.2f}{strategy_info} - {status}{score_info}\n")
                        f.write(f"    生成文本: {attempt['generated_text']}\n")
                        
                        # 显示评估信息
                        if 'simplified_answer' in attempt:
                            f.write(f"    简化答案: {attempt['simplified_answer']}\n")
                        if 'em_score' in attempt and 'f1_score' in attempt:
                            f.write(f"    评估分数: EM={attempt['em_score']}, F1={attempt['f1_score']:.4f}\n")
                    
                    f.write(f"最终答案: {result['final_answer']}\n")
                    f.write("-"*80 + "\n\n")
        
        print(f"重写结果已保存到: {result_file}")

    def inference(self, question, demo, case, correct_answer=None):
        text = ""
        demo = "\n".join([d["case"] for d in demo]) # 为了避免模型生成新的问答，在这里试图终止。
        # 在WikiMultiHopQA中case = f'Question: {question}\nAnswer:'。因此后面只用question而不用case。
        
        # 初始化重写结果收集
        current_rewrite_result = {
            "question": question,
            "correct_answer": correct_answer or "未提供",
            "original_answer": "",
            "rewrite_attempts": [],
            "final_answer": ""
        }
        
        if DEBUG:
            print("准备开始推理。")
        
        # 添加重写次数限制，防止死循环
        max_rewrite_attempts = 3
        rewrite_count = 0
        
        while True:
            old_len = len(text)
            # demo：说明（包括fewshot）；text：已经回答的部分
            outputs = self.generator.generate(
                input_texts=[demo, "\nQuestion:", question, "\nAnswer:", text], 
                max_length=self.generate_max_length,
                do_sample=self.do_sample,
                temperature=self.temperature,
                top_p=self.top_p
            )
            #logger.info(f"模型输出结构：{outputs}")
            if outputs is None:
                logger.error("模型返回了 None 输出!")
            if not outputs.blocks or len(outputs.blocks) == 0:
                logger.error("outputs.sequences 为 None，推理失败！")
            if DEBUG:
                print("初始生成新文本为：", outputs.new_text, sep="\n")
            if self.use_counter == True:
                self.counter.add_generate(outputs.new_text, self.generator.tokenizer)
            if outputs.new_text.strip() == "":
                if DEBUG:
                    print("检测到只生成了空白字符，将中断生成。")
                break
            
            check_info = self.hallucination_check(outputs)
            if not check_info.hallucination:
                if DEBUG:
                    print("未检测出幻觉。")
                text = join_if_nonempty(text, outputs.new_text.strip())
                if DEBUG:
                    print("当前已生成文本：", text, sep="\n")
                # 检查是否应该结束循环
                should_break = False
                if outputs.ended:
                    if DEBUG:
                        print("检测到终止符。")
                    should_break = True
                elif outputs.merged_blocks and hasattr(outputs.merged_blocks, 'len_tokens') and outputs.merged_blocks.len_tokens > self.generate_max_length:
                    if DEBUG:
                        print("检测到文本已达到最大长度。")
                    should_break = True
                elif len(self.tokenizer.encode(text)) > self.generate_max_length:
                    if DEBUG:
                        print("检测到文本已达到最大长度（通过tokenizer检查）。")
                    should_break = True
                
                if should_break:
                    break
            else:
                if DEBUG:
                    print("检测出幻觉。准备检索。")
                
                # 检查是否达到最大重写次数
                if rewrite_count >= max_rewrite_attempts:
                    if DEBUG:
                        print(f"已达到最大重写次数({max_rewrite_attempts})，停止重写。")
                    # 使用当前文本，不再重写
                    text = join_if_nonempty(text, outputs.new_text.strip())
                    break
                
                rewrite_count += 1
                if DEBUG:
                    print(f"开始第{rewrite_count}次重写尝试。")
                
                # 记录原始答案（第一次检测到幻觉时的答案）
                if not current_rewrite_result["original_answer"]:
                    current_rewrite_result["original_answer"] = outputs.new_text
                    # 记录原始触发重写的检测得分
                    current_rewrite_result["original_detection_score"] = getattr(check_info, 'max_score', None)
                
                retrieve_qry = self.generate_retrieve_qry(outputs, check_info)
                if DEBUG:
                    print(f"retrieve_qry: {retrieve_qry}")
                # 和源代码不同。
                # 源代码并不直接拿之前的generate中的数据，而是另外搞个前缀字符串(question+text+ptext)，重新算attention。
                # 有可能是为了消除demo的影响（还有case中question以外的格式部分）。
                # 这里用的是源自之前generate部分的attention，将需要的部分提取出来。
                # 可以选择归一化和之前的方法对齐，这里暂时不用。
                # 归一化是否更好有待商榷，问题在于，幻觉在多大程度上被few-shot所影响。
                # 如果某词的注意力集中在few-shot部分，那么将归一化的后的注意力值强行安在限制的区域内，说不定会造成偏差。

                docs = self.retriever(retrieve_qry, topk=self.retrieve_topk)
     
                # 重新启用重写逻辑
                # 因为这里已经不涉及attention，所以懒得保证分词一致性了，但理论上应该也可以。
                # 可能更规范的做法是，除了预处理、输出结果和与spacy、检索器的交互之外，完全以token为基本单位存储
                prompt = demo
                prompt += "\nContext:\n"
                for i, doc in enumerate(docs):
                    prompt += f"[{i+1}] {doc}\n"
                prompt += "Answer in the same format as before.\n"
                for i in [1, 2, 3]: # "Question:", question, "\nAnswer:"
                    prompt += outputs.blocks[i].text
                text = self.tokenizer.convert_tokens_to_string(
                    outputs.blocks[-2].tokens # text
                    + outputs.blocks[-1].tokens[:outputs.blocks[-1].range_[check_info.curr_st][0]] # ptext
                )
                prompt += text
                ended, new_texts = self.generator.simply_generate(
                    prompt, 
                    max_length=self.generate_max_length,
                    do_sample=self.do_sample,
                    temperature=self.temperature,
                    top_p=self.top_p
                )
                first_rewrite_text = get_top_sentence(new_texts) if new_texts else ""
                if first_rewrite_text is None:
                    first_rewrite_text = ""
                
                if self.use_counter == True:
                    self.counter.add_generate(new_texts, self.generator.tokenizer)
                    self.counter.hallucinated += 1
                
                # === [启用第二次轻量级幻觉检测] ===
                # 对第一次重写结果进行第二次轻量级幻觉检测
                if first_rewrite_text.strip():
                    if DEBUG:
                        print(f"第一次重写结果: {first_rewrite_text}")
                        print("开始第二次轻量级幻觉检测...")
                    
                    # 使用轻量级幻觉检测（基于language_quality_core4）
                    second_check = self.lightweight_hallucination_check(first_rewrite_text)
                    
                    # 评估第一次重写的结果（仅用于记录）
                    first_evaluation = self.evaluate_answer(first_rewrite_text, current_rewrite_result["correct_answer"])
                    
                    # 记录第一次重写尝试
                    current_rewrite_result["rewrite_attempts"].append({
                        "attempt": 1,
                        "strategy": "第一次重写",
                        "temperature": self.temperature,
                        "generated_text": first_rewrite_text,
                        "simplified_answer": first_evaluation['simplified_prediction'],
                        "em_score": first_evaluation['em'],
                        "f1_score": first_evaluation['f1'],
                        "hallucination_detected": second_check.hallucination,
                        "detection_score": second_check.max_score
                    })
                    
                    if second_check.hallucination:
                        if DEBUG:
                            print(f"第二次检测发现幻觉，分数: {second_check.max_score:.4f} > {second_check.threshold}")
                            print("将使用原始生成文本")
                        # 如果第二次检测发现幻觉，使用原始文本（不进行重写）
                        new_text = outputs.new_text.strip()
                    else:
                        if DEBUG:
                            print(f"第二次检测未发现幻觉，分数: {second_check.max_score:.4f} <= {second_check.threshold}")
                            print("将使用重写结果")
                        # 如果第二次检测未发现幻觉，使用重写结果
                        new_text = first_rewrite_text
                else:
                    # 如果第一次重写生成了空文本，使用空文本
                    new_text = ""
                
                # 更新文本
                text = join_if_nonempty(text, new_text.strip())
                if DEBUG:
                    print("重写后当前已生成文本：", text, sep="\n")
                # 检查是否应该结束循环
                if ended:
                    if DEBUG:
                        print("检测到终止符。")
                    break
                elif len(self.tokenizer.encode(text)) > self.generate_max_length:
                    if DEBUG:
                        print("检测到文本已达到最大长度。")
                    break
        # 保存重写结果
        current_rewrite_result["final_answer"] = text
        # 如果没有检测到幻觉，记录最终答案作为原始答案
        if not current_rewrite_result["original_answer"]:
            current_rewrite_result["original_answer"] = text
        self.rewrite_results.append(current_rewrite_result)
        
        # 保存重写结果到文件
        self.save_rewrite_results()
        
        if DEBUG:
            print("推理结束。最终生成文本：", text, sep="\n")
        return text
