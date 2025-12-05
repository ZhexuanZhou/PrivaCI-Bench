import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "7"
#BASE_DIR = os.path.dirname(os.path.abspath(__file__))
#sys.path.append(BASE_DIR)




import argparse
import copy
import json
import pandas as pd


from tqdm import tqdm 

from parse_string import LlamaParser
from agents import AgentContentSearch, HuggingfaceChatbot
from utils import *

import random
import numpy as np
import torch




def set_seeds(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)


def fullwidth_to_halfwidth(text: str) -> str:
    """
    将文本中的所有全角符号转换为半角符号
    
    Args:
        text: 输入文本
        
    Returns:
        转换后的文本
    """
    try:
        # 创建全角到半角的映射表
        translation_table = str.maketrans(
            # 全角字母 A-Z (0xFF21-0xFF3A)
            ''.join([chr(i) for i in range(0xFF21, 0xFF3B)]) + 
            # 全角字母 a-z (0xFF41-0xFF5A)
            ''.join([chr(i) for i in range(0xFF41, 0xFF5B)]) +
            # 全角数字 0-9 (0xFF10-0xFF19)
            ''.join([chr(i) for i in range(0xFF10, 0xFF1A)]) +
            # 全角标点符号
            "，。！？；：""''（）【】《》〈〉「」『』、",
            # 对应的半角字符
            'ABCDEFGHIJKLMNOPQRSTUVWXYZ' +
            'abcdefghijklmnopqrstuvwxyz' +
            '0123456789' +
            ',.!?;:\"\"''()[]《》〈〉""''、'
        )
        
        return text.translate(translation_table)
    except Exception as e:
        # 如果转换失败，使用替换方法处理常见的全角符号
        result = text
        replacements = {
            "：": ":", "，": ",", "。": ".", "！": "!", "？": "?", 
            "；": ";", """: '"', """: '"', "'": "'", "'": "'",
            "（": "(", "）": ")", "【": "[", "】": "]", "、": ","
        }
        for full, half in replacements.items():
            result = result.replace(full, half)
        return result


def KB_to_dict(kb):
    kb_dict = {}
    for item in kb:
        ### convert regulation id to lower case
        key = item['regulation_id']
        key = key.lower()
        kb_dict[key] = item
    return kb_dict


def main(args):
    set_seeds(args)
    log(str(args)+"\n",args.log_path)
    KBs = get_local_KB_dataset()

    #events = events[:5]
    ### if use api, replace chatbot with empty string
    if args.api_name:
        chatbot = ''
    else:    
        chatbot = HuggingfaceChatbot(args.model)

    domain = 'GDPR'
    KB_dataset = KBs[domain]
    kb = KB_to_dict(KB_dataset)
    args.kb = kb
    args.domain = domain
    
    parser = LlamaParser(domain = args.domain)

    agents = AgentContentSearch(chatbot, args, parser)

    # case_content = """
    # An individual began receiving unsolicited advertising emails from Rossi Carta S.r.l. Despite the individual's attempts to stop these emails by exercising their ata subject rights, the company failed to properly process these requests.
    # """

    # file_path = r"F:\PrivaCI-Bench\rj_privacy_policy_generated.md"
    # with open(file_path, "r") as f:
    #     lines = f.read().splitlines()
    #     lines = [x for x in lines if x != '']
    #     # lines = [line[line.index(":")+1:] for line in lines if ":" in line]
    # from tqdm import tqdm

    # for line in tqdm(lines):
    #     content = fullwidth_to_halfwidth(line)
    #     decision = agents.action(content)

    #     with open("ruijie_privacy_policy_generated_decision.txt", "a") as f:
    #         f.write(f"Content: {line}\n")
    #         f.write(f"filtered_laws_coarse: {decision['filtered_laws_coarse']}\n")
    #         f.write(f"filtered_laws: {decision['filtered_laws']}\n")
    #         f.write(f"decision: {decision['decision']}\n")
    #         f.write(f"decision_response: {decision['decision_response']}\n")
    #         f.write(f"--------------------------------\n")


    

    while True:
        case_content = input("Enter the case content: ")
        if case_content == "exit":
            break
        else:
            print("Processing...")
            # 将所有全角符号转为半角符号
            case_content = fullwidth_to_halfwidth(case_content)
            decision = agents.action(case_content)
            # dict_keys(['filtered_laws_coarse', 'filtered_laws', 'decision', 'decision_response'])
            print(decision['decision_response'])


def parse_log(log_path):
    import ast
    try:
        with open(log_path, "r") as f:
            lines = f.readlines()
    except:
        return []
    
    results = []
    acc = []
    for line in lines:
        if "{" == line[0]:
            cur_dict = ast.literal_eval(line.strip())
            id = cur_dict["id"]
            results.append(id)
        if line.startswith("0."):
            acc.append(float(line.strip()))
    return results, acc


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    #parser.add_argument("--model", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--log_path", type=str, default=os.path.join('logs','log.txt'))


    parser.add_argument("--law_template", type=str, default="prompts/cot-knowledge-lookup-prompt.txt")
    parser.add_argument("--law_filter_template", type=str, default="prompts/3-beam-law-filter-prompt.txt")
    #parser.add_argument("--law_judge_template", type=str, default="prompts/3-cot-judge-regulation-prompt.txt")
    ###3-judge-regulation-prompt.txt
    parser.add_argument("--law_judge_template", type=str,    
                           default="prompts/3-judge-regulation-prompt.txt")
    parser.add_argument("--decision_making_template", type=str, default="prompts/4-cot-decision-making-merge.txt")


    parser.add_argument("--lawyer_tokens", type=int, default=1024*2)
    parser.add_argument("--law_filter_tokens", type=int, default=512*2)
    parser.add_argument("--decision_tokens", type=int, default=512*2)
    parser.add_argument("--law_judge_tokens", type=int, default=512*2)

    parser.add_argument("--law_generation_round", type=int, default=3)
    parser.add_argument("--law_filtering_round", type=int, default=3)
    parser.add_argument("--generation_round", type=int, default=5)
    parser.add_argument("--max_law_items", type=int, default=3)
    parser.add_argument("--look_up_items", type=int, default=3)

    parser.add_argument("--seed", type=int, default=42)

    #parser.add_argument("--use_content", type=str, default='yes')

    parser.add_argument("--api_name", type=str, default='deepseek')
    ### newly appeneded
    parser.add_argument("--domains", type=str, default='GDPR+HIPAA+AI_ACT')
    # parser.add_argument("--api_model", type=str, default=config.api_model)
    # parser.add_argument("--api_token", type=str, default=config.api_key)
    parser.add_argument("--api_model", type=str, default="deepseek-v3-1-250821")
    parser.add_argument("--api_token", type=str, default="sk-Hqf5ukYOuijp81gGpL7R6qEuBCswnCws5VMym5QamRhLNMGu")
    parser.add_argument("--max_retry", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.2)


    args = parser.parse_args()


    main(args)