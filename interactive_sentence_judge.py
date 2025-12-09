#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
交互式句子合规判断工具
允许用户选择隐私政策中的特定句子进行合规性判断
"""

import os
import sys
import argparse
import numpy as np
import time
from types import SimpleNamespace
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics.pairwise import cosine_distances

# 导入必要的模块
from langchain_text_splitters import MarkdownHeaderTextSplitter
from agents import AgentContentSearch, HuggingfaceChatbot
from parse_string import LlamaParser
from utils import get_local_KB_dataset

# 导入pp_parser中的函数
from pp_parser import split_sentences, get_embedding_with_cache, load_embedding_cache, save_embedding_cache
from tqdm import tqdm


def print_separator(char="=", length=80):
    """打印分隔线"""
    print(char * length)


def display_sentences(sentences, start_idx=0, per_page=10):
    """
    分页显示句子列表
    
    参数:
        sentences: 句子列表
        start_idx: 起始索引
        per_page: 每页显示的句子数
    """
    end_idx = min(start_idx + per_page, len(sentences))
    
    print(f"\n句子列表 (显示 {start_idx + 1}-{end_idx} / 共 {len(sentences)} 句):")
    print_separator("-")
    
    for i in range(start_idx, end_idx):
        sentence = sentences[i]
        # 截断过长的句子用于显示
        display_text = sentence[:100] + "..." if len(sentence) > 100 else sentence
        print(f"{i + 1:4d}. {display_text}")
    
    print_separator("-")
    
    if end_idx < len(sentences):
        print(f"\n提示: 还有 {len(sentences) - end_idx} 个句子未显示")
        print("输入 'n' 查看下一页，输入 'p' 查看上一页")


def get_sentence_selection(sentences):
    """
    获取用户选择的句子索引
    
    参数:
        sentences: 句子列表
    
    返回:
        选择的句子索引列表
    """
    current_page = 0
    per_page = 10
    
    while True:
        display_sentences(sentences, current_page * per_page, per_page)
        
        print("\n请选择要判断的句子:")
        print("  - 输入句子编号 (如: 1, 3, 5-10, 或 1,3,5-10)")
        print("  - 输入 'n' 查看下一页")
        print("  - 输入 'p' 查看上一页")
        print("  - 输入 'all' 判断所有句子")
        print("  - 输入 'q' 退出")
        
        user_input = input("\n请输入: ").strip()
        
        if user_input.lower() == 'q':
            return []
        elif user_input.lower() == 'n':
            if (current_page + 1) * per_page < len(sentences):
                current_page += 1
            else:
                print("已经是最后一页了")
            continue
        elif user_input.lower() == 'p':
            if current_page > 0:
                current_page -= 1
            else:
                print("已经是第一页了")
            continue
        elif user_input.lower() == 'all':
            return list(range(len(sentences)))
        else:
            # 解析用户输入
            try:
                indices = parse_indices(user_input, len(sentences))
                if indices:
                    return indices
                else:
                    print("❌ 无效的输入，请重新输入")
            except ValueError as e:
                print(f"❌ 错误: {e}")


def parse_indices(input_str, max_index):
    """
    解析用户输入的索引字符串
    
    参数:
        input_str: 用户输入的字符串，如 "1,3,5-10"
        max_index: 最大索引值
    
    返回:
        索引列表
    """
    indices = set()
    parts = input_str.split(',')
    
    for part in parts:
        part = part.strip()
        if '-' in part:
            # 处理范围，如 "5-10"
            start, end = part.split('-', 1)
            try:
                start_idx = int(start.strip()) - 1  # 转换为0-based索引
                end_idx = int(end.strip())  # 保持1-based，因为range是左闭右开
                
                if start_idx < 0 or end_idx > max_index or start_idx >= end_idx:
                    raise ValueError(f"范围 {part} 无效")
                
                indices.update(range(start_idx, end_idx))
            except ValueError:
                raise ValueError(f"无效的范围格式: {part}")
        else:
            # 处理单个索引
            try:
                idx = int(part) - 1  # 转换为0-based索引
                if idx < 0 or idx >= max_index:
                    raise ValueError(f"索引 {part} 超出范围 (1-{max_index})")
                indices.add(idx)
            except ValueError:
                raise ValueError(f"无效的索引: {part}")
    
    return sorted(list(indices))


def perform_clustering(chunks, input_file):
    """
    对chunks进行聚类（与pp_parser.py逻辑一致）
    
    参数:
        chunks: chunk列表
        input_file: 输入文件路径（用于生成树状图文件名）
    
    返回:
        (valid_chunks, clusters_dict) 元组
        valid_chunks: 有效的chunks列表
        clusters_dict: 聚类字典 {cluster_id: [chunk_indices]}
    """
    print("\n开始进行聚类分析...")
    print_separator()
    
    # 1. 获取每个chunk的embedding（使用缓存）
    print("正在获取chunk的embedding...")
    embed_config = {
        "model_id": "Qwen3-Embed",
        "url": "http://172.30.232.97:3306"
    }
    
    # 加载缓存
    cache_file = 'embeddings_cache.pkl'
    embedding_cache = load_embedding_cache(cache_file)
    
    embeddings = []
    valid_chunks = []
    cache_hits = 0
    cache_misses = 0
    
    # 使用进度条显示 embedding 获取进度
    with tqdm(total=len(chunks), desc="获取embedding", unit="chunk") as pbar:
        for i, chunk in enumerate(chunks):
            try:
                embedding, from_cache = get_embedding_with_cache(embed_config, chunk.page_content, embedding_cache)
                if embedding is not None:
                    embeddings.append(embedding)
                    valid_chunks.append(chunk)
                    # 统计缓存命中情况
                    if from_cache:
                        cache_hits += 1
                        pbar.set_postfix({"状态": "缓存命中", "命中": cache_hits, "新计算": cache_misses})
                    else:
                        cache_misses += 1
                        pbar.set_postfix({"状态": "新计算", "命中": cache_hits, "新计算": cache_misses})
                else:
                    pbar.set_postfix({"状态": "失败", "命中": cache_hits, "新计算": cache_misses})
            except Exception as e:
                pbar.set_postfix({"状态": f"错误: {str(e)[:20]}", "命中": cache_hits, "新计算": cache_misses})
            finally:
                pbar.update(1)
    
    # 保存缓存
    save_embedding_cache(embedding_cache, cache_file)
    print(f"\n缓存统计: 命中 {cache_hits} 个，新计算 {cache_misses} 个")
    
    if len(embeddings) == 0:
        print("❌ 错误: 没有成功获取任何embedding，无法进行聚类")
        return None, None
    
    print(f"✅ 成功获取 {len(embeddings)} 个chunk的embedding")
    
    # 转换为numpy数组
    embeddings = np.array(embeddings)
    
    # 2. 计算相似度矩阵（使用余弦距离）
    print("正在计算相似度矩阵...")
    distance_matrix = cosine_distances(embeddings)
    
    # 3. 进行层次聚类
    print("正在进行层次聚类...")
    linkage_matrix = linkage(squareform(distance_matrix), method='ward')
    
    # 根据metadata和相似度确定聚类数量
    unique_metadata = set()
    for chunk in valid_chunks:
        metadata_str = str(sorted(chunk.metadata.items()))
        unique_metadata.add(metadata_str)
    
    suggested_clusters = max(len(unique_metadata), len(valid_chunks) // 10)
    n_clusters = min(suggested_clusters, len(valid_chunks))
    
    # 获取聚类标签（使用与pp_parser.py相同的参数）
    cluster_labels = fcluster(linkage_matrix, 0.6, criterion='distance')
    
    # 4. 构建聚类字典
    clusters_dict = {}
    for idx, label in enumerate(cluster_labels):
        if label not in clusters_dict:
            clusters_dict[label] = []
        clusters_dict[label].append(idx)
    
    print(f"\n✅ 聚类完成，共 {len(clusters_dict)} 个聚类")
    
    # 显示聚类信息
    print("\n聚类信息:")
    print_separator("-")
    for cluster_id in sorted(clusters_dict.keys()):
        chunk_indices = clusters_dict[cluster_id]
        print(f"聚类 {cluster_id}: 包含 {len(chunk_indices)} 个chunks (索引: {chunk_indices})")
    
    return valid_chunks, clusters_dict


def initialize_agents():
    """
    初始化agents，使用与pp_parser.py相同的配置
    
    返回:
        agents对象
    """
    print("正在初始化agents...")
    
    # 初始化 parser
    parser = LlamaParser(domain='GDPR')
    
    # 获取知识库
    try:
        KBs = get_local_KB_dataset()
        domain = 'GDPR'
        KB_dataset = KBs[domain]
        kb = {}
        for item in KB_dataset:
            key = item['regulation_id'].lower()
            kb[key] = item
        print(f"✅ 成功加载知识库，包含 {len(kb)} 条法规")
    except Exception as e:
        print(f"⚠️  警告: 加载知识库失败: {e}，使用空知识库")
        kb = {}
        domain = 'GDPR'
    
    # 创建 args 对象（与pp_parser.py保持一致）
    args_dict = {
        "model": "",
        "log_path": os.path.join('logs', 'log.txt'),
        "law_template": "prompts/cot-knowledge-lookup-prompt.txt",
        "law_filter_template": "prompts/3-beam-law-filter-prompt.txt",
        "law_judge_template": "prompts/3-judge-regulation-prompt.txt",
        "decision_making_template": "prompts/4-cot-decision-making-no-response.txt",
        "lawyer_tokens": 2048,
        "law_filter_tokens": 2048,
        "decision_tokens": 2048,
        "law_judge_tokens": 2048,
        "law_generation_round": 3,
        "law_filtering_round": 3,
        "generation_round": 5,
        "max_law_items": 3,
        "look_up_items": 3,
        "seed": 42,
        "api_name": "deepseek",
        "domains": "GDPR",
        "api_model": "deepseek-v3-1-250821",
        "api_token": "sk-Hqf5ukYOuijp81gGpL7R6qEuBCswnCws5VMym5QamRhLNMGu",
        "max_retry": 5,
        "temperature": 0.3,
        "kb": kb,
        "domain": domain
    }
    
    # 将字典转换为 SimpleNamespace 对象
    args = SimpleNamespace(**args_dict)
    
    # 初始化 chatbot（如果使用 API，chatbot 为空字符串）
    if args.api_name:
        chatbot = ''
    else:
        chatbot = HuggingfaceChatbot(args.model)
    
    # 初始化 agents
    agents = AgentContentSearch(
        chatbot=chatbot,
        args=args,
        parser=parser
    )
    
    print("✅ Agents初始化完成\n")
    return agents


def judge_sentence_with_details(agents, full_text, sentence, sentence_idx):
    """
    判断单个句子的合规性，并显示每个agent的详细输出
    
    参数:
        agents: AgentContentSearch对象
        full_text: 完整的上下文文本
        sentence: 要判断的句子
        sentence_idx: 句子索引（用于显示）
    
    返回:
        判断结果字典（包含所有agent的输出和耗时信息）
    """
    # 记录总开始时间
    total_start_time = time.time()
    
    print(f"\n{'='*80}")
    print(f"正在判断第 {sentence_idx + 1} 句...")
    print(f"{'='*80}")
    print(f"\n句子内容:\n{sentence}\n")
    
    import hashlib
    import copy
    import random
    
    # 定义MAX_REFERENCE_NUM（与agents.py保持一致）
    MAX_REFERENCE_NUM = 10
    
    logging = {}
    timing_info = {}  # 存储耗时信息
    
    # 生成 full_text 的 hash 作为缓存 key
    full_text_hash = hashlib.md5(full_text.encode('utf-8')).hexdigest()
    
    # Step 1: Lawyer Agent - 分析事件
    print("\n" + "="*80)
    print("Step 1: Lawyer Agent - 分析事件并提取法律概念")
    print("="*80)
    lawyer_outputs = []
    collected_candidates = []
    
    # 记录 Lawyer Agent 总耗时
    lawyer_total_start = time.time()
    lawyer_round_times = []
    search_agent_times = []
    
    for round_idx in range(agents.law_generation_round):
        print(f"\n[第 {round_idx + 1}/{agents.law_generation_round} 轮]")
        lawyer_round_start = time.time()
        for attempt in range(agents.generation_round):
            try:
                lawyer_start = time.time()
                content = agents.lawyer_agent.complete(event=full_text, domain=agents.args.domain)
                lawyer_elapsed = time.time() - lawyer_start
                lawyer_outputs.append(content)
                print(f"✅ Lawyer Agent 输出 (耗时: {lawyer_elapsed:.2f}秒):")
                print(f"   {content[:200]}..." if len(content) > 200 else f"   {content}")
                
                # Step 2: Search Agent - 搜索相关法规
                print(f"\n[Step 2: Search Agent - 搜索相关法规]")
                search_start = time.time()
                searched_items = agents.search_agent.search_related_regulations(content, agents.look_up_items)
                search_elapsed = time.time() - search_start
                search_agent_times.append(search_elapsed)
                collected_candidates += searched_items
                print(f"✅ Search Agent 找到 {len(searched_items)} 条相关法规 (耗时: {search_elapsed:.2f}秒):")
                for i, item in enumerate(searched_items[:5], 1):  # 只显示前5条
                    item_display = item[:150] + "..." if len(item) > 150 else item
                    print(f"   {i}. {item_display}")
                if len(searched_items) > 5:
                    print(f"   ... 还有 {len(searched_items) - 5} 条法规")
                break
            except Exception as e:
                print(f"⚠️  尝试 {attempt + 1} 失败: {e}")
                if attempt == agents.generation_round - 1:
                    print(f"❌ 第 {round_idx + 1} 轮失败")
                continue
        lawyer_round_elapsed = time.time() - lawyer_round_start
        lawyer_round_times.append(lawyer_round_elapsed)
    
    lawyer_total_elapsed = time.time() - lawyer_total_start
    timing_info["lawyer_agent_time"] = lawyer_total_elapsed
    timing_info["lawyer_agent_round_times"] = lawyer_round_times
    timing_info["search_agent_time"] = sum(search_agent_times) if search_agent_times else 0
    timing_info["search_agent_times"] = search_agent_times
    
    collected_candidates = list(set(collected_candidates))
    filtered_laws_coarse = copy.deepcopy(collected_candidates)
    logging["lawyer_outputs"] = lawyer_outputs
    logging["collected_candidates"] = collected_candidates
    logging["filtered_laws_coarse"] = filtered_laws_coarse
    
    print(f"\n✅ 总共收集到 {len(collected_candidates)} 条候选法规（去重后）")
    print(f"⏱️  Lawyer Agent 总耗时: {lawyer_total_elapsed:.2f}秒")
    if search_agent_times:
        print(f"⏱️  Search Agent 总耗时: {timing_info['search_agent_time']:.2f}秒 (共 {len(search_agent_times)} 次搜索)")
    
    # Step 3: Law Judge Agent - 判断每条法规是否相关
    print("\n" + "="*80)
    print("Step 3: Law Judge Agent - 判断每条法规的相关性")
    print("="*80)
    filtered_laws = []
    law_judge_results = []
    
    # 记录 Law Judge Agent 总耗时
    law_judge_total_start = time.time()
    law_judge_times = []
    
    for law_idx, law in enumerate(filtered_laws_coarse, 1):
        print(f"\n[判断第 {law_idx}/{len(filtered_laws_coarse)} 条法规]")
        law_display = law[:100] + "..." if len(law) > 100 else law
        print(f"法规: {law_display}")
        
        law_judge_start = time.time()
        for attempt in range(agents.generation_round):
            try:
                judge = agents.law_judge_agent.complete(event=full_text, candidate_law=law, domain=agents.args.domain)
                law_judge_elapsed = time.time() - law_judge_start
                law_judge_times.append(law_judge_elapsed)
                law_judge_results.append({
                    "law": law,
                    "judge": judge
                })
                
                decision = judge.get("decision", "unknown")
                response = judge.get("response", "")
                
                if decision == "yes":
                    print(f"✅ 判断结果: 相关 (decision: {decision}, 耗时: {law_judge_elapsed:.2f}秒)")
                    filtered_laws.append(law)
                else:
                    print(f"❌ 判断结果: 不相关 (decision: {decision}, 耗时: {law_judge_elapsed:.2f}秒)")
                
                if response:
                    response_display = response[:150] + "..." if len(response) > 150 else response
                    print(f"   理由: {response_display}")
                break
            except Exception as e:
                print(f"⚠️  尝试 {attempt + 1} 失败: {e}")
                if attempt == agents.generation_round - 1:
                    print(f"❌ 判断失败")
                continue
    
    law_judge_total_elapsed = time.time() - law_judge_total_start
    timing_info["law_judge_agent_total_time"] = law_judge_total_elapsed
    timing_info["law_judge_agent_times"] = law_judge_times
    timing_info["law_judge_agent_count"] = len(law_judge_times)
    
    logging["law_judge_results"] = law_judge_results
    logging["filtered_laws"] = [k.split(" - ")[0] for k in filtered_laws]
    
    print(f"\n✅ 经过判断，共 {len(filtered_laws)} 条法规被判定为相关")
    print(f"⏱️  Law Judge Agent 总耗时: {law_judge_total_elapsed:.2f}秒 (平均每条: {law_judge_total_elapsed/len(filtered_laws_coarse):.2f}秒)")
    
    # Step 4: Decision Agent - 做出最终判断
    print("\n" + "="*80)
    print("Step 4: Decision Agent - 做出最终合规性判断")
    print("="*80)
    
    decision_start = time.time()
    for attempt in range(agents.generation_round):
        try:
            # 限制法规数量以适应LLM上下文长度
            temp_laws = filtered_laws
            if len(filtered_laws) > MAX_REFERENCE_NUM:
                temp_laws = random.sample(filtered_laws, MAX_REFERENCE_NUM)
                print(f"⚠️  法规数量过多，随机选择 {MAX_REFERENCE_NUM} 条用于判断")
            
            print(f"\n使用 {len(temp_laws)} 条相关法规进行最终判断...")
            decision = agents.decision_agent.complete(
                full_text=full_text,
                sentence_text=sentence,
                reference_regulations="\n".join(temp_laws),
                domain=agents.args.domain
            )
            decision_elapsed = time.time() - decision_start
            timing_info["decision_agent_time"] = decision_elapsed
            
            logging["decision"] = decision.get("decision", "N/A")
            logging["decision_response"] = decision.get("response", "N/A")
            
            print(f"✅ Decision Agent 完成判断 (耗时: {decision_elapsed:.2f}秒)")
            break
        except Exception as e:
            print(f"⚠️  尝试 {attempt + 1} 失败: {e}")
            if attempt == agents.generation_round - 1:
                decision_elapsed = time.time() - decision_start
                timing_info["decision_agent_time"] = decision_elapsed
                logging["decision"] = "ERROR"
                logging["decision_response"] = f"判断失败: {str(e)}"
            continue
    
    # 计算总耗时
    total_elapsed = time.time() - total_start_time
    timing_info["total_time"] = total_elapsed
    
    # 将耗时信息添加到 logging
    logging["timing_info"] = timing_info
    
    # 显示耗时汇总
    print("\n" + "="*80)
    print("⏱️  耗时汇总")
    print("="*80)
    print(f"Lawyer Agent:      {timing_info.get('lawyer_agent_time', 0):.2f}秒")
    print(f"Search Agent:       {timing_info.get('search_agent_time', 0):.2f}秒")
    print(f"Law Judge Agent:    {timing_info.get('law_judge_agent_total_time', 0):.2f}秒 (共 {timing_info.get('law_judge_agent_count', 0)} 次判断)")
    print(f"Decision Agent:     {timing_info.get('decision_agent_time', 0):.2f}秒")
    print(f"{'-'*80}")
    print(f"总耗时:             {total_elapsed:.2f}秒")
    print("="*80)
    
    return logging


def judge_sentence(agents, full_text, sentence, sentence_idx):
    """
    判断单个句子的合规性（使用详细版本）
    
    参数:
        agents: AgentContentSearch对象
        full_text: 完整的上下文文本
        sentence: 要判断的句子
        sentence_idx: 句子索引（用于显示）
    
    返回:
        判断结果字典
    """
    try:
        # 调用详细版本的判断逻辑
        decision = judge_sentence_with_details(agents, full_text, sentence, sentence_idx)
        return decision
    except Exception as e:
        print(f"❌ 判断过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        return {
            "decision": "ERROR",
            "decision_response": f"判断失败: {str(e)}",
            "filtered_laws_coarse": [],
            "filtered_laws": [],
            "lawyer_outputs": [],
            "collected_candidates": [],
            "law_judge_results": []
        }


def format_output(decision, sentence_idx):
    """
    格式化输出判断结果（包含所有agent的详细输出）
    
    参数:
        decision: 判断结果字典
        sentence_idx: 句子索引
    """
    print(f"\n{'='*80}")
    print(f"第 {sentence_idx + 1} 句 - 完整判断结果汇总")
    print(f"{'='*80}\n")
    
    # 判断结果
    decision_result = decision.get('decision', 'N/A')
    decision_emoji = {
        'prohibited': '❌ 禁止',
        'permitted': '✅ 允许',
        'required': '⚠️  要求',
        'negative': '❌ 负面',
        'positive': '✅ 正面'
    }.get(decision_result.lower(), decision_result)
    
    print(f"最终判断结果: {decision_emoji} ({decision_result})")
    print_separator("-")
    
    # 详细分析
    decision_response = decision.get('decision_response', 'N/A')
    print(f"\n最终详细分析:\n{decision_response}")
    print_separator("-")
    
    # Lawyer Agent 输出
    lawyer_outputs = decision.get('lawyer_outputs', [])
    if lawyer_outputs:
        print(f"\n[Lawyer Agent 输出] (共 {len(lawyer_outputs)} 轮):")
        for i, output in enumerate(lawyer_outputs, 1):
            output_display = output[:200] + "..." if len(output) > 200 else output
            print(f"  第 {i} 轮: {output_display}")
    else:
        print("\n[Lawyer Agent 输出]: 无")
    
    print_separator("-")
    
    # 收集的候选法规
    collected_candidates = decision.get('collected_candidates', [])
    if collected_candidates:
        print(f"\n[Search Agent 收集的候选法规] (共 {len(collected_candidates)} 条):")
        for i, law in enumerate(collected_candidates[:10], 1):  # 显示前10条
            law_display = law[:150] + "..." if len(law) > 150 else law
            print(f"  {i}. {law_display}")
        if len(collected_candidates) > 10:
            print(f"  ... 还有 {len(collected_candidates) - 10} 条法规")
    else:
        print("\n[Search Agent 收集的候选法规]: 无")
    
    print_separator("-")
    
    # Law Judge Agent 的判断结果
    law_judge_results = decision.get('law_judge_results', [])
    if law_judge_results:
        print(f"\n[Law Judge Agent 判断结果] (共 {len(law_judge_results)} 条):")
        for i, result in enumerate(law_judge_results[:10], 1):  # 显示前10条
            law = result.get('law', '')
            judge = result.get('judge', {})
            decision_judge = judge.get('decision', 'unknown')
            response_judge = judge.get('response', '')
            
            law_display = law[:100] + "..." if len(law) > 100 else law
            status = "✅ 相关" if decision_judge == "yes" else "❌ 不相关"
            print(f"  {i}. {status} - {law_display}")
            if response_judge:
                response_display = response_judge[:100] + "..." if len(response_judge) > 100 else response_judge
                print(f"     理由: {response_display}")
        if len(law_judge_results) > 10:
            print(f"  ... 还有 {len(law_judge_results) - 10} 条判断结果")
    else:
        print("\n[Law Judge Agent 判断结果]: 无")
    
    print_separator("-")
    
    # 相关法规（粗筛选）
    filtered_laws_coarse = decision.get('filtered_laws_coarse', [])
    if filtered_laws_coarse:
        print(f"\n[相关法规 - 粗筛选] (共 {len(filtered_laws_coarse)} 条):")
        for i, law in enumerate(filtered_laws_coarse[:5], 1):  # 只显示前5条
            law_display = law[:150] + "..." if len(law) > 150 else law
            print(f"  {i}. {law_display}")
        if len(filtered_laws_coarse) > 5:
            print(f"  ... 还有 {len(filtered_laws_coarse) - 5} 条法规")
    else:
        print("\n[相关法规 - 粗筛选]: 无")
    
    # 相关法规（精筛选）
    filtered_laws = decision.get('filtered_laws', [])
    if filtered_laws:
        print(f"\n[相关法规 - 精筛选] (共 {len(filtered_laws)} 条):")
        for i, law_id in enumerate(filtered_laws, 1):
            print(f"  {i}. {law_id}")
    else:
        print("\n[相关法规 - 精筛选]: 无")
    
    # 显示耗时信息
    timing_info = decision.get('timing_info', {})
    if timing_info:
        print_separator("-")
        print(f"\n⏱️  耗时统计:")
        print(f"  Lawyer Agent:      {timing_info.get('lawyer_agent_time', 0):.2f}秒")
        if timing_info.get('lawyer_agent_round_times'):
            round_times = timing_info['lawyer_agent_round_times']
            print(f"    (各轮耗时: {', '.join([f'{t:.2f}秒' for t in round_times])})")
        print(f"  Search Agent:       {timing_info.get('search_agent_time', 0):.2f}秒")
        if timing_info.get('search_agent_times'):
            search_times = timing_info['search_agent_times']
            print(f"    (各次搜索: {', '.join([f'{t:.2f}秒' for t in search_times])})")
        print(f"  Law Judge Agent:    {timing_info.get('law_judge_agent_total_time', 0):.2f}秒")
        judge_count = timing_info.get('law_judge_agent_count', 0)
        if judge_count > 0:
            avg_judge_time = timing_info.get('law_judge_agent_total_time', 0) / judge_count
            print(f"    (共 {judge_count} 次判断, 平均每次: {avg_judge_time:.2f}秒)")
        print(f"  Decision Agent:     {timing_info.get('decision_agent_time', 0):.2f}秒")
        print(f"  总耗时:             {timing_info.get('total_time', 0):.2f}秒")
    
    print(f"\n{'='*80}\n")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='交互式句子合规判断工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  python interactive_sentence_judge.py -i ./rj_pp_data/reeye_pp.md
  python interactive_sentence_judge.py --input ./rj_pp_data/reeye_pp.md --context all
        """
    )
    
    parser.add_argument(
        '-i', '--input',
        type=str,
        required=True,
        help='输入的Markdown文件路径'
    )
    
    parser.add_argument(
        '--context',
        type=str,
        default='chunk',
        choices=['chunk', 'all', 'none'],
        help='上下文范围: chunk(使用chunk作为上下文), all(使用整个文档), none(不使用上下文)'
    )
    
    args = parser.parse_args()
    
    # 验证输入文件
    if not os.path.exists(args.input):
        print(f"❌ 错误: 输入文件不存在: {args.input}")
        return
    
    print(f"📄 输入文件: {args.input}")
    print(f"📋 上下文模式: {args.context}")
    print_separator()
    
    # 读取文件
    try:
        with open(args.input, "r", encoding='utf-8') as f:
            pp_content = f.read()
        print(f"✅ 成功读取文件，共 {len(pp_content)} 个字符")
    except Exception as e:
        print(f"❌ 读取文件失败: {e}")
        return
    
    # 根据上下文模式处理文本
    if args.context == 'all':
        # 使用整个文档作为上下文
        full_text = pp_content
        # 分割成句子
        sentences = split_sentences(pp_content)
    elif args.context == 'chunk':
        # 使用MarkdownHeaderTextSplitter分割成chunks
        header_to_split_on = [
            ("#", "Title"),
            ("##", "Header 1"),
            ("###", "Header 2"),
            ("####", "Header 3"),
        ]
        text_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=header_to_split_on,
            return_each_line=False,
            strip_headers=True,
        )
        chunks = text_splitter.split_text(pp_content)
        print(f"✅ 文档已分割成 {len(chunks)} 个chunks")
        
        # 进行聚类
        valid_chunks, clusters_dict = perform_clustering(chunks, args.input)
        
        if valid_chunks is None or clusters_dict is None:
            print("❌ 聚类失败，无法继续")
            return
        
        # 构建chunk到cluster的映射
        chunk_to_cluster = {}
        for cluster_id, chunk_indices in clusters_dict.items():
            for chunk_idx in chunk_indices:
                chunk_to_cluster[chunk_idx] = cluster_id
        
        # 让用户选择chunk
        print("\n请选择要分析的chunk:")
        for i, chunk in enumerate(valid_chunks):
            metadata = chunk.metadata
            title = metadata.get('Title', 'N/A')
            header1 = metadata.get('Header 1', '')
            header2 = metadata.get('Header 2', '')
            header3 = metadata.get('Header 3', '')
            
            header_str = " > ".join(filter(None, [title, header1, header2, header3]))
            content_preview = chunk.page_content[:80].replace('\n', ' ')
            cluster_id = chunk_to_cluster.get(i, 'N/A')
            print(f"  {i + 1}. {header_str} [聚类: {cluster_id}]")
            print(f"     预览: {content_preview}...")
        
        while True:
            try:
                chunk_idx = int(input(f"\n请输入chunk编号 (1-{len(valid_chunks)}): ").strip()) - 1
                if 0 <= chunk_idx < len(valid_chunks):
                    selected_chunk = valid_chunks[chunk_idx]
                    
                    # 获取该chunk所在的聚类
                    cluster_id = chunk_to_cluster.get(chunk_idx, None)
                    if cluster_id is not None:
                        # 获取该聚类的所有chunks作为上下文（与pp_parser.py一致）
                        cluster_chunk_indices = clusters_dict[cluster_id]
                        cluster_chunks = [valid_chunks[idx] for idx in cluster_chunk_indices]
                        full_text = '\n'.join([chunk.page_content for chunk in cluster_chunks])
                        print(f"\n✅ 使用聚类 {cluster_id} 作为上下文（包含 {len(cluster_chunks)} 个chunks）")
                    else:
                        # 如果没有找到聚类，只使用当前chunk
                        full_text = selected_chunk.page_content
                        print(f"\n⚠️  未找到该chunk的聚类，仅使用当前chunk作为上下文")
                    
                    sentences = split_sentences(selected_chunk.page_content)
                    break
                else:
                    print(f"❌ 无效的编号，请输入 1-{len(valid_chunks)}")
            except ValueError:
                print("❌ 请输入有效的数字")
    else:  # none
        # 不使用上下文
        full_text = ""
        sentences = split_sentences(pp_content)
    
    print(f"\n✅ 共提取 {len(sentences)} 个句子")
    
    if len(sentences) == 0:
        print("❌ 未找到任何句子")
        return
    
    # 初始化agents
    agents = initialize_agents()
    
    # 主循环
    while True:
        # 获取用户选择的句子
        selected_indices = get_sentence_selection(sentences)
        
        if not selected_indices:
            print("退出程序")
            break
        
        print(f"\n已选择 {len(selected_indices)} 个句子进行判断")
        print_separator()
        
        # 判断每个选中的句子
        results = []
        for idx in selected_indices:
            sentence = sentences[idx]
            decision = judge_sentence(agents, full_text, sentence, idx)
            format_output(decision, idx)
            results.append({
                "sentence_idx": idx + 1,
                "sentence": sentence,
                "decision": decision
            })
        
        # 询问是否继续
        print("\n是否继续判断其他句子？(y/n): ", end='')
        continue_choice = input().strip().lower()
        if continue_choice != 'y':
            break
    
    print("\n程序结束，感谢使用！")


if __name__ == '__main__':
    main()

