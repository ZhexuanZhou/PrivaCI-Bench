from glob import glob
import requests
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import squareform
from sklearn.metrics.pairwise import cosine_distances
import matplotlib.pyplot as plt
import hashlib
import pickle
import os
import re
import argparse
from types import SimpleNamespace
from tqdm import tqdm

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from agents import AgentContentSearch, HuggingfaceChatbot
from parse_string import LlamaParser
from utils import get_local_KB_dataset

import json



def post_embed_request(embed_config, text):
    """
    发送embedding请求

    参数:
        config: 包含 url 和 model_id 的配置字典
        text: 要获取embedding的文本

    返回:
        embedding向量列表，失败返回None
    """
    url = embed_config.get("url", "")
    model_id = embed_config.get("model_id", "")

    if not url or not model_id:
        return None

    # embeddings API 的标准格式
    post_data = {
        "input": text,  # embeddings API 使用 input 而不是 messages
        "model": model_id,
        "encoding_format": "float",
    }

    try:
        response = requests.post(url + "/v1/embeddings", json=post_data, timeout=30)
        response.raise_for_status()
        result = response.json()

        # 检查响应格式
        if "data" in result and len(result["data"]) > 0:
            return result["data"][0]["embedding"]
        else:
            return None
    except requests.exceptions.RequestException as e:
        return None
    except (KeyError, IndexError) as e:
        return None
    except Exception as e:
        return None


def get_content_hash(text):
    """
    生成文本内容的hash值作为唯一标识
    
    参数:
        text: 文本内容
    
    返回:
        hash字符串
    """
    return hashlib.md5(text.encode('utf-8')).hexdigest()


def load_embedding_cache(cache_file='embeddings_cache.pkl'):
    """
    加载embedding缓存
    
    参数:
        cache_file: 缓存文件路径
    
    返回:
        缓存字典，如果文件不存在返回空字典
    """
    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'rb') as f:
                cache = pickle.load(f)
                print(f"已加载缓存文件: {cache_file}，包含 {len(cache)} 个embedding")
                return cache
        except Exception as e:
            print(f"警告: 加载缓存文件失败: {e}，将创建新缓存")
            return {}
    return {}


def save_embedding_cache(cache, cache_file='embeddings_cache.pkl'):
    """
    保存embedding缓存
    
    参数:
        cache: 缓存字典
        cache_file: 缓存文件路径
    """
    try:
        with open(cache_file, 'wb') as f:
            pickle.dump(cache, f)
        print(f"已保存缓存文件: {cache_file}，包含 {len(cache)} 个embedding")
    except Exception as e:
        print(f"警告: 保存缓存文件失败: {e}")


def get_embedding_with_cache(embed_config, text, cache):
    """
    获取embedding，优先从缓存读取
    
    参数:
        embed_config: embedding配置
        text: 文本内容
        cache: 缓存字典
    
    返回:
        (embedding向量, 是否来自缓存) 元组，失败返回(None, False)
    """
    content_hash = get_content_hash(text)
    
    # 检查缓存
    if content_hash in cache:
        return cache[content_hash], True
    
    # 缓存未命中，请求embedding
    embedding = post_embed_request(embed_config, text)
    
    # 如果成功获取，保存到缓存
    if embedding is not None:
        cache[content_hash] = embedding
        return embedding, False
    
    return None, False


# 初始化 langchain 的文本分割器（用于句子分割）
# 使用较小的 chunk_size 和合适的 separators 来实现句子级别的分割
# 注意：移除了 " " 和 "" 分隔符，避免在逗号处分割句子
_sentence_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,  # 设置较小的chunk_size，确保每个chunk大约是一个句子
    chunk_overlap=0,  # 句子之间不需要重叠
    separators=["\n\n", "\n", ". ", "! ", "? ", "。", "！", "？"],  # 优先按句子分割，不包含空格和空字符串
    length_function=len,
    is_separator_regex=False
)


def split_sentences(text):
    """
    将文本分割成句子，保持列表和表格的完整性
    使用 langchain 的 RecursiveCharacterTextSplitter 进行智能句子分割
    
    参数:
        text: 输入文本
    
    返回:
        句子列表
    """
    try:
        if not text or not text.strip():
            return []
        
        lines = text.split('\n')
        result = []
        current_block = []
        in_table = False
        in_list = False
        
        # 检测表格行的正则表达式（至少包含两个 |）
        table_pattern = re.compile(r'^\s*\|.*\|.*\|')
        # 检测列表项的正则表达式（无序列表：-、*、+；有序列表：数字.）
        list_pattern = re.compile(r'^\s*([-*+]|\d+[.)])\s+')
        
        for line in lines:
            line_stripped = line.strip()
            
            # 跳过空行（但保留在块中）
            if not line_stripped:
                if current_block:
                    current_block.append('')
                continue
            
            # 检测表格
            is_table_line = bool(table_pattern.match(line))
            
            # 检测列表项
            is_list_item = bool(list_pattern.match(line))
            
            # 如果当前行是表格行
            if is_table_line:
                if not in_table and current_block:
                    # 结束之前的块
                    if in_list:
                        # 如果之前是列表，将整个列表作为一个块
                        result.append('\n'.join(current_block))
                    else:
                        # 如果是普通文本，使用 langchain 分割器按句子分割
                        block_text = '\n'.join(current_block)
                        sentences = _split_text_to_sentences_langchain(block_text)
                        result.extend(sentences)
                    current_block = []
                in_table = True
                in_list = False
                current_block.append(line)
            
            # 如果当前行是列表项
            elif is_list_item:
                if in_table and current_block:
                    # 结束表格块
                    result.append('\n'.join(current_block))
                    current_block = []
                elif not in_list and current_block:
                    # 结束之前的普通文本块
                    block_text = '\n'.join(current_block)
                    sentences = _split_text_to_sentences_langchain(block_text)
                    result.extend(sentences)
                    current_block = []
                in_list = True
                in_table = False
                current_block.append(line)
            
            # 普通文本行
            else:
                if in_table or in_list:
                    # 如果之前是表格或列表，检查是否继续
                    # 表格：如果当前行不是表格行，结束表格
                    # 列表：如果当前行不是列表项且不是空行，结束列表
                    if in_table:
                        # 表格结束
                        result.append('\n'.join(current_block))
                        current_block = []
                        in_table = False
                    elif in_list:
                        # 列表结束
                        result.append('\n'.join(current_block))
                        current_block = []
                        in_list = False
                
                # 对于普通文本，在遇到换行符时，先对当前块进行分割，然后再处理新行
                # 这样可以确保换行符分隔的句子不会被合并
                if current_block:
                    # 先处理当前块
                    block_text = '\n'.join(current_block)
                    sentences = _split_text_to_sentences_langchain(block_text)
                    result.extend(sentences)
                    current_block = []
                
                # 处理新行（单独处理，避免合并）
                # 但要注意：如果这一行是上一句的继续（比如以句号开头），应该合并
                sentences = _split_text_to_sentences_langchain(line)
                
                # 检查第一个句子是否以句号开头，如果是，应该与前一个结果合并
                if sentences and result:
                    first_sent = sentences[0].strip()
                    if first_sent.startswith('.'):
                        # 移除开头的句号，合并到前一个句子
                        last_sent = result[-1]
                        # 如果前一个句子以句号结尾，直接合并；否则添加句号
                        if not last_sent.rstrip().endswith('.'):
                            result[-1] = last_sent.rstrip() + '. ' + first_sent[1:].lstrip()
                        else:
                            result[-1] = last_sent.rstrip() + ' ' + first_sent[1:].lstrip()
                        # 处理剩余的句子
                        if len(sentences) > 1:
                            result.extend(sentences[1:])
                    else:
                        result.extend(sentences)
                else:
                    result.extend(sentences)
        
        # 处理最后一个块
        if current_block:
            if in_table or in_list:
                # 表格或列表作为整体
                result.append('\n'.join(current_block))
            else:
                # 普通文本使用 langchain 分割器按句子分割
                # 注意：这里不应该有普通文本块，因为我们在处理每一行时就已经分割了
                # 但为了安全起见，仍然保留这个逻辑
                block_text = '\n'.join(current_block)
                sentences = _split_text_to_sentences_langchain(block_text)
                result.extend(sentences)
        
        # 过滤空结果，但保留句子末尾的标点符号
        # 使用 rstrip() 只移除右侧空白，保留句号等标点符号
        filtered_result = []
        for s in result:
            s_cleaned = s.rstrip()  # 只移除右侧空白，保留句号
            if s_cleaned:  # 只检查是否有内容（不包括空白）
                filtered_result.append(s_cleaned)
        
        return filtered_result if filtered_result else [text]
        
    except Exception as e:
        # 如果分割失败，返回原文本
        print(f"警告: 句子分割失败: {e}")
        return [text]


def _split_text_to_sentences_langchain(text):
    """
    使用 langchain 的 RecursiveCharacterTextSplitter 将普通文本分割成句子
    
    参数:
        text: 输入文本
    
    返回:
        句子列表
    """
    try:
        if not text or not text.strip():
            return []
        
        # 使用 langchain 的文本分割器
        # 它会智能地处理 e.g.、网址等，不会错误地拆分
        chunks = _sentence_splitter.split_text(text)
        
        # 过滤空结果并清理，但保留句子末尾的标点符号
        # 使用 rstrip() 只移除右侧空白，保留句号等标点符号
        # 同时，如果句子不以标点符号结尾，检查下一个chunk是否以标点开头，如果是则添加
        result = []
        for i, chunk in enumerate(chunks):
            chunk_cleaned = chunk.rstrip()  # 只移除右侧空白，保留句号
            if chunk_cleaned:  # 只检查是否有内容（不包括空白）
                # 如果当前chunk不以标点符号结尾，且不是最后一个chunk
                # 检查下一个chunk是否以标点开头（可能是分割器留下的）
                if not chunk_cleaned.endswith(('.', '!', '?', '。', '！', '？')):
                    # 检查下一个chunk
                    if i + 1 < len(chunks):
                        next_chunk = chunks[i + 1].lstrip()
                        # 如果下一个chunk以标点开头，说明当前句子应该以该标点结尾
                        if next_chunk.startswith(('.', '!', '?', '。', '！', '？')):
                            # 添加句号到当前句子末尾
                            chunk_cleaned = chunk_cleaned + '.'
                result.append(chunk_cleaned)
        
        # 后处理：如果任何chunk超过500字符且包含多个句子，进一步分割
        final_result = []
        import re
        for chunk in result:
            if len(chunk) > 500:
                # 尝试在句号、问号、感叹号处进一步分割
                # 使用正则表达式查找所有句子（以句号、问号、感叹号结尾，后跟空格或换行）
                sentences = re.findall(r'[^.!?\n]*[.!?](?:\s+|$)', chunk)
                # 清理句子（去除首尾空白，但保留句号等标点符号）
                sentences = [s.rstrip() for s in sentences if s.rstrip()]
                
                # 如果成功分割成多个句子，使用分割结果；否则保留原chunk
                if len(sentences) > 1:
                    final_result.extend(sentences)
                else:
                    final_result.append(chunk)
            else:
                final_result.append(chunk)
        
        # 修复以句号开头的句子：移除前导句号，不要合并（因为已经正确分割了）
        fixed_result = []
        for i, sent in enumerate(final_result):
            # 如果句子以句号、问号、感叹号开头（可能是分割器留下的），移除它
            if sent.strip().startswith(('.', '!', '?')):
                # 移除开头的标点符号和空格
                cleaned_sent = sent.strip().lstrip('.!?').lstrip()
                if cleaned_sent:
                    fixed_result.append(cleaned_sent)
            else:
                fixed_result.append(sent)
        
        return fixed_result if fixed_result else [text]
    except Exception as e:
        print(f"警告: langchain 句子分割失败: {e}")
        # 如果 langchain 分割失败，使用简单的回退方法
        return [text]

# 转换numpy类型为Python原生类型的辅助函数
def convert_to_native_types(obj):
    """
    递归地将numpy类型转换为Python原生类型，以便JSON序列化
    
    参数:
        obj: 需要转换的对象
    
    返回:
        转换后的对象
    """
    import numpy as np
    
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_to_native_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_native_types(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_to_native_types(item) for item in obj)
    else:
        return obj


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='GDPR隐私政策分析工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  python pp_parser.py --input ./rj_pp_data/reeye_pp.md --output gdpr_analysis_results_reeye_pp.json --max-sentences 10
  python pp_parser.py -i ./rj_pp_data/reeye_pp.md -o results.json --max-sentences 0
        """
    )
    
    parser.add_argument(
        '-i', '--input',
        type=str,
        default='./rj_pp_data/reeye_pp.md',
        help='输入的Markdown文件路径 (默认: ./rj_pp_data/reeye_pp.md)'
    )
    
    parser.add_argument(
        '-o', '--output',
        type=str,
        default='gdpr_analysis_results_reeye_pp.json',
        help='输出的JSON文件路径 (默认: gdpr_analysis_results_reeye_pp.json)'
    )
    
    parser.add_argument(
        '--max-sentences',
        type=int,
        default=0,
        help='最大处理句子数量，0表示处理所有句子 (默认: 0)'
    )
    
    return parser.parse_args()


def main():
    """主函数"""
    # 解析命令行参数
    args = parse_arguments()
    
    # 设置参数
    input_file = args.input
    json_file = args.output
    MAX_SENTENCES_TO_PROCESS = args.max_sentences if args.max_sentences > 0 else None
    
    # 验证输入文件是否存在
    if not os.path.exists(input_file):
        print(f"❌ 错误: 输入文件不存在: {input_file}")
        return
    
    print(f"📄 输入文件: {input_file}")
    print(f"💾 输出文件: {json_file}")
    print(f"🔢 最大处理句子数: {'全部' if MAX_SENTENCES_TO_PROCESS is None else MAX_SENTENCES_TO_PROCESS}")
    print("-" * 80)
    
    # 读取输入文件
    try:
        with open(input_file, "r", encoding='utf-8') as f:
            pp_content = f.read()
    except Exception as e:
        print(f"❌ 读取输入文件失败: {e}")
        return
    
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
        print("错误: 没有成功获取任何embedding")
        return
    
    print(f"成功获取 {len(embeddings)} 个chunk的embedding")
    
    # 转换为numpy数组
    embeddings = np.array(embeddings)
    
    # 2. 计算相似度矩阵（使用余弦距离）
    print("正在计算相似度矩阵...")
    # 使用余弦距离：1 - 余弦相似度
    distance_matrix = cosine_distances(embeddings)
    
    # 3. 进行层次聚类
    print("正在进行层次聚类...")
    # 使用ward连接方法，基于距离矩阵
    linkage_matrix = linkage(squareform(distance_matrix), method='ward')
    
    # 根据metadata和相似度确定聚类数量（可以根据需要调整）
    # 这里使用一个简单的启发式方法：根据metadata的层次结构
    # 如果metadata相同，倾向于聚在一起
    n_clusters = None
    # 可以根据metadata的多样性来设置聚类数
    unique_metadata = set()
    for chunk in valid_chunks:
        metadata_str = str(sorted(chunk.metadata.items()))
        unique_metadata.add(metadata_str)
    
    # 设置聚类数：至少为metadata种类数，最多为chunk数的一半
    suggested_clusters = max(len(unique_metadata), len(valid_chunks) // 10)
    n_clusters = min(suggested_clusters, len(valid_chunks))
    
    # 获取聚类标签
    # cluster_labels = fcluster(linkage_matrix, n_clusters, criterion='maxclust')
    cluster_labels = fcluster(linkage_matrix, 0.55, criterion='distance')
    
    # 4. 输出聚类结果
    print(f"\n聚类完成，共 {n_clusters} 个聚类")
    print("="*100)
    
    # 按聚类分组显示
    clusters_dict = {}
    for idx, label in enumerate(cluster_labels):
        if label not in clusters_dict:
            clusters_dict[label] = []
        clusters_dict[label].append(idx)
    
    for cluster_id in sorted(clusters_dict.keys()):
        print(f"\n聚类 {cluster_id} (包含 {len(clusters_dict[cluster_id])} 个chunks):")
        print("-"*100)
        for chunk_idx in clusters_dict[cluster_id]:
            chunk = valid_chunks[chunk_idx]
            print(f"\n[Chunk {chunk_idx}]")
            print(f"Metadata: {chunk.metadata}")
            print(f"Content: {chunk.page_content[:200]}...")  # 只显示前200个字符
            print("-"*50)
    
    # 5. 可选：绘制树状图
    try:
        # 从输入文件名中提取后缀（不含路径和扩展名）
        input_basename = os.path.splitext(os.path.basename(input_file))[0]
        dendrogram_filename = f'chunk_clustering_dendrogram_{input_basename}.png'
        
        plt.figure(figsize=(15, 8))
        dendrogram(linkage_matrix, labels=[f"Chunk{i}" for i in range(len(valid_chunks))])
        plt.title('Chunk Hierarchical Clustering ')
        plt.xlabel('Chunk index')
        plt.ylabel('Distance')
        plt.xticks(rotation=90)
        plt.tight_layout()
        plt.savefig(dendrogram_filename, dpi=150, bbox_inches='tight')
        print(f"\n树状图已保存为: {dendrogram_filename}")
    except Exception as e:
        print(f"警告: 无法绘制树状图: {e}")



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
    except Exception as e:
        print(f"警告: 加载知识库失败: {e}，使用空知识库")
        kb = {}
        domain = 'GDPR'
    
    # 创建 args 对象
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
    
    # 遍历所有聚类，判断每个句子是否符合GDPR要求
    print("\n开始遍历聚类并判断句子是否符合GDPR要求...")
    print("="*100)



    # 用于存储所有结果的数据结构
    results_data = {
        "total_clusters": len(clusters_dict),
        "total_chunks": len(valid_chunks),
        "total_sentences": 0,
        "max_sentences_limit": MAX_SENTENCES_TO_PROCESS,
        "clusters": []
    }
    
    # 全局句子计数器（用于页面显示的顺序）
    global_sentence_counter = 0
    
    # 是否达到处理上限
    reached_limit = False
    
    # 按chunk索引顺序处理，以保持原始顺序
    # 首先收集所有chunk及其所属聚类
    all_chunks_with_cluster = []
    for cluster_id in sorted(clusters_dict.keys()):
        for chunk_idx in clusters_dict[cluster_id]:
            all_chunks_with_cluster.append({
                "cluster_id": cluster_id,
                "chunk_idx": chunk_idx
            })
    
    # 按chunk_idx排序，保持原始顺序
    all_chunks_with_cluster.sort(key=lambda x: x['chunk_idx'])
    
    # 用于跟踪每个聚类的处理状态
    cluster_results_map = {}
    for cluster_id in sorted(clusters_dict.keys()):
        cluster_results_map[cluster_id] = {
            "cluster_id": cluster_id,
            "chunk_count": len(clusters_dict[cluster_id]),
            "chunks": []
        }

    # 计算总句子数（用于进度条）
    total_sentences_count = 0
    for chunk_info in all_chunks_with_cluster:
        chunk_idx = chunk_info['chunk_idx']
        chunk = valid_chunks[chunk_idx]
        chunk_content = chunk.page_content
        sentences = split_sentences(chunk_content)
        total_sentences_count += len([s for s in sentences if s.strip()])
    
    # 如果设置了上限，使用上限作为总数
    if MAX_SENTENCES_TO_PROCESS is not None and MAX_SENTENCES_TO_PROCESS > 0:
        total_sentences_count = min(total_sentences_count, MAX_SENTENCES_TO_PROCESS)
    
    # 按chunk顺序处理，使用进度条
    with tqdm(total=total_sentences_count, desc="处理句子", unit="句", ncols=100) as pbar:
        for chunk_info in all_chunks_with_cluster:
            # 在chunk循环开始处检查是否达到上限
            if reached_limit:
                pbar.set_description("已停止")
                break
            
            cluster_id = chunk_info['cluster_id']
            chunk_idx = chunk_info['chunk_idx']
            
            # 获取该聚类的所有chunks（用于上下文）
            cluster_chunk_indices = clusters_dict[cluster_id]
            cluster_chunks = [valid_chunks[idx] for idx in cluster_chunk_indices]
            cluster_context = '\n'.join([chunk.page_content for chunk in cluster_chunks])
            
            chunk = valid_chunks[chunk_idx]
            chunk_content = chunk.page_content
            
            # 分割成句子
            sentences = split_sentences(chunk_content)
            
            # 存储当前chunk的结果
            chunk_result = {
                "chunk_idx": chunk_idx,
                "metadata": chunk.metadata,
                "content": chunk_content,
                "sentences": []
            }
            
            for sentence_idx, sentence in enumerate(sentences):
                if not sentence.strip():
                    continue
                
                # 检查是否达到处理上限（在增加计数器之前检查）
                if MAX_SENTENCES_TO_PROCESS is not None and MAX_SENTENCES_TO_PROCESS > 0:
                    if global_sentence_counter >= MAX_SENTENCES_TO_PROCESS:
                        reached_limit = True
                        pbar.set_description("已达到上限")
                        break
                
                # 只有在未达到上限时才增加计数器和处理句子
                if reached_limit:
                    break
                
                global_sentence_counter += 1
                
                try:
                    # 3. 利用整个聚类chunks和抽取的句子作为agent的输入
                    # event_text = f"Full Text:\n{cluster_context}\n\nSentence to be judged:\n{sentence}"
                    full_text = cluster_context
                    sentence_text = sentence
                    # 4. 判断该句是否满足GDPR的要求
                    decision = agents.action(full_text, sentence_text)
                    # decision = agents.action(event_text)
                    
                    # 更新进度条
                    decision_text = decision.get('decision', 'N/A')
                    pbar.set_postfix({
                        "当前": f"Cluster {cluster_id}",
                        "decision": decision_text[:20] if len(decision_text) > 20 else decision_text
                    })
                    
                    # 保存结果
                    sentence_result = {
                        "global_index": global_sentence_counter,  # 全局索引，用于页面显示顺序
                        "sentence_idx": sentence_idx + 1,  # chunk内的句子索引
                        "sentence": sentence,
                        "decision": decision.get('decision', 'N/A'),
                        "decision_response": decision.get('decision_response', 'N/A'),
                        "filtered_laws_coarse": decision.get('filtered_laws_coarse', []),
                        "filtered_laws": decision.get('filtered_laws', []),
                        "suggested_revisions": decision.get('suggested_revisions', 'N/A')
                    }
                    chunk_result["sentences"].append(sentence_result)
                    results_data["total_sentences"] += 1
                    
                except Exception as e:
                    # 更新进度条显示错误
                    pbar.set_postfix({"状态": f"错误: {str(e)[:20]}"})
                    # 保存错误信息
                    sentence_result = {
                        "global_index": global_sentence_counter,
                        "sentence_idx": sentence_idx + 1,
                        "sentence": sentence,
                        "error": str(e),
                        "decision": "N/A",
                        "decision_response": "N/A",
                        "filtered_laws_coarse": [],
                        "filtered_laws": [],
                        "suggested_revisions": 'N/A'
                    }
                    chunk_result["sentences"].append(sentence_result)
                    results_data["total_sentences"] += 1
                
                # 更新进度条
                pbar.update(1)
                
                # 检查是否达到上限
                if reached_limit:
                    break
            
            # 将chunk结果添加到对应的聚类中（即使没有处理完所有句子）
            if chunk_result["sentences"]:  # 只有当chunk中有句子结果时才添加
                cluster_results_map[cluster_id]["chunks"].append(chunk_result)
            
            # 检查是否达到上限，如果达到则跳出chunk循环
            if reached_limit:
                break
    
    # 将聚类结果按cluster_id排序后添加到results_data
    for cluster_id in sorted(cluster_results_map.keys()):
        cluster_result = cluster_results_map[cluster_id]
        # 对每个聚类的chunks按chunk_idx排序，保持顺序
        cluster_result["chunks"].sort(key=lambda x: x['chunk_idx'])
        results_data["clusters"].append(cluster_result)
    
    print("\n所有聚类处理完成！")
    print(f"总共处理了 {len(results_data['clusters'])} 个聚类，{results_data['total_sentences']} 个句子")
    
    # 生成扁平化的句子列表（按顺序排列，方便页面展示）
    # 按照chunk顺序和句子顺序排列，确保与原始顺序一致
    sentences_list = []
    for cluster in sorted(results_data['clusters'], key=lambda x: x['cluster_id']):
        # 对chunks按chunk_idx排序
        sorted_chunks = sorted(cluster['chunks'], key=lambda x: x['chunk_idx'])
        for chunk in sorted_chunks:
            # 对sentences按sentence_idx排序
            sorted_sentences = sorted(chunk['sentences'], key=lambda x: x['sentence_idx'])
            for sentence in sorted_sentences:
                sentences_list.append({
                    "global_index": sentence['global_index'],
                    "cluster_id": cluster['cluster_id'],
                    "chunk_idx": chunk['chunk_idx'],
                    "sentence_idx": sentence['sentence_idx'],
                    "sentence": sentence['sentence'],
                    "decision": sentence.get('decision', 'N/A'),
                    "decision_response": sentence.get('decision_response', 'N/A'),
                    "filtered_laws_coarse": sentence.get('filtered_laws_coarse', []),
                    "filtered_laws": sentence.get('filtered_laws', []),
                    "suggested_revisions": sentence.get('suggested_revisions', 'N/A'),
                    "error": sentence.get('error', None)
                })
    
    # 按global_index排序（这应该已经是按顺序的，但为了确保）
    sentences_list.sort(key=lambda x: x['global_index'])
    
    # 添加到结果数据中
    results_data['sentences_list'] = sentences_list
    
    # 保存结果为JSON
    try:
        # 转换所有numpy类型为Python原生类型
        results_data_converted = convert_to_native_types(results_data)
        
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(results_data_converted, f, ensure_ascii=False, indent=2)
        print(f"\n✅ JSON数据已保存: {json_file}")
        print(f"   文件路径: {os.path.abspath(json_file)}")
        print(f"   包含 {len(sentences_list)} 个句子的分析结果")
        print(f"\n💡 提示：JSON文件包含两种数据结构：")
        print(f"   1. 'clusters': 按聚类组织的完整数据（包含chunk和metadata信息）")
        print(f"   2. 'sentences_list': 扁平化的句子列表（按顺序排列，适合页面展示）")
    except Exception as e:
        print(f"\n❌ 保存JSON数据失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()

