#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
根据 gdpr_analysis_results.json 生成 HTML 报告页面
左侧：有序展示 chunk 内容
右侧：展示对应的分析结论
"""

import json
import os
import re


def escape_html(text, convert_newlines=True):
    """转义 HTML 特殊字符"""
    if not isinstance(text, str):
        text = str(text)
    result = (text.replace('&', '&amp;')
                .replace('<', '&lt;')
                .replace('>', '&gt;')
                .replace('"', '&quot;')
                .replace("'", '&#39;'))
    if convert_newlines:
        result = result.replace('\n', '<br>')
    return result


def get_decision_class(decision):
    """根据 decision 返回对应的 CSS 类名"""
    if not decision or decision == 'N/A':
        return 'unknown'
    
    decision_lower = str(decision).lower()
    
    # "not applicable" 视为合规
    if 'not applicable' in decision_lower or 'not related' in decision_lower:
        return 'compliant'
    elif 'yes' in decision_lower or 'compliant' in decision_lower or 'positive' in decision_lower or '符合' in decision_lower:
        return 'compliant'
    elif 'no' in decision_lower or 'non-compliant' in decision_lower or 'negative' in decision_lower or '不符合' in decision_lower:
        return 'non-compliant'
    else:
        return 'unknown'


def get_decision_text(decision):
    """获取决策的显示文本"""
    if not decision or decision == 'N/A':
        return 'N/A'
    
    decision_lower = str(decision).lower()
    
    # "not applicable" 显示为 "合规"
    if 'not applicable' in decision_lower or 'not related' in decision_lower:
        # return '合规 (Not Applicable)'
        return 'not applicable'
    
    return str(decision)


def remove_markdown_header_lines(text):
    """
    移除文本中的 markdown 标题行（包括 # 标记和标题文本）
    避免与通过 metadata 重建的标题重复
    
    参数:
        text: 输入文本
    
    返回:
        移除标题行后的文本
    """
    if not text or not isinstance(text, str):
        return text
    
    lines = text.split('\n')
    cleaned_lines = []
    
    # 匹配 markdown 标题行：行首可能有空格，然后是 1-6 个 # 符号，后面跟空格和标题文本
    header_pattern = re.compile(r'^\s*#{1,6}\s+.*')
    
    for line in lines:
        # 如果是标题行，完全跳过（不保留）
        if not header_pattern.match(line):
            # 不是标题行，保留
            cleaned_lines.append(line)
    
    return '\n'.join(cleaned_lines)


def markdown_to_html(text):
    """将 markdown 文本转换为 HTML（用于右侧面板的分析结果）"""
    if not isinstance(text, str):
        text = str(text)
    
    if not text:
        return ''
    
    # 处理可能的转义序列（如果 JSON 中的转义序列没有被正确解码）
    # 将字面量的 \n 转换为实际的换行符
    # 将字面量的 \u2019 等 Unicode 转义序列转换为实际字符
    import codecs
    try:
        # 如果文本中包含字面量的转义序列（如 \\n 或 \\u2019），尝试解码
        if '\\n' in text or '\\u' in text:
            # 使用 encode/decode 来处理转义序列
            text = text.encode().decode('unicode_escape')
    except:
        # 如果解码失败，使用原始文本
        pass
    
    # 确保换行符被正确处理
    # 先转义 HTML 特殊字符（除了我们需要的标记）
    # 但保留换行符，稍后处理
    lines = text.split('\n')
    html_lines = []
    in_list = False
    list_type = None
    consecutive_empty_lines = 0
    in_nested_ul = False  # 是否在嵌套的无序列表中
    
    for i, line in enumerate(lines):
        stripped = line.strip()
        # 计算行首的缩进（空格数）
        leading_spaces = len(line) - len(line.lstrip())
        
        # 处理有序列表 (1. 或 1) 开头)
        if stripped and re.match(r'^\d+[.)]\s+', stripped):
            # 如果之前在嵌套的无序列表中，先关闭它和之前的li
            if in_nested_ul:
                html_lines.append('</ul>')
                html_lines.append('</li>')  # 关闭之前的有序列表项
                in_nested_ul = False
            # 如果之前在有序列表中但没有嵌套ul，需要关闭之前的li
            elif in_list and list_type == 'ol':
                html_lines.append('</li>')
            
            # 如果之前是列表但类型不同，先关闭
            if in_list and list_type != 'ol':
                html_lines.append(f'</{list_type}>')
                in_list = False
                list_type = None
            
            # 如果不在列表中，开始新列表
            if not in_list:
                in_list = True
                list_type = 'ol'
                html_lines.append('<ol>')
            
            # 提取列表项内容
            list_content = re.sub(r'^\d+[.)]\s+', '', stripped)
            # 处理加粗
            list_content = process_bold(list_content)
            # 不立即关闭 <li>，等待可能出现的嵌套列表
            html_lines.append(f'<li>{list_content}')
            consecutive_empty_lines = 0
        # 处理无序列表 (- 或 * 开头)
        elif stripped and (stripped.startswith('- ') or stripped.startswith('* ') or stripped.startswith('+ ')):
            # 检查是否是嵌套在有序列表中的子列表（有缩进，且当前在有序列表中）
            if in_list and list_type == 'ol' and leading_spaces > 0:
                # 这是嵌套在有序列表项中的无序列表
                if not in_nested_ul:
                    # 在 <li> 内容后面添加嵌套的 <ul>
                    html_lines.append('<ul>')
                    in_nested_ul = True
            elif in_list and list_type != 'ul':
                # 如果之前是有序列表，先关闭当前项和嵌套的ul
                if in_nested_ul:
                    html_lines.append('</ul>')
                    html_lines.append('</li>')
                    in_nested_ul = False
                else:
                    html_lines.append('</li>')
                html_lines.append(f'</{list_type}>')
                in_list = False
                list_type = None
                # 开始新的无序列表
                in_list = True
                list_type = 'ul'
                html_lines.append('<ul>')
            elif not in_list:
                # 如果不在列表中，开始新列表
                in_list = True
                list_type = 'ul'
                html_lines.append('<ul>')
            
            # 提取列表项内容
            list_content = stripped[2:].strip()
            # 处理加粗
            list_content = process_bold(list_content)
            html_lines.append(f'<li>{list_content}</li>')
            consecutive_empty_lines = 0
        # 处理空行
        elif not stripped:
            consecutive_empty_lines += 1
            # 只有在连续多个空行（>=2）且不在列表中时，才添加 <br>
            # 如果只有一个空行且在列表中，不关闭列表（允许列表项之间有间隔）
            if not in_list:
                html_lines.append('<br>')
            # 如果连续多个空行（>=2）且在列表中，关闭列表
            elif consecutive_empty_lines >= 2:
                # 关闭嵌套的ul和当前li（如果有）
                if in_nested_ul:
                    html_lines.append('</ul>')
                    html_lines.append('</li>')
                    in_nested_ul = False
                elif in_list and list_type == 'ol':
                    html_lines.append('</li>')
                html_lines.append(f'</{list_type}>')
                in_list = False
                list_type = None
                consecutive_empty_lines = 0
        # 处理普通文本
        else:
            # 如果之前在嵌套的无序列表中，先关闭它和当前li
            if in_nested_ul:
                html_lines.append('</ul>')
                html_lines.append('</li>')
                in_nested_ul = False
            elif in_list and list_type == 'ol':
                # 如果之前在有序列表中，关闭当前li
                html_lines.append('</li>')
            
            # 如果之前在列表中，关闭列表
            if in_list:
                html_lines.append(f'</{list_type}>')
                in_list = False
                list_type = None
            consecutive_empty_lines = 0
            # 处理加粗和转义
            processed_line = process_bold(stripped)
            # 检查上一行是否是普通文本段落，如果是，用 <br> 连接（保留换行）
            if html_lines and html_lines[-1].startswith('<p>') and html_lines[-1].endswith('</p>') and html_lines[-1] != '<p></p>':
                # 上一行是段落，当前行也是普通文本，用 <br> 连接在同一段落中
                # 这样可以保留段落内的换行符显示
                last_line = html_lines[-1]
                html_lines[-1] = last_line[:-4] + f'<br>{processed_line}</p>'
            else:
                html_lines.append(f'<p>{processed_line}</p>')
    
    # 关闭未关闭的列表
    if in_nested_ul:
        html_lines.append('</ul>')
        html_lines.append('</li>')
    elif in_list and list_type == 'ol':
        html_lines.append('</li>')
    if in_list:
        html_lines.append(f'</{list_type}>')
    
    return '\n'.join(html_lines)


def process_bold(text):
    """处理 markdown 加粗语法 **text** 和转义 HTML"""
    if not isinstance(text, str):
        text = str(text)
    
    # 先转义 HTML 特殊字符
    text = (text.replace('&', '&amp;')
                .replace('<', '&lt;')
                .replace('>', '&gt;')
                .replace('"', '&quot;')
                .replace("'", '&#39;'))
    
    # 处理加粗 **text**
    text = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', text)
    
    return text


def parse_decision_response(decision_response):
    """
    解析 decision_response 字段
    返回一个字典，包含 'result' 和 'steps' 两个字段
    - result: 分析结果（Choice 和 Suggested Revisions）
    - steps: 分析步骤（Choice 之前的内容）
    """
    # 处理 None 值
    if decision_response is None:
        return {'result': 'N/A', 'steps': None}
    
    if decision_response == 'N/A':
        return {'result': 'N/A', 'steps': None}
    
    if not isinstance(decision_response, str):
        decision_response = str(decision_response)
    
    # 尝试解析为 JSON
    try:
        # 清理可能的 markdown 代码块标记
        cleaned_response = decision_response.strip()
        if cleaned_response.startswith('```json'):
            cleaned_response = cleaned_response.replace('```json', '').replace('```', '').strip()
        elif cleaned_response.startswith('```'):
            cleaned_response = cleaned_response.replace('```', '').strip()
        
        # 解析 JSON
        # 注意：如果 decision_response 是从 JSON 文件中读取的字符串，
        # 其中的 \n 等转义序列可能已经被解码，也可能还是字面量
        # 先尝试直接解析
        try:
            response_json = json.loads(cleaned_response)
        except json.JSONDecodeError:
            # 如果失败，尝试处理可能的转义序列
            # 将字面量的 \n 等转换为真正的字符
            import codecs
            try:
                # 尝试解码 unicode 转义序列
                cleaned_response = cleaned_response.encode('latin-1').decode('unicode_escape')
                response_json = json.loads(cleaned_response)
            except:
                # 如果还是失败，抛出原始异常
                raise
        
        # 提取字段并组成文本（key 使用 markdown 加粗语法）
        # 即使值为 None 也显示
        parts = []
        
        if 'decision' in response_json:
            decision_value = response_json['decision'] if response_json['decision'] is not None else 'None'
            parts.append(f"**Decision:** {decision_value}")
        
        if 'reason' in response_json:
            reason_value = response_json['reason'] if response_json['reason'] is not None else 'None'
            parts.append(f"**Reason:** {reason_value}")
        
        if 'suggested_revisions' in response_json:
            revisions_value = response_json['suggested_revisions'] if response_json['suggested_revisions'] is not None else 'None'
            parts.append(f"**Suggested Revisions:** {revisions_value}")
        
        # 如果成功提取了字段，返回结果（JSON格式没有分析步骤）
        if parts:
            return {'result': '\n\n'.join(parts), 'steps': None}
        else:
            # 如果 JSON 中没有有效字段，返回原文本作为结果
            return {'result': decision_response, 'steps': None}
            
    except (json.JSONDecodeError, ValueError, TypeError, Exception):
        # 如果不是有效的 JSON，检查是否包含 "Choice:"
        # 根据 "Choice:" 分成分析步骤和分析结果两部分
        if 'Choice:' in decision_response or 'choice:' in decision_response.lower():
            # 查找 "Choice:" 的位置（不区分大小写）
            choice_pattern = re.compile(r'Choice:', re.IGNORECASE)
            match = choice_pattern.search(decision_response)
            
            if match:
                # 分割成两部分
                analysis_steps = decision_response[:match.start()].strip()  # Choice: 之前的内容（分析步骤）
                analysis_result = decision_response[match.start():].strip()  # Choice: 及之后的内容（分析结果）
                
                # 移除 Choice 行中的加粗符号 (****)
                lines = analysis_result.split('\n')
                cleaned_lines = []
                for line in lines:
                    # 如果这一行包含 "Choice:"，移除所有的 ** 符号
                    if 'Choice:' in line or 'choice:' in line.lower():
                        # 移除所有的 ** 符号（markdown 加粗语法）
                        cleaned_line = line.replace('**', '')
                        cleaned_lines.append(cleaned_line)
                    else:
                        cleaned_lines.append(line)
                analysis_result = '\n'.join(cleaned_lines)
                
                # 返回分离的结果和步骤
                return {
                    'result': analysis_result if analysis_result else 'N/A',
                    'steps': analysis_steps if analysis_steps else None
                }
        
        # 如果不包含 "Choice:"，返回原文本作为结果
        return {'result': decision_response, 'steps': None}


def generate_html_report(json_file='gdpr_analysis_results.json', output_file='gdpr_analysis_report.html'):
    """生成 HTML 报告"""
    
    # 读取 JSON 数据
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        print(f"❌ 读取 JSON 文件失败: {e}")
        return None
    
    # 收集所有 chunk 和句子，按顺序排列
    all_chunks = []
    for cluster in data.get('clusters', []):
        for chunk in cluster.get('chunks', []):
            # 按 chunk_idx 排序
            all_chunks.append({
                'cluster_id': cluster['cluster_id'],
                'chunk_idx': chunk['chunk_idx'],
                'metadata': chunk.get('metadata', {}),
                'content': chunk.get('content', ''),
                'sentences': chunk.get('sentences', [])
            })
    
    # 按 chunk_idx 排序
    all_chunks.sort(key=lambda x: x['chunk_idx'])
    
    # 统计信息
    total_chunks = len(all_chunks)
    total_sentences = data.get('total_sentences', 0)
    
    # 统计审核结果
    compliant_count = 0
    non_compliant_count = 0
    
    for chunk in all_chunks:
        sentences = chunk.get('sentences', [])
        for sentence in sentences:
            if not sentence.get('error'):
                decision = sentence.get('decision', 'N/A')
                decision_class = get_decision_class(decision)
                if decision_class == 'compliant':
                    compliant_count += 1
                elif decision_class == 'non-compliant':
                    non_compliant_count += 1
    
    # 生成 HTML
    html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>GDPR合规性分析报告</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: #f5f5f5;
            overflow-x: hidden;
        }}
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            position: sticky;
            top: 0;
            z-index: 100;
        }}
        .header h1 {{
            margin-bottom: 15px;
        }}
        .summary {{
            display: flex;
            gap: 20px;
            flex-wrap: wrap;
        }}
        .summary-card {{
            background: rgba(255,255,255,0.2);
            padding: 15px 25px;
            border-radius: 8px;
            text-align: center;
        }}
        .summary-card h3 {{
            font-size: 2em;
            margin-bottom: 5px;
        }}
        .summary-card p {{
            font-size: 0.9em;
            opacity: 0.9;
        }}
        .main-container {{
            display: flex;
            min-height: calc(100vh - 150px);
        }}
        .left-panel, .right-panel {{
            overflow-y: auto;
            padding: 20px;
            height: calc(100vh - 150px);
        }}
        .left-panel {{
            width: 50%;
            border-right: 2px solid #ddd;
            background: white;
        }}
        .right-panel {{
            width: 50%;
            background: #fafafa;
        }}
        .chunk-item {{
            display: none; /* 隐藏chunk分块 */
        }}
        .chunk-header {{
            display: none; /* 隐藏chunk header */
        }}
        .chunk-content {{
            /* 不再需要单独的chunk-content样式 */
        }}
        #merged_content {{
            background: white;
            padding: 20px;
            border-radius: 5px;
        }}
        .metadata {{
            display: none; /* 隐藏元数据 */
        }}
        .markdown-content {{
            color: #333;
            line-height: 1.8;
            font-size: 0.95em;
        }}
        .markdown-content h1, .markdown-content h2, .markdown-content h3, .markdown-content h4 {{
            margin-top: 20px;
            margin-bottom: 10px;
            font-weight: bold;
        }}
        .markdown-content h1 {{
            font-size: 1.8em;
            border-bottom: 2px solid #667eea;
            padding-bottom: 5px;
        }}
        .markdown-content h2 {{
            font-size: 1.5em;
            border-bottom: 1px solid #ddd;
            padding-bottom: 3px;
        }}
        .markdown-content h3 {{
            font-size: 1.2em;
        }}
        .markdown-content h4 {{
            font-size: 1.1em;
        }}
        .markdown-content p {{
            margin-bottom: 10px;
        }}
        .markdown-content ul, .markdown-content ol {{
            margin-left: 20px;
            margin-bottom: 10px;
        }}
        .markdown-content ol {{
            list-style: none; /* 隐藏有序列表的序号 */
        }}
        .markdown-content li {{
            margin-bottom: 5px;
            word-wrap: break-word;
            word-break: break-word;
            white-space: normal;
        }}
        .markdown-content table {{
            border-collapse: collapse;
            width: 100%;
            margin: 15px 0;
        }}
        .markdown-content table th, .markdown-content table td {{
            border: 1px solid #ddd;
            padding: 8px;
            text-align: left;
        }}
        .markdown-content table th {{
            background-color: #f5f5f5;
            font-weight: bold;
        }}
        .markdown-content code {{
            background: #f5f5f5;
            padding: 2px 6px;
            border-radius: 3px;
            font-family: 'Courier New', monospace;
            font-size: 0.9em;
        }}
        .markdown-content pre {{
            background: #f5f5f5;
            padding: 10px;
            border-radius: 5px;
            overflow-x: auto;
            margin: 10px 0;
        }}
        .markdown-content blockquote {{
            border-left: 4px solid #667eea;
            padding-left: 15px;
            margin: 10px 0;
            color: #666;
        }}
        .sentence-item {{
            display: inline;
            cursor: pointer;
            transition: all 0.3s;
            padding: 2px 4px;
            border-radius: 3px;
            background: transparent;
            border-bottom: 2px solid transparent;
        }}
        .sentence-item:hover {{
            background: rgba(102, 126, 234, 0.1);
            border-bottom-color: #667eea;
        }}
        .sentence-item.highlighted {{
            background: #fff3cd;
            border-bottom-color: #ffc107;
            box-shadow: 0 2px 4px rgba(255,193,7,0.3);
        }}
        /* Negative/Non-compliant 内容高亮 */
        .sentence-item.negative-highlight {{
            background: rgba(244, 67, 54, 0.15) !important;
            border-left: 3px solid #f44336;
            padding-left: 4px;
            border-radius: 3px;
        }}
        .sentence-item.negative-highlight:hover {{
            background: rgba(244, 67, 54, 0.25) !important;
            border-left-color: #d32f2f;
        }}
        .sentence-item.negative-highlight.highlighted {{
            background: #ffebee !important;
            border-left-color: #f44336;
            border-bottom-color: #f44336;
            box-shadow: 0 2px 8px rgba(244, 67, 54, 0.4);
        }}
        /* 合并列表区域的样式 */
        .sentence-item[style*="display: block"] {{
            padding: 8px 12px;
            margin: 5px 0;
            border: 2px solid transparent;
            border-radius: 5px;
            background: rgba(102, 126, 234, 0.05);
        }}
        .sentence-item[style*="display: block"]:hover {{
            background: rgba(102, 126, 234, 0.15);
            border-color: #667eea;
        }}
        .sentence-item[style*="display: block"].highlighted {{
            background: #fff3cd;
            border-color: #ffc107;
            box-shadow: 0 4px 8px rgba(255,193,7,0.3);
        }}
        /* 合并列表区域的 negative 样式 */
        .sentence-item[style*="display: block"].negative-highlight {{
            background: rgba(244, 67, 54, 0.1) !important;
            border-left: 4px solid #f44336;
            border-color: #f44336;
        }}
        .sentence-item[style*="display: block"].negative-highlight:hover {{
            background: rgba(244, 67, 54, 0.2) !important;
            border-color: #d32f2f;
        }}
        .sentence-item[style*="display: block"].negative-highlight.highlighted {{
            background: #ffebee !important;
            border-color: #f44336;
            box-shadow: 0 4px 12px rgba(244, 67, 54, 0.4);
        }}
        .sentence-text {{
            color: #333;
            line-height: 1.6;
            margin-bottom: 8px;
        }}
        .result-item {{
            margin-bottom: 20px;
            padding: 15px;
            border-radius: 8px;
            background: white;
            border: 2px solid transparent;
            transition: all 0.3s;
            display: none;
        }}
        .result-item.active {{
            display: block;
            border-color: #ffc107;
            box-shadow: 0 4px 12px rgba(255,193,7,0.2);
            animation: slideIn 0.3s ease-out;
        }}
        @keyframes slideIn {{
            from {{
                opacity: 0;
                transform: translateY(-10px);
            }}
            to {{
                opacity: 1;
                transform: translateY(0);
            }}
        }}
        .decision {{
            display: inline-block;
            padding: 6px 15px;
            border-radius: 20px;
            font-weight: bold;
            margin-bottom: 10px;
        }}
        .decision.compliant {{
            background: #4caf50;
            color: white;
        }}
        .decision.non-compliant {{
            background: #f44336;
            color: white;
        }}
        .decision.unknown {{
            background: #ff9800;
            color: white;
        }}
        .decision-info {{
            margin-top: 15px;
            padding: 12px;
            background: #e3f2fd;
            border-radius: 5px;
            border-left: 4px solid #2196f3;
        }}
        .laws {{
            margin-top: 15px;
            padding: 12px;
            background: #fff3e0;
            border-radius: 5px;
            border-left: 4px solid #ff9800;
        }}
        .laws-header {{
            cursor: pointer;
            user-select: none;
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        .laws-header:hover {{
            opacity: 0.8;
        }}
        .laws-toggle {{
            display: inline-block;
            transition: transform 0.3s ease;
            font-size: 0.9em;
        }}
        .laws-toggle.expanded {{
            transform: rotate(90deg);
        }}
        .laws-content {{
            max-height: 0;
            overflow: hidden;
            transition: max-height 0.3s ease;
            margin-top: 10px;
        }}
        .laws-content.expanded {{
            max-height: 5000px;
        }}
        .laws ul {{
            margin-left: 20px;
            margin-top: 8px;
        }}
        .laws li {{
            margin-bottom: 5px;
            font-size: 0.9em;
        }}
        .analysis-steps {{
            margin-top: 15px;
            padding: 12px;
            background: #f5f5f5;
            border-radius: 5px;
            border-left: 4px solid #9e9e9e;
        }}
        .analysis-steps-header {{
            cursor: pointer;
            user-select: none;
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        .analysis-steps-header:hover {{
            opacity: 0.8;
        }}
        .analysis-steps-toggle {{
            display: inline-block;
            transition: transform 0.3s ease;
            font-size: 0.9em;
        }}
        .analysis-steps-toggle.expanded {{
            transform: rotate(90deg);
        }}
        .analysis-steps-content {{
            max-height: 0;
            overflow: hidden;
            transition: max-height 0.3s ease;
            margin-top: 10px;
        }}
        .analysis-steps-content.expanded {{
            max-height: 5000px;
        }}
        .error {{
            color: #f44336;
            padding: 12px;
            background: #ffebee;
            border-radius: 5px;
            border-left: 4px solid #f44336;
        }}
        .empty-state {{
            text-align: center;
            padding: 60px 20px;
            color: #999;
        }}
        .empty-state-icon {{
            font-size: 4em;
            margin-bottom: 20px;
        }}
        ::-webkit-scrollbar {{
            width: 8px;
        }}
        ::-webkit-scrollbar-track {{
            background: #f1f1f1;
        }}
        ::-webkit-scrollbar-thumb {{
            background: #888;
            border-radius: 4px;
        }}
        ::-webkit-scrollbar-thumb:hover {{
            background: #555;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>📊 GDPR合规性分析报告</h1>
        <div class="summary">
            <div class="summary-card">
                <h3>{total_chunks}</h3>
                <p>文本块数量</p>
            </div>
            <div class="summary-card">
                <h3>{total_sentences}</h3>
                <p>分析句子数</p>
            </div>
            <div class="summary-card" style="background: rgba(76, 175, 80, 0.2);">
                <h3>{compliant_count}</h3>
                <p>合规 (Compliant)</p>
            </div>
            <div class="summary-card" style="background: rgba(244, 67, 54, 0.2);">
                <h3>{non_compliant_count}</h3>
                <p>不合规 (Non-compliant)</p>
            </div>
        </div>
    </div>
    
    <div class="main-container">
        <!-- 左侧：原文 -->
        <div class="left-panel">
"""
    
    # 生成左侧内容 - 合并所有chunk，不分块显示
    sentence_counter = 0
    last_metadata = {}  # 记录上一个chunk的metadata，用于去重
    
    # 收集所有chunk的内容，合并为完整的markdown
    all_markdown_parts = []
    all_sentences_map = {}  # 映射：句子文本 -> (sentence_id, sentence_data)
    
    for chunk in all_chunks:
        chunk_idx = chunk['chunk_idx']
        metadata = chunk.get('metadata', {})
        # 获取原始 content，并移除其中的 markdown 标题行，避免与 metadata 重建的标题重复
        content = chunk.get('content', '')
        # 移除 content 中的 markdown 标题行（包括 # 标记和标题文本）
        content = remove_markdown_header_lines(content)
        sentences = chunk.get('sentences', [])
        
        # 根据metadata重建markdown层级结构
        # 只显示与上一个chunk不同的层级信息
        chunk_markdown = []
        
        # 添加标题（按层级顺序，只显示变化的部分）
        if 'Title' in metadata and metadata['Title']:
            if metadata['Title'] != last_metadata.get('Title'):
                chunk_markdown.append(f"# {metadata['Title']}")
        
        if 'Header 1' in metadata and metadata['Header 1']:
            if metadata['Header 1'] != last_metadata.get('Header 1'):
                chunk_markdown.append(f"## {metadata['Header 1']}")
        
        if 'Header 2' in metadata and metadata['Header 2']:
            if metadata['Header 2'] != last_metadata.get('Header 2'):
                chunk_markdown.append(f"### {metadata['Header 2']}")
        
        if 'Header 3' in metadata and metadata['Header 3']:
            if metadata['Header 3'] != last_metadata.get('Header 3'):
                chunk_markdown.append(f"#### {metadata['Header 3']}")
        
        # 添加内容（已移除 markdown 标题行）
        if content:
            chunk_markdown.append(content)
        
        # 记录句子映射
        for sentence in sentences:
            sentence_counter += 1
            sentence_id = f"sentence_{sentence_counter}"
            sentence_text = sentence.get('sentence', '')
            if sentence_text:
                all_sentences_map[sentence_text] = (sentence_id, sentence)
        
        # 合并到总内容
        if chunk_markdown:
            all_markdown_parts.append('\n'.join(chunk_markdown))
        
        # 更新last_metadata
        last_metadata = metadata.copy()
    
    # 合并所有markdown内容
    full_markdown = '\n\n'.join(all_markdown_parts)
    
    # 转换为HTML
    lines = full_markdown.split('\n')
    html_lines = []
    in_table = False
    table_rows = []
    current_para = []
    
    # 第一步：转换markdown结构为HTML
    for i, line in enumerate(lines):
        stripped = line.strip()
        original_line = line  # 保留原始行（用于检查缩进）
        
        # 处理表格
        if '|' in stripped and stripped.startswith('|'):
            if not in_table:
                in_table = True
                table_rows = []
                is_first_row = True  # 标记第一行作为表头
            # 跳过分隔行
            if '---' in stripped or '===' in stripped:
                is_first_row = False  # 分隔行后不再是表头
                continue
            cells = [cell.strip() for cell in stripped.split('|')[1:-1]]
            if cells:
                table_rows.append((cells, is_first_row))
                is_first_row = False  # 第一行后不再是表头
            continue
        elif in_table:
            # 表格结束
            if table_rows:
                html_lines.append('<table>')
                for row, is_header in table_rows:
                    if is_header:
                        # 第一行作为表头
                        html_lines.append('<tr>' + ''.join([f'<th>{escape_html(cell)}</th>' for cell in row]) + '</tr>')
                    else:
                        html_lines.append('<tr>' + ''.join([f'<td>{escape_html(cell)}</td>' for cell in row]) + '</tr>')
                html_lines.append('</table>')
            table_rows = []
            in_table = False
        
        # 处理标题（必须在行首，保留层级）
        if stripped.startswith('####'):
            if current_para:
                html_lines.append('<p>' + ' '.join(current_para) + '</p>')
                current_para = []
            html_lines.append(f'<h4>{escape_html(stripped[4:].strip())}</h4>')
        elif stripped.startswith('###'):
            if current_para:
                html_lines.append('<p>' + ' '.join(current_para) + '</p>')
                current_para = []
            html_lines.append(f'<h3>{escape_html(stripped[3:].strip())}</h3>')
        elif stripped.startswith('##'):
            if current_para:
                html_lines.append('<p>' + ' '.join(current_para) + '</p>')
                current_para = []
            html_lines.append(f'<h2>{escape_html(stripped[2:].strip())}</h2>')
        elif stripped.startswith('#'):
            if current_para:
                html_lines.append('<p>' + ' '.join(current_para) + '</p>')
                current_para = []
            html_lines.append(f'<h1>{escape_html(stripped[1:].strip())}</h1>')
        # 处理无序列表 - 作为普通文本显示
        elif stripped.startswith('- ') or stripped.startswith('* ') or stripped.startswith('+ '):
            if current_para:
                html_lines.append('<p>' + ' '.join(current_para) + '</p>')
                current_para = []
            # 将列表项作为普通文本显示（保留列表标记）
            html_lines.append(f'<p>{escape_html(stripped)}</p>')
        # 处理有序列表 - 作为普通文本显示
        elif stripped and re.match(r'^\d+[.)]\s+', stripped):
            if current_para:
                html_lines.append('<p>' + ' '.join(current_para) + '</p>')
                current_para = []
            # 将列表项作为普通文本显示（保留序号）
            html_lines.append(f'<p>{escape_html(stripped)}</p>')
        # 处理空行
        elif not stripped:
            if current_para:
                html_lines.append('<p>' + ' '.join(current_para) + '</p>')
                current_para = []
            html_lines.append('<br>')
        # 普通文本
        else:
            current_para.append(escape_html(stripped))
    
    # 处理最后的段落
    if current_para:
        html_lines.append('<p>' + ' '.join(current_para) + '</p>')
    if in_table and table_rows:
        html_lines.append('<table>')
        for row, is_header in table_rows:
            if is_header:
                # 第一行作为表头
                html_lines.append('<tr>' + ''.join([f'<th>{escape_html(cell)}</th>' for cell in row]) + '</tr>')
            else:
                html_lines.append('<tr>' + ''.join([f'<td>{escape_html(cell)}</td>' for cell in row]) + '</tr>')
        html_lines.append('</table>')
    
    markdown_html = '\n'.join(html_lines)
    
    # 第二步：在HTML中标记可点击的句子
    # 按句子长度从长到短排序，避免短句子被长句子包含
    sorted_sentences = sorted(all_sentences_map.items(), key=lambda x: len(x[0]), reverse=True)
    
    def find_table_positions(html):
        """找到所有表格的位置范围，返回 [(start, end), ...]"""
        table_positions = []
        pattern = r'<table>.*?</table>'
        for match in re.finditer(pattern, html, re.DOTALL):
            table_positions.append((match.start(), match.end()))
        return table_positions
    
    def is_in_table(pos, table_positions):
        """检查位置是否在表格内"""
        for start, end in table_positions:
            if start <= pos < end:
                return True
        return False
    
    def find_and_replace_sentence(html, sentence_text, sentence_id, sentence_data=None):
        """在HTML中查找并替换句子文本为可点击元素，支持列表项和跨段落匹配"""
        if not sentence_text:
            return html, False
        
        # 检查是否为 negative/non-compliant
        is_negative = False
        if sentence_data:
            decision = sentence_data.get('decision', 'N/A')
            decision_class = get_decision_class(decision)
            is_negative = (decision_class == 'non-compliant')
        
        # 根据是否为 negative 添加 CSS 类
        negative_class = ' negative-highlight' if is_negative else ''
        
        # 检查句子是否是表格（包含表格标记）
        if '|' in sentence_text and sentence_text.strip().startswith('|'):
            # 这是表格句子，需要特殊处理
            # 提取 markdown 表格的单元格内容（去除 | 和分隔行）
            def extract_markdown_table_cells(markdown_table):
                """从 markdown 表格中提取所有单元格内容"""
                lines = markdown_table.strip().split('\n')
                cells = []
                for line in lines:
                    line = line.strip()
                    # 跳过分隔行
                    if '---' in line or '===' in line or not line.startswith('|'):
                        continue
                    # 提取单元格（去除首尾的 |）
                    if line.startswith('|') and line.endswith('|'):
                        row_cells = [cell.strip() for cell in line[1:-1].split('|')]
                        cells.extend(row_cells)
                return cells
            
            def extract_html_table_cells(table_html):
                """从 HTML 表格中提取所有单元格内容"""
                # 提取所有 th 和 td 标签中的内容
                cells = []
                # 匹配 <th>...</th> 和 <td>...</td>
                for match in re.finditer(r'<(?:th|td)[^>]*>(.*?)</(?:th|td)>', table_html, re.DOTALL):
                    cell_content = match.group(1)
                    # 去除 HTML 标签，只保留文本
                    cell_text = re.sub(r'<[^>]+>', ' ', cell_content)
                    cell_text = ' '.join(cell_text.split()).strip()
                    cells.append(cell_text)
                return cells
            
            # 提取 markdown 表格的单元格
            markdown_cells = extract_markdown_table_cells(sentence_text)
            markdown_text = ' '.join(markdown_cells).strip()
            
            # 查找匹配的表格
            table_positions = find_table_positions(html)
            # 尝试在HTML中找到匹配的表格
            for start, end in table_positions:
                table_html = html[start:end]
                # 提取 HTML 表格的单元格
                html_cells = extract_html_table_cells(table_html)
                html_text = ' '.join(html_cells).strip()
                
                # 比较表格内容（比较单元格文本）
                # 允许部分匹配（至少匹配80%的单元格）
                if markdown_text and html_text:
                    # 方法1: 完全匹配
                    if markdown_text == html_text:
                        clickable_table = f'<span class="sentence-item{negative_class}" id="left_{sentence_id}" onclick="showResult(\'{sentence_id}\')" title="点击查看分析结果" style="display: block;">{table_html}</span>'
                        html = html[:start] + clickable_table + html[end:]
                        return html, True
                    # 方法2: 检查 markdown 表格的主要单元格是否都在 HTML 表格中
                    matched_cells = sum(1 for cell in markdown_cells if cell and cell in html_text)
                    if len(markdown_cells) > 0 and matched_cells >= len(markdown_cells) * 0.8:
                        clickable_table = f'<span class="sentence-item{negative_class}" id="left_{sentence_id}" onclick="showResult(\'{sentence_id}\')" title="点击查看分析结果" style="display: block;">{table_html}</span>'
                        html = html[:start] + clickable_table + html[end:]
                        return html, True
                    # 方法3: 检查 HTML 表格的主要单元格是否都在 markdown 表格中
                    matched_cells = sum(1 for cell in html_cells if cell and cell in markdown_text)
                    if len(html_cells) > 0 and matched_cells >= len(html_cells) * 0.8:
                        clickable_table = f'<span class="sentence-item{negative_class}" id="left_{sentence_id}" onclick="showResult(\'{sentence_id}\')" title="点击查看分析结果" style="display: block;">{table_html}</span>'
                        html = html[:start] + clickable_table + html[end:]
                        return html, True
            
            # 如果找不到匹配的表格，返回False
            return html, False
        
        # 获取所有表格位置，用于跳过表格内容
        table_positions = find_table_positions(html)
        
        # 处理句子文本：将换行符转换为空格，规范化空格
        normalized_sentence = ' '.join(sentence_text.replace('\n', ' ').replace('\r', ' ').split())
        # 转义句子文本以便在HTML中查找
        escaped_sentence = escape_html(normalized_sentence, convert_newlines=False)
        # 规范化空格（因为 HTML 中多个空格会被合并）
        escaped_sentence = ' '.join(escaped_sentence.split())
        
        # 创建可点击的标记
        escaped_display = escape_html(normalized_sentence)
        clickable_sentence = f'<span class="sentence-item{negative_class}" id="left_{sentence_id}" onclick="showResult(\'{sentence_id}\')" title="点击查看分析结果">{escaped_display}</span>'
        
        # 策略0: 处理跨多个<p>标签的列表项（句子包含多个列表项）
        # 检查句子是否包含多个列表项（以数字或符号开头，用换行分隔）
        list_item_pattern = r'(\d+[.)]|[-*+])\s+[^\n]+'
        list_items_in_sentence = re.findall(list_item_pattern, sentence_text)
        if len(list_items_in_sentence) > 1:
            # 句子包含多个列表项，需要跨段落匹配
            # 提取每个列表项的内容（去除标记）
            list_item_contents = []
            for match in re.finditer(r'(\d+[.)]|[-*+])\s+([^\n]+)', sentence_text):
                marker = match.group(1)
                content = match.group(2).strip()
                list_item_contents.append((marker, content))
            
            # 在 HTML 中查找这些列表项（可能分散在多个 <p> 标签中）
            matched_paragraphs = []
            for marker, content in list_item_contents:
                # 转义内容
                escaped_content = escape_html(content, convert_newlines=False)
                escaped_content = ' '.join(escaped_content.split())
                
                # 尝试多种匹配策略
                patterns = []
                # 策略1: 完整匹配
                patterns.append(rf'<p>{re.escape(marker)}\s+{re.escape(escaped_content)}</p>')
                # 策略2: 部分匹配（前80%内容）
                if len(escaped_content) > 20:
                    partial_content = escaped_content[:int(len(escaped_content) * 0.8)]
                    patterns.append(rf'<p>{re.escape(marker)}\s+{re.escape(partial_content)}[^<]*</p>')
                # 策略3: 匹配开头部分（至少前50个字符）
                if len(escaped_content) > 50:
                    start_content = escaped_content[:50]
                    patterns.append(rf'<p>{re.escape(marker)}\s+{re.escape(start_content)}[^<]*</p>')
                
                match = None
                for pattern in patterns:
                    match = re.search(pattern, html)
                    if match and not is_in_table(match.start(), table_positions):
                        break
                    match = None
                
                if match:
                    matched_paragraphs.append((match.start(), match.end(), match.group(0), marker, content))
            
            # 如果找到了所有或大部分列表项，将它们合并为一个可点击区域
            if len(matched_paragraphs) >= max(1, len(list_item_contents) * 0.7):  # 至少匹配70%的列表项
                # 按位置从前往后排序
                matched_paragraphs.sort(key=lambda x: x[0])
                
                # 找到所有列表项的整体范围（第一个开始位置到最后一个结束位置）
                first_start = matched_paragraphs[0][0]
                last_end = matched_paragraphs[-1][1]
                
                # 提取所有列表项的HTML内容
                list_items_html = []
                current_pos = first_start
                for start, end, original, marker, content in matched_paragraphs:
                    # 如果中间有间隔，保留间隔内容
                    if current_pos < start:
                        gap_content = html[current_pos:start]
                        list_items_html.append(gap_content)
                    # 添加列表项内容（保留原始格式）
                    list_items_html.append(original)
                    current_pos = end
                
                # 合并所有列表项为一个整体
                merged_list_html = ''.join(list_items_html)
                
                # 用可点击的span包裹整个列表区域
                clickable_list = f'<span class="sentence-item{negative_class}" id="left_{sentence_id}" onclick="showResult(\'{sentence_id}\')" title="点击查看分析结果" style="display: block;">{merged_list_html}</span>'
                
                # 替换整个列表区域
                result_html = html[:first_start] + clickable_list + html[last_end:]
                
                return result_html, True
        
        # 策略1: 优先在列表项中精确匹配
        # 匹配模式：<p>(- |* |\+ |\d+[.)] )?句子文本
        list_pattern = r'<p>([-*+]|\d+[.)])\s+' + re.escape(escaped_sentence)
        match = re.search(list_pattern, html)
        if match and not is_in_table(match.start(), table_positions):
            # 在列表项中，保留列表标记
            list_marker = match.group(1)
            full_match = match.group(0)
            replacement = f'<p>{list_marker} {clickable_sentence}'
            html = html.replace(full_match, replacement, 1)
            return html, True
        
        # 策略1b: 在普通文本中精确匹配（不含列表标记）
        if escaped_sentence in html:
            # 确保不在列表项中（避免重复匹配）
            # 检查匹配位置前后是否有列表标记
            start_idx = html.find(escaped_sentence)
            if start_idx != -1 and not is_in_table(start_idx, table_positions):
                # 检查前面是否有列表标记
                before_text = html[max(0, start_idx-20):start_idx]
                if not re.search(r'<p>([-*+]|\d+[.)])\s+[^<]*$', before_text):
                    # 不在列表项中，直接替换
                    html = html.replace(escaped_sentence, clickable_sentence, 1)
                    return html, True
        
        # 策略2: 在列表项中匹配（考虑列表标记）
        # 匹配模式：<p>(- |* |\+ |\d+[.)] )?句子文本（允许列表标记）
        list_patterns = [
            r'<p>-\s+' + re.escape(escaped_sentence),
            r'<p>\*\s+' + re.escape(escaped_sentence),
            r'<p>\+\s+' + re.escape(escaped_sentence),
            r'<p>\d+[.)]\s+' + re.escape(escaped_sentence),
        ]
        for pattern in list_patterns:
            match = re.search(pattern, html)
            if match and not is_in_table(match.start(), table_positions):
                full_match = match.group(0)
                # 提取列表标记
                marker_match = re.search(r'<p>([-*+]|\d+[.)])\s+', full_match)
                if marker_match:
                    list_marker = marker_match.group(1)
                    replacement = f'<p>{list_marker} {clickable_sentence}'
                    html = html.replace(full_match, replacement, 1)
                    return html, True
        
        # 策略3: 使用正则表达式匹配（允许中间有 HTML 标签和列表标记）
        escaped_for_regex = re.escape(escaped_sentence)
        # 将空格替换为正则表达式，允许任意空白字符
        pattern = escaped_for_regex.replace(r'\ ', r'\s+')
        # 尝试匹配（忽略大小写），允许前面有列表标记
        list_regex_patterns = [
            r'(<p>[-*+]\s+)' + pattern,  # 无序列表
            r'(<p>\d+[.)]\s+)' + pattern,  # 有序列表
            pattern,  # 普通文本
        ]
        for regex_pattern in list_regex_patterns:
            match = re.search(regex_pattern, html, re.IGNORECASE)
            if match and not is_in_table(match.start(), table_positions):
                matched_text = match.group(0)
                # 如果匹配到列表标记，保留它
                if match.lastindex and match.lastindex > 0:
                    list_prefix = match.group(1)
                    replacement = list_prefix + clickable_sentence
                else:
                    replacement = clickable_sentence
                html = html.replace(matched_text, replacement, 1)
                return html, True
        
        # 策略4: 部分匹配（前80%）
        if len(escaped_sentence) > 50:
            partial_length = int(len(escaped_sentence) * 0.8)
            partial_sentence = escaped_sentence[:partial_length]
            if partial_sentence in html:
                # 尝试在列表项中匹配
                list_partial_patterns = [
                    r'<p>-\s+' + re.escape(partial_sentence),
                    r'<p>\*\s+' + re.escape(partial_sentence),
                    r'<p>\+\s+' + re.escape(partial_sentence),
                    r'<p>\d+[.)]\s+' + re.escape(partial_sentence),
                ]
                for pattern in list_partial_patterns:
                    match = re.search(pattern, html)
                    if match and not is_in_table(match.start(), table_positions):
                        start_idx = match.start()
                        # 向前查找，找到句子开始
                        sentence_start = start_idx
                        while sentence_start > 0 and html[sentence_start-1] not in '<>':
                            sentence_start -= 1
                        # 向后查找，找到句子结束
                        sentence_end = start_idx + len(escaped_sentence) + 10  # 多留一些空间
                        sentence_end = min(sentence_end, len(html))
                        matched_text = html[sentence_start:sentence_end]
                        # 提取列表标记（如果有）
                        marker_match = re.search(r'<p>([-*+]|\d+[.)])\s+', matched_text)
                        if marker_match:
                            list_marker = marker_match.group(1)
                            # 在匹配文本中找到句子文本的位置
                            sentence_in_match = matched_text.find(partial_sentence)
                            if sentence_in_match != -1:
                                # 替换句子文本部分
                                before_sentence = matched_text[:sentence_in_match]
                                after_sentence = matched_text[sentence_in_match + len(partial_sentence):]
                                # 尝试找到完整句子
                                remaining_needed = len(escaped_sentence) - len(partial_sentence)
                                if len(after_sentence) >= remaining_needed:
                                    full_sentence_match = partial_sentence + after_sentence[:remaining_needed]
                                    if full_sentence_match.strip() == escaped_sentence.strip():
                                        new_matched = before_sentence + clickable_sentence + after_sentence[remaining_needed:]
                                        html = html.replace(matched_text, new_matched, 1)
                                        return html, True
                        break
        
        return html, False
    
    # 对每个句子进行匹配和替换
    for sentence_text, (sentence_id, sentence_data) in sorted_sentences:
        markdown_html, replaced = find_and_replace_sentence(markdown_html, sentence_text, sentence_id, sentence_data)
    
    # 输出合并后的内容（不分块）
    html_content += """
                    <div class="markdown-content" id="merged_content">
"""
    html_content += markdown_html
    html_content += """
                    </div>
"""
    
    html_content += """
        </div>
        
        <!-- 右侧：分析结果 -->
        <div class="right-panel">
            <div class="empty-state" id="empty-state">
                <div class="empty-state-icon">👈</div>
                <h3>点击左侧句子查看分析结果</h3>
                <p>选择左侧任意句子，右侧将显示对应的GDPR合规性分析结果</p>
            </div>
"""
    
    # 生成右侧结果内容
    sentence_counter = 0
    for chunk in all_chunks:
        sentences = chunk.get('sentences', [])
        for sentence in sentences:
            sentence_counter += 1
            sentence_id = f"sentence_{sentence_counter}"
            
            if sentence.get('error'):
                html_content += f"""
            <div class="result-item" id="right_{sentence_id}">
                <div class="error">
                    <strong>❌ 处理失败</strong><br>
                    <strong>错误信息:</strong> {escape_html(sentence['error'])}<br>
                    <strong>句子内容:</strong> {escape_html(sentence.get('sentence', '')[:200])}...
                </div>
            </div>
"""
            else:
                decision = sentence.get('decision', 'N/A')
                decision_class = get_decision_class(decision)
                decision_text = get_decision_text(decision)
                decision_response = sentence.get('decision_response', 'N/A')
                
                # 解析 decision_response，分离分析结果和分析步骤
                parsed_response = parse_decision_response(decision_response)
                
                # 将分析结果转换为 HTML
                result_html = markdown_to_html(str(parsed_response['result'])) if parsed_response['result'] else ''
                
                # 将分析步骤转换为 HTML（如果有）
                steps_html = ''
                if parsed_response['steps']:
                    steps_html = markdown_to_html(str(parsed_response['steps']))
                
                html_content += f"""
            <div class="result-item" id="right_{sentence_id}">
                <div style="margin-bottom: 15px;">
                    <span class="decision {decision_class}">{escape_html(decision_text)}</span>
                </div>
                <div class="decision-info">
                    <strong>📋 分析结果:</strong><br>
                    <div class="markdown-content" style="margin-top: 10px;">
                        {result_html}
                    </div>
                </div>
"""
                
                # 如果有分析步骤，添加折叠的分析步骤模块
                if parsed_response['steps']:
                    steps_id = f"steps_{sentence_id}"
                    html_content += f"""
                <div class="analysis-steps">
                    <div class="analysis-steps-header" onclick="toggleAnalysisSteps('{steps_id}')">
                        <span class="analysis-steps-toggle" id="toggle_{steps_id}">▶</span>
                        <strong>🔍 分析步骤:</strong>
                    </div>
                    <div class="analysis-steps-content" id="{steps_id}">
                        <div class="markdown-content" style="margin-top: 10px;">
                            {steps_html}
                        </div>
                    </div>
                </div>
"""
                
                if sentence.get('filtered_laws_coarse'):
                    laws_id = f"laws_{sentence_id}"
                    html_content += f"""
                <div class="laws">
                    <div class="laws-header" onclick="toggleLaws('{laws_id}')">
                        <span class="laws-toggle" id="toggle_{laws_id}">▶</span>
                        <strong>📚 相关法规:</strong>
                    </div>
                    <div class="laws-content" id="{laws_id}">
                        <div class="markdown-content" style="margin-top: 10px;">
"""
                    for law in sentence['filtered_laws_coarse']:
                        if isinstance(law, str):
                            # 将法规内容中的 markdown 转换为 HTML
                            law_html = markdown_to_html(law)
                            html_content += f'                            <div style="margin-bottom: 15px; padding: 10px; background: #f9f9f9; border-left: 3px solid #667eea; border-radius: 3px;">{law_html}</div>\n'
                    html_content += "                        </div>\n                    </div>\n                </div>\n"
                
#                 if sentence.get('filtered_laws'):
#                     html_content += f"""
#                 <div class="laws">
#                     <strong>📖 相关法规（精筛选）:</strong>
#                     <ul>
# """
#                     for law in sentence['filtered_laws']:
#                         if isinstance(law, str):
#                             html_content += f"                        <li>{escape_html(law[:200])}{'...' if len(law) > 200 else ''}</li>\n"
#                     html_content += "                    </ul>\n                </div>\n"
            
            html_content += "            </div>\n"
    
    html_content += """
        </div>
    </div>
    
    <script>
        let currentActiveId = null;
        
        function showResult(sentenceId) {
            // 隐藏空状态
            document.getElementById('empty-state').style.display = 'none';
            
            // 移除之前的高亮
            if (currentActiveId) {
                const leftEl = document.getElementById('left_' + currentActiveId);
                const rightEl = document.getElementById('right_' + currentActiveId);
                if (leftEl) leftEl.classList.remove('highlighted');
                if (rightEl) rightEl.classList.remove('active');
            }
            
            // 高亮当前句子
            const leftElement = document.getElementById('left_' + sentenceId);
            const rightElement = document.getElementById('right_' + sentenceId);
            
            if (leftElement && rightElement) {
                leftElement.classList.add('highlighted');
                rightElement.classList.add('active');
                
                // 滚动到可见位置
                leftElement.scrollIntoView({ behavior: 'smooth', block: 'center' });
                rightElement.scrollIntoView({ behavior: 'smooth', block: 'start' });
                
                currentActiveId = sentenceId;
            }
        }
        
        // 折叠/展开相关法规
        function toggleLaws(lawsId) {
            const content = document.getElementById(lawsId);
            const toggle = document.getElementById('toggle_' + lawsId);
            
            if (content && toggle) {
                content.classList.toggle('expanded');
                toggle.classList.toggle('expanded');
            }
        }
        
        // 折叠/展开分析步骤
        function toggleAnalysisSteps(stepsId) {
            const content = document.getElementById(stepsId);
            const toggle = document.getElementById('toggle_' + stepsId);
            
            if (content && toggle) {
                content.classList.toggle('expanded');
                toggle.classList.toggle('expanded');
            }
        }
        
        // 键盘导航支持
        document.addEventListener('keydown', function(e) {
            if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
                const sentences = document.querySelectorAll('.sentence-item');
                if (sentences.length === 0) return;
                
                let currentIndex = -1;
                if (currentActiveId) {
                    const current = document.getElementById('left_' + currentActiveId);
                    if (current) {
                        currentIndex = Array.from(sentences).indexOf(current);
                    }
                }
                
                if (e.key === 'ArrowDown') {
                    currentIndex = (currentIndex + 1) % sentences.length;
                } else {
                    currentIndex = (currentIndex - 1 + sentences.length) % sentences.length;
                }
                
                const targetId = sentences[currentIndex].id.replace('left_', '');
                showResult(targetId);
                e.preventDefault();
            }
        });
    </script>
</body>
</html>
"""
    
    # 保存 HTML 文件
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(html_content)
        print(f"✅ HTML报告已生成: {output_file}")
        print(f"   文件路径: {os.path.abspath(output_file)}")
        return output_file
    except Exception as e:
        print(f"❌ 生成HTML报告失败: {e}")
        return None


if __name__ == '__main__':
    import sys
    
    json_file = sys.argv[1] if len(sys.argv) > 1 else 'gdpr_analysis_results.json'
    output_file = sys.argv[2] if len(sys.argv) > 2 else 'gdpr_analysis_report.html'
    
    generate_html_report(json_file, output_file)

