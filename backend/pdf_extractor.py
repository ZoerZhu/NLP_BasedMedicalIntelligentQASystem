"""
PDF 医疗知识提取工具
从 PDF 文件中提取医学知识并转换为三元组
"""

import re
import json
import csv
import os
from typing import List, Tuple, Dict, Any
from pathlib import Path


def extract_text_from_pdf(pdf_path: str) -> str:
    """从 PDF 提取文本"""
    try:
        import pdfplumber
        
        text = ""
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                text += page.extract_text() or ""
        return text
    except ImportError:
        print("请安装 pdfplumber: pip install pdfplumber")
        return ""


def extract_text_by_page(pdf_path: str) -> List[str]:
    """按页提取文本"""
    try:
        import pdfplumber
        
        pages = []
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    pages.append(text)
        return pages
    except ImportError:
        print("请安装 pdfplumber: pip install pdfplumber")
        return []


def extract_tables_from_pdf(pdf_path: str) -> List[List[List[str]]]:
    """从 PDF 提取表格"""
    try:
        import pdfplumber
        
        tables = []
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_tables = page.extract_tables()
                if page_tables:
                    tables.extend(page_tables)
        return tables
    except ImportError:
        print("请安装 pdfplumber: pip install pdfplumber")
        return []


def parse_medical_knowledge_from_text(text: str) -> List[Tuple[str, str, str]]:
    """
    从文本中解析医学知识
    
    支持的模式:
    - 疾病：症状有XXX
    - 疾病：治疗方法包括XXX
    - 疾病：可能引起XXX
    - 疾病：使用药物治疗
    """
    triples = []
    
    # 关系模式
    patterns = [
        # 症状模式
        (r'([^：]+)[：:]有(.*?)(?:症状|表现)', 'has_symptom'),
        (r'([^：]+)[：:]主要症状是(.*?)(?:，|。|$)', 'has_symptom'),
        (r'([^：]+)[：:]表现为(.*?)(?:，|。|$)', 'has_symptom'),
        (r'症状[是为：:](.*?)(?:，|。|$)', 'has_symptom'),
        
        # 并发症模式
        (r'([^：]+)[：:]可能引起(.*?)(?:并发症|，|。|$)', 'has_complication'),
        (r'([^：]+)[：:]并发症有(.*?)(?:，|。|$)', 'has_complication'),
        
        # 治疗方法模式
        (r'([^：]+)[：:]治疗(?:方法)?(?:包括|有|是)(.*?)(?:，|。|$)', 'has_treatment'),
        (r'([^：]+)[：:]可用(.*?)(?:治疗|，|。|$)', 'has_treatment'),
        
        # 药物模式
        (r'([^：]+)[：:]使用(.*?)(?:药物|药|治疗)(?:，|。|$)', 'has_drug'),
        (r'([^：]+)[：:]服用(.*?)(?:，|。|$)', 'has_drug'),
        (r'(?:药物|药)[是为：:](.*?)(?:用于|治疗)(?:，|。|$)', 'has_drug'),
        
        # 预防模式
        (r'([^：]+)[：:]预防(?:方法)?(?:包括|是)(.*?)(?:，|。|$)', 'has_prevention'),
        
        # 检查模式
        (r'([^：]+)[：:]可通过(.*?)(?:检查|检测)(?:，|。|$)', 'has_examine'),
        (r'(?:检查|诊断)(?:方法)?(?:是|包括)(.*?)(?:，|。|$)', 'has_diagnosis'),
    ]
    
    for pattern, relation in patterns:
        matches = re.finditer(pattern, text)
        for match in matches:
            if len(match.groups()) >= 2:
                entity = match.group(1).strip()
                value = match.group(2).strip()
                
                # 分割多个值
                items = re.split(r'[,，、]', value)
                for item in items:
                    item = item.strip()
                    if item and len(item) > 1:
                        triples.append((entity, relation, item))
    
    return triples


def parse_table_to_triples(table: List[List[str]]) -> List[Tuple[str, str, str]]:
    """从表格数据转换为三元组"""
    triples = []
    
    if not table or len(table) < 2:
        return triples
    
    # 假设第一行是表头
    headers = [h.strip() for h in table[0] if h]
    
    # 关系映射
    relation_map = {
        '症状': 'has_symptom',
        '并发症': 'has_complication',
        '治疗': 'has_treatment',
        '药物': 'has_drug',
        '预防': 'has_prevention',
        '检查': 'has_examine',
        '诊断': 'has_diagnosis',
        '病因': 'has_cause',
    }
    
    for row in table[1:]:
        if not row or not row[0]:
            continue
        
        entity = row[0].strip()
        
        for i, header in enumerate(headers[1:], 1):
            if i < len(row) and row[i]:
                relation = relation_map.get(header, 'related_to')
                value = row[i].strip()
                
                if value and value != entity:
                    triples.append((entity, relation, value))
    
    return triples


def extract_from_pdf_file(pdf_path: str) -> List[Tuple[str, str, str]]:
    """从 PDF 文件提取三元组"""
    all_triples = []
    
    # 提取文本并解析
    text = extract_text_from_pdf(pdf_path)
    if text:
        triples = parse_medical_knowledge_from_text(text)
        all_triples.extend(triples)
    
    # 提取表格并解析
    tables = extract_tables_from_pdf(pdf_path)
    for table in tables:
        triples = parse_table_to_triples(table)
        all_triples.extend(triples)
    
    # 去重
    unique_triples = list(set(all_triples))
    
    return unique_triples


def save_triples(triples: List[Tuple[str, str, str]], output_path: str):
    """保存三元组"""
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    
    if output_path.endswith('.csv'):
        with open(output_path, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['head', 'relation', 'tail'])
            for h, r, t in triples:
                writer.writerow([h, r, t])
    elif output_path.endswith('.json'):
        data = [{"head": h, "relation": r, "tail": t} for h, r, t in triples]
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    print(f"已保存 {len(triples)} 条到 {output_path}")


def demo():
    """演示用法"""
    print("=" * 50)
    print("PDF 医疗知识提取工具")
    print("=" * 50)
    print("""
使用方法:

1. 安装依赖:
   pip install pdfplumber

2. 提取PDF内容:
   from pdf_extractor import extract_from_pdf_file, save_triples
   
   triples = extract_from_pdf_file("medical_knowledge.pdf")
   save_triples(triples, "data/medical_knowledge.csv")

3. 或者手动提取:
   from pdf_extractor import extract_text_by_page, parse_medical_knowledge_from_text
   
   pages = extract_text_by_page("medical_knowledge.pdf")
   all_triples = []
   for page in pages:
       triples = parse_medical_knowledge_from_text(page)
       all_triples.extend(triples)
""")
    
    # 测试解析
    test_text = """
    感冒：主要症状是发热、咳嗽、鼻塞、流鼻涕。
    感冒可能引起肺炎、中耳炎等并发症。
    感冒治疗方法包括多休息、多喝水。
    感冒预防方法包括勤洗手、戴口罩。
    
    高血压：症状有头晕、头痛、胸闷。
    高血压可能引起心脏病、中风。
    高血压治疗方法是服用降压药。
    """
    
    print("\n测试文本解析结果:")
    print("-" * 30)
    triples = parse_medical_knowledge_from_text(test_text)
    for h, r, t in triples:
        print(f"{h} --[{r}]--> {t}")


if __name__ == "__main__":
    demo()
