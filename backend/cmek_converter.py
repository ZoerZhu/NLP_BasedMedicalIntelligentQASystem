"""
CMeKG 数据转换工具
将 CMeKG 或其他医疗知识图谱数据转换为项目所需的三元组格式
"""

import json
import csv
import os
from typing import List, Tuple, Dict, Any
from pathlib import Path


RELATION_MAPPING = {
    # CMeKG 关系 -> 项目关系
    "治疗": "has_treatment",
    "预防": "has_prevention",
    "诊断": "has_diagnosis",
    "检查": "has_examine",
    "症状": "has_symptom",
    "并发症": "has_complication",
    "病因": "has_cause",
    "药物": "has_drug",
    "属于": "belongs_to",
    "相关": "related_to",
    "类型": "is_a",
    "禁忌": "contraindicated_with",
    "不良反应": "has_side_effect",
    "适用": "applicable_to",
    "用法": "usage_method",
    "剂量": "dosage",
    "成分": "has_component",
}


def convert_cmekglite_to_triples(json_file: str) -> List[Tuple[str, str, str]]:
    """
    转换 CMeKG Lite 数据为三元组
    
    CMeKG Lite 数据格式示例:
    {
        "entity1": {
            "entity2": ["关系1", "关系2"],
            "entity3": ["关系3"]
        }
    }
    """
    triples = []
    
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    for head, relations in data.items():
        if isinstance(relations, dict):
            for tail, rel_list in relations.items():
                if isinstance(rel_list, list):
                    for rel in rel_list:
                        mapped_rel = RELATION_MAPPING.get(rel, rel)
                        triples.append((head, mapped_rel, tail))
                elif isinstance(rel_list, str):
                    mapped_rel = RELATION_MAPPING.get(rel_list, rel_list)
                    triples.append((head, mapped_rel, tail))
    
    return triples


def convert_cmeie_to_triples(json_file: str) -> List[Tuple[str, str, str]]:
    """
    转换 CMeIE 数据为三元组
    
    CMeIE 数据格式: 每行一个JSON，包含 head, relation, tail
    """
    triples = []
    
    with open(json_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                head = data.get('head', '')
                relation = data.get('relation', '')
                tail = data.get('tail', '')
                
                if head and relation and tail:
                    mapped_rel = RELATION_MAPPING.get(relation, relation)
                    triples.append((head, mapped_rel, tail))
    
    return triples


def convert_csv_to_triples(csv_file: str, head_col: str = 'head', 
                          rel_col: str = 'relation', tail_col: str = 'tail') -> List[Tuple[str, str, str]]:
    """
    转换通用CSV格式为三元组
    """
    triples = []
    
    with open(csv_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            head = row.get(head_col, '').strip()
            relation = row.get(rel_col, '').strip()
            tail = row.get(tail_col, '').strip()
            
            if head and relation and tail:
                mapped_rel = RELATION_MAPPING.get(relation, relation)
                triples.append((head, mapped_rel, tail))
    
    return triples


def convert_json_to_triples(json_file: str) -> List[Tuple[str, str, str]]:
    """
    转换通用JSON格式为三元组
    
    支持格式:
    1. [{"head": "...", "relation": "...", "tail": "..."}, ...]
    2. {"head": {"tail": ["relation1", "relation2"]}}
    """
    triples = []
    
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 格式1: 列表格式
    if isinstance(data, list):
        for item in data:
            head = item.get('head', '').strip()
            relation = item.get('relation', '').strip()
            tail = item.get('tail', '').strip()
            
            if head and relation and tail:
                mapped_rel = RELATION_MAPPING.get(relation, relation)
                triples.append((head, mapped_rel, tail))
    
    # 格式2: 嵌套字典格式
    elif isinstance(data, dict):
        for head, relations in data.items():
            if isinstance(relations, dict):
                for tail, rel_list in relations.items():
                    if isinstance(rel_list, list):
                        for rel in rel_list:
                            mapped_rel = RELATION_MAPPING.get(rel, rel)
                            triples.append((head, mapped_rel, tail))
                    elif isinstance(rel_list, str):
                        mapped_rel = RELATION_MAPPING.get(rel_list, rel_list)
                        triples.append((head, mapped_rel, tail))
    
    return triples


def save_triples_to_csv(triples: List[Tuple[str, str, str]], output_file: str):
    """保存三元组为CSV文件"""
    os.makedirs(os.path.dirname(output_file) or '.', exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['head', 'relation', 'tail'])
        for head, relation, tail in triples:
            writer.writerow([head, relation, tail])
    
    print(f"已保存 {len(triples)} 条三元组到 {output_file}")


def save_triples_to_json(triples: List[Tuple[str, str, str]], output_file: str):
    """保存三元组为JSON文件"""
    os.makedirs(os.path.dirname(output_file) or '.', exist_ok=True)
    
    data = [
        {"head": h, "relation": r, "tail": t}
        for h, r, t in triples
    ]
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    print(f"已保存 {len(triples)} 条三元组到 {output_file}")


def load_sample_medical_data() -> List[Tuple[str, str, str]]:
    """加载内置的示例医疗数据"""
    return [
        # 感冒相关
        ("感冒", "has_symptom", "发热"),
        ("感冒", "has_symptom", "咳嗽"),
        ("感冒", "has_symptom", "鼻塞"),
        ("感冒", "has_symptom", "流鼻涕"),
        ("感冒", "has_symptom", "喉咙痛"),
        ("感冒", "has_complication", "肺炎"),
        ("感冒", "has_complication", "中耳炎"),
        ("感冒", "has_treatment", "多休息"),
        ("感冒", "has_treatment", "多喝水"),
        ("感冒", "has_drug", "感冒灵"),
        ("感冒", "has_drug", "布洛芬"),
        ("感冒", "has_prevention", "勤洗手"),
        ("感冒", "has_prevention", "戴口罩"),
        ("感冒", "has_prevention", "增强免疫力"),
        
        # 肺炎相关
        ("肺炎", "has_symptom", "发热"),
        ("肺炎", "has_symptom", "咳嗽"),
        ("肺炎", "has_symptom", "胸痛"),
        ("肺炎", "has_symptom", "呼吸困难"),
        ("肺炎", "has_symptom", "咳痰"),
        ("肺炎", "has_complication", "呼吸衰竭"),
        ("肺炎", "has_complication", "脓胸"),
        ("肺炎", "has_treatment", "抗生素"),
        ("肺炎", "has_treatment", "吸氧"),
        ("肺炎", "has_diagnosis", "胸部X光"),
        ("肺炎", "has_diagnosis", "CT检查"),
        ("肺炎", "has_examine", "血常规"),
        ("肺炎", "has_examine", "痰培养"),
        
        # 高血压相关
        ("高血压", "has_symptom", "头晕"),
        ("高血压", "has_symptom", "头痛"),
        ("高血压", "has_symptom", "胸闷"),
        ("高血压", "has_symptom", "视力模糊"),
        ("高血压", "has_complication", "心脏病"),
        ("高血压", "has_complication", "中风"),
        ("高血压", "has_complication", "肾脏损害"),
        ("高血压", "has_complication", "视网膜病变"),
        ("高血压", "has_treatment", "降压药"),
        ("高血压", "has_treatment", "低盐饮食"),
        ("高血压", "has_treatment", "适度运动"),
        ("高血压", "has_prevention", "低盐饮食"),
        ("高血压", "has_prevention", "戒烟限酒"),
        ("高血压", "has_prevention", "控制体重"),
        ("高血压", "has_diagnosis", "血压测量"),
        ("高血压", "has_examine", "心电图"),
        
        # 糖尿病相关
        ("糖尿病", "has_symptom", "多饮"),
        ("糖尿病", "has_symptom", "多尿"),
        ("糖尿病", "has_symptom", "体重下降"),
        ("糖尿病", "has_symptom", "乏力"),
        ("糖尿病", "has_symptom", "视力模糊"),
        ("糖尿病", "has_complication", "糖尿病足"),
        ("糖尿病", "has_complication", "视网膜病变"),
        ("糖尿病", "has_complication", "肾脏病变"),
        ("糖尿病", "has_complication", "心血管疾病"),
        ("糖尿病", "has_treatment", "胰岛素"),
        ("糖尿病", "has_treatment", "二甲双胍"),
        ("糖尿病", "has_treatment", "控制饮食"),
        ("糖尿病", "has_treatment", "适度运动"),
        ("糖尿病", "has_prevention", "控制饮食"),
        ("糖尿病", "has_prevention", "适度运动"),
        ("糖尿病", "has_prevention", "定期体检"),
        ("糖尿病", "has_diagnosis", "血糖检测"),
        ("糖尿病", "has_examine", "糖化血红蛋白"),
        
        # 心脏病相关
        ("心脏病", "has_symptom", "胸闷"),
        ("心脏病", "has_symptom", "心悸"),
        ("心脏病", "has_symptom", "胸痛"),
        ("心脏病", "has_symptom", "呼吸困难"),
        ("心脏病", "has_symptom", "水肿"),
        ("心脏病", "has_complication", "心力衰竭"),
        ("心脏病", "has_complication", "心律失常"),
        ("心脏病", "has_treatment", "心脏支架"),
        ("心脏病", "has_treatment", "药物治疗"),
        ("心脏病", "has_treatment", "心脏搭桥"),
        ("心脏病", "has_examine", "心电图"),
        ("心脏病", "has_examine", "心脏彩超"),
        ("心脏病", "has_examine", "冠脉CT"),
        
        # 脑卒中相关
        ("脑卒中", "has_symptom", "偏瘫"),
        ("脑卒中", "has_symptom", "言语不清"),
        ("脑卒中", "has_symptom", "口眼歪斜"),
        ("脑卒中", "has_symptom", "意识障碍"),
        ("脑卒中", "has_complication", "肺部感染"),
        ("脑卒中", "has_complication", "压疮"),
        ("脑卒中", "has_treatment", "溶栓治疗"),
        ("脑卒中", "has_treatment", "介入治疗"),
        ("脑卒中", "has_treatment", "康复训练"),
        ("脑卒中", "has_diagnosis", "头颅CT"),
        ("脑卒中", "has_diagnosis", "MRI检查"),
        
        # 癌症相关
        ("肺癌", "has_symptom", "咳嗽"),
        ("肺癌", "has_symptom", "咳血"),
        ("肺癌", "has_symptom", "胸痛"),
        ("肺癌", "has_symptom", "体重下降"),
        ("肺癌", "has_complication", "转移"),
        ("肺癌", "has_treatment", "化疗"),
        ("肺癌", "has_treatment", "放疗"),
        ("肺癌", "has_treatment", "手术"),
        ("肺癌", "has_diagnosis", "病理活检"),
        ("肺癌", "has_diagnosis", "胸部CT"),
        
        ("胃癌", "has_symptom", "上腹痛"),
        ("胃癌", "has_symptom", "食欲减退"),
        ("胃癌", "has_symptom", "体重下降"),
        ("胃癌", "has_symptom", "呕血"),
        ("胃癌", "has_complication", "转移"),
        ("胃癌", "has_treatment", "手术"),
        ("胃癌", "has_treatment", "化疗"),
        ("胃癌", "has_treatment", "放疗"),
        
        # 肝炎相关
        ("肝炎", "has_symptom", "乏力"),
        ("肝炎", "has_symptom", "食欲减退"),
        ("肝炎", "has_symptom", "恶心"),
        ("肝炎", "has_symptom", "黄疸"),
        ("肝炎", "has_complication", "肝硬化"),
        ("肝炎", "has_complication", "肝癌"),
        ("肝炎", "has_treatment", "抗病毒治疗"),
        ("肝炎", "has_treatment", "保肝治疗"),
        ("肝炎", "has_examine", "肝功能检查"),
        ("肝炎", "has_examine", "乙肝五项"),
        
        # 胃炎相关
        ("胃炎", "has_symptom", "上腹痛"),
        ("胃炎", "has_symptom", "腹胀"),
        ("胃炎", "has_symptom", "恶心"),
        ("胃炎", "has_symptom", "反酸"),
        ("胃炎", "has_treatment", "抑酸药"),
        ("胃炎", "has_treatment", "保护胃黏膜"),
        ("胃炎", "has_treatment", "饮食调理"),
        ("胃炎", "has_diagnosis", "胃镜检查"),
    ]


def export_sample_data():
    """导出示例数据"""
    triples = load_sample_medical_data()
    
    # 保存为CSV
    save_triples_to_csv(triples, "data/sample_medical_knowledge.csv")
    
    # 保存为JSON
    save_triples_to_json(triples, "data/sample_medical_knowledge.json")
    
    return triples


if __name__ == "__main__":
    # 导出示例数据
    export_sample_data()
    
    print("\n可用的关系类型映射:")
    for key, value in RELATION_MAPPING.items():
        print(f"  {key} -> {value}")
