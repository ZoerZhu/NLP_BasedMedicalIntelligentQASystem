"""
Medical QA System - Streamlit Web Application
"""

import streamlit as st
import pandas as pd
import time
import json
from typing import Dict, List
from datetime import datetime
import plotly.graph_objects as go

import os
import sys
import tempfile

sys_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, sys_path)

from backend.medical_qa_system import create_qa_system
from backend.config import get_system_config, get_model_options, get_ner_model_options
from backend.data_importer import MedicalDataImporter
from backend.neo4j_manager import Neo4jManager
from backend.config import get_neo4j_config


st.set_page_config(
    page_title="医疗智能问答系统",
    page_icon="MED",  # 简单文本，避免 emoji
    layout="wide"
)
st.markdown("""
<link rel="stylesheet"
      href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.1/css/all.min.css">
""", unsafe_allow_html=True)

class QASession:
    """会话状态管理"""
    
    def __init__(self):
        if 'qa_system' not in st.session_state:
            st.session_state.qa_system = None
        
        if 'history' not in st.session_state:
            st.session_state.history = []
        
        if 'current_result' not in st.session_state:
            st.session_state.current_result = None
        
        if 'model_select' not in st.session_state:
            st.session_state.model_select = "glm-4-flash-250414"
        
        if 'use_biobert' not in st.session_state:
            st.session_state.use_biobert = False
        
        if 'biobert_model' not in st.session_state:
            st.session_state.biobert_model = "dmis-lab/biobert-base-cased-v1.1"
    
    @staticmethod
    def get_qa_system():
        if getattr(st.session_state, 'qa_system', None) is None:
            try:
                model = getattr(st.session_state, 'model_select', 'glm-4-flash-250414')
                use_biobert = getattr(st.session_state, 'use_biobert', False)
                biobert_model = getattr(st.session_state, 'biobert_model', 'dmis-lab/biobert-base-cased-v1.1')
                
                config = get_system_config(model, use_biobert=use_biobert)
                if use_biobert:
                    config['ner']['model_name'] = biobert_model
                
                config['use_mock_llm'] = False
                config['load_sample_knowledge'] = False
                st.session_state.qa_system = create_qa_system(config)
            except Exception as e:
                st.error(f"系统初始化失败：{e}")
                return None
        return st.session_state.qa_system
    
    @staticmethod
    def add_to_history(question: str, answer: str, metadata: Dict):
        if 'history' not in st.session_state:
            st.session_state.history = []
        st.session_state.history.append({
            "question": question,
            "answer": answer,
            "metadata": metadata
        })
    
    @staticmethod
    def get_history():
        return getattr(st.session_state, 'history', [])


def init_session():
    """Initialize session"""
    QASession.get_qa_system()


def render_sidebar():
    """渲染侧边栏系统信息"""
    st.sidebar.markdown(
    '<h2><i class="fa-solid fa-hospital"></i> 医疗智能问答系统</h2>',
    unsafe_allow_html=True)
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("系统状态")
    
    qa_system = QASession.get_qa_system()
    if qa_system:
        stats = qa_system.get_system_stats()
        
        neo4j_connected = bool(stats.get("neo4j_connected"))
        st.sidebar.info(f"Neo4j：{'已连接' if neo4j_connected else '未连接'}")
        if not neo4j_connected:
            if stats.get("neo4j_uri"):
                st.sidebar.caption(f"地址：{stats.get('neo4j_uri')}")
            if stats.get("neo4j_user"):
                st.sidebar.caption(f"用户：{stats.get('neo4j_user')}")
            if stats.get("neo4j_error"):
                st.sidebar.error(f"Neo4j 错误：{stats.get('neo4j_error')}")
        
        use_biobert = getattr(st.session_state, 'use_biobert', False)
        if use_biobert:
            biobert_model = getattr(st.session_state, 'biobert_model', 'dmis-lab/biobert-base-cased-v1.1')
            st.sidebar.info(f"实体识别：BioBERT（{biobert_model.split('/')[-1]}）")
        else:
            st.sidebar.info("实体识别：关键词规则")
        
        st.sidebar.info(f"同义词条目：{stats.get('synonym_count', 0)}")
        
        current_model = getattr(st.session_state, 'model_select', 'glm-4-flash-250414')
        st.sidebar.info(f"大模型：{current_model}")
        
        if stats.get('nodes'):
            st.sidebar.metric("知识库实体数", stats.get('nodes', 0))
            st.sidebar.metric("知识库关系数", stats.get('relationships', 0))
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("设置")
    
    model_options = get_model_options()
    selected_model = st.sidebar.selectbox(
        "选择大语言模型",
        options=model_options,
        index=model_options.index("glm-4-flash-250414") if "glm-4-flash-250414" in model_options else 0,
        key="model_select"
    )
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("实体识别模型设置")
    
    use_biobert = st.sidebar.checkbox(
        "使用 BioBERT 实体识别模型",
        value=getattr(st.session_state, 'use_biobert', False),
        help="启用预训练的 BioBERT 模型以提升实体识别效果"
    )
    
    if use_biobert:
        biobert_options = get_ner_model_options()
        selected_biobert = st.sidebar.selectbox(
            "选择 BioBERT 模型",
            options=biobert_options,
            index=0,
            key="biobert_model"
        )
        st.sidebar.caption("BioBERT 将在首次使用时下载（约 400MB）")
    else:
        st.sidebar.caption("使用关键词规则实体识别（速度更快，无需下载模型）")
    
    if st.sidebar.button("应用设置"):
        st.session_state.qa_system = None
        st.session_state.use_biobert = use_biobert

        config = get_system_config(selected_model, use_biobert=use_biobert)
        if use_biobert:
            config['ner']['model_name'] = selected_biobert

        config['use_mock_llm'] = False
        config['load_sample_knowledge'] = False
        st.session_state.qa_system = create_qa_system(config)
        st.rerun()
    
    use_rag = st.sidebar.checkbox("启用检索增强（RAG）", value=True, key="use_rag")
    
    if st.sidebar.button("清空对话历史"):
        if 'history' in st.session_state:
            st.session_state.history = []
        st.rerun()
    
    return use_rag


def render_main():
    """渲染主内容区域"""
    st.markdown(
    '<h1><i class="fa-solid fa-hospital"></i> 医疗知识问答系统</h1>',
    unsafe_allow_html=True)

    st.markdown("请输入与疾病、症状、治疗、预防等相关的医疗健康问题。")
    
    use_rag = render_sidebar()
    
    question = st.text_input(
        "请输入您的医疗问题：",
        placeholder="例如：感冒有哪些常见症状？",
        key="question_input"
    )
    
    col1, col2 = st.columns([1, 5])
    with col1:
        submit = st.button("提问", type="primary", width="stretch")
    # with col2:
    #     example_questions = [
    #         "What are the symptoms of cold?",
    #         "What medicine for hypertension?",
    #         "How to prevent diabetes?"
    #     ]
    #     selected = st.selectbox("Examples:", [""] + example_questions)
    #     if selected:
    #         st.session_state.question_input = selected
    
    if submit and question:
        with st.spinner("正在处理中，请稍候..."):
            start_time = time.time()
            
            qa_system = QASession.get_qa_system()
            if qa_system:
                result = qa_system.ask(question, use_rag=use_rag)
                result["elapsed_time"] = time.time() - start_time
                
                st.session_state.current_result = result
                
                QASession.add_to_history(
                    question,
                    result.get("answer", ""),
                    result
                )
    
    if getattr(st.session_state, 'current_result', None):
        render_result(st.session_state.current_result)
    
    render_history()


def render_result(result: Dict):
    """渲染问答结果"""
    st.markdown("---")
    st.subheader("回答结果")
    
    # 检查是否没有检索到数据
    retrieved_count = result.get('retrieved_count', 0)
    has_context = result.get('has_context', False)
    
    if retrieved_count == 0 and has_context == False:
        st.warning("⚠️ 未在知识库中找到相关信息，系统将基于通用知识回答。")
    
    answer = result.get("answer", "暂无回答")
    st.markdown(f"### {answer}")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("处理耗时", f"{result.get('elapsed_time', 0):.2f}s")
    with col2:
        st.metric("识别到的实体数", len(result.get('extracted_entities', [])))
    with col3:
        st.metric("检索到的三元组数", result.get('retrieved_count', 0))
    
    with st.expander("查看详情"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**抽取的实体：**")
            entities = result.get('extracted_entities', [])
            if entities:
                for e in entities:
                    st.write(f"- {e}")
            else:
                st.write("无")
        
        with col2:
            st.markdown("**标准化实体：**")
            std_entities = result.get('standardized_entities', [])
            if std_entities:
                for e in std_entities:
                    st.write(f"- {e}")
            else:
                st.write("无")
        
        st.markdown("**元数据：**")
        st.json({
            "success": result.get("success"),
            "has_context": result.get("has_context"),
            "model": result.get("model", "unknown")
        })


def render_history():
    """渲染对话历史"""
    st.markdown("---")
    st.subheader("对话历史")
    
    history = QASession.get_history()
    
    if not history:
        st.info("暂无对话历史。")
        return
    
    for i, item in enumerate(reversed(history[-5:])):
        with st.container():
            st.markdown(f"**问：{item['question']}**")
            st.markdown(f"答：{item['answer']}")
            st.markdown("---")


def render_stats_tab():
    """渲染统计页"""
    st.markdown(
    '<h1><i class="fa-solid fa-chart-column"></i> 系统统计</h1>',
    unsafe_allow_html=True)

    qa_system = QASession.get_qa_system()
    if qa_system:
        stats = qa_system.get_system_stats()

        # 系统状态指标
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Neo4j 状态", "已连接" if stats.get('neo4j_connected') else "未连接")
        with col2:
            st.metric("实体识别模型", "已加载" if stats.get('ner_model_loaded') else "未加载")
        with col3:
            st.metric("同义词条目数", stats.get('synonym_count', 0))
        with col4:
            st.metric("累计对话次数", len(QASession.get_history()))

        # 知识库统计图表
        if stats.get('nodes'):
            st.subheader("知识库统计")

            # 实体与关系数量对比柱状图
            fig = go.Figure()
            fig.add_trace(go.Bar(x=["实体总数", "关系总数"],
                               y=[stats.get('nodes', 0), stats.get('relationships', 0)],
                               name="数量",
                               marker_color=['#1f77b4', '#ff7f0e']))
            fig.update_layout(title="知识库实体与关系数量",
                             yaxis_title="数量",
                             xaxis_title="类型",
                             barmode='group',
                             height=300)
            st.plotly_chart(fig, width="stretch")

        # 对话历史统计
        history = QASession.get_history()
        if history:
            st.subheader("对话历史统计")

            # 按日期统计对话数量
            dates = []
            for item in history:
                # 简化日期处理，使用当前日期
                dates.append(datetime.now().strftime("%Y-%m-%d"))

            # 统计每日对话次数
            date_counts = {}
            for date in dates:
                date_counts[date] = date_counts.get(date, 0) + 1

            # 生成图表
            fig = go.Figure()
            fig.add_trace(go.Bar(x=list(date_counts.keys()),
                               y=list(date_counts.values()),
                               name="对话次数",
                               marker_color='#2ca02c'))
            fig.update_layout(title="每日对话次数",
                             yaxis_title="对话次数",
                             xaxis_title="日期",
                             height=300)
            st.plotly_chart(fig, width="stretch")

        # 系统资源使用统计
        st.subheader("系统资源使用")

        # 模拟系统资源使用数据（实际项目中可以使用psutil获取真实数据）
        cpu_usage = [35, 42, 38, 45, 50, 48, 40]
        memory_usage = [65, 68, 70, 72, 75, 73, 71]
        time_points = ["00:00", "04:00", "08:00", "12:00", "16:00", "20:00", "23:59"]

        # CPU和内存使用趋势图
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=time_points, y=cpu_usage, name="CPU 使用率",
                               line=dict(width=3, color='#1f77b4'),
                               mode='lines+markers'))
        fig.add_trace(go.Scatter(x=time_points, y=memory_usage, name="内存使用率",
                               line=dict(width=3, color='#ff7f0e'),
                               mode='lines+markers'))
        fig.update_layout(title="系统资源使用趋势",
                         yaxis_title="使用率 (%)",
                         xaxis_title="时间",
                         height=300,
                         legend=dict(x=0.01, y=0.99))
        st.plotly_chart(fig, width="stretch")

        # 知识库详细统计
        if stats.get('nodes'):
            st.subheader("知识库详细统计")

            # 知识类型分布（模拟数据）
            knowledge_types = ["疾病", "症状", "药物", "治疗方法", "预防措施"]
            type_counts = [35, 42, 28, 15, 20]

            fig = go.Figure()
            fig.add_trace(go.Pie(labels=knowledge_types,
                               values=type_counts,
                               hoverinfo='label+percent',
                               textinfo='value',
                               textfont_size=12,
                               marker=dict(colors=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])))
            fig.update_layout(title="知识库内容类型分布",
                             height=350)
            st.plotly_chart(fig, width="stretch")


def render_search_tab():
    """渲染知识搜索页"""
    st.markdown(
    '<h1><i class="fa-solid fa-magnifying-glass"></i> 知识库搜索</h1>',
    unsafe_allow_html=True)
    
    search_query = st.text_input("搜索实体：", placeholder="请输入疾病、症状或药物名称")
    
    if st.button("搜索") and search_query:
        qa_system = QASession.get_qa_system()
        if qa_system:
            with st.spinner("正在搜索，请稍候..."):
                results = qa_system.search_knowledge(search_query)
                
                if results:
                    st.success(f"共找到 {len(results)} 条结果")
                    
                    for result in results:
                        with st.expander(f"实体：{result.get('entity', 'Unknown')}"):
                            st.write(f"**直接三元组数量：** {result.get('total_relations', 0)}")
                            
                            triples = result.get('direct_triples', [])
                            for triple in triples:
                                st.write(f"- {triple[0]} --[{triple[1]}]--> {triple[2]}")
                else:
                    st.warning("未找到相关结果")


def render_import_tab():
    """渲染数据导入页"""
    st.markdown(
    '<h1><i class="fa-solid fa-folder-open"></i> 导入知识数据</h1>',
    unsafe_allow_html=True)
    
    st.markdown("### 上传文件进行导入")
    st.markdown("支持的格式：CSV、JSON、PDF")
    
    uploaded_file = st.file_uploader(
        "选择文件",
        type=['csv', 'json', 'pdf'],
        help="上传 CSV/JSON 知识数据文件或包含知识的 PDF 文档"
    )
    
    if uploaded_file is not None:
        st.success(f"文件已上传：{uploaded_file.name}")
        
        # Save uploaded file to temp
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
        
        file_ext = os.path.splitext(uploaded_file.name)[1].lower()
        
        try:
            neo4j_config = get_neo4j_config()
            neo4j = Neo4jManager(
                uri=neo4j_config["uri"],
                user=neo4j_config["user"],
                password=neo4j_config["password"]
            )
            
            if not neo4j.connect():
                st.error("连接 Neo4j 失败")
                return
            
            importer = MedicalDataImporter(neo4j)
            
            if file_ext == '.csv':
                st.info("正在处理 CSV 文件...")
                stats = importer.import_from_csv(tmp_path)
            elif file_ext == '.json':
                st.info("正在处理 JSON 文件...")
                stats = importer.import_from_json(tmp_path)
            elif file_ext == '.pdf':
                st.info("正在处理 PDF 文件...（需要安装 pdfplumber）")
                try:
                    from backend.pdf_extractor import extract_from_pdf_file
                    triples = extract_from_pdf_file(tmp_path)
                    if triples:
                        stats = importer.import_triples(triples)
                    else:
                        st.warning("未能从 PDF 中抽取到知识三元组")
                        return
                except Exception as e:
                    st.error(f"PDF 处理失败：{e}")
                    return
            else:
                st.error("不支持的文件格式")
                return
            
            st.success("导入完成！")
            st.metric("导入成功条数", stats.get('success', 0))
            st.metric("导入失败条数", stats.get('failed', 0))
            st.metric("创建实体数", stats.get('entities_created', 0))
            st.metric("创建关系数", stats.get('relationships_created', 0))

            # 绘制导入数据的图表
            st.markdown("---")
            st.subheader("导入数据可视化")

            # 成功/失败对比饼图
            fig1 = go.Figure(data=[go.Pie(labels=['导入成功', '导入失败'],
                                        values=[stats.get('success', 0), stats.get('failed', 0)],
                                        hole=0.3,
                                        marker_colors=['#1f77b4', '#ff7f0e'])])
            fig1.update_layout(title="导入结果分布",
                             height=300,
                             legend=dict(orientation="h", yanchor="bottom", y=-0.1, xanchor="center", x=0.5))
            st.plotly_chart(fig1, width="stretch")

            # 实体和关系创建对比柱状图
            fig2 = go.Figure()
            fig2.add_trace(go.Bar(x=["创建实体数", "创建关系数"],
                               y=[stats.get('entities_created', 0), stats.get('relationships_created', 0)],
                               name="数量",
                               marker_color=['#2ca02c', '#d62728']))
            fig2.update_layout(title="实体与关系创建数量",
                             yaxis_title="数量",
                             xaxis_title="类型",
                             barmode='group',
                             height=300)
            st.plotly_chart(fig2, width="stretch")

            # 导入成功率图表
            total = stats.get('success', 0) + stats.get('failed', 0)
            if total > 0:
                success_rate = (stats.get('success', 0) / total) * 100
                failure_rate = (stats.get('failed', 0) / total) * 100

                fig3 = go.Figure(data=[go.Bar(x=['成功率', '失败率'],
                                           y=[success_rate, failure_rate],
                                           name="百分比",
                                           marker_color=['#9467bd', '#8c564b'])])
                fig3.update_layout(title="导入成功率",
                                 yaxis_title="百分比 (%)",
                                 xaxis_title="状态",
                                 height=300)
                st.plotly_chart(fig3, width="stretch")

            neo4j.close()
            
        except Exception as e:
            st.error(f"导入失败：{e}")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    
    st.markdown("---")
    st.markdown("### 示例数据")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("加载示例数据"):
            try:
                from backend.cmek_converter import load_sample_medical_data
                
                triples = load_sample_medical_data()
                
                neo4j_config = get_neo4j_config()
                neo4j = Neo4jManager(
                    uri=neo4j_config["uri"],
                    user=neo4j_config["user"],
                    password=neo4j_config["password"]
                )
                
                if neo4j.connect():
                    importer = MedicalDataImporter(neo4j)
                    stats = importer.import_triples(triples)
                    
                    st.success("示例数据已加载！")
                    st.metric("三元组数量", stats.get('success', 0))
                    st.metric("实体数量", stats.get('entities_created', 0))
                    st.metric("关系数量", stats.get('relationships_created', 0))

                    # 绘制示例数据加载的图表
                    st.markdown("---")
                    st.subheader("示例数据加载可视化")

                    # 三元组和实体数量对比
                    fig1 = go.Figure()
                    fig1.add_trace(go.Bar(x=["三元组数量", "实体数量", "关系数量"],
                                       y=[stats.get('success', 0), stats.get('entities_created', 0), stats.get('relationships_created', 0)],
                                       name="数量",
                                       marker_color=['#1f77b4', '#2ca02c', '#ff7f0e']))
                    fig1.update_layout(title="示例数据加载统计",
                                     yaxis_title="数量",
                                     xaxis_title="类型",
                                     barmode='group',
                                     height=300)
                    st.plotly_chart(fig1, width="stretch")

                    # 成功率图表
                    total = stats.get('success', 0) + stats.get('failed', 0)
                    if total > 0:
                        success_rate = (stats.get('success', 0) / total) * 100

                        # 使用 Indicator 的 gauge 模式绘制仪表盘，以兼容当前 Plotly 版本
                        fig2 = go.Figure(
                            data=[
                                go.Indicator(
                                    mode="gauge+number",
                                    value=success_rate,
                                    domain={'x': [0, 1], 'y': [0, 1]},
                                    gauge={
                                        'axis': {'range': [0, 100]},
                                        'steps': [
                                            {'range': [0, 50], 'color': 'red'},
                                            {'range': [50, 80], 'color': 'yellow'},
                                            {'range': [80, 100], 'color': 'green'}
                                        ],
                                        'threshold': {
                                            'line': {'color': 'black', 'width': 4},
                                            'thickness': 0.75,
                                            'value': 100
                                        }
                                    },
                                    title={'text': '数据加载成功率 (%)'}
                                )
                            ]
                        )
                        fig2.update_layout(height=300)
                        st.plotly_chart(fig2, width="stretch")

                    neo4j.close()
                else:
                    st.error("连接 Neo4j 失败")
            except Exception as e:
                st.error(f"加载示例数据失败：{e}")
    
    with col2:
        if st.button("清空全部数据"):
            try:
                neo4j_config = get_neo4j_config()
                neo4j = Neo4jManager(
                    uri=neo4j_config["uri"],
                    user=neo4j_config["user"],
                    password=neo4j_config["password"]
                )
                
                if neo4j.connect():
                    neo4j.delete_all()
                    st.success("已清空所有知识数据！")
                    neo4j.close()
                else:
                    st.error("连接 Neo4j 失败")
            except Exception as e:
                st.error(f"清空数据失败：{e}")


def render_ablation_experiment_tab():
    """渲染消融实验页"""
    st.markdown(
    '<h1><i class="fa-solid fa-flask"></i> 消融实验（RAG 与非 RAG 对比）</h1>',
    unsafe_allow_html=True)

    st.markdown("""
    **消融实验功能说明**

    本页面用于对比 **启用 RAG** 和 **不启用 RAG** 两种模式下的回答差异。
    系统会针对同一批问题分别在两种模式下运行，并展示响应时间、实体数量、三元组数量等差异。
    """)

    # 实验输入
    st.subheader("实验配置")

    col1, col2 = st.columns(2)

    with col1:
        num_questions = st.number_input("问题数量", min_value=1, max_value=20, value=5)

    with col2:
        experiment_name = st.text_input("实验名称", value=f"experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}")

    st.markdown("---")

    # 输入测试问题
    st.subheader("测试问题列表")

    questions = []
    for i in range(num_questions):
        question = st.text_input(f"问题 {i+1}", key=f"exp_question_{i}")
        if question:
            questions.append(question)

    # 运行实验
    st.markdown("---")
    st.subheader("运行实验")

    if st.button("开始消融实验", type="primary"):
        if not questions or any(not q.strip() for q in questions):
            st.error("请填写完整且有效的问题")
        else:
            with st.spinner("实验运行中，请稍候..."):
                try:
                    # 导入模块
                    import sys
                    sys_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                    sys.path.insert(0, sys_path)

                    from backend.ablation_experiment import create_experiment_manager
                    from backend.medical_qa_system import create_qa_system
                    from backend.config import get_system_config

                    # 初始化系统
                    config = get_system_config()
                    qa_system = create_qa_system(config)

                    # 创建实验管理器
                    experiment_manager = create_experiment_manager(experiment_name)

                    # 运行实验
                    results = experiment_manager.run_batch_experiments(qa_system, questions)

                    # 显示结果
                    st.success(f"实验完成！结果已保存到 experiments/{experiment_name}")

                    # 显示实验结果
                    st.markdown("---")
                    st.subheader("实验结果")

                    for i, result in enumerate(results):
                        st.markdown(f"### 问题 {i+1}：{result['question']}")

                        col1, col2 = st.columns(2)

                        with col1:
                            st.markdown("#### 不启用 RAG")
                            st.markdown(f"**回答：** {result['no_rag']['answer']}")
                            st.caption(f"耗时：{result['no_rag']['total_time']:.2f}s")
                            st.caption(f"识别实体数：{len(result['no_rag']['extracted_entities'])}")

                        with col2:
                            st.markdown("#### 启用 RAG")
                            st.markdown(f"**回答：** {result['with_rag']['answer']}")
                            st.caption(f"耗时：{result['with_rag']['total_time']:.2f}s")
                            st.caption(f"识别实体数：{len(result['with_rag']['extracted_entities'])}")
                            st.caption(f"检索三元组数：{result['with_rag']['retrieved_count']}")

                        st.markdown("---")

                    # 生成可视化图表
                    st.markdown("---")
                    st.subheader("可视化对比图")

                    try:
                        experiment_manager.generate_visualizations()
                        chart_dir = os.path.join("experiments", experiment_manager.experiment_name, "charts")

                        if os.path.exists(chart_dir):
                            # 显示图表（按文件是否存在逐个展示，避免缺失文件时报错）
                            charts = [
                                ("response_time_comparison.png", "响应时间对比"),
                                ("entity_count_comparison.png", "实体数量对比"),
                                ("triple_count_distribution.png", "三元组数量分布"),
                                ("answer_similarity.png", "回答相似度"),
                                ("comprehensive_comparison.png", "综合对比"),
                            ]

                            any_shown = False
                            for filename, caption in charts:
                                img_path = os.path.join(chart_dir, filename)
                                if os.path.exists(img_path):
                                    st.image(img_path, caption=caption)
                                    any_shown = True

                            if not any_shown:
                                st.warning("图表目录存在，但未找到可展示的图像文件。")
                        else:
                            st.warning("未生成可视化图表，请确认已安装 matplotlib 和 seaborn。")

                    except Exception as e:
                        st.warning(f"生成或展示可视化图表失败：{e}")

                    # 显示实验报告
                    st.markdown("---")
                    st.subheader("实验报告")

                    st.markdown(experiment_manager.generate_report())

                except Exception as e:
                    st.error(f"运行实验出错：{e}")
                    import traceback
                    st.code(traceback.format_exc())

    # 加载已保存的实验
    st.markdown("---")
    st.subheader("加载已保存的实验")

    exp_dir = "experiments"
    if os.path.exists(exp_dir) and os.path.isdir(exp_dir):
        existing_experiments = [d for d in os.listdir(exp_dir) if os.path.isdir(os.path.join(exp_dir, d))]

        selected_exp = st.selectbox("选择实验", existing_experiments)

        if st.button("加载所选实验"):
            try:
                import sys
                sys_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                sys.path.insert(0, sys_path)

                from backend.ablation_experiment import create_experiment_manager

                experiment_manager = create_experiment_manager(selected_exp)
                experiment_manager.load_results()

                st.success(f"已加载实验：{selected_exp}")

                # 显示结果
                st.markdown("---")
                st.subheader("实验结果")

                for i, result in enumerate(experiment_manager.results):
                    st.markdown(f"### 问题 {i+1}：{result['question']}")

                    col1, col2 = st.columns(2)

                    with col1:
                        st.markdown("#### 不启用 RAG")
                        st.markdown(f"**回答：** {result['no_rag']['answer']}")
                        st.caption(f"耗时：{result['no_rag']['total_time']:.2f}s")
                        st.caption(f"识别实体数：{len(result['no_rag']['extracted_entities'])}")

                    with col2:
                        st.markdown("#### 启用 RAG")
                        st.markdown(f"**回答：** {result['with_rag']['answer']}")
                        st.caption(f"耗时：{result['with_rag']['total_time']:.2f}s")
                        st.caption(f"识别实体数：{len(result['with_rag']['extracted_entities'])}")
                        st.caption(f"检索三元组数：{result['with_rag']['retrieved_count']}")

                    st.markdown("---")

                # 显示可视化图表
                st.markdown("---")
                st.subheader("可视化对比图")

                chart_dir = os.path.join("experiments", experiment_manager.experiment_name, "charts")
                if os.path.exists(chart_dir) and os.listdir(chart_dir):
                    # 按文件是否存在逐个展示，避免缺失文件时报错
                    charts = [
                        ("response_time_comparison.png", "响应时间对比"),
                        ("entity_count_comparison.png", "实体数量对比"),
                        ("triple_count_distribution.png", "三元组数量分布"),
                        ("answer_similarity.png", "回答相似度"),
                        ("comprehensive_comparison.png", "综合对比"),
                    ]

                    any_shown = False
                    for filename, caption in charts:
                        img_path = os.path.join(chart_dir, filename)
                        if os.path.exists(img_path):
                            st.image(img_path, caption=caption)
                            any_shown = True

                    if not any_shown:
                        st.warning("图表目录存在，但未找到可展示的图像文件。")
                else:
                    st.warning("未找到可视化图表，您可以尝试重新生成。")
                    if st.button("重新生成可视化图表"):
                        try:
                            experiment_manager.generate_visualizations()
                            st.success("可视化图表已重新生成！")
                            # 刷新页面以显示新图表
                            st.rerun()
                        except Exception as e:
                            st.error(f"重新生成可视化图表出错：{e}")

                # 显示实验报告
                st.markdown("---")
                st.subheader("实验报告")

                st.markdown(experiment_manager.generate_report())

            except Exception as e:
                st.error(f"加载实验出错：{e}")
                import traceback
                st.code(traceback.format_exc())
    else:
        st.info("尚未找到已保存的实验。请先运行一次实验以生成结果。")


def main():
    """应用入口"""
    init_session()

    tabs = st.tabs(["问答", "搜索", "数据导入", "统计", "消融实验"])

    with tabs[0]:
        render_main()

    with tabs[1]:
        render_search_tab()

    with tabs[2]:
        render_import_tab()

    with tabs[3]:
        render_stats_tab()

    with tabs[4]:
        render_ablation_experiment_tab()


if __name__ == "__main__":
    main()
