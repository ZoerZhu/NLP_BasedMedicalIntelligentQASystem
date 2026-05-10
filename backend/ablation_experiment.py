"""
Ablation Experiment Module
用于记录和对比开启/关闭RAG两种模式的答案
"""

import json
import os
from typing import Dict, List, Tuple
import time
from datetime import datetime


class AblationExperiment:
    """
    消融实验管理类
    用于记录和对比开启/关闭RAG两种模式的答案
    """

    def __init__(self, experiment_name: str = None):
        """
        初始化实验管理器

        Args:
            experiment_name: 实验名称，默认使用时间戳
        """
        self.experiment_name = experiment_name or f"experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.results: List[Dict] = []
        self.output_dir = os.path.join("experiments", self.experiment_name)
        self._ensure_dir()

    def _ensure_dir(self):
        """确保实验结果存储目录存在"""
        os.makedirs(self.output_dir, exist_ok=True)

    def run_experiment(self, qa_system, question: str) -> Dict:
        """
        运行单个问题的对比实验

        Args:
            qa_system: QA系统实例
            question: 测试问题

        Returns:
            实验结果字典
        """
        print(f"Running experiment for question: {question}")

        # 关闭RAG的结果
        start_time_no_rag = time.time()
        result_no_rag = qa_system.ask(question, use_rag=False)
        result_no_rag["total_time"] = time.time() - start_time_no_rag
        result_no_rag["mode"] = "no_rag"

        # 开启RAG的结果
        start_time_rag = time.time()
        result_rag = qa_system.ask(question, use_rag=True)
        result_rag["total_time"] = time.time() - start_time_rag
        result_rag["mode"] = "with_rag"

        # 记录结果
        experiment_result = {
            "question": question,
            "timestamp": datetime.now().isoformat(),
            "no_rag": result_no_rag,
            "with_rag": result_rag
        }

        self.results.append(experiment_result)
        return experiment_result

    def run_batch_experiments(self, qa_system, questions: List[str]) -> List[Dict]:
        """
        批量运行实验

        Args:
            qa_system: QA系统实例
            questions: 测试问题列表

        Returns:
            实验结果列表
        """
        print(f"Running batch experiments with {len(questions)} questions")
        batch_results = []

        for i, question in enumerate(questions, 1):
            print(f"Question {i}/{len(questions)}: {question}")
            result = self.run_experiment(qa_system, question)
            batch_results.append(result)
            # 保存中间结果
            self.save_results()

        return batch_results

    def save_results(self):
        """保存实验结果到JSON文件"""
        output_file = os.path.join(self.output_dir, "experiment_results.json")
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(self.results, f, ensure_ascii=False, indent=4)
        print(f"Results saved to {output_file}")

    def generate_visualizations(self):
        """生成可视化图表"""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            import numpy as np

            sns.set_style("whitegrid")

            # 创建图表目录
            chart_dir = os.path.join(self.output_dir, "charts")
            os.makedirs(chart_dir, exist_ok=True)

            # 1. 回答时间对比
            self._plot_response_time_comparison(chart_dir)

            # 2. 实体数量对比
            self._plot_entity_count_comparison(chart_dir)

            # 3. 三元组数量分布
            self._plot_triple_count_distribution(chart_dir)

            # 4. 答案相似度对比
            self._plot_answer_similarity(chart_dir)

            # 5. 综合对比图表
            self._plot_comprehensive_comparison(chart_dir)

            print(f"Visualizations saved to {chart_dir}")

        except ImportError as e:
            print(f"Warning: Required visualization libraries not installed: {e}")
            print("Please install required libraries with: pip install matplotlib seaborn pandas")
        except Exception as e:
            print(f"Error generating visualizations: {e}")
            import traceback
            print(traceback.format_exc())

    def _plot_response_time_comparison(self, chart_dir):
        """回答时间对比图表"""
        import matplotlib.pyplot as plt
        import seaborn as sns
        import pandas as pd

        df = []
        for result in self.results:
            df.append({
                'Question': f"Q{len(df)+1}",
                'Mode': 'Without RAG',
                'Time': result['no_rag']['total_time']
            })
            df.append({
                'Question': f"Q{len(df)}",
                'Mode': 'With RAG',
                'Time': result['with_rag']['total_time']
            })

        df = pd.DataFrame(df)

        plt.figure(figsize=(12, 6))
        sns.barplot(data=df, x='Question', y='Time', hue='Mode', palette='Set2')
        plt.title('Response Time Comparison (Without RAG vs With RAG)', fontsize=14)
        plt.xlabel('Question', fontsize=12)
        plt.ylabel('Time (seconds)', fontsize=12)
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(chart_dir, 'response_time_comparison.png'), dpi=300)
        plt.close()

    def _plot_entity_count_comparison(self, chart_dir):
        """实体数量对比图表"""
        import matplotlib.pyplot as plt
        import seaborn as sns
        import pandas as pd

        df = []
        for result in self.results:
            df.append({
                'Question': f"Q{len(df)+1}",
                'Mode': 'Without RAG',
                'Entities': len(result['no_rag']['extracted_entities'])
            })
            df.append({
                'Question': f"Q{len(df)}",
                'Mode': 'With RAG',
                'Entities': len(result['with_rag']['extracted_entities'])
            })

        df = pd.DataFrame(df)

        plt.figure(figsize=(12, 6))
        sns.barplot(data=df, x='Question', y='Entities', hue='Mode', palette='Set1')
        plt.title('Entity Count Comparison (Without RAG vs With RAG)', fontsize=14)
        plt.xlabel('Question', fontsize=12)
        plt.ylabel('Number of Entities', fontsize=12)
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(chart_dir, 'entity_count_comparison.png'), dpi=300)
        plt.close()

    def _plot_triple_count_distribution(self, chart_dir):
        """三元组数量分布图表"""
        import matplotlib.pyplot as plt
        import seaborn as sns
        import pandas as pd

        df = []
        for result in self.results:
            df.append({
                'Question': f"Q{len(df)+1}",
                'Triples': result['with_rag']['retrieved_count']
            })

        df = pd.DataFrame(df)

        plt.figure(figsize=(12, 6))
        sns.barplot(data=df, x='Question', y='Triples', color='skyblue')
        plt.title('Triple Count Distribution (With RAG)', fontsize=14)
        plt.xlabel('Question', fontsize=12)
        plt.ylabel('Number of Triples', fontsize=12)
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(chart_dir, 'triple_count_distribution.png'), dpi=300)
        plt.close()

    def _plot_answer_similarity(self, chart_dir):
        """答案相似度对比图表"""
        import matplotlib.pyplot as plt
        import seaborn as sns
        import pandas as pd

        # scikit-learn 可能未安装，这里单独捕获以避免影响其他图表生成
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
        except ImportError as e:
            print(f"scikit-learn not installed, skip answer similarity plot: {e}")
            return

        # 计算答案相似度
        answers = []
        questions = []

        for i, result in enumerate(self.results):
            question = f"Q{i+1}: {result['question']}"
            answers.append(result['no_rag']['answer'])
            answers.append(result['with_rag']['answer'])
            questions.extend([question, question])

        # 使用TF-IDF计算文本相似度
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(answers)
        cosine_sim = cosine_similarity(tfidf_matrix)

        # 提取问题间的相似度
        similarity_scores = []
        for i in range(0, len(answers), 2):
            score = cosine_sim[i][i+1]
            similarity_scores.append(score)

        plt.figure(figsize=(10, 6))
        sns.boxplot(y=similarity_scores, palette='Blues')
        sns.stripplot(y=similarity_scores, color='black', size=5)
        plt.title('Answer Similarity Between Modes', fontsize=14)
        plt.ylabel('Cosine Similarity', fontsize=12)
        plt.ylim(-0.1, 1.1)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(chart_dir, 'answer_similarity.png'), dpi=300)
        plt.close()

    def _plot_comprehensive_comparison(self, chart_dir):
        """综合对比图表"""
        import matplotlib.pyplot as plt
        import seaborn as sns
        import pandas as pd

        metrics = []

        for i, result in enumerate(self.results):
            metrics.append({
                'Question': f"Q{i+1}",
                'Metric': 'Response Time',
                'Without RAG': result['no_rag']['total_time'],
                'With RAG': result['with_rag']['total_time']
            })
            metrics.append({
                'Question': f"Q{i+1}",
                'Metric': 'Entity Count',
                'Without RAG': len(result['no_rag']['extracted_entities']),
                'With RAG': len(result['with_rag']['extracted_entities'])
            })
            metrics.append({
                'Question': f"Q{i+1}",
                'Metric': 'Triple Count',
                'Without RAG': 0,
                'With RAG': result['with_rag']['retrieved_count']
            })

        metrics = pd.DataFrame(metrics)

        plt.figure(figsize=(15, 8))
        for i, metric in enumerate(['Response Time', 'Entity Count', 'Triple Count']):
            plt.subplot(3, 1, i+1)
            subset = metrics[metrics['Metric'] == metric]

            df_melt = pd.melt(subset, id_vars=['Question', 'Metric'],
                            value_vars=['Without RAG', 'With RAG'],
                            var_name='Mode', value_name='Value')

            sns.lineplot(data=df_melt, x='Question', y='Value', hue='Mode',
                        marker='o', linewidth=2)

            plt.title(metric, fontsize=12)
            plt.xlabel('')
            plt.ylabel('')
            plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(chart_dir, 'comprehensive_comparison.png'), dpi=300)
        plt.close()

    def generate_report(self) -> str:
        """生成实验报告，包含可视化图表"""
        report = []

        report.append("# 消融实验报告")
        report.append(f"**实验名称:** {self.experiment_name}")
        report.append(f"**实验时间:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"**测试问题数量:** {len(self.results)}")
        report.append("")
        report.append("## 结果对比")
        report.append("")

        for i, result in enumerate(self.results, 1):
            report.append(f"### 问题 {i}: {result['question']}")
            report.append("")
            report.append("#### 无RAG模式")
            report.append(f"- **答案:** {result['no_rag']['answer']}")
            report.append(f"- **处理时间:** {result['no_rag']['total_time']:.2f}秒")
            report.append(f"- **实体数量:** {len(result['no_rag']['extracted_entities'])}")
            report.append("")
            report.append("#### 有RAG模式")
            report.append(f"- **答案:** {result['with_rag']['answer']}")
            report.append(f"- **处理时间:** {result['with_rag']['total_time']:.2f}秒")
            report.append(f"- **实体数量:** {len(result['with_rag']['extracted_entities'])}")
            report.append(f"- **检索到的三元组数量:** {result['with_rag']['retrieved_count']}")
            report.append("")
            report.append("---")
            report.append("")

        report.append("## 性能指标")
        report.append("")
        report.append("### 平均值对比")
        report.append(f"- **平均回答时间(无RAG):** {self._calculate_avg_time('no_rag'):.2f}秒")
        report.append(f"- **平均回答时间(有RAG):** {self._calculate_avg_time('with_rag'):.2f}秒")
        report.append(f"- **平均实体数量(无RAG):** {self._calculate_avg_entity_count('no_rag'):.1f}")
        report.append(f"- **平均实体数量(有RAG):** {self._calculate_avg_entity_count('with_rag'):.1f}")
        report.append(f"- **平均检索到的三元组数量:** {self._calculate_avg_triple_count():.1f}")
        report.append("")
        report.append("### 图表分析")
        report.append("详细图表已生成在 `charts/` 目录下：")
        report.append("- `response_time_comparison.png` - 回答时间对比图表")
        report.append("- `entity_count_comparison.png` - 实体数量对比图表")
        report.append("- `triple_count_distribution.png` - 三元组数量分布图表")
        report.append("- `answer_similarity.png` - 答案相似度图表")
        report.append("- `comprehensive_comparison.png` - 综合对比图表")
        report.append("")
        report.append("## 观察结果")
        report.append("- 开启RAG模式通常会增加回答的准确性和详细性")
        report.append("- RAG模式会增加处理时间，主要用于知识检索")
        report.append("- 对于简单问题，无RAG模式可能已经足够")
        report.append("- 对于复杂问题，RAG模式能提供更全面的答案")

        report_content = "\n".join(report)
        report_file = os.path.join(self.output_dir, "experiment_report.md")
        with open(report_file, "w", encoding="utf-8") as f:
            f.write(report_content)
        print(f"Report generated at {report_file}")
        return report_content

    def _calculate_avg_time(self, mode: str) -> float:
        """计算平均处理时间"""
        if not self.results:
            return 0.0

        total_time = 0.0
        count = 0

        for result in self.results:
            if mode in result and "total_time" in result[mode]:
                total_time += result[mode]["total_time"]
                count += 1

        return total_time / count if count > 0 else 0.0

    def _calculate_avg_entity_count(self, mode: str) -> float:
        """计算平均提取的实体数量"""
        if not self.results:
            return 0.0

        total_entities = 0
        count = 0

        for result in self.results:
            if mode in result and "extracted_entities" in result[mode]:
                total_entities += len(result[mode]["extracted_entities"])
                count += 1

        return total_entities / count if count > 0 else 0.0

    def _calculate_avg_triple_count(self) -> float:
        """计算平均检索到的三元组数量"""
        if not self.results:
            return 0.0

        total_triples = 0
        count = 0

        for result in self.results:
            if "with_rag" in result and "retrieved_count" in result["with_rag"]:
                total_triples += result["with_rag"]["retrieved_count"]
                count += 1

        return total_triples / count if count > 0 else 0.0

    def load_results(self, experiment_name: str = None):
        """加载已保存的实验结果"""
        if experiment_name:
            self.experiment_name = experiment_name
            self.output_dir = os.path.join("experiments", self.experiment_name)

        results_file = os.path.join(self.output_dir, "experiment_results.json")
        if os.path.exists(results_file):
            with open(results_file, "r", encoding="utf-8") as f:
                self.results = json.load(f)
            print(f"Loaded {len(self.results)} results from {results_file}")
        else:
            print(f"Results file not found: {results_file}")


def create_experiment_manager(experiment_name: str = None):
    """
    创建实验管理器实例

    Args:
        experiment_name: 实验名称

    Returns:
        AblationExperiment 实例
    """
    return AblationExperiment(experiment_name)