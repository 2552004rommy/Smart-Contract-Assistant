import time
import matplotlib.pyplot as plt
from rag_chain import answer_question, load_vector_store
import numpy as np
import os

class Evaluator:
    def __init__(self):
        self.results_dir = "evaluation_results"
        os.makedirs(self.results_dir, exist_ok=True)
    
    def test_response_time(self, questions, repetitions=1):
        """قياس زمن الاستجابة"""
        times = []
        
        for q in questions:
            q_times = []
            for _ in range(repetitions):
                start = time.time()
                answer_question(q)
                end = time.time()
                q_times.append(end - start)
            
            avg_time = np.mean(q_times)
            times.append({
                "question": q,
                "avg_time": avg_time,
                "min_time": np.min(q_times),
                "max_time": np.max(q_times)
            })
            print(f"✓ Tested: {q[:30]}... → {avg_time:.2f}s")
        
        return times
    
    def test_retrieval_quality(self, test_pairs):
        """اختبار جودة الاسترجاع (يحتاج تقييم يدوي)"""
        results = []
        
        for question, expected_topics in test_pairs:
            response = answer_question(question)
            sources = response.get("source_documents", [])
            
            # هنا هتحتاج تقيم بنفسك
            results.append({
                "question": question,
                "expected": expected_topics,
                "sources_count": len(sources),
                "sources": sources[:2]  # أول مصدرين
            })
        
        return results
    
    def generate_report(self, response_times, filename="report.txt"):
        """توليد تقرير"""
        report_path = os.path.join(self.results_dir, filename)
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("="*50 + "\n")
            f.write("SMART CONTRACT ASSISTANT - EVALUATION REPORT\n")
            f.write("="*50 + "\n\n")
            
            # إحصائيات عامة
            all_times = [t["avg_time"] for t in response_times]
            f.write(f"Total questions tested: {len(response_times)}\n")
            f.write(f"Average response time: {np.mean(all_times):.2f}s\n")
            f.write(f"Min response time: {np.min(all_times):.2f}s\n")
            f.write(f"Max response time: {np.max(all_times):.2f}s\n")
            f.write(f"Standard deviation: {np.std(all_times):.2f}s\n\n")
            
            f.write("-"*50 + "\n")
            f.write("DETAILED RESULTS:\n")
            f.write("-"*50 + "\n\n")
            
            for t in response_times:
                f.write(f"Q: {t['question']}\n")
                f.write(f"  ⏱️  Avg: {t['avg_time']:.2f}s (Min: {t['min_time']:.2f}s, Max: {t['max_time']:.2f}s)\n\n")
        
        print(f"✅ Report saved to {report_path}")
        return report_path
    
    def plot_times(self, response_times, filename="times_plot.png"):
        """رسم بياني لأوقات الاستجابة"""
        questions = [f"Q{i+1}" for i in range(len(response_times))]
        times = [t["avg_time"] for t in response_times]
        
        plt.figure(figsize=(10, 6))
        plt.bar(questions, times)
        plt.xlabel('Questions')
        plt.ylabel('Response Time (seconds)')
        plt.title('Response Time per Question')
        plt.axhline(y=5, color='r', linestyle='--', label='Target (5s)')
        plt.legend()
        
        plot_path = os.path.join(self.results_dir, filename)
        plt.savefig(plot_path)
        plt.close()
        
        print(f"✅ Plot saved to {plot_path}")
        return plot_path

# اختبارات جاهزة
TEST_QUESTIONS = [
    "What is the problem with long sentences in machine translation?",
    "How does attention mechanism work?",
    "What is Bahdanau's contribution to attention?",
    "Explain soft attention vs hard attention",
    "What similarity measures are used in attention?",
    "How does bidirectional RNN help?",
]

if __name__ == "__main__":
    # تشغيل التقييم
    print("🚀 Starting evaluation...")
    evaluator = Evaluator()
    
    # اختبار زمن الاستجابة
    print("\n📊 Testing response times...")
    times = evaluator.test_response_time(TEST_QUESTIONS)
    
    # توليد التقرير
    print("\n📝 Generating report...")
    report = evaluator.generate_report(times)
    
    # رسم بياني
    print("\n📈 Generating plot...")
    plot = evaluator.plot_times(times)
    
    print(f"\n✅ Evaluation complete!")
    print(f"📁 Results saved in: {evaluator.results_dir}")