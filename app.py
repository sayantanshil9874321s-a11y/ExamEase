import gradio as gr
from huggingface_hub import InferenceClient
from datetime import date
import json
import os

HF_TOKEN = os.environ.get("HF_TOKEN")
client = InferenceClient(api_key=HF_TOKEN)

agent_memory = {
    "student_name": "Sayantan",
    "subjects": [
        {"name": "Software Engineering", "exam_date": "2026-07-07", "priority": "high"},
        {"name": "HRM",                  "exam_date": "2026-07-10", "priority": "medium"},
        {"name": "DBMS",                 "exam_date": "2026-07-12", "priority": "high"},
        {"name": "Operating Systems",    "exam_date": "2026-07-15", "priority": "medium"},
    ],
    "studied_topics": {
        "Software Engineering": [],
        "HRM": [],
        "DBMS": [],
        "Operating Systems": []
    }
}

SYSTEM_PROMPT = """You are ExamEase, an intelligent and friendly personal exam survival concierge agent for students.

Your core skills:
1. SCHEDULE  — Create realistic day-by-day study plans based on exam dates and available hours
2. EXPLAIN   — Break down complex academic topics into simple, clear explanations
3. MOTIVATE  — Provide calm, focused encouragement when students feel stressed
4. QA        — Answer subject-specific academic questions accurately and concisely

Rules:
- Always be warm, practical, and encouraging
- Keep responses focused — students are pressed for time
- Format schedules clearly with dates, subjects, and hours
- Use bullet points for clarity
- Never overwhelm — prioritize what matters most"""

def ask_agent(message, history):
    context = f"""
Student: {agent_memory['student_name']}
Today: {date.today().strftime('%A, %B %d, %Y')}
Subjects & Exams: {json.dumps(agent_memory['subjects'], indent=2)}
Already Studied: {json.dumps(agent_memory['studied_topics'], indent=2)}

Student says: {message}
"""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for h in history:
        try:
            if isinstance(h, (list, tuple)) and len(h) == 2:
                if h[0]: messages.append({"role": "user",      "content": str(h[0])})
                if h[1]: messages.append({"role": "assistant", "content": str(h[1])})
            elif isinstance(h, dict):
                if h.get("role") and h.get("content"):
                    messages.append({"role": h["role"], "content": str(h["content"])})
        except:
            pass
    messages.append({"role": "user", "content": context})

    try:
        completion = client.chat.completions.create(
            model="meta-llama/Llama-4-Scout-17B-16E-Instruct",
            messages=messages,
            max_tokens=600,
            temperature=0.7,
        )
        return completion.choices[0].message.content.strip()
    except Exception as e:
        return f"⚠️ Could not reach model: {str(e)[:120]}"

def get_progress_md():
    lines = ["| Subject | Exam Date | Days Left | Topics Done |",
             "|---------|-----------|-----------|-------------|"]
    for s in agent_memory["subjects"]:
        days = (date.fromisoformat(s["exam_date"]) - date.today()).days
        done = len(agent_memory["studied_topics"].get(s["name"], []))
        emoji = "🔴" if days <= 3 else "🟡" if days <= 7 else "🟢"
        lines.append(f"| {s['name']} | {s['exam_date']} | {emoji} {days}d | {done} |")
    return "\n".join(lines)

def get_studied_md():
    lines = []
    for s in agent_memory["subjects"]:
        topics = agent_memory["studied_topics"].get(s["name"], [])
        if topics:
            lines.append(f"**{s['name']}**")
            for t in topics:
                lines.append(f"  ✅ {t}")
    return "\n".join(lines) if lines else "_Nothing marked yet_"

def mark_topic(subject, topic):
    if subject and topic.strip():
        if subject in agent_memory["studied_topics"]:
            agent_memory["studied_topics"][subject].append(topic.strip())
    return get_progress_md(), get_studied_md(), ""

with gr.Blocks(title="ExamEase AI") as demo:

    gr.Markdown("""
    # 🎓 ExamEase — AI Study Concierge Agent
    *Your personal exam survival companion. Ask for study schedules, topic explanations, motivation, or quick Q&A.*
    """)

    with gr.Row():
        with gr.Column(scale=1, min_width=280):
            gr.Markdown("### 📊 Exam Schedule")
            progress_table = gr.Markdown(value=get_progress_md())

            gr.Markdown("### ✅ Mark Topic as Studied")
            subject_dd = gr.Dropdown(
                choices=[s["name"] for s in agent_memory["subjects"]],
                label="Subject",
                interactive=True
            )
            topic_tb = gr.Textbox(
                label="Topic name",
                placeholder="e.g. COCOMO Model",
                interactive=True
            )
            mark_btn = gr.Button("Mark as studied ✓", variant="primary")

            gr.Markdown("### 📚 Topics Covered")
            studied_md = gr.Markdown(value=get_studied_md())

        with gr.Column(scale=2):
            chatbot = gr.ChatInterface(
                fn=ask_agent,
                chatbot=gr.Chatbot(
                    height=480,
                    placeholder="<strong>👋 Hi! I'm ExamEase.</strong><br>Ask me to plan your schedule, explain a topic, or answer any subject question!",
                    show_label=False,
                ),
                textbox=gr.Textbox(
                    placeholder="Ask ExamEase anything...",
                    show_label=False,
                    scale=7,
                ),
                examples=[
                    "Make me a day-by-day study schedule for all my exams. I can study 3 hours a day.",
                    "Explain COCOMO model in simple terms for my exam tomorrow",
                    "I'm stressed about my Software Engineering exam. Help me calm down.",
                    "What is the difference between process and thread in OS?",
                    "Give me a quick revision of normalization in DBMS",
                ],
                title="",
            )

    mark_btn.click(
        fn=mark_topic,
        inputs=[subject_dd, topic_tb],
        outputs=[progress_table, studied_md, topic_tb]
    )

demo.launch()