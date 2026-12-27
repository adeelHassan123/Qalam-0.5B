import json
from pathlib import Path
from gradio_client import Client
from app.config import MODEL_REGISTRY

cases = [
("EN","Arithmetic","A shop has 24 notebooks. It sells 9 and receives 6 more. How many are left? Give only the number."),
("EN","Summarization","Summarize in one sentence: The library used to close at 5 p.m. During exams it will close at 8 p.m. Monday to Friday. Weekend hours will stay the same."),
("EN","Translation to Urdu","Translate into Urdu only: The first train arrived on time, but the second train was late."),
("EN","Instruction following","Return exactly two comma-separated items, with no other text: the capital of France and the capital of Japan."),
("EN","Reasoning","Ali is older than Sara. Sara is older than Zain. Who is youngest? Answer with only the name."),
("UR","Arithmetic","ایک دکان میں 18 سیب تھے۔ 7 سیب فروخت ہوئے اور 4 نئے سیب آئے۔ اب کتنے سیب ہیں؟ صرف عدد لکھیں۔"),
("UR","Summarization","ایک جملے میں خلاصہ لکھیں: بارش کی وجہ سے پیر کو اسکول بند رہا۔ منگل کو کلاسیں معمول کے مطابق ہوں گی، لیکن کھیلوں کا مقابلہ جمعے کو ہوگا۔"),
("UR","Translation to English","صرف انگریزی میں ترجمہ کریں: ہم بارش کے باوجود وقت پر اسکول پہنچ گئے۔"),
("UR","Instruction following","پاکستان کے دو شہروں کے نام اردو میں ایک سطر میں لکھیں اور انہیں کوما سے الگ کریں۔ کوئی اور متن نہ لکھیں۔"),
("UR","Reasoning","علی کے پاس سارہ سے زیادہ کتابیں ہیں، اور سارہ کے پاس زین سے زیادہ کتابیں ہیں۔ سب سے کم کتابیں کس کے پاس ہیں؟ صرف نام لکھیں۔"),
]
a = MODEL_REGISTRY["qalam_sft"].label
b = MODEL_REGISTRY["instruct"].label
client = Client("http://127.0.0.1:7860", verbose=False)
out = Path("downloads/compare_10_prompt_results.json")
out.parent.mkdir(exist_ok=True)
results = []
for index, (language, task, prompt) in enumerate(cases, 1):
    qa, sa, qb, sb = client.submit(prompt, a, b, 96, "Local", "Local", "Local", api_name="/run_comparison").result(timeout=150)
    row = dict(id=index, language=language, task=task, prompt=prompt, qalam=qa, instruct=qb, qalam_status=sa, instruct_status=sb)
    results.append(row)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(row, ensure_ascii=False), flush=True)
