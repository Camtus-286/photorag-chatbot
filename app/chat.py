"""Chatbot RAG của PhotoRAG: một ô chat duy nhất.

Mỗi lượt, router (một lần gọi LLM ngắn) quyết định câu hỏi thuộc loại nào:
    search  → tìm bộ ảnh mới bằng search.py rồi trả lời
    current → hỏi về các ảnh đang hiện, không tìm lại
    chat    → chào hỏi / nói chuyện, không cần ảnh
History đi vào mảng messages đúng role (system → user → assistant → ...).
Các lượt cũ chỉ giữ câu hỏi gốc và câu trả lời cuối; caption chỉ gắn vào câu hỏi mới nhất.
"""
import json
import os

from dotenv import load_dotenv
from openai import OpenAI

from app.search import Searcher

load_dotenv()

MAX_HISTORY = 10                       # số tin gần nhất gửi cho LLM (= 5 cặp hỏi–đáp)
DEFAULT_K = 5                          # số ảnh khi người dùng không nói muốn mấy ảnh
MAX_K = 20                             # chặn trên, tránh "show me 500 photos"
ROUTES = ("search", "current", "chat")

SYSTEM_PROMPT = """You are a friendly librarian at a photo library. The library holds photos, and each photo has a few captions written by different people. You cannot see the photos; you only know their captions.
The photos currently on screen, with their captions, are listed in the visitor's latest message.

How to respond:
- If the visitor greets you, thanks you, or makes small talk, reply warmly in one short sentence and offer to help. Do not mention captions in that case.
- If the visitor asks what you can do, explain briefly that you can find photos and answer questions about them based on their captions.
- If the visitor looks for photos or asks about the photos, follow the rules below.

Rules for photos:
1. Use ONLY the captions listed in the visitor's latest message. Earlier messages are only there to understand what the visitor means.
2. If none of the captions match what the visitor is looking for, say that no suitable photo was found.
3. If the captions do not contain the answer, say politely that the captions do not say. Do not guess.
4. Do not use outside knowledge. Do not add details, feelings, moods or reasons that are not written in the captions.
5. "The first picture" means photo [1], "the second picture" means photo [2], and so on.
6. Cite the photos you used by number with plain square brackets, like [1] or [3].
Keep the answer to 2-4 sentences."""

ROUTER_PROMPT = """You route messages for a photo search chatbot.
Photos currently on screen: {on_screen}

Recent conversation:
{history}

New message: {question}

Reply with ONLY a JSON object: {{"route": ..., "query": ..., "k": ...}}
- route:
  "search"  : the message describes something to find, so NEW photos are needed
  "current" : the message asks about the photos already on screen (e.g. "the second one", "what color is the car?")
  "chat"    : greeting, thanks, small talk, or asking what the bot can do
- query: for "search", ONLY the visual content to look for, in English. Drop request words like "show me", "find", "photos of", "pictures with". Keep numbers that describe the content ("two girls"). For other routes use "".
- k: how many photos the user asks for, as a number; null if not stated.

Examples:
"show me 3 photos of two girls" -> {{"route": "search", "query": "two girls", "k": 3}}
"2 dogs on a beach"             -> {{"route": "search", "query": "two dogs on a beach", "k": null}}
"give me 4 pictures of a man surfing" -> {{"route": "search", "query": "a man surfing", "k": 4}}
"what is the second one doing?" -> {{"route": "current", "query": "", "k": null}}
"thanks!"                       -> {{"route": "chat", "query": "", "k": null}}
JSON:"""


class Chatbot:
    def __init__(self, searcher=None):
        self.searcher = searcher or Searcher()          # dùng Searcher có sẵn nếu được đưa, không thì tự tạo
        self.client = OpenAI(base_url=os.getenv("LLM_BASE_URL"), api_key=os.getenv("LLM_API_KEY"))
        self.model = os.getenv("LLM_MODEL")
        # image_id → cả 5 caption của ảnh (search() chỉ trả 1 caption mỗi ảnh)
        self.all_captions = self.searcher.caps.groupby("image_id")["caption"].apply(list).to_dict()

    def _call_llm(self, messages, temperature=0.3):
        """Gửi mảng messages cho LLM, trả về câu trả lời dạng chuỗi."""
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            messages=messages,
        )
        text = resp.choices[0].message.content or ""
        return text.replace("【", "[").replace("】", "]").strip()   # model hay viết 【1】, đổi về [1]

    def _route(self, question, history, has_photos):
        """Lần gọi LLM thứ 1: trả (route, query, k). LLM không trả JSON hợp lệ thì tìm bằng câu gốc."""
        recent = "\n".join(f"{m['role']}: {m['content']}" for m in history[-4:]) or "(no conversation yet)"
        prompt = ROUTER_PROMPT.format(on_screen="yes" if has_photos else "none",
                                      history=recent, question=question)
        out = self._call_llm([{"role": "user", "content": prompt}], temperature=0)
        try:
            data = json.loads(out[out.index("{"): out.rindex("}") + 1])   # bỏ chữ thừa quanh JSON
            route = data["route"] if data.get("route") in ROUTES else "search"
            k = max(1, min(int(data.get("k") or DEFAULT_K), MAX_K))
            return route, data.get("query") or question, k
        except (ValueError, TypeError, AttributeError):
            return "search", question, DEFAULT_K

    def ask(self, question, history=None, image_ids=None):
        """Một lượt chat.

        question:  câu người dùng vừa gõ.
        history:   các tin trước, list {"role": "user"/"assistant", "content": ...} (không kèm caption).
        image_ids: ảnh đang hiện trên màn hình, theo đúng thứ tự (ảnh đầu là [1]); rỗng nếu chưa có.
        Trả về {"answer", "route", "query", "results", "image_ids"}; query và results chỉ có khi vừa tìm ảnh mới.
        """
        if not question.strip():
            raise ValueError("câu hỏi rỗng, hãy nhập câu hỏi")
        question = question.strip()
        history = [m for m in (history or []) if m.get("role") in ("user", "assistant")][-MAX_HISTORY:]
        image_ids = list(image_ids or [])
        unknown = [i for i in image_ids if i not in self.all_captions]
        if unknown:
            raise ValueError(f"không có ảnh với image_id: {unknown}")

        route, query, k = self._route(question, history, has_photos=bool(image_ids))   # query, k chỉ dùng khi route = search
        if route == "current" and not image_ids:          # chưa có ảnh thì không thể hỏi về ảnh đang hiện
            route = "search"

        results = None
        if route == "search":
            results = self.searcher.search(query, mode="image", k=k)   # tìm bằng câu router đã làm sạch
            for h in results:                              # kèm cả 5 caption để giao diện cho xem đủ
                h["captions"] = self.all_captions[h["image_id"]]
            image_ids = [h["image_id"] for h in results]

        if route == "chat":
            user_msg = question
        else:
            context = "\n".join(
                f"[{n}] " + " | ".join(self.all_captions[img_id]) for n, img_id in enumerate(image_ids, start=1)
            )
            user_msg = f"Photos on screen:\n{context}\n\nQuestion: {question}"

        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history + [{"role": "user", "content": user_msg}]
        answer = self._call_llm(messages)
        return {"answer": answer, "route": route, "query": query if route == "search" else None,
                "results": results, "image_ids": image_ids}


if __name__ == "__main__":
    bot = Chatbot()
    history, image_ids = [], []
    print("Type 'exit' to quit.")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in {"exit", "quit"}:
            break
        try:
            out = bot.ask(q, history=history, image_ids=image_ids)
        except ValueError as e:                         # câu hỏi rỗng / không phải tiếng Anh / quá dài / image_id lạ
            print("Error:", e)
            continue
        print(f"  (route: {out['route']}" + (f", query: {out['query']!r}" if out["query"] else "") + ")")
        for h in out["results"] or []:
            print(f"  [{h['rank']}] {h['caption']}")
        print("Bot:", out["answer"])
        image_ids = out["image_ids"]
        history += [{"role": "user", "content": q},       # lưu câu hỏi GỐC, không kèm caption
                    {"role": "assistant", "content": out["answer"]}]
