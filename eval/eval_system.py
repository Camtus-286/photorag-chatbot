"""Đánh giá hệ thống: gửi test case vào /ask (API phải đang chạy), đo router và Hit@k.
Chạy từ thư mục flickr-search/:  python3 eval/eval_system.py
"""
import json, time
import numpy as np, pandas as pd, requests

API = "http://127.0.0.1:8000"
cases = json.load(open("eval/test_cases.json"))
rows = []

for c in cases:
    history, image_ids = [], [] # lưu lại lịch sử để còn thử xem gọi đúng route ko
    for t in c["turns"]:
        try:
            resp = requests.post(f"{API}/ask", timeout=120, json={
                "question": t["q"], "history": history, "image_ids": image_ids}) # gủi 3 thứ api: 1 là câu hỏi 2 lịch sử hội thoại trước, 3 ảnh của hội thoại trc để thực kiện turn 2
            resp.raise_for_status()
            d = resp.json()
            print(f"[{c['id']}] {t['q'][:40]} → {d['route']}", flush=True)
        except Exception as e:                        # API lỗi → ghi lại, bỏ phần còn lại của case này
            print(f"[{c['id']}] LỖI: {e}")
            rows.append({"case": c["id"], "q": t["q"], "route_gold": t["route"], "route": "ERROR",
                         "rewritten": None, "gold": t.get("gold"), "got": [], "rank": None})
            break
        got = [h["image_id"] for h in (d["results"] or [])] # lấy ảnh hệ thống so vs đáp án
        gold = t.get("gold")
        rank = min((got.index(g) + 1 for g in gold if g in got), default=None) if gold else None # lấy min của rank xem so vs gold thì cái ở got dứng số mấy, vì nó chỉ muốn biết cái got tìm được cái nào trong đáp án mà đáp án có thể có nhiều ảnh
        rows.append({"case": c["id"], "q": t["q"], "route_gold": t["route"], "route": d["route"],
                     "rewritten": d["query"], "gold": gold, "got": got, "rank": rank}) # lưu kết quả 
        history += [{"role": "user", "content": t["q"]}, {"role": "assistant", "content": d["answer"]}] # cập nhập history để cbi cho lần hỏi tiếp 
        image_ids = d["image_ids"]
        time.sleep(1)

df = pd.DataFrame(rows)
df.to_csv("eval/results_system.csv", index=False)

print(f"\nRouter đúng: {(df.route == df.route_gold).mean():.3f}  ({(df.route == df.route_gold).sum()}/{len(df)} lượt)") # đánh giá khả năng phân loại router correct/total
print(pd.crosstab(df.route_gold, df.route, rownames=["đúng"], colnames=["router chọn"]))

s = df[df.gold.notna()]
r = s["rank"].astype(float).fillna(np.inf)
print(f"\nHit@1: {(r <= 1).mean():.3f}   Hit@5: {(r <= 5).mean():.3f}   MRR: {np.where(r < np.inf, 1/r, 0).mean():.3f}   (trên {len(s)} câu tìm ảnh)")

miss = s[r > 5]
print(f"\nCâu trượt top-5 ({len(miss)}):")
for _, m in miss.iterrows():
    print(f"  {m.case} | hỏi: {m.q} | router viết lại: {m.rewritten} | ảnh trả về: {m.got}") # là câu query sau khi đi qua LLM 1 tìm router đến search.py để tìm ảnh