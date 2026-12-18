import re
from pathlib import Path

import nltk
import numpy as np
import pandas as pd
import torch
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from rank_bm25 import BM25Okapi
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parent.parent      # thư mục flickr-search/
EMB = ROOT / "artifacts" / "embeddings"
MODEL = "openai/clip-vit-base-patch32"            
RRF_K = 60                                         
N_CANDIDATES = 100                                 # k tối đa người dùng được hỏi (mỗi pp vẫn xếp hạng đủ 1000 ảnh)
MODES = ("caption", "image")

nltk.download("stopwords", quiet=True)
STOP = set(stopwords.words("english"))
stemmer = PorterStemmer()


def tokenize(text):
    """Tiền xử lý cho BM25, giống hệt notebook 04: lowercase, bỏ stopword, stemming."""
    words = re.findall(r"[a-z]+", text.lower())
    return [stemmer.stem(w) for w in words if w not in STOP]


def validate_query(text, mode, k):

    # text phải là chuỗi: None hay số sẽ làm .strip() văng AttributeError khó hiểu
    if not isinstance(text, str):
        raise ValueError(f"query phải là chuỗi, nhận được {type(text).__name__}")
    text = text.strip()
    if not text:                                   # rỗng hoặc toàn dấu cách
        raise ValueError("query rỗng, hãy nhập câu tìm kiếm")
    # Chỉ hỗ trợ tiếng Anh, còn tokenize() của BM25 chỉ giữ a–z
    # có CHỮ CÁI nào ngoài a–z thì coi là không phải tiếng Anh.
    # - Bắt được: tiếng Việt có dấu ("chó chơi trên tuyết"), chữ Trung/Nhật/Nga...
    # - Số, dấu câu, emoji không phải chữ cái nên vẫn cho qua.
    non_english = sorted({ch for ch in text if ch.isalpha() and not ch.isascii()}) # những từ ko phỉa tiếng anh 
    if non_english:
        raise ValueError(f"chỉ hỗ trợ query tiếng Anh, có ký tự lạ: {''.join(non_english)}")

    if mode not in MODES:
        raise ValueError(f"mode phải là một trong {MODES}, nhận được {mode!r}")

    # k phải là số nguyên trong [1, N_CANDIDATES]:
    # - bool là lớp con của int trong Python (True == 1) nên phải loại riêng
    # - k <= 0 làm ranked[:k] cắt sai mà không báo lỗi
    # - giới hạn trên N_CANDIDATES để UI/API không phải trả về quá nhiều ảnh một lần
    if not isinstance(k, int):
        raise ValueError(f"k phải là số nguyên, nhận được {type(k).__name__}")
    if not 1 <= k <= N_CANDIDATES:
        raise ValueError(f"k phải nằm trong khoảng 1–{N_CANDIDATES}, nhận được {k}")

    return text


class Searcher:
    """Nạp model + dữ liệu một lần, sau đó gọi search() bao nhiêu lần cũng được."""

    def __init__(self):
        # CLIP chỉ dùng phần text (và phần ảnh cho search_image): ảnh và caption của kho đã encode sẵn ở notebook 03
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(MODEL).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(MODEL)
        # load model CLIP 
        #tìm kiếm, vừa truy xuất thông tin cần thiết để hiển thị kết quả.
        caps = pd.read_csv(ROOT / "data" / "captions.csv")
        self.caps = caps[caps["split"] == "test"].reset_index(drop=True)
        meta = pd.read_csv(ROOT / "data" / "metadata.csv")
        imgs = meta[meta["split"] == "test"].reset_index(drop=True)
        self.img_path = dict(zip(imgs["image_id"], imgs["path"]))          # image_id → đường dẫn ảnh
        self.first_caption = self.caps.groupby("image_id")["caption"].first().to_dict()   # caption dự phòng để hiển thị

        # Vector của kho, giữ trong RAM bằng numpy (thay cho Qdrant):
        # test_images.npy: (1000, 512), thứ tự khớp imgs; test_captions.npy: (4999, 512), thứ tự khớp self.caps
        self.img_vecs = np.load(EMB / "test_images.npy")
        self.cap_vecs = np.load(EMB / "test_captions.npy")
        assert len(self.img_vecs) == len(imgs) and len(self.cap_vecs) == len(self.caps)
        self.img_ids = imgs["image_id"].to_numpy()                          # dòng j của img_vecs → image_id
        img_idx = {img_id: j for j, img_id in enumerate(self.img_ids)}
        self.cap_img = self.caps["image_id"].map(img_idx).to_numpy()        # caption thứ i thuộc ảnh dòng nào

        # BM25 dựng trên 4999 caption, thứ tự dòng khớp self.caps
        self.bm25 = BM25Okapi([tokenize(c) for c in self.caps["caption"]])

    # ---------- 3 thành phần của hybrid: mỗi hàm trả về danh sách (image_id, điểm, caption khớp) đã xếp hạng ----------
    # Người dùng không gọi trực tiếp các hàm này; hybrid() gọi cả 3 rồi gộp bằng RRF.
    # Mặc định (n=None) mỗi hàm xếp hạng ĐỦ 1000 ảnh, giống notebook 04, nên hybrid ra đúng số của Bảng 2.

    def encode(self, text): # biến truy vấn thành vector dang pytorch 
        """Câu text → vector CLIP 512 chiều, đã chuẩn hoá L2 (giống lúc encode caption ở notebook 03)."""
        inputs = self.processor(text=[text], return_tensors="pt", padding=True, truncation=True).to(self.device)
        with torch.no_grad(): #tắt gradient vì ko huấn luyện 
            v = self.model.get_text_features(**inputs).pooler_output[0] #Đưa các token vào CLIP để lấy vector biểu diễn ngữ nghĩa của câu.
        return (v / v.norm()).cpu().numpy() # chuân hoá L2 để có thể tính similarity giữa các vector

    def t2i(self, vec, n=None): # Tìm ảnh bằng cách so sánh trực tiếp vector text của người dùng với các vector ảnh trong kho.
        """Text → Image: cosine giữa query và 1000 vector ảnh (đã chuẩn hoá nên chỉ cần tích vô hướng)."""
        scores = self.img_vecs @ vec                                        # (1000,)
        top = np.argsort(-scores)[:n]
        return [(self.img_ids[j], float(scores[j]), None) for j in top]    # T2I không có caption khớp

    def t2t(self, vec, n=None, exclude=None):
        """Text → Text: cosine giữa query và 4999 vector caption, rồi gộp theo ảnh (caption cao nhất đại diện ảnh).

        exclude: số dòng (trong self.caps) của caption cần bỏ qua. Dùng khi đánh giá: query chính là
        một caption của kho, không bỏ thì nó tự khớp với chính nó (giống fill_diagonal ở notebook 04).
        """
        return self._rank_images(self.cap_vecs @ vec, n, exclude)

    def bm25_search(self, text, n=None, exclude=None):
        """BM25: so từ khoá của query với 4999 caption, rồi gộp theo ảnh. exclude giống t2t."""
        scores = self.bm25.get_scores(tokenize(text))

        # Query không có từ nào BM25 dùng được (toàn stopword như "the a of", toàn số/ký hiệu,
        # hoặc từ không có trong caption nào) → mọi điểm đều bằng 0.
        # Khi đó argsort vẫn trả về một thứ tự CỐ ĐỊNH, tức là luôn cùng những ảnh không liên quan
        # gì tới query. Nếu giữ lại, hybrid sẽ cho các ảnh này phiếu RRF giả và làm lệch top-k.
        # Vì vậy trả [] để báo "BM25 không có ý kiến":
        # BM25 không cộng phiếu nào → hybrid tự lùi về T2I + T2T (CLIP-only)
        if scores.max() == 0:
            return []
        return self._rank_images(scores, n, exclude)

    def _rank_images(self, cap_scores, n=None, exclude=None):
        """Điểm theo caption (4999,) → danh sách (image_id, điểm, caption khớp) xếp theo ảnh.

        Điểm của ảnh = điểm caption cao nhất của ảnh đó (giống per_image_max ở notebook 04).
        """
        cap_scores = np.asarray(cap_scores, dtype=float).copy()
        if exclude is not None:
            cap_scores[exclude] = -np.inf                                   # loại caption query
        img_scores = np.full(len(self.img_ids), -np.inf)
        np.maximum.at(img_scores, self.cap_img, cap_scores)                 # (1000,) caption cao nhất mỗi ảnh
        # caption khớp nhất của mỗi ảnh: duyệt caption từ cao xuống thấp, gặp ảnh lần đầu thì ghi lại
        order = np.argsort(-cap_scores, kind="stable")
        _, first = np.unique(self.cap_img[order], return_index=True)
        best_cap = np.empty(len(self.img_ids), dtype=int)
        best_cap[self.cap_img[order[first]]] = order[first]

        top = np.argsort(-img_scores)[:n]
        captions = self.caps["caption"].to_numpy()
        return [(self.img_ids[j], float(img_scores[j]), captions[best_cap[j]]) for j in top]

    def hybrid(self, text, vec, n=None, exclude=None):
        """RRF T2I + T2T + BM25: mỗi phương pháp 'bỏ phiếu' 1/(60 + hạng), ảnh nào tổng cao nhất thì thắng.

        Nếu BM25 trả [] (query không có từ khoá dùng được) thì vòng lặp bên dưới không cộng phiếu nào
        từ BM25, nên kết quả tự động chỉ là RRF của T2I + T2T. Không cần if riêng.
        exclude: chuyển cho t2t và bm25_search (xem t2t), chỉ dùng khi đánh giá.
        """
        score, caption = {}, {} # lưu tổng điểm RRF từng ảnh và caption đại diện cho từng ảnh
        for ranked in (self.t2i(vec, n), self.t2t(vec, n, exclude), self.bm25_search(text, n, exclude)):
            for rank, (img_id, _, cap) in enumerate(ranked, start=1):
                score[img_id] = score.get(img_id, 0) + 1 / (RRF_K + rank)   # ảnh không có trong top n của 1 phương pháp thì được 0 điểm từ phương pháp đó
                if cap and img_id not in caption: # dừng khi duyệt hết 
                    caption[img_id] = cap                                    # giữ caption khớp đầu tiên (T2T trước, rồi BM25)
        order = sorted(score, key=score.get, reverse=True)
        return [(i, score[i], caption.get(i)) for i in order]
# vòng ngoài lấy 1 phương pháp vòng trong là tính điểm caption cao nhất cho ảnh đó của phương pháp đó, sau đó cứ lặp lại đến hết  
    def check_clip_length(self, text):
        """Câu dài quá giới hạn của CLIP → raise ValueError thay vì để CLIP cắt đuôi âm thầm.

        CLIP chỉ đọc tối đa 77 token (kể cả 2 token đánh dấu đầu/cuối câu), khoảng 50–60 từ tiếng Anh.
        encode() dùng truncation=True nên câu dài không crash mà bị bỏ phần đuôi, người dùng không biết.
        Đếm bằng chính tokenizer của CLIP vì 1 từ có thể thành nhiều token (đếm từ/ký tự sẽ sai).
        Nằm trong Searcher chứ không trong validate_query vì cần tokenizer đã nạp ở __init__.
        Trong hybrid còn có lý do nữa: BM25 đọc cả câu, CLIP chỉ đọc nửa đầu → hai bên lệch nhau.
        """
        tok = self.processor.tokenizer
        max_len = tok.model_max_length                                     # = 77 với CLIP
        n = len(tok(text, truncation=False, verbose=False)["input_ids"])   # verbose=False: tắt cảnh báo "quá dài" của HF
        if n > max_len:
            raise ValueError(f"câu quá dài ({n} token, CLIP chỉ đọc tối đa {max_len}), hãy rút gọn")

    # ---------- hàm chính mà api.py / ui.py gọi ----------

    def search(self, text, mode="image", k=10): # cái này là hàm điều phối hệ thống
        """Tìm bằng hybrid T2I + T2T + BM25, trả về top k kết quả.

        mode="image":   list dict {rank, image_id, score, caption, path}  → UI hiện ảnh kèm caption
        mode="caption": list dict {rank, image_id, score, caption}        → UI chỉ hiện caption
        Hai mode dùng CHUNG một bảng xếp hạng, chỉ khác phần trả về.

        Input sai → raise ValueError (xem validate_query và check_clip_length).
        """
        text = validate_query(text, mode, k)         # kiểm tra input trước khi tốn công encode CLIP
        self.check_clip_length(text)
        ranked = self.hybrid(text, self.encode(text))

        results = []
        for r, (img_id, score, cap) in enumerate(ranked[:k], start=1):
            hit = {
                "rank": r,
                "image_id": img_id,
                "score": round(score, 4),
                "caption": cap or self.first_caption[img_id],   # ảnh chỉ đến từ T2I thì không có caption khớp → hiện caption đầu của ảnh
            }
            if mode == "image":
                hit["path"] = str(ROOT / self.img_path[img_id])  # đường dẫn tuyệt đối để UI mở ảnh
            results.append(hit)
        return results
    def search_image(self, image, k=5):
        """Ảnh → vector CLIP → cosine với 1000 vector ảnh của kho, lấy top k."""
        inputs = self.processor(images=image.convert("RGB"), return_tensors="pt").to(self.device)
        with torch.no_grad():
            v = self.model.get_image_features(**inputs).pooler_output[0]
        vec = (v / v.norm()).cpu().numpy()
        return [{"rank": r, "image_id": img_id, "score": round(score, 4),
                 "caption": self.first_caption[img_id],
                 "captions": self.caps.loc[self.caps["image_id"] == img_id, "caption"].tolist(),  # đủ 5 caption cho nút "Show all captions"
                 "path": str(ROOT / self.img_path[img_id])}
                for r, (img_id, score, _) in enumerate(self.t2i(vec, k), start=1)]

if __name__ == "__main__":
    # chạy thử: python app/search.py
    s = Searcher()
    for m in MODES:
        print(f"\n== {m}")
        for hit in s.search("The dogs are in the snow in front of a fence .", mode=m, k=5):
            print(hit["rank"], hit["image_id"], hit["score"], "|", hit["caption"])
