import os
import time
import fitz
import numpy as np
import pandas as pd
import chromadb
import requests

from pathlib import Path
from zhipuai import ZhipuAI
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize


class KnowledgeProcessor:

    def __init__(self, zhipu_key=None, kimi_key=None):
        self.zhipu_key = zhipu_key
        self.kimi_key = kimi_key

        self.chroma_client = chromadb.PersistentClient(path="./db_cache")
        self.collection = self.chroma_client.get_or_create_collection(
            name="kb_vectors"
        )

    # =========================================================
    # 1. 扫描 & 提取 (优化：增强标题权重)
    # =========================================================
    def scan_and_extract(self, base_path):

        data = []

        for root, _, files in os.walk(base_path):
            for file in files:

                if not file.lower().endswith((".md", ".pdf")):
                    continue

                file_path = Path(root) / file

                try:
                    content = ""

                    if file.endswith(".md"):
                        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                            content = f.read(1500)

                    elif file.endswith(".pdf"):
                        with fitz.open(file_path) as doc:
                            content = "".join(
                                [page.get_text() for page in doc[:3]]
                            )

                    clean = content.strip()[:800]
                    # 💡 优化：把标题重复 3 次，人为提高标题在 Embedding 中的权重
                    title_boost = (f"{file_path.stem} " * 2)
                    combined = f"文件标题：{title_boost}\n正文摘要：{clean}"
                    """
                    combined = (
                        f"知识库文件\n"
                        f"标题：{file_path.stem}\n"
                        f"标题：{file_path.stem}\n"
                        f"正文：{clean}"
                    )
                    """
                    data.append({
                        "id": str(file_path),
                        "filename": file,
                        "stem": file_path.stem,
                        "text_for_embedding": combined,
                        "text_for_summary": clean[:300]
                    })

                except Exception as e:
                    print("解析失败:", file, e)

        # 💡 重要：重置索引确保后面对齐不出错
        #return pd.DataFrame(data)
        return pd.DataFrame(data).reset_index(drop=True)

    # =========================================================
    # 2. 向量化（带缓存）
    # =========================================================
    def get_embeddings_with_cache(self, df):

        if not self.zhipu_key:
            raise ValueError("需要智谱 API Key")

        client = ZhipuAI(api_key=self.zhipu_key)
        embedding_dict = {}

        existing = self.collection.get(
            ids=df["id"].tolist(),
            include=["embeddings"]
        )

        if existing["ids"]:
            for id_, vec in zip(existing["ids"], existing["embeddings"]):
                embedding_dict[id_] = vec

        missing_rows = df[~df["id"].isin(embedding_dict.keys())]

        batch_size = 32

        for i in range(0, len(missing_rows), batch_size):

            batch_df = missing_rows.iloc[i:i+batch_size]

            texts = batch_df["text_for_embedding"].tolist()
            ids = batch_df["id"].tolist()

            res = client.embeddings.create(
                model="embedding-3",
                input=texts
            )

            vectors = [item.embedding for item in res.data]

            self.collection.add(
                ids=ids,
                embeddings=vectors,
                documents=texts
            )

            for id_, vec in zip(ids, vectors):
                embedding_dict[id_] = vec

            time.sleep(0.5)

        embeddings = np.array(
            [embedding_dict[row["id"]] for _, row in df.iterrows()]
        )

        return embeddings

    # =========================================================
    # 3. 两级 KMeans 聚类(修复索引 Bug)
    # =========================================================
    def hierarchical_cluster(self,
                             df,
                             embeddings,
                             n_parent=18,
                             n_child=5):

        # 💡 优化：确保数据是连续生成的索引
        # emb_np = normalize(embeddings)
        df = df.reset_index(drop=True)
        emb_np = normalize(embeddings)

        # ===== 一级分类 增加 n_init 提高稳定性=====
        kmeans_parent = KMeans(
            n_clusters=n_parent,
            random_state=42,
            #n_init="auto"
            n_init= 20 # 增加尝试次数防止收敛到局部最优
        )

        df["parent_cluster"] = kmeans_parent.fit_predict(emb_np)
        df["sub_cluster"] = -1

        # ===== 二级分类 =====
        for p in df["parent_cluster"].unique():
                   
            # 💡 修复：使用布尔掩码精确定位
            mask = df["parent_cluster"] == p
            current_cluster_count = mask.sum()
            # 如果这类文件太少（比如少于8个），没必要分二级
            if current_cluster_count < 8:
                continue

            # 💡 修复：确保从 emb_np 中切出正确的行
            sub_emb = emb_np[mask]
            '''
            sub_df = df[df["parent_cluster"] == p]

            if len(sub_df) < n_child * 3:
                continue

            sub_emb = emb_np[sub_df.index]

            kmeans_child = KMeans(
                n_clusters=n_child,
                random_state=42,
                n_init="auto"
            )

            child_labels = kmeans_child.fit_predict(sub_emb)

            df.loc[sub_df.index, "sub_cluster"] = child_labels
            '''
            # 子类数量动态调整：不要固定死，根据父类大小来
            dynamic_n_child = min(n_child, current_cluster_count // 3)
            if dynamic_n_child < 2: continue

            kmeans_child = KMeans(n_clusters=dynamic_n_child, random_state=42, n_init=10)
            child_labels = kmeans_child.fit_predict(sub_emb)

            # 💡 修复：利用索引对齐写回 df
            df.loc[mask, "sub_cluster"] = child_labels

        return df

    # =========================================================
    # 4. Moonshot 直调
    # =========================================================
    def kimi_chat(self, prompt):

        url = "https://api.moonshot.cn/v1/chat/completions"

        headers = {
            "Authorization": f"Bearer {self.kimi_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": "moonshot-v1-8k",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2
        }

        response = requests.post(
            url,
            json=payload,
            headers=headers,
            timeout=30
        )

        if response.status_code != 200:
            raise Exception(response.text)

        return response.json()["choices"][0]["message"]["content"]

    # =========================================================
    # 5. AI 命名（支持两级）(优化：增加层级提示词)
    # =========================================================
    def ai_naming(self, cluster_df, level="一级"):

        if cluster_df.empty: return "杂项内容"
        
        # 限制样本数量，避免 Context 爆炸
        samples = [f"【{row['filename']}】" for _, row in cluster_df.head(10).iterrows()]
        summary_context = cluster_df.iloc[0]['text_for_summary'][:200] if not cluster_df.empty else ""
        
        prompt = (
            f"你是一个知识库管理员。请观察以下属于同一个{level}目录的文件名：\n"
            f"{' | '.join(samples)}\n\n"
            f"参考摘要内容：{summary_context}\n"
            f"请根据这些文件的共同点，给出一个10字以内的中文文件夹名称。直接输出名称，不要有描述。"
        )

        '''
        if cluster_df.empty:
            return "杂项内容"

        samples = []

        for _, row in cluster_df.head(6).iterrows():
            samples.append(
                f"【{row['filename']}】摘要:{row['text_for_summary'][:600]}"
            )

        prompt = (
            "请根据以下文件摘要，总结一个15字以内的中文分类主题：\n"
            + "\n".join(samples)
        )
        '''

        # 优先智谱
        if self.zhipu_key:
            try:
                client = ZhipuAI(api_key=self.zhipu_key)

                res = client.chat.completions.create(
                    model="glm-4-flash",
                    messages=[{"role": "user", "content": prompt}]
                )

                return res.choices[0].message.content.strip()

            except Exception as e:
                print("智谱命名失败:", e)

        # 备用 Moonshot
        if self.kimi_key:
            try:
                return self.kimi_chat(prompt).strip()
            except Exception as e:
                print("Kimi 命名失败:", e)

        return "未命名分类"

    # =========================================================
    # 6. 生成分类名称结构
    # =========================================================
    def generate_category_structure(self, df):

        df["一级分类名称"] = ""
        df["二级分类名称"] = ""

        for p in df["parent_cluster"].unique():

            parent_df = df[df["parent_cluster"] == p]
            parent_name = self.ai_naming(parent_df)

            df.loc[parent_df.index, "一级分类名称"] = parent_name

            for s in parent_df["sub_cluster"].unique():

                if s == -1:
                    continue

                sub_df = parent_df[parent_df["sub_cluster"] == s]

                sub_name = self.ai_naming(sub_df)

                df.loc[sub_df.index, "二级分类名称"] = sub_name

        return df
