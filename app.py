import streamlit as st
import numpy as np
from processor import KnowledgeProcessor

st.set_page_config(page_title="Pro知识库专家", layout="wide")

if "proc" not in st.session_state:
    st.session_state.proc = KnowledgeProcessor()
if "data" not in st.session_state:
    st.session_state.data = {"df": None, "vecs": None}

st.title("🧠 长期可维护知识库系统")
st.sidebar.header("配置中心")
zp_key = st.sidebar.text_input("智谱 API Key", type="password")
km_key = st.sidebar.text_input("Kimi API Key", type="password")
f_path = st.sidebar.text_input("本地库路径", "e:\\knowledge_base")

st.session_state.proc.zhipu_key = zp_key
st.session_state.proc.kimi_key = km_key

col1, col2, col3 = st.columns(3)

with col1:
    if st.button("1. 深度扫描 & 索引"):
        with st.spinner("构建本地索引中..."):
            df = st.session_state.proc.scan_and_extract(f_path)
            st.session_state.data["df"] = df
            st.success(f"扫描完成：{len(df)}个文件")

with col2:
    if st.button("2. 向量化 (ChromaDB 缓存)"):
        df = st.session_state.data["df"]
        if df is not None:
            with st.spinner("同步向量数据库..."):
                vecs = st.session_state.proc.get_embeddings_with_cache(df)
                st.session_state.data["vecs"] = vecs
                st.success("向量化同步完成")

with col3:
    if st.button("3. 两级聚类 & AI 命名"):
        df, vecs = st.session_state.data["df"], st.session_state.data["vecs"]
        if vecs is not None:
            with st.spinner("执行两级架构聚类..."):
                df = st.session_state.proc.hierarchical_cluster(df, vecs)
                
                # 层级命名逻辑
                parent_names = {}
                for pid in df['parent_cluster'].unique():
                    p_name = st.session_state.proc.ai_naming(df[df['parent_cluster'] == pid])
                    parent_names[pid] = f"📁 {p_name}" if pid != -1 else "❓ 离群杂项"
                
                df['大类'] = df['parent_cluster'].map(parent_names)
                st.session_state.data["df"] = df
                st.success("层级化结构构建完成")

# 展示区
df_res = st.session_state.data["df"]
if df_res is not None and '大类' in df_res.columns:
    st.divider()
    st.subheader("📂 知识库层级视图")
    # 使用 Streamlit 的多级展示
    for parent in df_res['大类'].unique():
        with st.expander(parent):
            sub_df = df_res[df_res['大类'] == parent]
            st.table(sub_df[['filename', 'stem']].head(10))

    csv = df_res.to_csv(index=False).encode('utf-8-sig')
    st.download_button("📥 导出层级索引表", csv, "kb_structure.csv")
