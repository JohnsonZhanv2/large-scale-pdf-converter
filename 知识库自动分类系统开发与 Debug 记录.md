知识库自动分类系统完整技术文档
作者：Qiang Zhan
版本：v1.0
日期：2026-02

一、项目概述
1.1 项目目标
构建一个本地知识库自动分类系统，实现：

扫描本地 .md / .pdf 文件

自动生成向量（Embedding）

自动聚类（≥15 个一级分类）

自动生成二级分类

自动生成分类名称

使用 Web UI 可视化展示

二、系统整体架构
2.1 总体架构图
                ┌─────────────┐
                │   本地文件   │
                └──────┬──────┘
                       ↓
               scan_and_extract()
                       ↓
               生成结构化 DataFrame
                       ↓
          get_embeddings_with_cache()
                       ↓
                向量缓存（Chroma）
                       ↓
             hierarchical_cluster()
                       ↓
               一级 / 二级 聚类
                       ↓
               generate_category_structure()
                       ↓
                 AI 自动命名
                       ↓
                    app.py
                       ↓
                Streamlit UI
三、项目结构说明
project/
│
├── app.py                # 前端界面
├── processor.py          # 核心处理逻辑
├── db_cache/             # 向量缓存数据库
└── requirements.txt      # 依赖包
四、文件处理逻辑设计
4.1 支持格式
.md

.pdf

4.2 文件扫描逻辑
函数：

scan_and_extract(base_path)
流程：

递归遍历目录

过滤非 md/pdf 文件

读取内容

清洗文本

构造 embedding 输入文本

4.3 文本增强策略
为提升聚类效果：

combined = (
    f"知识库文件\n"
    f"标题：{file_path.stem}\n"
    f"标题：{file_path.stem}\n"
    f"正文：{clean}"
)
增强标题权重，提高语义区分度。

4.4 PDF 处理逻辑
使用 fitz（PyMuPDF）

只读取前 3 页

避免大文件过载

五、向量生成与缓存机制
5.1 向量模型
使用：

智谱 embedding-3

5.2 缓存机制
使用：

Chroma 本地持久化数据库

路径：./db_cache

流程：

查询已有 id
    ↓
缺失的才请求 API
    ↓
写入缓存
优势：

避免重复计费

加快重跑速度

提高稳定性

六、聚类架构设计
6.1 为什么不用 HDBSCAN？
HDBSCAN：

自动决定类别数量

不可控

本项目目标：

构建可控知识体系结构

因此采用：

KMeans 强制分群
6.2 两级聚类结构
一级：

KMeans(n_parent=18~22)
二级：

每个一级内部 KMeans(n_child=4~6)
6.3 聚类规模建议
若文件数量约 2500：

一级：18~22
二级：4~6
结构健康：

2500 / 20 ≈ 125
125 / 5 ≈ 25

七、AI 命名逻辑
7.1 命名流程
抽取每个类前 6 个文件

拼接摘要

调用大模型生成 15 字以内主题

7.2 命名优先级
智谱 GLM-4

Kimi Moonshot（备用）

八、环境安装指南
8.1 Python 版本
推荐：

Python 3.10 或 3.11
不建议 3.12（部分包兼容性问题）。

8.2 创建虚拟环境
python -m venv venv
激活：

Windows:

venv\Scripts\activate
Mac/Linux:

source venv/bin/activate
8.3 安装依赖
创建 requirements.txt：

streamlit
pandas
numpy
chromadb
scikit-learn
hdbscan
zhipuai
pymupdf
requests
安装：

pip install -r requirements.txt
九、运行指南
进入项目目录：

cd project
运行：

python -m streamlit run app.py
默认访问：

http://localhost:8501
端口冲突：

streamlit run app.py --server.port 8502
十、完整执行流程
1. 扫描文件
2. 生成 embedding（带缓存）
3. 一级聚类
4. 二级聚类
5. AI 命名
6. 前端展示
十一、Debug 过程记录
问题一：Kimi 404
原因：

使用 OpenAI SDK 默认 endpoint。

解决：

改为 requests 直调：

https://api.moonshot.cn/v1/chat/completions
问题二：只有 9 个分类
原因：

HDBSCAN 自适应聚类。

解决：

改为 KMeans 强制分群。

问题三：复制粘贴格式错乱
原因：

富文本编辑器自动格式化。

解决：

使用 VSCode 或纯文本编辑器。

十二、系统优势
成本可控

本地运行

可扩展

可生成知识树

不依赖本地 GPU

十三、未来可扩展方向
自动生成 Obsidian 目录结构

自动知识图谱 JSON

分类质量评分

增量更新机制

可视化知识树

十四、当前系统状态
系统已经：

稳定运行

支持 2500+ 文件

分类可控

命名自动化

成本可管理

结语
本项目已从调试阶段进入：

知识架构工程阶段
后续重点应放在：

分类质量优化

用户体验优化

结构可视化

