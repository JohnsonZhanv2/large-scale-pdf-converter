# LLM知识库系统 & HTML格式转换工具

一个基于Python的工具集，包含两大核心功能：
1. LLM驱动的知识库系统：对Markdown/PDF文档向量化、聚类、LLM分类总结
2. HTML格式转换工具：将HTML文件（含本地资源）转为Markdown/PDF

## 功能特点
- 支持5000+ Markdown/PDF文档的批量向量化
- 基于K-means的文档自动聚类，结合LLM完成聚类后的分类、总结、打标签
- 完整支持HTML文件（含本地图片/资源）转Markdown/PDF，保留原格式结构

## 环境依赖
Python 3.8+

## 安装步骤
```bash
# 克隆仓库
git clone https://github.com/你的用户名/your-project-name.git
cd your-project-name

# 安装依赖
pip install -r requirements.txt
