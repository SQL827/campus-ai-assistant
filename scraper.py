"""
====================================================
校园数据爬取器 — 从学校网站采集知识库数据
====================================================

面试知识点：数据采集是AI工程师的基本功之一。
没有好的数据，模型再好也没用。

这个模块演示了如何从网页抓取数据并保存为知识库可用的格式。
"""

import requests
from bs4 import BeautifulSoup
import os
import re
from pathlib import Path

# ================================================================
# 📚 面试知识点13：网络爬虫基础
# ================================================================
#
# 爬虫三步走：
# ① 发送HTTP请求 → 获取HTML
# ② 解析HTML → 提取需要的内容
# ③ 清洗数据 → 保存为可用格式
#
# 面试可能的问题：
# Q: requests 和 urllib 有什么区别？
# A: requests 是 urllib 的高级封装，API更简洁，自动处理Cookie、
#    连接池、SSL验证等。99%的情况下用requests就够了。
#
# Q: BeautifulSoup 怎么解析HTML？
# A: 它把HTML转成DOM树，你可以用 CSS选择器、标签名、属性来定位元素。
#    soup.find('div', class_='content') → 找第一个匹配的div
#    soup.find_all('p') → 找所有p标签
#    soup.select('.article > p') → CSS选择器
#
# Q: 反爬虫怎么办？
# A: ① 加User-Agent模拟浏览器
#    ② 加请求间隔（time.sleep）
#    ③ 用代理IP池
#    ④ 对于复杂网站，用Playwright/Selenium渲染JavaScript
#

def scrape_ahut_website():
    """
    从安工大官网采集信息

    注意：这只是示例代码，实际运行需要根据网站结构调整选择器。
    对于真实项目，建议优先手动整理核心信息（比爬虫更可靠）。
    """
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    }

    target_urls = [
        ("https://www.ahut.edu.cn/xxgk/xxjj.htm", "学校简介"),
        # 更多URL可以在这里添加
    ]

    output_dir = Path("./data/campus_docs")
    output_dir.mkdir(parents=True, exist_ok=True)

    for url, title in target_urls:
        try:
            print(f"🌐 正在爬取: {title} ({url})")
            resp = requests.get(url, headers=headers, timeout=10)
            resp.encoding = 'utf-8'

            soup = BeautifulSoup(resp.text, 'html.parser')

            # 提取正文（选择器需要根据实际网页结构调整）
            content_div = soup.find('div', class_='content') or soup.find('article')
            if not content_div:
                print(f"  ⚠️ 未找到正文区域，尝试提取所有p标签")
                paragraphs = soup.find_all('p')
            else:
                paragraphs = content_div.find_all('p')

            # 清洗文本
            text_parts = []
            for p in paragraphs:
                text = p.get_text(strip=True)
                if text and len(text) > 10:  # 过滤太短的
                    text_parts.append(text)

            full_text = '\n'.join(text_parts)

            # 保存
            safe_name = re.sub(r'[^\w]', '_', title)
            filename = output_dir / f"{safe_name}.txt"
            filename.write_text(full_text, encoding='utf-8')

            print(f"  ✅ 保存成功: {filename} ({len(full_text)} 字符)")

        except Exception as e:
            print(f"  ❌ 爬取失败: {e}")



def manual_knowledge_collector():
    """
    ================================================================
    📚 面试知识点14：数据标注 vs 数据采集
    ================================================================

    面试可能问"你的训练数据怎么做标注的"：
    对于RAG项目，不需要传统意义上的"标注"，但需要：
    ① 数据清洗：去掉HTML标签、广告、导航栏等噪音
    ② 数据组织：给每段文档打上元数据（来源、类别）
    ③ 数据更新：定期重新爬取保持知识新鲜度

    这个"手动整理+程序组织"的半自动化流程就是企业里最常见的做法。
    """
    import json

    output_dir = Path("./data/campus_docs")
    output_dir.mkdir(parents=True, exist_ok=True)

    knowledge_items = []

    # 让你手动输入知识（交互式）
    print("=" * 50)
    print("📝 手动知识录入器")
    print("=" * 50)
    print("输入校园知识，每段一条。输入空行结束。")
    print("格式示例：")
    print("  类别: 生活")
    print("  内容: 食堂在XXX")

    current_category = ""
    while True:
        print(f"\n当前类别: {current_category or '(未设置)'}")
        print("输入 'c 类别名' 切换类别，'q' 退出，或直接输入知识内容：")

        line = input("> ").strip()
        if not line:
            continue
        if line.lower() == 'q':
            break
        if line.lower().startswith('c '):
            current_category = line[2:]
            print(f"  ✅ 已切换到类别: {current_category}")
            continue

        # 保存知识条目
        knowledge_items.append({
            "content": line,
            "category": current_category or "未分类"
        })
        print(f"  ✅ 已记录 ({len(knowledge_items)}条)")

    if knowledge_items:
        # 按类别保存
        from collections import defaultdict
        by_category = defaultdict(list)
        for item in knowledge_items:
            by_category[item['category']].append(item['content'])

        for cat, contents in by_category.items():
            filename = output_dir / f"manual_{cat}.txt"
            filename.write_text('\n'.join(contents), encoding='utf-8')
            print(f"✅ 保存: {filename} ({len(contents)} 条)")

    return knowledge_items



if __name__ == "__main__":
    import sys

    print("选择操作：")
    print("  1 - 自动爬取学校网站（需要网络）")
    print("  2 - 手动录入知识")
    print("  3 - 使用内置示例数据（直接运行 knowledge_builder.py 即可）")

    choice = input("请输入 1/2/3: ").strip()

    if choice == '1':
        scrape_ahut_website()
    elif choice == '2':
        manual_knowledge_collector()
    elif choice == '3':
        print("请直接运行: python knowledge_builder.py")
    else:
        print("无效选择")
