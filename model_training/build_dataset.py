import asyncio
import random
import torch
import numpy as np
from tqdm import tqdm
from bs4 import BeautifulSoup, Tag
from collections import Counter
from torch_geometric.data import Data
from playwright.async_api import async_playwright

MAX_PAGES = 500
OUTPUT_PATH = "dataset.pt"

TAG_VOCAB = {
    "div": 0, "section": 1, "article": 2, "nav": 3,
    "header": 4, "footer": 5, "main": 6, "button": 7,
    "a": 8, "input": 9, "form": 10, "textarea": 11,
    "select": 12, "img": 13, "label": 14,
    "ul": 15, "li": 16, "p": 17,
    "h1": 18, "h2": 19, "h3": 20,
    "h4": 21, "h5": 22, "h6": 23,
}

# ----------------------------
# DOM Parsing
# ----------------------------

def parse_dom(html):
    soup = BeautifulSoup(html, "lxml")
    body = soup.body
    if not body:
        return []

    nodes = []
    node_id = 0

    def traverse(el, parent_id, depth):
        nonlocal node_id
        if not isinstance(el, Tag):
            return

        current_id = node_id
        node_id += 1

        nodes.append({
            "id": current_id,
            "tag": el.name,
            "text": el.get_text(strip=True)[:300],
            "parent_id": parent_id,
            "depth": depth
        })

        for child in el.children:
            traverse(child, current_id, depth + 1)

    traverse(body, -1, 0)
    return nodes


# ----------------------------
# Graph Builder
# ----------------------------

def build_graph(nodes):
    if not nodes:
        return None

    id_map = {n["id"]: i for i, n in enumerate(nodes)}
    node_features = []
    edges = []

    for n in nodes:
        tag_index = TAG_VOCAB.get(n["tag"], -1)
        one_hot = [0]*len(TAG_VOCAB)
        if tag_index >= 0:
            one_hot[tag_index] = 1

        depth = n["depth"]
        text_len = len(n["text"])
        has_child = any(c["parent_id"] == n["id"] for c in nodes)

        feature = one_hot + [depth, text_len, int(has_child)]
        node_features.append(feature)

        if n["parent_id"] != -1:
            edges.append([id_map[n["parent_id"]], id_map[n["id"]]])

    x = torch.tensor(node_features, dtype=torch.float)
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous() if edges else torch.empty((2,0), dtype=torch.long)

    return Data(x=x, edge_index=edge_index)


# ----------------------------
# Layout + Labels
# ----------------------------

def compute_layout(nodes):
    total = len(nodes)
    if total == 0:
        return None

    tag_counts = Counter(n["tag"] for n in nodes)

    max_depth = max(n["depth"] for n in nodes)
    interaction = tag_counts.get("button",0)+tag_counts.get("a",0)+tag_counts.get("input",0)
    interaction_density = interaction/total

    visual_density = total/(max_depth+1)

    return {
        "max_depth": max_depth,
        "interaction_density": interaction_density,
        "visual_density": visual_density
    }


def structural_label(layout):
    return float(
        0.4*np.tanh(layout["max_depth"]/20) +
        0.3*layout["interaction_density"] +
        0.3*np.tanh(layout["visual_density"]/50)
    )


def semantic_score(text):
    words = text.split()
    if not words:
        return 0.5
    avg_word_len = np.mean([len(w) for w in words])
    return float(np.exp(-abs(avg_word_len-5)/5))


def final_label(y_structural, y_semantic):
    return float(0.6*y_structural + 0.4*y_semantic)


# ----------------------------
# Rendering
# ----------------------------

async def render(url):
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()
        try:
            await page.goto(url, timeout=30000, wait_until="networkidle")
            html = await page.content()
        except:
            html = None
        await browser.close()
        return html


async def process(url):
    html = await render(url)
    if not html:
        return None

    nodes = parse_dom(html)
    layout = compute_layout(nodes)
    if not layout:
        return None

    graph = build_graph(nodes)
    text = " ".join(n["text"] for n in nodes)

    y_struct = structural_label(layout)
    y_sem = semantic_score(text)
    y_final = final_label(y_struct, y_sem)

    return {
        "graph": graph,
        "y_structural": y_struct,
        "y_final": y_final
    }


async def main():
    with open("urls.txt") as f:
        urls = [l.strip() for l in f.readlines()]

    urls = random.sample(urls, min(MAX_PAGES, len(urls)))

    dataset = []

    for url in tqdm(urls):
        try:
            sample = await process(url)
            if sample:
                dataset.append(sample)
        except:
            continue

    torch.save(dataset, OUTPUT_PATH)
    print("Saved dataset:", len(dataset))


if __name__ == "__main__":
    asyncio.run(main())