import requests
import json

# Use a valid crawl index (check http://index.commoncrawl.org/)
CC_INDEX = "http://index.commoncrawl.org/CC-MAIN-2025-47-index"

LIMIT = 1000
output_urls = []

params = {
    "url": ".com",        # filter by domain pattern
    "matchType": "domain", # match type can be 'domain', 'prefix', 'host'
    "output": "json",
    "pageSize": LIMIT
}

response = requests.get(CC_INDEX, params=params, stream=True)

for line in response.iter_lines():
    if line:
        data = json.loads(line)
        url = data.get("url")
        if url and url.startswith("http"):
            output_urls.append(url)

with open("urls.txt", "w") as f:
    for u in output_urls:
        f.write(u + "\n")

print(f"Saved {len(output_urls)} URLs.")
