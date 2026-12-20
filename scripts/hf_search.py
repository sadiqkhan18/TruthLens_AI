import sys
from huggingface_hub import HfApi

api = HfApi()
queries = sys.argv[1:] or [
    "genimage",
    "ai generated images real",
    "ai generated image detection",
]

seen = set()
for q in queries:
    print(f"\n##### search: {q}")
    try:
        results = list(api.list_datasets(search=q, limit=40))
    except Exception as e:
        print("search failed:", e)
        continue
    results.sort(key=lambda d: (d.downloads or 0), reverse=True)
    for d in results[:15]:
        if d.id in seen:
            continue
        seen.add(d.id)
        lic = [t for t in (d.tags or []) if t.startswith("license:")]
        print(f"{d.id} | downloads={d.downloads} | {lic}")