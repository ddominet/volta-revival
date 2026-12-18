#!/usr/bin/env python3
"""Greedy answers to twelve fixed prompts (temperature 0), saved so that two runs can be compared text for text.

    qwen4_repeat_probe.py URL OUT.json [MODEL] [API_KEY]

Run it against servers whose expert caches differ (a full one, one started with a smaller --expert-cache-mib) and
compare the files: with the default settings every answer is the same. Only the standard library is used.
"""
import json, sys, urllib.request
url, out = sys.argv[1], sys.argv[2]
PROMPTS = [
    "Write a Python function that merges overlapping intervals and explain its complexity.",
    "Explain how a B-tree keeps itself balanced during insertions.",
    "Summarise the causes of the French Revolution in six sentences.",
    "Derive the quadratic formula step by step.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "Describe how TCP congestion control works, including slow start and fast recovery.",
    "Give a recipe for vegetable soup with exact quantities and steps.",
    "Explain the difference between a mutex and a semaphore with examples in C.",
    "What is the proof that the square root of 2 is irrational?",
    "Write a SQL query that finds the second highest salary per department and explain it.",
    "Describe the life cycle of a star like the Sun.",
    "Explain how garbage collection works in a generational collector.",
]
texts = []
for i, p in enumerate(PROMPTS):
    body = json.dumps({"model": sys.argv[3] if len(sys.argv) > 3 else "qwen4-35b-a3b",
                       "messages": [{"role": "user", "content": p}], "max_tokens": 300, "temperature": 0,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", body,
                                 {"Content-Type": "application/json", "Authorization": "Bearer " + (sys.argv[4] if len(sys.argv) > 4 else "")})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    m = d["choices"][0]["message"]
    texts.append((m.get("reasoning_content") or "") + "|" + (m.get("content") or ""))
    print(i, len(texts[-1]), flush=True)
json.dump(texts, open(out, "w"))
