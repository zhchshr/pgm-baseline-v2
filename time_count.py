import csv
import json
from pathlib import Path

WORKING_DIR = Path("PGM/baseline/HyperGraphRAG/KG-v3/KG-gpt-6-luna")
insert_file = WORKING_DIR / "time_insert.csv"
query_file = WORKING_DIR / "answer.json"

with open(insert_file, 'r') as file:
    reader = csv.reader(file)
    rows = list(reader)

insert_time = 0
for row in rows:
    insert_time += float(row[1])

print(f"total insert time:{insert_time}")

with open(query_file, 'r', encoding='utf-8') as f:
    data = json.load(f)

r_time, a_time = 0, 0
for index, info in data.items():
    if 'retrieval_time' in info.keys(): # hypergraphrag
        r_time+=info['retrieval_time']
        a_time+=info['answer_time']
    else: #lightrag，两个baseline时间记录格式不一样
        r_time+=info["time"][0]
        a_time+=info["time"][1]

print(f"average retrieval time:{r_time/len(data)}")
print(f"average answer time:{a_time/len(data)}")