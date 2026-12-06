import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2,3"
os.environ["TIKTOKEN_CACHE_DIR"] = "LightRAG/tiktoken_cache"
import json
from pathlib import Path
from typing import Any, Dict, List
import torch
import re
torch.cuda.empty_cache()
from sklearn.metrics import f1_score, mean_squared_error,accuracy_score,mean_absolute_error

ANSWER_FILE="PGM/baseline/HyperGraphRAG/KG-v3/KG-gemini-3.5-flash-lite/answer.json"

int_fields = ("days_at_home",)
bool_fields = ("infective", "pneumonia", "antibiotics")

def norm_text(text: Any):
    return str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()

def parse_assistant_fields(text: str):
    content = norm_text(text).lower()
    parsed: Dict[str, Any] = {}

    for field in bool_fields:
        m = re.search(rf"{field}\s*:\s*(yes|no)", content)
        parsed[field] = m.group(1) if m else None
    
    m_day = re.search(r"days[\s_-]*at[\s_-]*home\s*:\s*(-?\d+)", content)
    parsed["days_at_home"] = int(m_day.group(1)) if m_day else None

    return parsed

with open("PGM/dataset/test.json", "r", encoding="utf-8") as f:
    gold_data = json.load(f)

answer_data = []

with open(ANSWER_FILE, "r", encoding="utf-8") as f:
    answer_data = json.load(f)

count = {"pneu":[], "inf":[], "antibiotics":[],"days_at_home":[]}
co = 0
for index, v in gold_data.items():
    for kk, vv in count.items():
        if not kk == "days_at_home":
            if v[kk] == "yes":
                vv.append(1)
            elif v[kk] == "no":
                vv.append(0)
        else:
            vv.append(v[kk]) # days_at_home直接append 数值，后面再计算mse等指标

    if index not in answer_data.keys():
        print(index)
        
    co+=1
    if co == len(answer_data):
        break


count1 = {"pneu":[], "inf":[], "antibiotics":[],"days_at_home":[]}
key_map = {"infective": "inf", "pneumonia": "pneu"}
# format check
wrong, wrong1 = [], []
for index, v in answer_data.items():
    answer = parse_assistant_fields(v["answer"])
    if None in answer.values():
        print(f"{index} : None in answer.values")
        wrong.append(index)
    elif not isinstance(answer['days_at_home'],int):
        print(f"{index} days wrong")
        wrong.append(index)

if wrong == []:
    for index, v in answer_data.items():
        d = parse_assistant_fields(v["answer"])
        answer = {key_map.get(k, k): v for k, v in d.items()}
        for kk, vv in count1.items():
            if not kk == "days_at_home":
                if answer[kk] == "yes":
                    vv.append(1)
                elif answer[kk] == "no":
                    vv.append(0)
                else:
                    wrong1.append(index)
                    print(index, kk, answer[kk])
                    #vv.append(-1)
            else:
                vv.append(answer[kk])

    if not wrong1 == []:
        print("wrong1: ", wrong1)
        exit()

    #print(count1['days_at_home'])
    for k in count1.keys():
        if not k == "days_at_home":
            #f1 = f1_score(count[k], count1[k], average='binary')
            #print(k,f1)
            print(k,accuracy_score(count[k], count1[k]))
            c =0
            for d1, d2 in zip(count[k], count1[k]):
                if d1 == d2:
                    c+=1
            print(k, c/len(count[k]))
        else:
            print(k)
            print("mae",mean_absolute_error(count[k], count1[k]))
            c = 0
            for d1, d2 in zip(count[k], count1[k]):
                if d1 == d2:
                    c+=1
            print("exact acc:",c/len(count[k]))
            count2, count3 = [], []
            for d1,d2 in zip(count[k], count1[k]):
                if d2 == -1:
                    continue
                else:
                    count2.append(d1)
                    count3.append(d2)
            print("mae_1",mean_absolute_error(count2, count3))
            print(len(count3))
else:
    print("wrong: ", wrong)
