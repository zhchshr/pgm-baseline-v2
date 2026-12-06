# 文件组织

本目录包含两个 RAG baseline（HyperGraphRAG、LightRAG）的核心代码、知识库构造与问答脚本，以及指标评估和时间统计的参考实现。

## 目录结构

```text
PGM/baseline/
├── HyperGraphRAG/
│   ├── hypergraphrag/          # 核心代码
│   ├── hyper-insert.py         # 知识库构造运行脚本
│   ├── hyper-query.py          # 问答任务运行脚本
│   ├── KG-v3/                  # 知识库保存路径
│   └── requirements.txt        # 环境依赖
│
├── LightRAG/
│   ├── lightrag/               # 核心代码
│   ├── light-insert.py         # 知识库构造运行脚本
│   ├── light-query.py          # 问答任务运行脚本
│   └── KG-v2/                  # 知识库保存路径
│
├── accuracy_eval.py            # 指标评估参考代码
└── time_count.py               # 时间统计参考代码
```

## 备注

### 更换模型

- 更换LLM：在对应 baseline 的 insert / query 脚本中修改 API 地址（base_url）、模型名（model）和 API Key 即可；

- 更换embedding model：

    - LightRAG：在 PGM/baseline/LightRAG/lightrag/utils.py 第 60 行修改。

    - HyperGraphRAG：在 insert / query 脚本中修改模型名与 embedding 维度。

### 关闭思考

两个 baseline 中用于关闭 LLM 思考模式的 `extra_body` 参数因模型厂商而异，不能通用。切换模型时需同步调整对应的 `extra_body` 参数；若使用 `THINKING_CONFIGS` 表中未收录的模型，请先在表中补充该模型的配置项。
