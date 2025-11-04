## 抽象 LLM 接入（OpenAI 兼容）+ Qwen + ChromaDB（本地向量库）

### 功能特性
- ✅ **通用 OpenAI 接口封装**：支持 DashScope（Qwen）、OpenAI、ModelScope 等兼容接口
- ✅ **YAML 提示词管理**：支持变量替换的提示词模板
- ✅ **流式对话支持**：支持流式输出和思维链（thinking）显示
- ✅ **向量嵌入生成**：支持 text-embedding-v4 等模型，可配置维度与编码格式
- ✅ **本地向量库**：使用 ChromaDB 持久化存储，支持文档分块入库与相似度检索

### 目录结构
```
yuanchengproject/
├── src/
│   ├── __init__.py
│   ├── config.py              # 环境配置与模型默认值
│   ├── llm_client.py          # OpenAI 兼容客户端（支持流式/thinking）
│   ├── prompt_loader.py       # YAML 提示词加载与变量渲染
│   └── vectorstore.py         # ChromaDB 向量库封装
├── examples/
│   ├── __init__.py
│   ├── test_chat.py           # 基础对话示例（YAML 提示词）
│   ├── test_embeddings_chroma.py  # 向量入库与检索示例
│   └── ingest_txt_chroma.py   # TXT 文件分块入库示例
├── prompts/
│   └── qwen_example.yaml       # 示例提示词模板
├── data/
│   └── sample.txt             # 示例文本文件
├── chroma/                     # ChromaDB 持久化目录（自动创建）
├── requirements.txt
└── README.md
```

### 快速开始

#### 1. 环境要求
- Python 3.10+
- 安装依赖：
```bash
pip install -r requirements.txt
```

#### 2. 配置环境变量

创建 `.env` 文件（或在系统环境变量中设置）：

**Qwen / DashScope（推荐国内使用）**
```bash
LLM_PROVIDER=qwen
DASHSCOPE_API_KEY=你的DashScope密钥
QWEN_COMPAT_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

# 默认模型
CHAT_MODEL=qwen-plus
EMBEDDING_MODEL=text-embedding-v3

```

**OpenAI**
```bash
LLM_PROVIDER=openai
OPENAI_API_KEY=你的OpenAI密钥
OPENAI_BASE_URL=  # 一般留空（使用官方地址）
```



**ChromaDB 持久化目录**
```bash
CHROMA_PERSIST_DIR=./chroma
```

### 使用示例

#### 示例 1：基础对话（使用 YAML 提示词）

```bash
# 模块化运行（推荐）
python -m examples.test_chat

# 或直接运行
python examples/test_chat.py
```

#### 示例 2：向量入库与相似度检索

```bash
python -m examples.test_embeddings_chroma
# 或
python examples/test_embeddings_chroma.py
```

#### 示例 3：TXT 文件分块入库

```bash
# 基本用法：将文件分块后入库
python examples/ingest_txt_chroma.py --file data/sample.txt

# 自定义参数：指定集合名、分块大小、重叠
python examples/ingest_txt_chroma.py \
    --file data/sample.txt \
    --collection my_docs \
    --chunk_size 800 \
    --chunk_overlap 100

# 入库后立即检索
python examples/ingest_txt_chroma.py \
    --file data/sample.txt \
    --query "如何进行数据分块？"
```

### YAML 提示词格式

`prompts/qwen_example.yaml`：
```yaml
greeting:
  messages:
    - role: system
      content: "You are a helpful AI assistant. Answer concisely in Chinese."
    - role: user
      content: "請用中文打招呼給${name}，並簡述今天的天氣主題：${topic}"

summarize:
  messages:
    - role: system
      content: "You are an assistant that summarizes text into bullet points in Chinese."
    - role: user
      content: "將以下文本用3點摘要：\n${text}"
```

使用 `${变量名}` 占位，运行时通过 `YamlPromptLoader.build_messages("greeting", {"name": "小王", "topic": "陰天轉晴"})` 替换。

### 代码示例

#### 流式对话（支持思维链）

```python
from src.llm_client import LLMClient

client = LLMClient()
messages = [{"role": "user", "content": "9.9和9.11谁大"}]

# 流式输出（支持 thinking）
response = client.chat(
    messages=messages,
    model="Qwen/Qwen3-8B",
    stream=True,
    extra_body={"enable_thinking": True}
)

done_thinking = False
for chunk in response:
    thinking_chunk = chunk.choices[0].delta.reasoning_content
    answer_chunk = chunk.choices[0].delta.content
    if thinking_chunk:
        print(thinking_chunk, end="", flush=True)
    elif answer_chunk:
        if not done_thinking:
            print("\n\n === Final Answer ===\n")
            done_thinking = True
        print(answer_chunk, end="", flush=True)
```

#### 向量入库与检索

```python
from src.vectorstore import ChromaVectorStore

store = ChromaVectorStore(collection_name="my_docs")

# 添加文档
docs = ["文档内容1", "文档内容2"]
store.add_texts(
    texts=docs,
    metadatas=[{"source": "doc1"}, {"source": "doc2"}],
    ids=["doc-1", "doc-2"],
    dimensions=1024,  # 可选：指定向量维度
    encoding_format="float"  # 可选：编码格式
)

# 相似度检索
results = store.similarity_search("查询问题", k=5)
for r in results:
    print(f"ID: {r['id']}, Distance: {r['distance']}, Doc: {r['document']}")
```

### 架构说明

- **LLMClient**：封装 OpenAI 兼容接口，支持：
  - 非流式对话（自动处理 ModelScope 的 `enable_thinking=False` 要求）
  - 流式对话（支持思维链显示）
  - 向量嵌入生成（支持 dimensions、encoding_format 参数）

- **ChromaVectorStore**：向量库封装
  - `_client`：Chroma 持久化客户端
  - `_embedding_client`：嵌入向量生成客户端（LLMClient）
  - 支持文档分块入库、相似度检索

- **向量检索流程**：
  1. 外部调用 embedding 模型生成向量
  2. 向量写入 ChromaDB
  3. 查询时同样外部生成查询向量
  4. ChromaDB 内部进行 KNN 相似度检索

### 注意事项

1. **ModelScope 特殊要求**：
   - 非流式调用必须设置 `enable_thinking=False`
   - 流式调用才支持 `enable_thinking=True`
   - 代码已自动处理此逻辑

2. **ChromaDB 集合管理**：
   - 同一 `persist_directory` 下可创建多个集合（通过 `collection_name` 区分）
   - 不同 `CHROMA_PERSIST_DIR` 对应不同的数据库实例

3. **环境变量加载**：
   - 优先从 `.env` 文件加载
   - 支持 `local.env` 作为备选
   - 也可通过系统环境变量设置

### 许可证

本项目采用 MIT 许可证。
