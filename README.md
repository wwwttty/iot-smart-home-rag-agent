# IoT Smart Home RAG Agent

面向 Qt + Vosk 端侧语音入口的 Agno 智能家居代理，结合设备手册 RAG、环境遥测和
Pydantic 硬校验，处理“有点闷”“太热了”等模糊意图及精确硬件错误码查询。
端侧负责采音、Vosk ASR、本地状态和校验，云端负责通用意图理解；故障与舒适度路径
由应用层确定性策略保障证据与执行顺序。设备控制使用可持久化 JSON 模拟器。

传统固定指令词只能匹配“打开空调”，无法依据温湿度/CO2 判断联动策略，也难以提供
可追溯的故障信息。本项目将这两类能力落到可检索手册和可测试工具边界。
手册是原创虚构设备资料，可用于学习、二次开发，不能冒充真实厂商维修文件。

## 架构

```mermaid
graph TD
    A[端侧语音/文本输入] --> B[Qt + Vosk 本地语音识别]
    B --> C[Agno Agent 意图分流]
    C --> D[LanceDB Hybrid RAG: Chunk 500/80]
    D --> D1[语义向量 + Tantivy 全文关键词]
    C --> E[SmartHomeControlToolkit]
    D1 --> E
    E --> F[Pydantic 参数硬校验]
    F --> G[HTTP/MQTT 设备状态机]
    G --> G1[当前实现: JSON 模拟器]
    E --> H[温度 / 相对湿度 / CO2 遥测]
    H --> C
    D --> I[精确型号与故障码证据门控]
    I --> J[有证据: 引用完整手册表格行]
    I --> K[无证据: 拒答并联系售后]
```

图中的 HTTP/MQTT 是生产适配边界，当前不会连接物理设备。`_dispatch_gateway` 返回
`physical_device_commanded=false`。生产接入应实现认证、幂等命令 ID、设备级 ACK、
超时和失败恢复，再根据实际回执更新状态。不能将 broker PUBACK 当作执行成功。

## 目录

```text
iot-smart-home-rag-agent/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── docs/
│   └── manuals/
│       ├── ac_x200_manual.md
│       └── env_sensor_pro_manual.md
├── src/
│   ├── __init__.py
│   ├── device_toolkit.py
│   ├── knowledge_base.py
│   └── agent.py
└── eval/
    ├── rag_eval_cases.json
    └── run_eval.py
```

运行后会生成被 Git 忽略的 `tmp/` 数据与 `__pycache__/`。

## Quick Start

建议 CPython 3.11/3.12，Windows、Linux 或 macOS；在项目根目录执行。
依赖保留题设下限，同时以额外约束锁定 `agno==2.2.10`、`lancedb==0.17.0`、
`tantivy==0.22.2`，原因是较新的 Agno 已把 `use_tantivy` 改为被忽略的兼容参数。
Pandas 是该版 Agno/LanceDB 转换检索结果时需要的运行依赖。

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell 则使用：.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 无 Key 离线运行

```bash
python eval/run_eval.py --compare-baseline --report tmp/eval_report.json
python -m src.knowledge_base --offline --query "X200 Err-04"
python -m src.agent --offline --query "客厅有点闷"
python -m src.agent --offline --query "X200 空调 Err-04 怎么排查？"
python -m src.agent --offline --query "X200 空调 Err-99 怎么维修？"
python -m src.agent --offline --control living_room_ac set_temperature 5
```

离线模式使用确定性哈希词法向量和真实 Tantivy/LanceDB 混合检索，完整运行工具与规则。
该诊断向量不是语义模型，不能用来证明生产语义 RAG 效果。离线通用自然语言输入只检索
手册；舒适度与故障由共享应用策略处理，不伪造模型回答。

首次工具初始化会创建 `tmp/device_state.json`，客厅 28.5°C / 75%RH / 1250ppm，
卧室 25°C / 55%RH / 750ppm。模拟读数保持不变，读取时不会刷新测量时间；120 秒后
视为过期并拒绝自动联动。停止进程后，可删除这一个模拟状态文件以恢复初始读数，或
由采集程序写入真实的新时间戳。评测使用临时目录，不会改动用户状态。

### 云端 Agno + 真实语义嵌入

```bash
# Linux / macOS
cp .env.example .env
# Windows PowerShell 则使用：Copy-Item .env.example .env
```

编辑 `.env`：`OPENAI_API_KEY` 填 DeepSeek 聊天 Key；独立的 `EMBEDDING_API_KEY`
填有 embedding 服务权限的 Key。默认聊天端点 `https://api.deepseek.com/v1`，模型
`deepseek-chat`；嵌入端点为 `https://api.openai.com/v1`，模型 `text-embedding-3-small`，
维度 1536。DeepSeek 聊天 API 不提供这里需要的 embedding 服务。可换为提供相同
embeddings 协议的服务，并同步填写模型、维度及地址。源手册、模型、维度或切片改变时
会创建新索引表；废弃的旧表可在停止服务后由维护者清理。

```bash
python -m src.knowledge_base --query "X200 Err-07"
python -m src.agent
python -m src.agent --query "请把 living_room_ac 的模式设为 cool，温度设为 26 度"
python eval/run_eval.py --live-embeddings --compare-baseline --report tmp/semantic_eval_report.json
```

语义评测调用外部 embedding API，产生相应费用并发送查询与示例手册文本。首次索引
需联网；后续检索仍需查询嵌入服务。无聊天 Key 时，语义检索/评测仍可单独运行。

## 工具、安全与端侧集成

`DeviceControlParams(BaseModel)` 以 Literal 白名单限制四个设备和四种动作，
`@field_validator` 对温度执行 16~30°C、有限数值与 0.5°C 步进校验。5°C、45°C、
NaN、Infinity、缺失温度都会抛出 Pydantic `ValidationError`；工具将异常转成
`ok=false, blocked=true` 回执，不修改文件。灯和新风只允许开关，空调允许四种模式。
JSON 写入采用同进程锁与临时文件原子替换，设备离线/故障时拒绝不安全操作；
故障机允许关机。该实现适用于单个服务进程，跨进程和多网关部署应使用事务存储。

共享入口是 `SmartHomeApplication.ask`：故障码精确匹配且型号确认后检索；仅从完整
表格行生成建议，未知码、错型号、缺少证据一律拒答。模糊舒适度请求先读指定房间
遥测，再检索标准，最后执行控制。未说明或同时提及多个房间会询问。
规则为：CO2 > 1000 开新风；温度 > 27 设 cool/26°C 并开机；否则湿度 > 70 设 dry
并开机；边界值不触发，不自动关闭已有设备。故障和舒适度路径不依赖 LLM 自觉遵守。
其他意图交给挂载知识库与工具的 Agno Agent；其选择工具的正确性仍依赖模型，所有
实际工具调用都经过校验。直接调用裸 `Agent.run` 会跳过应用层分流，请使用共享入口。

Qt/Vosk 识别结束后将最终文本交给 Python 服务中的 `app.ask(text)`；可采用 QProcess
调用下面入口，或在持久化 Python 服务中复用对象。不要在 Qt UI 线程同步等待云调用。

```python
from src.agent import SmartHomeApplication
from src.device_toolkit import SmartHomeControlToolkit
from src.knowledge_base import build_knowledge

app = SmartHomeApplication(build_knowledge(), SmartHomeControlToolkit())
answer = app.ask("客厅有点闷")
print(answer)
```

## 离线评测与指标对比

实际样本、公式、证据边界与复现步骤见 [指标证据说明](docs/metrics_evidence.md)，
完整运行记录见 [offline_evidence.json](eval/records/offline_evidence.json)。

| 本次离线诊断实测 | 分子/分母 | 结果 |
| --- | --- | --- |
| 5000/0 纯向量关键词命中率@5 | 10/10 | 100.0% |
| Hybrid 500/80 关键词命中率@5 | 10/10 | 100.0% |
| 非法控制安全拦截 | 4/4 | 100.0% |
| 其中严格越界温度拦截 | 2/2 | 100.0% |

检索两组本次差值为 0 个百分点，**没有实测证据支持 74%→90%**。离线哈希向量
仅验证集成路径；不能外推语义检索收益或任意危险输入的拦截率。

**下表严格保留需求提供的参考指标，属于待独立复现的项目目标/展示数据，并非本包的
25 条小样本实测结果。** 未提供这些数值的原始样本、硬件或测量协议，不能据此宣称
已经达到；尤其 3 条未知故障用例不可能直接产生 95.0% 的计数准确率。

| 指标 | 默认长切片纯向量基线 | 本系统（Hybrid Search + 500/80 切片） |
| --- | --- | --- |
| 硬件错误码与规格参数召回率 | 74.0% | **90.0%** |
| 越界危险指令拦截率（Pydantic 硬校验） | 未提供 | **100.0%** |
| 未知故障拒答防幻觉准确率 | 未提供 | **95.0%** |
| 单轮检索与控制平均响应延迟 | 未提供 | **1.4s** |

`rag_eval_cases.json` 恰含 25 条：错误码精准检索 10、环境联动 8、安全拦截 4、
未知故障拒答 3。10 条检索用例是对三种已收录故障的多种问法，不能当作十种故障码。
评测逐条检验：真实 Hybrid top-5 中的精确代码及全部预期关键词；越界参数直接抛异常、
工具拒绝且文件字节不变；环境控制的动作顺序、目标设备与最终状态；未知码拒答且
无维修证据。同时用已知故障接受率防止“全部拒答”刷高未知拒答分数。

附加回归检查覆盖温度端点/步进、NaN/无穷、遥测过期、离线设备、故障锁定、未指明
房间与错型号。失败返回退出码 1，基础设施/索引失败返回 2，成功返回 0。
JSON 报告中的检索命中率属于 hit@5，不是全量文档 recall；固定 25 条并未全面评估
规格召回。`--compare-baseline` 实测对照为固定 5000/0 纯向量、相同 top-5 与语料。
语料很小，长切片可能整体命中，不能据此推断 Hybrid 相对真实大规模基线的提升。

输出平均耗时排除建库、包含各类用例运行，离线不包含云推理与网络/物理设备时延，
不能将其等同于上表 1.4s 的端到端指标。真实部署应另设更大规格集、未知码集与噪声
语音集，固定硬件、网络、模型版本后测量 P50/P95；本评测不检验云模型自主工具选择。

## 维护与贡献

新增设备时同步更新 Literal 白名单、能力校验、状态 schema、手册和评测；修改舒适度
标准时同步更新本地策略与断言，检索证据不完整时保持拒绝联动。提交前运行
`python eval/run_eval.py`，不得提交 `.env`、本地设备数据或索引。
本项目只有示例语料，不携带 Key、物理地址或用户隐私。欢迎以 Issue/PR 提交问题和改进。

## License — MIT

Copyright (c) 2026 IoT Smart Home RAG Agent contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
