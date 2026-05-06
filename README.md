# 从 Deep Agents 学习 LangGraph Agent 搭建：10 个可复用的设计模式

> 基于 [LangChain Deep Agents](https://github.com/langchain-ai/deepagents) 源码分析，提炼出 10 个可用于自己搭建 LangGraph Agent 的核心设计模式。按学习难度分层，从入门到专家。

## 目录

- [第一层：基础模式（入门）](#第一层基础模式入门)
  - [模式 1：声明式 Agent 构建](#模式-1声明式-agent-构建)
  - [模式 2：系统提示词三段式](#模式-2系统提示词三段式)
  - [模式 3：工具即函数](#模式-3工具即函数)
- [第二层：中间件模式（进阶）](#第二层中间件模式进阶)
  - [模式 4：Middleware 链 — 最核心的设计](#模式-4middleware-链--最核心的设计)
  - [模式 5：大结果驱逐](#模式-5大结果驱逐)
- [第三层：架构模式（高级）](#第三层架构模式高级)
  - [模式 6：Backend 抽象 — 存储与逻辑分离](#模式-6backend-抽象--存储与逻辑分离)
  - [模式 7：子代理隔离](#模式-7子代理隔离)
  - [模式 8：渐进式披露](#模式-8渐进式披露)
- [第四层：高级模式（专家）](#第四层高级模式专家)
  - [模式 9：Profile 驱动的多模型适配](#模式-9profile-驱动的多模型适配)
  - [模式 10：权限模型](#模式-10权限模型)
- [学习路线图](#学习路线图)
- [Deep Agents 架构速览](#deep-agents-架构速览)
- [参考资源](#参考资源)

---

## 第一层：基础模式（入门）

### 模式 1：声明式 Agent 构建

**Deep Agents 做法：**

```python
# 一个函数搞定一切，所有能力通过参数声明
agent = create_deep_agent(
    model="anthropic:claude-sonnet-4-6",
    tools=[search, code_execute],
    system_prompt="你是...",
    subagents=[researcher],
)
```

**你该学的：**

不要手动拼 LangGraph 的 `StateGraph` + `add_node` + `add_edge`。封装一个工厂函数，把图的构建细节藏起来，对外只暴露声明式参数。

```python
def create_my_agent(
    model: str,
    tools: list = None,
    prompt: str = "",
    sub_agents: list = None,
) -> CompiledStateGraph:
    """声明式 Agent 工厂函数"""
    graph = StateGraph(MyState)
    # ... 内部自动配置节点、边、条件路由
    return graph.compile()
```

**核心思想：** 对外声明"要什么"，内部处理"怎么做"。

---

### 模式 2：系统提示词三段式

**Deep Agents 做法：**

```
[用户 prompt] + [框架 BASE prompt] + [Profile suffix]
```

三段拼接，各司其职：用户定义任务、框架定义行为准则、Profile 定义模型特化行为。

**你该学的：**

系统提示词不要写成一坨。分成三层：

```python
def build_system_prompt(user_prompt: str, profile: dict) -> str:
    # 第一层：框架级，定义 agent 基本行为准则（不变）
    base = """你是一个 AI 助手。工作流程：理解 → 行动 → 验证。
保持简洁直接，不要过度解释。"""

    # 第二层：场景级，针对特定任务/模型的补充（可变）
    suffix = profile.get("suffix", "")

    return f"{user_prompt}\n\n{base}\n\n{suffix}"
```

**核心思想：** 提示词是可组合的，不是写死的。

---

### 模式 3：工具即函数

**Deep Agents 做法：**

```python
# 工具可以是 BaseTool、callable、dict，统一处理
tools = [search_tool, my_function, {"name": "x", "description": "..."}]
```

**你该学的：**

封装一个工具注册表，统一处理不同来源的工具：

```python
from langchain_core.tools import BaseTool, StructuredTool

def normalize_tools(tools: list) -> list[BaseTool]:
    """将各种格式的工具统一为 BaseTool"""
    result = []
    for tool in tools:
        if isinstance(tool, BaseTool):
            result.append(tool)
        elif callable(tool):
            result.append(StructuredTool.from_function(tool))
        elif isinstance(tool, dict):
            result.append(StructuredTool(
                name=tool["name"],
                description=tool["description"],
                func=tool["func"],
                args_schema=tool.get("schema"),
            ))
    return result
```

**核心思想：** 统一接口，降低使用门槛。

---

## 第二层：中间件模式（进阶）

### 模式 4：Middleware 链 — 最核心的设计

**Deep Agents 做法：**

```python
# 每个关注点是一个 middleware，有标准化钩子
class MyMiddleware(AgentMiddleware):
    def before_agent(self, state): ...        # agent 启动前
    def wrap_model_call(self, request): ...   # 模型调用前
    def wrap_tool_call(self, tool_name, result): ...  # 工具执行后
```

Deep Agents 用 13 个中间件覆盖了：任务规划、文件系统、子代理、记忆、技能、摘要、权限、缓存等所有横切关注点。

**你该学的：**

这是 Deep Agents 最值得学的模式。定义一个 middleware 基类：

```python
from abc import ABC, abstractmethod
from typing import Any


class AgentMiddleware(ABC):
    """Agent 中间件基类 — 所有横切关注点的基础"""

    def before_agent(self, state: dict) -> dict | None:
        """agent 启动前调用，可修改状态"""
        return None

    def wrap_model_call(self, request: dict) -> dict | None:
        """模型调用前调用，可修改请求（提示词、工具列表等）"""
        return None

    def wrap_tool_call(self, tool_name: str, result: str, state: dict) -> str | None:
        """工具执行后调用，可修改结果"""
        return None

    def after_agent(self, state: dict) -> dict | None:
        """agent 结束后调用"""
        return None
```

**实际应用 — 三个必备中间件：**

```python
# 1. 记忆注入中间件
class MemoryMiddleware(AgentMiddleware):
    """启动时注入记忆到系统提示词"""
    def __init__(self, memory_path: str):
        self.memory_path = memory_path

    def before_agent(self, state):
        with open(self.memory_path) as f:
            state["memory"] = f.read()

    def wrap_model_call(self, request):
        if memory := request.get("state", {}).get("memory"):
            request["system"] += f"\n\n## 持久记忆\n{memory}"
        return request


# 2. 上下文压缩中间件
class SummarizationMiddleware(AgentMiddleware):
    """上下文过长时自动压缩"""
    def __init__(self, max_tokens: int = 100_000):
        self.max_tokens = max_tokens

    def wrap_model_call(self, request):
        messages = request.get("messages", [])
        total = sum(count_tokens(m) for m in messages)
        if total > self.max_tokens:
            # 保留最近 10 条，其余压缩为摘要
            summary = summarize(messages[:-10])
            request["messages"] = [summary] + messages[-10:]
        return request


# 3. 权限检查中间件
class PermissionMiddleware(AgentMiddleware):
    """工具执行前权限检查"""
    def __init__(self, rules: list[dict]):
        self.rules = rules

    def wrap_tool_call(self, tool_name, result, state):
        path = state.get("current_tool_args", {}).get("path", "")
        for rule in self.rules:
            if rule["tool"] == tool_name and match(path, rule["path"]):
                if rule["mode"] == "deny":
                    return "操作被拒绝：权限不足"
        return result
```

**在 LangGraph 中集成 middleware 链：**

```python
class MiddlewareAgent:
    def __init__(self, middleware: list[AgentMiddleware] = None):
        self.middleware = middleware or []

    def _run_before_hooks(self, state: dict):
        for mw in self.middleware:
            result = mw.before_agent(state)
            if result:
                state.update(result)

    def _run_model_call_hooks(self, request: dict) -> dict:
        for mw in self.middleware:
            result = mw.wrap_model_call(request)
            if result:
                request = result
        return request

    def _run_tool_call_hooks(self, tool_name: str, result: str, state: dict) -> str:
        for mw in self.middleware:
            new_result = mw.wrap_tool_call(tool_name, result, state)
            if new_result is not None:
                result = new_result
        return result
```

**核心思想：** 横切关注点（记忆、摘要、权限、缓存）不要写进主逻辑，用 middleware 链组合。每个 middleware 只做一件事。

---

### 模式 5：大结果驱逐

**Deep Agents 做法：**

```
工具返回 50KB 内容
  → 写入后端文件 /large_tool_results/xxx.txt
  → 返回截断预览（2000 字符）+ 文件路径引用
```

这防止了单个工具结果占满整个上下文窗口。

**你该学的：**

在 middleware 中实现：

```python
import uuid


class LargeResultEvictionMiddleware(AgentMiddleware):
    """大结果驱逐 — 防止单个工具结果占满上下文"""

    def __init__(self, threshold: int = 5000, backend=None):
        self.threshold = threshold
        self.backend = backend  # 存储后端

    def wrap_tool_call(self, tool_name, result, state):
        if len(result) <= self.threshold:
            return result

        # 写入后端存储
        path = f"/tool_results/{tool_name}_{uuid.uuid4().hex[:8]}.txt"
        self.backend.write(path, result)

        # 返回截断预览 + 路径引用
        preview = result[:2000]
        return (
            f"{preview}\n\n"
            f"... [结果过大，已写入 {path}，共 {len(result)} 字符]\n"
            f"需要完整内容请用 read_file 读取该文件。"
        )
```

**核心思想：** 永远不要让单个工具结果占满上下文窗口。宁可多一次 read_file 调用，也不要溢出。

---

## 第三层：架构模式（高级）

### 模式 6：Backend 抽象 — 存储与逻辑分离

**Deep Agents 做法：**

```python
# 同一套 middleware，零改动切换后端
agent_memory  = create_deep_agent(backend=StateBackend())              # 内存
agent_fs      = create_deep_agent(backend=FilesystemBackend("./"))     # 文件系统
agent_sandbox = create_deep_agent(backend=LangSmithSandbox(...))       # 远程沙箱
agent_composite = create_deep_agent(backend=CompositeBackend(          # 复合路由
    default=StateBackend(),
    routes={"/workspace/": FilesystemBackend("./")},
))
```

**你该学的：**

定义一个存储协议，让 agent 的文件操作与存储实现完全解耦：

```python
from abc import ABC, abstractmethod


class StorageBackend(ABC):
    """存储后端协议 — agent 的"文件系统"不一定是真的文件系统"""

    @abstractmethod
    async def read(self, path: str) -> str: ...

    @abstractmethod
    async def write(self, path: str, content: str) -> None: ...

    @abstractmethod
    async def list_dir(self, path: str) -> list[str]: ...

    async def execute(self, command: str) -> str:
        raise NotImplementedError("此后端不支持命令执行")


class MemoryBackend(StorageBackend):
    """内存存储 — 用于测试和临时会话"""
    def __init__(self):
        self.files: dict[str, str] = {}

    async def read(self, path: str) -> str:
        return self.files.get(path, "")

    async def write(self, path: str, content: str) -> None:
        self.files[path] = content

    async def list_dir(self, path: str) -> list[str]:
        prefix = path.rstrip("/") + "/"
        return [k for k in self.files if k.startswith(prefix)]


class LocalBackend(StorageBackend):
    """本地文件系统 — 真实磁盘读写"""
    def __init__(self, root: str = "."):
        self.root = os.path.abspath(root)

    async def read(self, path: str) -> str:
        full = os.path.join(self.root, path.lstrip("/"))
        with open(full) as f:
            return f.read()

    async def write(self, path: str, content: str) -> None:
        full = os.path.join(self.root, path.lstrip("/"))
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w") as f:
            f.write(content)


class SandboxBackend(StorageBackend):
    """远程沙箱 — Docker / 云函数"""
    async def execute(self, command: str) -> str:
        return await self.docker_client.exec(command)
```

**核心思想：** agent 的"文件系统"可以是内存、数据库、远程沙箱、S3。通过抽象层切换，middleware 零改动。

---

### 模式 7：子代理隔离

**Deep Agents 做法：**

```python
# 子代理有独立的状态、工具、模型、middleware
subagent = {
    "name": "researcher",
    "model": "openai:gpt-4o",
    "tools": [search],
    "system_prompt": "你是研究专家...",
}
# 子代理运行时排除父代理的 messages、todos、memory 等状态
EXCLUDED_KEYS = {"messages", "todos", "structured_response", "memory_contents"}
```

**你该学的：**

子代理不是"再调一次模型"，而是"隔离的 agent 实例"：

```python
EXCLUDED_STATE_KEYS = {"messages", "todos", "memory", "conversation_history"}


async def delegate_to_subagent(
    spec: dict,
    parent_state: dict,
    default_model: str,
) -> str:
    """将子任务委派给隔离的子代理"""

    # 1. 过滤父状态 — 子代理不需要知道父代理的对话历史
    filtered_state = {
        k: v for k, v in parent_state.items()
        if k not in EXCLUDED_STATE_KEYS
    }

    # 2. 用子代理自己的配置创建独立 agent
    sub_agent = create_my_agent(
        model=spec.get("model", default_model),
        tools=spec.get("tools", []),
        prompt=spec.get("system_prompt", ""),
    )

    # 3. 独立运行，只返回最终结果
    result = await sub_agent.ainvoke(filtered_state)
    return result["messages"][-1].content
```

**在 LangGraph 中作为工具暴露：**

```python
from langchain_core.tools import tool


def create_task_tool(subagents: dict, default_model: str):
    """创建 task 工具 — 模型通过调用此工具委派子任务"""

    @tool
    async def task(subagent_type: str, task_description: str) -> str:
        """将子任务委派给指定类型的子代理。

        Args:
            subagent_type: 子代理类型名称
            task_description: 任务描述
        """
        spec = subagents.get(subagent_type)
        if not spec:
            return f"未知子代理类型: {subagent_type}，可用: {list(subagents.keys())}"

        # 注入任务描述到子代理提示词
        spec = {**spec, "system_prompt": f"{spec['system_prompt']}\n\n## 当前任务\n{task_description}"}
        return await delegate_to_subagent(spec, {}, default_model)

    return task
```

**核心思想：** 子代理是独立的执行单元，有自己的上下文窗口和能力边界。父代理只看到子代理的最终结果，不共享状态。

---

### 模式 8：渐进式披露

**Deep Agents 做法：**

```
启动时：只注入技能名称和描述（几十个 token）
运行时：模型判断需要时，才用 read_file 加载完整 SKILL.md（几千个 token）
```

**你该学的：**

不要把所有上下文一次性塞进提示词。用"目录 + 按需加载"：

```python
class ProgressiveContextMiddleware(AgentMiddleware):
    """渐进式上下文 — 只注入索引，按需加载全文"""

    def __init__(self, knowledge_base: dict[str, str]):
        # knowledge_base = {"topic_a": "完整内容...", "topic_b": "..."}
        self.knowledge_base = knowledge_base

    def wrap_model_call(self, request):
        # 只注入目录（几十个 token）
        index = "\n".join(
            f"- **{name}**: {content[:80]}..."
            for name, content in self.knowledge_base.items()
        )
        request["system"] += (
            f"\n\n## 可用知识库\n{index}\n\n"
            "需要时请用 read_file 加载完整内容。不要一次性加载所有。"
        )
        return request
```

**更进一步 — 技能系统：**

```python
# 技能 = 目录下的 SKILL.md 文件
# 结构：
# skills/
#   blog-post/
#     SKILL.md       # YAML frontmatter + markdown 内容
#   code-review/
#     SKILL.md

# SKILL.md 格式：
# ---
# name: blog-post
# description: 写长篇博客文章
# ---
# # 博客写作技能
# ## 步骤
# 1. 先研究主题
# 2. 写大纲
# 3. 逐节写作
# ...

class SkillsMiddleware(AgentMiddleware):
    """技能系统 — 启动时扫描元数据，运行时按需加载"""

    def __init__(self, skills_dir: str):
        self.skills_dir = skills_dir
        self.skills_index = self._scan_skills()

    def _scan_skills(self) -> list[dict]:
        """只读取 YAML frontmatter，不加载全文"""
        skills = []
        for path in glob(f"{self.skills_dir}/*/SKILL.md"):
            with open(path) as f:
                content = f.read()
            # 解析 YAML frontmatter
            meta = parse_frontmatter(content)
            skills.append({
                "name": meta["name"],
                "description": meta["description"],
                "path": path,
            })
        return skills

    def wrap_model_call(self, request):
        # 注入技能目录（不是全文）
        index = "\n".join(
            f"- {s['name']}: {s['description']}"
            for s in self.skills_index
        )
        request["system"] += f"\n\n## 可用技能\n{index}\n\n需要时用 read_file 加载完整技能文档。"
        return request
```

**核心思想：** 上下文是稀缺资源。用"索引 + 按需加载"代替"全文注入"，可以支持数倍多的技能/知识而不溢出上下文。

---

## 第四层：高级模式（专家）

### 模式 9：Profile 驱动的多模型适配

**Deep Agents 做法：**

```python
# Claude Sonnet 和 GPT-5 自动使用不同的系统提示词、工具描述、middleware
agent = create_deep_agent(model="anthropic:claude-sonnet-4-6")  # 自动应用 Sonnet profile
agent = create_deep_agent(model="openai:gpt-5")                 # 自动应用 GPT profile
```

Deep Agents 维护了两套 Profile 注册表：
- **ProviderProfile** — 控制模型构建参数（`init_kwargs`）
- **HarnessProfile** — 控制运行时行为（系统提示词、工具描述、排除的工具/中间件）

**你该学的：**

不同模型有不同的"性格"和能力边界。用 profile 自动适配：

```python
PROFILES = {
    "anthropic": {
        "system_suffix": "\n\n用 <thinking> 标签组织你的内部思考。",
        "tool_desc_style": "详细、自然语言描述",
        "preferred_max_tokens": 200_000,
        "extra_middleware": ["AnthropicCachingMiddleware"],
    },
    "openai": {
        "system_suffix": "\n\n用 JSON 格式输出结构化结果。",
        "tool_desc_style": "简洁、函数式签名",
        "preferred_max_tokens": 128_000,
        "extra_middleware": [],
    },
    "google": {
        "system_suffix": "\n\n分步骤思考。",
        "tool_desc_style": "详细、带示例",
        "preferred_max_tokens": 1_000_000,
        "extra_middleware": [],
    },
}


def apply_profile(model_name: str, config: dict) -> dict:
    """自动应用模型 profile，用户配置优先"""
    provider = model_name.split(":")[0] if ":" in model_name else "default"
    profile = PROFILES.get(provider, PROFILES.get("default", {}))
    # 用户配置覆盖 profile 默认值
    return {**profile, **{k: v for k, v in config.items() if v is not None}}
```

**核心思想：** 不要为每个模型写一套代码。用 profile 注册表 + 合并语义，一套代码适配所有模型。

---

### 模式 10：权限模型

**Deep Agents 做法：**

```python
# 声明式权限，第一匹配生效
permissions = [
    FilesystemPermission(operations="write", paths=["/src/**"], mode="allow"),
    FilesystemPermission(operations="write", paths=["/secrets/**"], mode="deny"),
    FilesystemPermission(operations="read", paths=["/**"], mode="allow"),
]
```

**你该学的：**

agent 的工具调用需要权限控制，尤其是文件写入和命令执行：

```python
from fnmatch import fnmatch
from dataclasses import dataclass


@dataclass
class PermissionRule:
    tool: str         # 工具名，"*" 匹配所有
    path: str         # glob 模式
    mode: str         # "allow" 或 "deny"


class PermissionGate:
    """声明式权限门控 — 第一匹配生效，默认允许"""

    def __init__(self, rules: list[PermissionRule]):
        self.rules = rules

    def check(self, tool_name: str, path: str) -> tuple[bool, str]:
        """返回 (是否允许, 原因)"""
        for rule in self.rules:
            if (rule.tool == "*" or rule.tool == tool_name) and fnmatch(path, rule.path):
                if rule.mode == "deny":
                    return False, f"被规则拒绝: {rule.tool} {rule.path}"
                return True, f"被规则允许: {rule.tool} {rule.path}"
        return True, "默认允许"


# 使用示例
gate = PermissionGate([
    PermissionRule(tool="write_file", path="/secrets/**", mode="deny"),
    PermissionRule(tool="execute", path="*", mode="allow"),
    PermissionRule(tool="*", path="*", mode="allow"),
])


def guarded_tool_call(tool_name: str, args: dict, gate: PermissionGate):
    path = args.get("path", args.get("command", "*"))
    allowed, reason = gate.check(tool_name, path)
    if not allowed:
        return f"操作被拒绝: {reason}"
    return execute_actual_tool(tool_name, args)
```

**核心思想：** 权限应该是声明式的、可审计的、第一匹配生效的。不要用 if-else 堆砌权限逻辑。

---

## 学习路线图

```
第 1 周：基础 — 搭建 agent 骨架
  ├── 模式 1：封装 create_agent 工厂函数
  ├── 模式 2：系统提示词三段式
  └── 模式 3：工具注册表（统一 BaseTool / callable / dict）

第 2 周：中间件 — 添加横切关注点
  ├── 模式 4：实现 Middleware 基类
  │   ├── MemoryMiddleware（记忆注入）
  │   ├── SummarizationMiddleware（上下文压缩）
  │   └── PermissionMiddleware（权限检查）
  └── 模式 5：LargeResultEvictionMiddleware（大结果驱逐）

第 3 周：架构 — 解耦与隔离
  ├── 模式 6：Backend 抽象（MemoryBackend + LocalBackend + SandboxBackend）
  ├── 模式 7：子代理隔离（状态过滤 + 独立运行 + task 工具）
  └── 模式 8：渐进式披露（技能索引 + 按需加载）

第 4 周：高级 — 生产化
  ├── 模式 9：Profile 多模型适配（注册表 + 合并语义）
  └── 模式 10：权限模型（声明式规则 + 第一匹配生效）
```

---

## Deep Agents 架构速览

```
Deep Agents 六层架构：

┌─────────────────────────────────────────────────┐
│  CLI 层 (deepagents_cli)                        │
│  Textual TUI / 非交互模式 / 子命令 / 部署       │
├─────────────────────────────────────────────────┤
│  协议层 (ACP / MCP / Deploy)                    │
│  Agent Context Protocol / Model Context Protocol│
├─────────────────────────────────────────────────┤
│  Profile 层 (HarnessProfile / ProviderProfile)  │
│  为不同模型定制行为和构建参数                     │
├─────────────────────────────────────────────────┤
│  Middleware 层 (13 个中间件)                     │
│  文件系统 / 子代理 / 记忆 / 技能 / 摘要 / 权限  │
├─────────────────────────────────────────────────┤
│  Backend 层 (8 种后端)                          │
│  State / Filesystem / Shell / Sandbox / Store   │
├─────────────────────────────────────────────────┤
│  评估层 (Evals / Harbor / LangSmith)            │
│  雷达图 / 统计分析 / 轨迹录制                    │
└─────────────────────────────────────────────────┘
```

**13 个 Middleware 组装顺序：**

1. `TodoListMiddleware` — 任务规划
2. `SkillsMiddleware` — 技能按需加载
3. `FilesystemMiddleware` — 文件操作（不可排除）
4. `SubAgentMiddleware` — 子代理调度（不可排除）
5. `SummarizationMiddleware` — 上下文压缩
6. `PatchToolCallsMiddleware` — 修复悬空工具调用
7. `AsyncSubAgentMiddleware` — 异步子代理
8. 用户自定义 middleware
9. Profile extra_middleware
10. `_ToolExclusionMiddleware` — 工具过滤
11. `AnthropicPromptCachingMiddleware` — 提示词缓存
12. `MemoryMiddleware` — 记忆注入
13. `HumanInTheLoopMiddleware` — 人类在环

**8 种 Backend：**

| 后端 | 持久性 | Shell 执行 | 用途 |
|---|---|---|---|
| StateBackend | 临时（线程内） | 否 | 默认，文件存在 agent 状态中 |
| FilesystemBackend | 持久（磁盘） | 否 | 真实文件系统，支持 virtual_mode |
| LocalShellBackend | 持久（磁盘） | 是（无沙箱） | 本地直接执行 |
| BaseSandbox | 远程 | 是（沙箱） | 抽象基类 |
| LangSmithSandbox | 远程 | 是（沙箱） | LangSmith 沙箱 |
| CompositeBackend | 取决于路由 | 取决于默认 | 路径前缀路由，挂载多个后端 |
| StoreBackend | 持久（跨线程） | 否 | LangGraph Store |

---

## 参考资源

- [Deep Agents 源码](https://github.com/langchain-ai/deepagents) — 本文所有模式的出处
- [Deep Agents 文档](https://docs.langchain.com/oss/python/deepagents/overview) — 官方文档
- [LangGraph 文档](https://langchain-ai.github.io/langgraph/) — 底层图引擎
- [LangChain 文档](https://python.langchain.com/) — 模型和工具抽象
- [Claude Code](https://docs.anthropic.com/en/docs/claude-code) — Deep Agents 的灵感来源

---

## 许可证

MIT License

## 引用

如果你觉得这篇文章有用，欢迎 star 和分享：

```bibtex
@misc{langgraph-agent-patterns,
  title={从 Deep Agents 学习 LangGraph Agent 搭建：10 个可复用的设计模式},
  year={2026},
  url={https://github.com/YOUR_USERNAME/langgraph-agent-patterns}
}
```
