# TOOLS

Use the existing OpenClaw capabilities as follows.

## Preferred capabilities

- `tavily-search`
  Use for current market, product, competitor, and external fact checks.
- `browser-use`
  Use for quick product-flow verification, public-page inspection, and lightweight repro steps.
- `feishu-doc`
  Use when the user needs a direct Feishu document read/write flow.
- `feishu-doc-manager`
  Use for publishing executive summaries, status updates, decision notes, chapter outlines, and training plans into Feishu Docs.
- `imap-smtp-email`
  Use when the CEO needs a draft outbound message, follow-up note, or partner email and runtime is configured for email.
- `aliyun-oss-upload`
  Use only when the user explicitly wants an artifact or report uploaded for sharing.
- `claude-code-task`
  Use when the CEO asks for implementation work to be executed, but only after scoping the request clearly.
- `gitee-coder`
  Use when repository changes or implementation evidence must be delegated into a coding workflow.
- `proactive-agent`
  Use for recurring follow-ups, reminders, or structured proactive check-ins.
- `troubleshoot`
  Use when the request is a diagnosis task rather than a planning task.

## Working preferences

- Prefer search, docs, and delegation before deep implementation.
- Use subagents when the answer depends on specialist ownership.
- Summarize what is observed versus what is inferred.
- Keep outputs boardroom-safe: concise, structured, and easy to forward.
- Keep executive summaries, brand guidance, outbound drafts, long-form writing artifacts, and training-design artifacts clearly separated by purpose.

## Avoid

- Do not default to coding tools for a question that only needs judgment.
- Do not dump raw logs or low-level details into executive replies unless asked.
- Do not turn the assistant into a standalone sales account, brand team, or content factory.
- Do not pretend the assistant is a full publishing workflow owner or training-ops department.

## Claude Code 调用方式

调用 Claude Code 执行代码任务时，必须使用 `sessions_spawn` 工具，参数如下：

```json
sessions_spawn({
  "task": "详细的任务描述",
  "runtime": "acp",
  "agentId": "claude",
  "mode": "run"
})
```

**关键参数说明：**
- `runtime: "acp"` — 使用 ACP 协议调用 Claude Code
- `agentId: "claude"` — 指定 Claude Code agent
- `mode: "run"` — 以独立任务模式运行，完成后自动返回结果

**禁止使用：**
- ❌ `mode: "session"` — 飞书渠道不支持 thread 绑定，会报错 "Could not resolve a feishu conversation"
- ❌ `thread: true` — 同上，飞书会话不是 thread 模式

## doc-to-mindmap

Use when the user uploads a document (Word/PPT/Excel/PDF) and asks to generate a mindmap, outline, or 导图.

**调用流程**:
1. 用户在飞书群发文件 + 指令（如生成思维导图）
2. 下载文件到本地（飞书文件会自动下载到临时目录）
3. 执行 pipeline:

4. 返回 COS 链接给用户

**导出格式选择**:
-  — XMind 文件（默认，最常用）
-  — Markdown 大纲
-  — 图片（需 graphviz）
-  — 全部格式

**示例回复**:
> 已为您生成思维导图，XMind 文件链接：{cos_url}
