# MEMORY.md - CEO助手记忆库

## 定时任务配置（AI任务管理系统提醒）

**脚本位置：** `/root/.openclaw/workspace-staging/pc-ceo_assistant/tasks/task_reminder.py`

**功能：** 每天自动从多维表格读取任务，按负责人分组，通过飞书机器人发提醒
- 🕗 8:10 morning 模式 → 推送当日待办清单
- 🕕 18:30 evening 模式 → 推送进展填写提醒

**cron配置：**
- 10 8 * * * → 早安提醒
- 30 18 * * * → 晚安提醒

**多维表格地址（每次提醒必须携带）：**
https://ycntc00k4b56.feishu.cn/base/SXdebcLbGalsudsvcrOcQlCLnqg?table=tbluJGnR6CR04LvM

**关键要求：** 提醒消息末尾必须附上多维表格链接，便于负责人实时跟踪和更新任务进展。

---

## 定时任务配置（新增）

### 每日简报阅读统计

**脚本位置：** `/root/.openclaw/workspace-staging/pc-ceo_assistant/tasks/daily_report_stats.py`
**运行时：** `/root/.openclaw/workspace-staging/pc-ceo_assistant/tasks/venv/bin/python3`
**日志文件：** `/root/.openclaw/workspace-staging/pc-ceo_assistant/tasks/cron_daily_report.log`

**功能：** 每天 9:05 统计上一个自然周（周一~周日）每日简报阅读情况，推送到本群（oc_24323c0a8457fd985216f547e938e1e3）
- 查询 24 所学校各自的 t_daily_report + t_daily_report_read 表
- 用户信息从 znxf_sclist_com.znxf_users 联查
- cron: `0 21 * * 1`（每周一 21:00 推送上周简报阅读情况）

**数据库连接：**
- Host: sh-cdb-4chy2e8c.sql.tencentcdb.com:21839
- User: szxy_onlyread / 密码: Q4jL8vB6yN1p
- 学校库：znxf_xxx_com（24所），用户库：znxf_sclist_com

---

## 飞书应用凭证

- App ID: cli_a92beea7e0b8dcca
- App Secret: pgnvrksxMARTh2ECa5MvYfQRaDPiu23C（已写入 tasks/.env）
- 多维表格 app_token: SXdebcLbGalsudsvcrOcQlCLnqg
- 多维表格 table_id: tbluJGnR6CR04LvM

---

## 任务管理系统

- 名称：AI 任务管理系统
- 用途：从会议纪要自动提取待办、分配负责人、设置优先级和截止日期
- 表格共 23 条任务（截至 2026-04-13）
- 每次早安/晚安提醒，必须在消息末尾附上多维表格链接
