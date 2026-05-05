#!/usr/bin/env python3
"""
AI任务管理系统 - 定时提醒脚本
- 早安提醒（8:10）：每人推送当日待办
- 晚安提醒（18:30）：每人推送进展填写提醒

依赖：pip install requests python-dateutil
配置：执行前请先设置环境变量 FEISHU_BOT_TOKEN
"""

import os
import sys
import json
from datetime import datetime, date
from collections import defaultdict

import requests
from dateutil import tz

# ============ 配置区 ============
BITABLE_APP_TOKEN = "SXdebcLbGalsudsvcrOcQlCLnqg"
BITABLE_TABLE_ID = "tbluJGnR6CR04LvM"
BITABLE_URL = "https://ycntc00k4b56.feishu.cn/base/SXdebcLbGalsudsvcrOcQlCLnqg?table=tbluJGnR6CR04LvM"

# 飞书应用凭证（用于自动获取 tenant_access_token）
FEISHU_APP_ID = os.environ.get("FEISHU_APP_ID", "")
FEISHU_APP_SECRET = os.environ.get("FEISHU_APP_SECRET", "")
# 兼容直接传 token 的方式
FEISHU_BOT_TOKEN = os.environ.get("FEISHU_BOT_TOKEN", "")

# 多维表格字段 ID（从 feishu_bitable_list_fields 获取）
FIELD_NAMES = {
    "任务名称": "fldaxqIJ1m",
    "任务分类": "fld75F77KF",
    "优先级": "fld9cvGzic",
    "状态": "fldZxemLfr",
    "负责人": "fldp8FSfnw",
    "截止日期": "flddOQSEwM",
    "进展": "fldJjwpiC3",
    "最新进展记录": "fldq2mc2Al",
}

FEISHU_API_BASE = "https://open.feishu.cn/open-apis"

# ============ 工具函数 ============

def get_tenant_token() -> str:
    """使用 App ID + Secret 获取 tenant_access_token"""
    if FEISHU_BOT_TOKEN:
        return FEISHU_BOT_TOKEN
    if not FEISHU_APP_ID or not FEISHU_APP_SECRET:
        raise ValueError("必须设置 FEISHU_APP_ID + FEISHU_APP_SECRET 或 FEISHU_BOT_TOKEN")
    resp = requests.post(
        "https://open.feishu.cn/open-apis/auth/v3/tenant_access_token/internal",
        json={"app_id": FEISHU_APP_ID, "app_secret": FEISHU_APP_SECRET}
    )
    resp.raise_for_status()
    data = resp.json()
    if data.get("code") != 0:
        raise Exception(f"获取 Token 失败: {data}")
    return data["tenant_access_token"]


# 全局 token（在 run() 时获取）
_token = None

def get_token() -> str:
    global _token
    if _token is None:
        _token = get_tenant_token()
    return _token


def feishu_get(endpoint: str, params=None):
    """发 GET 请求到飞书 API"""
    headers = {"Authorization": f"Bearer {get_token()}"}
    resp = requests.get(f"{FEISHU_API_BASE}/{endpoint}", headers=headers, params=params)
    resp.raise_for_status()
    return resp.json()


def feishu_post(endpoint: str, json_data):
    """发 POST 请求到飞书 API"""
    headers = {"Authorization": f"Bearer {get_token()}", "Content-Type": "application/json"}
    resp = requests.post(f"{FEISHU_API_BASE}/{endpoint}", headers=headers, json=json_data)
    resp.raise_for_status()
    return resp.json()


def get_bitable_records():
    """获取多维表格所有记录"""
    records = []
    page_token = None
    while True:
        params = {"page_size": 500}
        if page_token:
            params["page_token"] = page_token
        data = feishu_get(
            f"bitable/v1/apps/{BITABLE_APP_TOKEN}/tables/{BITABLE_TABLE_ID}/records",
            params=params
        )
        items = data.get("data", {}).get("items", [])
        records.extend(items)
        if not data.get("data", {}).get("has_more", False):
            break
        page_token = data["data"]["page_token"]
    return records


def get_user_info(user_id: str) -> dict:
    """获取用户信息"""
    try:
        return feishu_get(f"contact/v3/users/{user_id}", {"user_id_type": "open_id"})["data"]["user"]
    except Exception:
        return {"name": user_id, "open_id": user_id}


def send_feishu_message(open_id: str, msg_type: str, content: dict):
    """发送飞书消息"""
    feishu_post("im/v1/messages?receive_id_type=open_id", {
        "receive_id": open_id,
        "msg_type": msg_type,
        "content": json.dumps(content),
    })


# ============ 核心业务逻辑 ============

def build_morning_message(tasks_by_owner: dict, user_infos: dict) -> dict:
    """构建早安提醒消息（每人一条，包含自己所有待办）"""
    messages = {}
    for user_id, tasks in tasks_by_owner.items():
        user = user_infos.get(user_id, {})
        name = user.get("name", user_id)

        # 筛选进行中/待启动/未完成的任务
        active_tasks = [
            t for t in tasks
            if t.get("fields", {}).get("状态", "") not in ["已完成"]
               and t.get("fields", {}).get("进展", "") != "已完成"
        ]
        if not active_tasks:
            content = {
                "text": f"☀️ 早！{name}，今天暂无待办任务，好好休息～\n\n📎 任务管理系统：{BITABLE_URL}"
            }
        else:
            task_lines = []
            for t in active_tasks:
                fields = t.get("fields", {})
                task_name = fields.get("任务名称", "（无标题）")
                priority = fields.get("优先级", "未设")
                deadline_raw = fields.get("截止日期", "")
                deadline = ""
                if deadline_raw:
                    try:
                        # 尝试毫秒时间戳（如 1776441600000）
                        ts = int(str(deadline_raw)[:13])
                        deadline = datetime.fromtimestamp(ts / 1000, tz=tz.tzlocal()).strftime("%m/%d")
                    except Exception:
                        try:
                            # 尝试 ISO 日期字符串（如 2025-01-01T00:00:00）
                            deadline = datetime.strptime(str(deadline_raw)[:19], "%Y-%m-%dT%H:%M:%S").strftime("%m/%d")
                        except Exception:
                            pass
                status = fields.get("状态", "")
                progress = fields.get("进展", "")

                line = f"• **{task_name}**"
                line += f"\n  优先级：{priority} | 状态：{status} | 进展：{progress}"
                if deadline:
                    line += f" | 截止：{deadline}"
                task_lines.append(line)

            task_list_md = "\n\n".join(task_lines)
            content = {
                "text": f"☀️ 早安 {name}，今日待办（共 {len(active_tasks)} 项）：\n\n{task_list_md}\n\n💡 记得按时推进，有问题随时找我！\n📎 任务管理系统：{BITABLE_URL}"
            }
        messages[user_id] = (name, content)
    return messages


def build_evening_message(tasks_by_owner: dict, user_infos: dict) -> dict:
    """构建晚安提醒消息（提醒填写进展）"""
    messages = {}
    for user_id, tasks in tasks_by_owner.items():
        user = user_infos.get(user_id, {})
        name = user.get("name", user_id)

        # 筛选进行中且有进展的任务
        ongoing = [
            t for t in tasks
            if t.get("fields", {}).get("进展", "") not in ["已完成", ""]
               and t.get("fields", {}).get("状态", "") != "已完成"
        ]

        if not ongoing:
            content = {
                "text": f"🌙 晚安 {name}，今日任务均已更新或无进展需要填写，早点休息！\n\n📎 任务管理系统：{BITABLE_URL}"
            }
        else:
            task_lines = []
            for t in ongoing:
                fields = t.get("fields", {})
                task_name = fields.get("任务名称", "（无标题）")
                current_progress = fields.get("最新进展记录", "") or fields.get("进展", "（未填写）")
                task_lines.append(f"• **{task_name}**\n  当前进展：{current_progress}")

            task_list_md = "\n\n".join(task_lines)
            content = {
                "text": f"🌙 {name}，今日工作进展请记得填写/更新哦（共 {len(ongoing)} 项）：\n\n{task_list_md}\n\n💡 方便我明天一早为你整理待办～\n📎 任务管理系统：{BITABLE_URL}"
            }
        messages[user_id] = (name, content)
    return messages


def group_by_owner(records: list) -> dict:
    """按负责人分组"""
    groups = defaultdict(list)
    for record in records:
        fields = record.get("fields", {})
        owner_list = fields.get("负责人", [])
        if isinstance(owner_list, list):
            for owner in owner_list:
                if isinstance(owner, dict):
                    uid = owner.get("id", "")
                else:
                    uid = str(owner)
                if uid:
                    groups[uid].append(record)
        elif isinstance(owner_list, dict):
            uid = owner_list.get("id", "")
            if uid:
                groups[uid].append(record)
    return groups


def run(mode: str):
    """
    执行提醒
    mode: 'morning' | 'evening'
    """
    if not FEISHU_BOT_TOKEN and not (FEISHU_APP_ID and FEISHU_APP_SECRET):
        print("❌ 未设置 FEISHU_BOT_TOKEN 或 FEISHU_APP_ID+FEISHU_APP_SECRET")
        sys.exit(1)

    print(f"🕑 [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] 开始执行 {mode} 提醒...")

    # 1. 获取所有任务记录
    records = get_bitable_records()
    print(f"📋 共获取 {len(records)} 条任务记录")

    # 2. 按负责人分组
    tasks_by_owner = group_by_owner(records)
    print(f"👥 共 {len(tasks_by_owner)} 位负责人")

    # 3. 获取用户信息（名字）
    user_infos = {}
    for user_id in tasks_by_owner:
        user_infos[user_id] = get_user_info(user_id)

    # 4. 构建消息
    if mode == "morning":
        messages = build_morning_message(tasks_by_owner, user_infos)
    else:
        messages = build_evening_message(tasks_by_owner, user_infos)

    # 5. 发送消息
    sent = 0
    for user_id, (name, content) in messages.items():
        try:
            send_feishu_message(user_id, "text", content)
            print(f"  ✅ 已发送给 {name} ({user_id})")
            sent += 1
        except Exception as e:
            print(f"  ❌ 发送给 {name} ({user_id}) 失败: {e}")

    print(f"🎉 {mode} 提醒完成，已发送 {sent}/{len(messages)} 条消息")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "morning"
    run(mode)
