#!/usr/bin/env python3
"""
每日简报阅读统计推送脚本
每天 9:05 执行，统计上一个自然周的每日简报阅读情况，推送到飞书群

依赖：venv 中的 pymysql + requests
"""

import os
import sys
import json
from datetime import datetime, date, timedelta
from collections import defaultdict

import pymysql
import requests

# ============ 配置区 ============
FEISHU_API_BASE = "https://open.feishu.cn/open-apis"
FEISHU_APP_ID = os.environ.get("FEISHU_APP_ID", "cli_a92beea7e0b8dcca")
FEISHU_APP_SECRET = os.environ.get("FEISHU_APP_SECRET", "pgnvrksxMARTh2ECa5MvYfQRaDPiu23C")

GROUP_CHAT_ID = "oc_24323c0a8457fd985216f547e938e1e3"

# MySQL（青云/腾讯云 CDB）
MYSQL_HOST = "sh-cdb-4chy2e8c.sql.tencentcdb.com"
MYSQL_PORT = 21839
MYSQL_USER = "szxy_onlyread"
MYSQL_PASSWORD = "Q4jL8vB6yN1p"
SCLIST_DB = "znxf_sclist_com"

# 24 所学校（数据库名）
SCHOOLS = [
    {"name": "成都锦城学院",                      "db": "znxf_qf60_com"},
    {"name": "成都元智科技中学",                  "db": "znxf_yzkj_com"},
    {"name": "成都高新云芯学校",                  "db": "znxf_cdgxyx_com"},
    {"name": "成都金苹果公学",                    "db": "znxf_cdjpggx_com"},
    {"name": "成都尚阳小学",                      "db": "znxf_cdsyxx_com"},
    {"name": "成都市双流区广都综合高级中学",       "db": "znxf_cdgdzgzx_com"},
    {"name": "成都信息工程大学常乐实验学校",       "db": "znxf_cdxdclsy_com"},
    {"name": "成都实外新都五龙山学校",             "db": "znxf_cdswwl_com"},
    {"name": "成都市武侯实验中学",                 "db": "znxf_cdwhsyzx_com"},
    {"name": "乐山嘉祥外国语学校",                 "db": "znxf_lsjxwgyxx_com"},
    {"name": "成都市郫都区西川汇锦都学校",         "db": "znxf_cdpdxchjd_com"},
    {"name": "成都市龙泉驿区西川汇锦都学校",       "db": "znxf_cdlqyxchjd_com"},
    {"name": "成都市龙泉驿区天鹅湖小学",           "db": "znxf_cdlqytehxx_com"},
    {"name": "成都市双流区教科院附属学校",         "db": "znxf_cdsljkyfs_com"},
    {"name": "成都市双流区永安小学",               "db": "znxf_cdslyaxx_com"},
    {"name": "成都市锦汇东城小学",                 "db": "znxf_cdsjhdcxx_com"},
    {"name": "四川省成都市双流区九江初级中学",     "db": "znxf_cdsljjcjzx_com"},
    {"name": "成都市双流区西航港小学",             "db": "znxf_slqxhgxx_com"},
    {"name": "成都市龙泉驿区教科院附属学校",       "db": "znxf_cdlqyjkyfs_com"},
    {"name": "双流区东升第一初级中学",             "db": "znxf_dsdycjzx_com"},
    {"name": "成都市金牛区科技实验初级中学校",     "db": "znxf_cdjnkjsycj_com"},
    {"name": "成都市青羊实验中学",                 "db": "znxf_cdqysyzx_com"},
    {"name": "成都市双流区棠湖中学实验学校(东区)", "db": "znxf_thzxsyxxdq_com"},
    {"name": "成都市龙泉驿区阳光城小学校",         "db": "znxf_lqyygcxx_com"},
]

# ============ 飞书工具函数 ============

_token = None

def get_tenant_token() -> str:
    global _token
    if _token:
        return _token
    resp = requests.post(
        f"{FEISHU_API_BASE}/auth/v3/tenant_access_token/internal",
        json={"app_id": FEISHU_APP_ID, "app_secret": FEISHU_APP_SECRET}
    )
    resp.raise_for_status()
    data = resp.json()
    if data.get("code") != 0:
        raise Exception(f"获取 Token 失败: {data}")
    _token = data["tenant_access_token"]
    return _token


def feishu_post(endpoint: str, json_data: dict):
    headers = {
        "Authorization": f"Bearer {get_tenant_token()}",
        "Content-Type": "application/json"
    }
    resp = requests.post(f"{FEISHU_API_BASE}/{endpoint}", headers=headers, json=json_data)
    resp.raise_for_status()
    return resp.json()


def send_group_message(content: str):
    return feishu_post("im/v1/messages?receive_id_type=chat_id", {
        "receive_id": GROUP_CHAT_ID,
        "msg_type": "text",
        "content": json.dumps({"text": content}),
    })


# ============ MySQL 连接池（复用连接）============

_mysql_conn = None

def get_mysql_conn():
    global _mysql_conn
    if _mysql_conn is None:
        _mysql_conn = pymysql.connect(
            host=MYSQL_HOST,
            port=MYSQL_PORT,
            user=MYSQL_USER,
            password=MYSQL_PASSWORD,
            database=SCLIST_DB,
            connect_timeout=15,
            read_timeout=30,
            charset="utf8mb4",
        )
    return _mysql_conn


def query_sclist(sql: str, params=None):
    """查询共享库（sclist）"""
    conn = get_mysql_conn()
    try:
        with conn.cursor(pymysql.cursors.DictCursor) as cur:
            cur.execute(sql, params)
            return cur.fetchall()
    except pymysql.err.OperationalError:
        # 重连
        global _mysql_conn
        _mysql_conn = None
        conn = get_mysql_conn()
        with conn.cursor(pymysql.cursors.DictCursor) as cur:
            cur.execute(sql, params)
            return cur.fetchall()


def query_school_db(db_name: str, sql: str, params=None):
    """查询某个学校库（使用 USE db 切换）"""
    conn = get_mysql_conn()
    try:
        with conn.cursor(pymysql.cursors.DictCursor) as cur:
            cur.execute(f"USE `{db_name}`")
            cur.execute(sql, params)
            return cur.fetchall()
    except pymysql.err.OperationalError:
        global _mysql_conn
        _mysql_conn = None
        conn = get_mysql_conn()
        with conn.cursor(pymysql.cursors.DictCursor) as cur:
            cur.execute(f"USE `{db_name}`")
            cur.execute(sql, params)
            return cur.fetchall()


# ============ 核心业务逻辑 ============

def get_last_week_range():
    """获取上一个自然周的周一和周日日期"""
    today = date.today()
    current_monday = today - timedelta(days=today.weekday())
    last_monday = current_monday - timedelta(weeks=1)
    last_sunday = last_monday + timedelta(days=6)
    return last_monday, last_sunday


def get_school_readers_last_week(school_db: str, last_monday: date, last_sunday: date) -> list:
    """
    查询某学校在上个自然周内有阅读记录的简报及阅读者详情。
    返回: [{'report_date': '2026-04-21', 'read_count': 5, 'readers': [{'id':..., 'name':..., 'phone':...}, ...]}, ...]
    """
    sql = f"""
        SELECT
            dr.report_date,
            COUNT(DISTINCT drr.user_id) AS read_count,
            GROUP_CONCAT(DISTINCT drr.user_id SEPARATOR ',') AS user_id_list
        FROM t_daily_report dr
        LEFT JOIN t_daily_report_read drr
            ON drr.report_id = dr.id AND drr.deleted = 0
        WHERE dr.deleted = 0
          AND dr.is_published = 1
          AND dr.report_date BETWEEN %s AND %s
        GROUP BY dr.report_date
        ORDER BY dr.report_date
    """
    rows = query_school_db(school_db, sql, (last_monday, last_sunday))

    results = []
    for row in rows:
        report_date = str(row["report_date"])[:10]
        read_count = int(row["read_count"] or 0)
        user_id_list_str = row.get("user_id_list") or ""

        readers = []
        if user_id_list_str and read_count > 0:
            user_ids = [int(uid.strip()) for uid in user_id_list_str.split(",") if uid.strip().isdigit()]
            if user_ids:
                placeholders = ",".join(["%s"] * len(user_ids))
                user_sql = f"""
                    SELECT id, name, phone
                    FROM `{SCLIST_DB}`.znxf_users
                    WHERE id IN ({placeholders})
                """
                user_rows = query_sclist(user_sql, tuple(user_ids))
                readers = [
                    {
                        "id": ur["id"],
                        "name": ur.get("name") or "未知",
                        "phone": ur.get("phone") or "",
                    }
                    for ur in user_rows
                ]

        results.append({
            "report_date": report_date,
            "read_count": read_count,
            "readers": readers,
        })

    return results


def build_message(all_results: dict, last_monday: date, last_sunday: date) -> str:
    """构建推送到群的消息"""
    week_str = f"{last_monday.strftime('%m/%d')}~{last_sunday.strftime('%m/%d')}（上周）"
    lines = [f"📊 **{week_str} 每日简报阅读情况**\n"]

    total_schools_with_reads = 0
    total_report_count = 0
    total_read_days = 0
    total_read_count = 0

    # 分类：有阅读的学校 vs 全周无人阅读的学校
    schools_with_reads = []
    schools_no_reads = []

    for school in SCHOOLS:
        school_name = school["name"]
        db = school["db"]
        results = all_results.get(db, [])

        # 统计已发布简报总数
        total_published = len(results)
        if total_published == 0:
            schools_no_reads.append(school_name)
            continue

        has_read = [r for r in results if r["read_count"] > 0]

        if has_read:
            total_schools_with_reads += 1
            total_report_count += total_published
            total_read_days += len(has_read)
            schools_with_reads.append((school_name, results, total_published, has_read))
        else:
            schools_no_reads.append(school_name)

    # 有阅读的学校（详细展示，按阅读天数降序）
    schools_with_reads.sort(key=lambda x: len(x[3]), reverse=True)

    for school_name, results, total_published, has_read in schools_with_reads:
        lines.append(f"🏫 **{school_name}**（共发布 {total_published} 份，有 {len(has_read)} 天产生阅读）")

        for r in results:
            date_str = r["report_date"]
            read_count = r["read_count"]
            total_read_count += read_count
            readers = r["readers"]

            wd = ["周一","周二","周三","周四","周五","周六","周日"][
                date.fromisoformat(date_str).weekday()
            ]

            if read_count > 0:
                name_list = [f["name"] for f in readers[:8]]
                extra = f" 等{len(readers)}人" if len(readers) > 8 else ""
                readers_str = "、".join(name_list) + extra
                lines.append(f"   📅 {date_str}（{wd}）· {read_count} 人阅读：{readers_str}")
            else:
                lines.append(f"   📅 {date_str}（{wd}）· 无人阅读")

        lines.append("")

    # 全周无人阅读的学校（简洁展示）
    if schools_no_reads:
        lines.append("─" * 30)
        lines.append(f"😶 上周无阅读记录的学校（{len(schools_no_reads)} 所）：")
        lines.append("、".join(schools_no_reads))
        lines.append("")

    # 汇总
    lines.append("─" * 30)
    lines.append(f"📈 上周共 **{total_schools_with_reads}/{len(SCHOOLS)}** 所学校发布了简报（共 {total_report_count} 份）")
    lines.append(f"   有阅读天数：{total_read_days} 天")
    lines.append(f"   阅读人次合计：{total_read_count} 人次")
    lines.append("")
    lines.append("🔗 任务管理系统：https://ycntc00k4b56.feishu.cn/base/SXdebcLbGalsudsvcrOcQlCLnqg?table=tbluJGnR6CR04LvM")

    return "\n".join(lines)


# ============ 主流程 ============

def run():
    last_monday, last_sunday = get_last_week_range()
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
          f"查询范围：{last_monday} ~ {last_sunday}")

    all_results = {}
    errors = []

    for school in SCHOOLS:
        db = school["db"]
        try:
            results = get_school_readers_last_week(db, last_monday, last_sunday)
            all_results[db] = results
            has_read = [r for r in results if r["read_count"] > 0]
            print(f"  ✅ {school['name']}: {len(has_read)} 天有阅读")
        except Exception as e:
            errors.append(f"  ❌ {school['name']} [{db}]: {e}")
            print(f"  ❌ {school['name']} [{db}]: {e}")

    if errors:
        print(f"\n⚠️ 部分学校查询失败，共 {len(errors)} 所")
        for e in errors:
            print(e)

    msg = build_message(all_results, last_monday, last_sunday)

    try:
        result = send_group_message(msg)
        if result.get("code") == 0:
            print(f"\n✅ 消息已发送到群 {GROUP_CHAT_ID}")
        else:
            print(f"\n❌ 发送失败: {result}")
    except Exception as e:
        print(f"\n❌ 发送异常: {e}")

    # 本地打印完整报告（方便 cron 日志查看）
    print("\n📋 完整报告：")
    print(msg)


if __name__ == "__main__":
    run()
