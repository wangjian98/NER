#!/bin/bash
# 定时任务配置脚本
# 用法: bash setup_cron.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_SCRIPT="${SCRIPT_DIR}/task_reminder.py"

echo "🔧 AI任务管理系统 - 定时提醒配置"
echo "================================"

# 读取配置
read -p "请输入飞书应用 App ID [cli_a92beea7e0b8dcca]: " APP_ID
read -p "请输入飞书应用 App Secret: " APP_SECRET
APP_ID="${APP_ID:-cli_a92beea7e0b8dcca}"

if [ -z "$APP_SECRET" ]; then
    echo "❌ App Secret 不能为空"
    exit 1
fi

# 写入环境变量文件（供 cron 使用）
ENV_FILE="${SCRIPT_DIR}/.env"
cat > "${ENV_FILE}" << EOF
FEISHU_APP_ID=${APP_ID}
FEISHU_APP_SECRET=${APP_SECRET}
EOF
echo "✅ 环境变量已写入 ${ENV_FILE}"

# 构建 cron 命令
MORNING_CMD="cd ${SCRIPT_DIR} && . ${ENV_FILE} && /usr/bin/python3 ${PYTHON_SCRIPT} morning"
EVENING_CMD="cd ${SCRIPT_DIR} && . ${ENV_FILE} && /usr/bin/python3 ${PYTHON_SCRIPT} evening"

# 添加 cron 任务（去重）
( crontab -l 2>/dev/null | grep -v "task_reminder.py" ; echo "# AI任务管理系统 - 早安提醒 8:10" ; echo "10 8 * * * ${MORNING_CMD}" ; echo "# AI任务管理系统 - 晚安提醒 18:30" ; echo "30 18 * * * ${EVENING_CMD}" ) | crontab -

echo ""
echo "✅ Cron 任务已配置完成："
echo "   🕗  8:10  - 早安提醒（推送今日待办）"
echo "   🕕 18:30 - 晚安提醒（填写进展）"
echo ""
echo "当前 cron 任务列表："
crontab -l | grep "task_reminder"
