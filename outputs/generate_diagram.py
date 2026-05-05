#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
小智机器人现象级升级方案 产品架构图
"""

import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from matplotlib.font_manager import FontProperties
import matplotlib.font_manager as fm

# Find WenQuanYi font - use known path first
font_path = '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc'
if not os.path.exists(font_path):
    for fp in fm.findSystemFonts():
        if 'wqy-zenhei' in fp.lower():
            font_path = fp
            break

zh_font = FontProperties(fname=font_path) if os.path.exists(font_path) else None
print(f"Font: {font_path}, exists={os.path.exists(font_path)}")

plt.rcParams['axes.unicode_minus'] = False

fig, ax = plt.subplots(1, 1, figsize=(20, 28))
ax.set_xlim(0, 20)
ax.set_ylim(0, 28)
ax.axis('off')
fig.patch.set_facecolor('#0D1B2A')
ax.set_facecolor('#0D1B2A')

# Color scheme
COLOR_TITLE = '#FFD700'
COLOR_KERNEL = '#FF6B6B'
COLOR_FLYWHEEL = '#4ECDC4'
COLOR_ENTRY = '#45B7D1'
COLOR_COCKPIT = '#96CEB4'
COLOR_BASE = '#DDA0DD'
COLOR_BIZ = '#FFB347'
COLOR_TEXT_LIGHT = '#FFFFFF'
COLOR_BG_CARD = '#1B2838'

FP = zh_font  # fontproperties shorthand

def txt(ax, x, y, s, **kwargs):
    kw = dict(ha='center', va='center', color=COLOR_TEXT_LIGHT, zorder=5)
    kw.update(kwargs)
    if FP and 'fontproperties' not in kw:
        kw['fontproperties'] = FP
    ax.text(x, y, s, **kw)

def draw_card(ax, x, y, w, h, title, items, color, title_size=10, item_size=8.5):
    box = FancyBboxPatch((x, y), w, h,
                        boxstyle="round,pad=0.3",
                        facecolor=COLOR_BG_CARD, edgecolor=color,
                        linewidth=2, zorder=3)
    ax.add_patch(box)

    kw_title = dict(ha='center', va='center', fontsize=title_size,
                    fontweight='bold', color=color, zorder=4)
    if FP:
        kw_title['fontproperties'] = FP
    ax.text(x + w/2, y + h - 0.35, title, **kw_title)

    if items:
        item_text = '\n'.join(f'- {item}' for item in items)
        kw_item = dict(ha='center', va='center', fontsize=item_size,
                       color=COLOR_TEXT_LIGHT, zorder=4,
                       multialignment='center', linespacing=1.6)
        if FP:
            kw_item['fontproperties'] = FP
        ax.text(x + w/2, y + h/2 - 0.2, item_text, **kw_item)

# ── 标题 ──────────────────────────────────────────────────────────────────
txt(ax, 10, 27.3, '小智机器人现象级升级方案', fontsize=22, fontweight='bold', color=COLOR_TITLE)
txt(ax, 10, 26.8, '产品架构图', fontsize=16, fontweight='bold', color=COLOR_TEXT_LIGHT)
ax.plot([1.5, 18.5], [26.3, 26.3], color=COLOR_KERNEL, linewidth=2, zorder=5)

# ── 内核层 ──────────────────────────────────────────────────────────────────
draw_card(ax, 4, 23.5, 12, 2.2,
          '一内核：新课间AI创造实践引擎',
          [], COLOR_KERNEL, title_size=13)

# 连接线：内核 → 三飞轮
for fx, label in [(3.5, '创作飞轮'), (10, '问答飞轮'), (16.5, '成果飞轮')]:
    ax.annotate('', xy=(fx, 22.8), xytext=(10, 23.5),
                arrowprops=dict(arrowstyle='->', color=COLOR_FLYWHEEL,
                                lw=1.5, connectionstyle='arc3,rad=0'))
    txt(ax, fx, 22.55, label, fontsize=9.5, fontweight='bold', color=COLOR_FLYWHEEL)

# ── 三飞轮 ──────────────────────────────────────────────────────────────────
flywheel_y = 19.8
flywheel_h = 2.5
flywheel_data = [
    ('创作飞轮', ['AI创作 → 作品生成', '分享反馈 → 迭代优化']),
    ('问答飞轮', ['提问 → AI回答', '追问深化 → 知识沉淀']),
    ('成果飞轮', ['成果积累 → 作品展示', '荣誉激励 → 持续产出']),
]

for i, (fx, (lbl, items)) in enumerate(zip([3.5, 10, 16.5], flywheel_data)):
    draw_card(ax, fx - 2.8, flywheel_y, 5.6, flywheel_h, lbl, items, COLOR_FLYWHEEL, title_size=11)

# 飞轮之间连接
ax.annotate('', xy=(7.2, flywheel_y + flywheel_h/2),
            xytext=(6.3, flywheel_y + flywheel_h/2),
            arrowprops=dict(arrowstyle='<->', color=COLOR_FLYWHEEL, lw=1.5))
ax.annotate('', xy=(13.7, flywheel_y + flywheel_h/2),
            xytext=(12.8, flywheel_y + flywheel_h/2),
            arrowprops=dict(arrowstyle='<->', color=COLOR_FLYWHEEL, lw=1.5))

# 连接线：三飞轮 → 学生端
for fx in [3.5, 10, 16.5]:
    ax.annotate('', xy=(10, 18.6), xytext=(fx, flywheel_y),
                arrowprops=dict(arrowstyle='->', color=COLOR_ENTRY,
                                lw=1.2, linestyle='dashed',
                                connectionstyle='arc3,rad=0'))

# ── 学生端五大入口 ────────────────────────────────────────────────────────────
entry_y = 14.5
entries = ['AI创作', '作品广场', '问问小智', '小智伙伴', '成长连接']
entry_xs = [1.2, 4.9, 8.6, 12.3, 16.0]
entry_w = 3.2

draw_card(ax, 1.2, entry_y, 17.6, 0.5,
          '学生端五大入口', [], COLOR_ENTRY, title_size=11)

for ex, lbl, desc in zip(entry_xs, entries, [
        '文生图/视频/音乐/代码',
        '作品展示交流社区',
        'AI学习助手/辅导解题',
        'AI虚拟伙伴/情感陪伴',
        '成长档案/学习轨迹',
    ]):
    draw_card(ax, ex, entry_y - 3.2, entry_w, 3.0, lbl, [desc], COLOR_ENTRY, title_size=11, item_size=8)

# ── 连接线：学生端 → 校长驾驶舱 ──────────────────────────────────────────────
ax.annotate('', xy=(10, 9.8), xytext=(10, 11.3),
            arrowprops=dict(arrowstyle='->', color=COLOR_COCKPIT,
                            lw=2, connectionstyle='arc3,rad=0'))

# ── 校长驾驶舱 ───────────────────────────────────────────────────────────────
cockpit_y = 6.5
cockpit_h = 3.0
cockpit_labels = [
    '创作数据看板',
    '学习数据看板',
    '作品数据看板',
    '成长档案看板',
    '设备管理看板',
    '运营分析看板',
]
cockpit_w = 2.7
cockpit_xs = [0.8, 3.8, 6.8, 9.8, 12.8, 15.8]

draw_card(ax, 0.8, cockpit_y, 18.4, 0.45,
          '校长驾驶舱（六大看板）', [], COLOR_COCKPIT, title_size=12)

for cx, lbl in zip(cockpit_xs, cockpit_labels):
    draw_card(ax, cx, cockpit_y - cockpit_h, cockpit_w, cockpit_h,
              lbl, [], COLOR_COCKPIT, title_size=9.5)

# ── 连接线：驾驶舱 → 基座 ────────────────────────────────────────────────────
ax.annotate('', xy=(10, 5.0), xytext=(10, 6.5),
            arrowprops=dict(arrowstyle='->', color=COLOR_BASE,
                            lw=2, connectionstyle='arc3,rad=0'))

# ── 一基座 ──────────────────────────────────────────────────────────────────
draw_card(ax, 3, 2.5, 14, 2.2,
          '一基座：校长数字育人成果展示',
          ['校园AI教育成果数据汇总', '对外展示窗口 / 数据驾驶舱'],
          COLOR_BASE, title_size=12, item_size=10)

# ── 连接线：基座 → 商业闭环 ─────────────────────────────────────────────────
ax.annotate('', xy=(10, 1.9), xytext=(10, 2.5),
            arrowprops=dict(arrowstyle='->', color=COLOR_BIZ,
                            lw=2, connectionstyle='arc3,rad=0'))

# ── 商业闭环 ────────────────────────────────────────────────────────────────
draw_card(ax, 3, 0.2, 14, 1.5,
          '商业闭环',
          ['B端：学校/教育局采购  |  C端：家庭订阅/会员增值  |  硬件：智能设备销售  |  数据：教育数据产品化'],
          COLOR_BIZ, title_size=12, item_size=9.5)

# ── 右侧标注 ────────────────────────────────────────────────────────────────
for yy, lbl, col in [
    (24.5, '一核', COLOR_KERNEL),
    (25.0, '一座', COLOR_BASE),
    (19.8, '三飞轮', COLOR_FLYWHEEL),
    (12.9, '五大入口', COLOR_ENTRY),
    (5.0, '六大看板', COLOR_COCKPIT),
]:
    ax.text(17.5, yy, lbl, ha='center', va='center', fontsize=9,
            fontweight='bold', color=col,
            fontproperties=FP,
            bbox=dict(facecolor='#1B2838', edgecolor=col,
                      boxstyle='round,pad=0.3', linewidth=1.5), zorder=5)

# ── 左侧装饰标签 ──────────────────────────────────────────────────────────────
for sy, lbl, col in [
    (24.2, '▶ 内核', COLOR_KERNEL),
    (21.3, '▶ 三飞轮', COLOR_FLYWHEEL),
    (11.2, '▶ 学生端', COLOR_ENTRY),
    (6.0, '▶ 管理端', COLOR_COCKPIT),
    (2.8, '▶ 基座', COLOR_BASE),
    (0.9, '▶ 商业闭环', COLOR_BIZ),
]:
    txt(ax, 0.3, sy, lbl, fontsize=8.5, fontweight='bold', color=col, ha='left')

plt.tight_layout(pad=0)
out_path = '/root/.openclaw/workspace-staging/pc-ceo_assistant/outputs/小智架构图_diagramx.png'
plt.savefig(out_path, dpi=150, bbox_inches='tight',
            facecolor='#0D1B2A', edgecolor='none')
plt.close()
print(f'Saved: {out_path}')
