#!/usr/bin/env python3
"""
XMind风格思维导图生成器
生成 .xmind 格式思维导图（PNG预览 + 可导出结构）
"""
import graphviz

# 颜色配置
COLORS = {
    'root':    ('#1a3a6e', '#ffffff'),   # 深蓝白字
    'main':    ('#4a90d9', '#ffffff'),   # 主分支蓝
    'sub':     ('#ffffff', '#2c3e50'),   # 子节点白底
    'school':  ('#3498db', '#ffffff'),   # 学校信息蓝
    'info':    ('#2980b9', '#ffffff'),   # 信息蓝色
    'contact': ('#9b59b6', '#ffffff'),   # 联系人紫
    'net':     ('#27ae60', '#ffffff'),   # 网络绿
    'focus':   ('#e67e22', '#ffffff'),   # 应用重点橙
    'result':  ('#c0392b', '#ffffff'),   # 预期成果红
    'declare': ('#8e44ad', '#ffffff'),   # 声明紫红
    'submit':  ('#2c3e50', '#ffffff'),   # 提交深灰
    'leaf':    ('#ecf0f1', '#2c3e50'),   # 叶子节点灰底
}

dot = graphviz.Digraph('mindmap', format='png',
    graph_attr={
        'rankdir': 'LR',
        'splines': 'curved',
        'nodesep': '0.5',
        'ranksep': '1.2',
        'bgcolor': 'white',
        'pad': '0.4',
        'fontname': 'SimHei',
        'dpi': '150',
    },
    node_attr={
        'shape': 'box',
        'fontname': 'SimHei',
        'fontsize': '11',
        'style': 'rounded,filled',
        'fillcolor': '#ecf0f1',
        'color': '#bdc3c7',
        'penwidth': '1.5',
        'margin': '0.15,0.1',
    },
    edge_attr={
        'color': '#7f8c8d',
        'penwidth': '2',
        'arrowsize': '0.8',
    })

# ===== 中心根节点 =====
dot.node('root', label='人工智能+\n教育创新应用\n示范基地申请',
         fillcolor=COLORS['root'][0], fontcolor=COLORS['root'][1],
         fontsize='14', penwidth='3', shape='ellipse', color=COLORS['root'][0])

# ===== 一级分支 =====
branches = [
    ('b1', '学校信息', COLORS['school']),
    ('b2', '学校基本情况', COLORS['school']),
    ('b3', '项目联系人', COLORS['contact']),
    ('b4', '网络信息化现状', COLORS['net']),
    ('b5', '应用重点\n（可多选）', COLORS['focus']),
    ('b6', '预期成果\n（可多选）', COLORS['result']),
    ('b7', '申请单位声明', COLORS['declare']),
    ('b8', '提交方式', COLORS['submit']),
]

for bid, label, (bg, fg) in branches:
    dot.node(bid, label=label, fillcolor=bg, fontcolor=fg,
             penwidth='2', color=bg, shape='ellipse')
    dot.edge('root', bid, color=bg, penwidth='2.5')

# ===== 学校信息 子节点 =====
children_b1 = ['学校名称', '学校性质\n（公办/民办）', '学校地址']
for i, label in enumerate(children_b1):
    dot.node(f'b1_{i}', label=label, fillcolor='#d6eaf8', color='#3498db', penwidth='1')
    dot.edge('b1', f'b1_{i}', color='#3498db')

# ===== 学校基本情况 子节点 =====
children_b2 = ['学校类别\n（小学/初中/高中/\n九年一贯制）', '在校学生数', '教学班级数']
for i, label in enumerate(children_b2):
    dot.node(f'b2_{i}', label=label, fillcolor='#d6eaf8', color='#3498db', penwidth='1')
    dot.edge('b2', f'b2_{i}', color='#3498db')

# ===== 项目联系人 子节点 =====
children_b3 = ['姓名', '性别', '职务', '联系电话']
for i, label in enumerate(children_b3):
    dot.node(f'b3_{i}', label=label, fillcolor='#f4ecf7', color='#9b59b6', penwidth='1')
    dot.edge('b3', f'b3_{i}', color='#9b59b6')

# ===== 网络信息化 子节点 =====
children_b4 = ['校园网宽带\n（100M~1000M+）', '设备部署地点\n（教学楼/图书馆/\n功能室/其他）']
for i, label in enumerate(children_b4):
    dot.node(f'b4_{i}', label=label, fillcolor='#e8f9f0', color='#27ae60', penwidth='1')
    dot.edge('b4', f'b4_{i}', color='#27ae60')

# ===== 应用重点 子节点 =====
children_b5 = ['数字素养与\nAI应用能力提升', '学生心理\n健康关怀', '家校沟通与\n家校共育', '智慧校园\n创新应用探索', 'AI主题活动与\n校园文化建设', '其他']
for i, label in enumerate(children_b5):
    dot.node(f'b5_{i}', label=label, fillcolor='#fef3e8', color='#e67e22', penwidth='1')
    dot.edge('b5', f'b5_{i}', color='#e67e22')

# ===== 预期成果 子节点 =====
children_b6 = ['校本AI应用案例\n（应用模式/经验）', '校本特色课程', '学生AI创意\n成果展示', '心理健康\n教育创新实践', '教育信息化\n项目申报', '科研课题\n或论文成果', '媒体宣传/\n品牌影响力']
for i, label in enumerate(children_b6):
    dot.node(f'b6_{i}', label=label, fillcolor='#fde8e8', color='#c0392b', penwidth='1')
    dot.edge('b6', f'b6_{i}', color='#c0392b')

# ===== 申请单位声明 子节点 =====
children_b7 = ['自愿申报承诺', '材料真实有效', '配备专门团队', '配合设备部署\n与数据反馈', '公章+负责人签字']
for i, label in enumerate(children_b7):
    dot.node(f'b7_{i}', label=label, fillcolor='#f5eef8', color='#8e44ad', penwidth='1')
    dot.edge('b7', f'b7_{i}', color='#8e44ad')

# ===== 提交方式 =====
dot.node('b8_detail', label='发送至:\nbd@cdyzyc.com\n（扫描电子版）',
         fillcolor='#34495e', fontcolor='#ffffff', color='#2c3e50', penwidth='2')
dot.edge('b8', 'b8_detail', color='#2c3e50', penwidth='2')

# 渲染
output_path = '/root/.openclaw/workspace-staging/pc-ceo_assistant/outputs/mindmap_xmind_style'
dot.render(output_path, cleanup=True)
print(f'Saved: {output_path}.png')
