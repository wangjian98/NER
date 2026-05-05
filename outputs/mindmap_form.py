#!/usr/bin/env python3
import graphviz

dot = graphviz.Digraph('人工智能教育创新应用示范基地申请', format='png',
    graph_attr={'rankdir': 'LR', 'splines': 'ortho', 'nodesep': '0.6', 'ranksep': '0.8'},
    node_attr={'shape': 'box', 'fontname': 'SimHei', 'fontsize': '12', 'style': 'rounded,filled', 'fillcolor': '#f0f4ff', 'color': '#4a6fa5', 'penwidth': '2'},
    edge_attr={'color': '#4a6fa5', 'penwidth': '1.5'})

root = '人工智能+\n教育创新应用\n示范基地申请'
dot.node(root, fillcolor='#1a3a6e', fontcolor='white', fontsize='14', penwidth='3')

# 学校信息
s1 = '学校信息'
dot.node(s1, fillcolor='#4a90d9')
dot.edge(root, s1)
for label in ['学校名称', '学校性质\n（公办/民办）', '学校地址']:
    dot.node(label, fillcolor='#e8f0fb', fontsize='11')
    dot.edge(s1, label)

# 学校基本情况
s2 = '学校基本情况'
dot.node(s2, fillcolor='#4a90d9')
dot.edge(root, s2)
for label in ['学校类别\n（小学/初中/高中/\n九年一贯制）', '在校学生数', '教学班级数']:
    dot.node(label, fillcolor='#e8f0fb', fontsize='11')
    dot.edge(s2, label)

# 项目联系人
s3 = '项目联系人'
dot.node(s3, fillcolor='#4a90d9')
dot.edge(root, s3)
for label in ['姓名', '性别', '职务', '联系电话']:
    dot.node(label, fillcolor='#e8f0fb', fontsize='11')
    dot.edge(s3, label)

# 网络信息化现状
s4 = '网络信息化\n现状'
dot.node(s4, fillcolor='#27ae60')
dot.edge(root, s4)
for label in ['校园网宽带\n（100M~1000M+）', '设备部署地点\n（教学楼/图书馆/\n功能室/其他）']:
    dot.node(label, fillcolor='#e8f9f0', fontsize='11')
    dot.edge(s4, label)

# 应用重点
s5 = '应用重点\n（可多选）'
dot.node(s5, fillcolor='#e67e22')
dot.edge(root, s5)
for label in ['数字素养与\nAI应用能力提升', '学生心理\n健康关怀', '家校沟通与\n家校共育', '智慧校园\n创新应用探索', 'AI主题活动与\n校园文化建设']:
    dot.node(label, fillcolor='#fef3e8', fontsize='11')
    dot.edge(s5, label)

# 预期成果
s6 = '预期成果\n（可多选）'
dot.node(s6, fillcolor='#9b59b6')
dot.edge(root, s6)
for label in ['校本AI应用案例\n（应用模式/经验）', '校本特色课程', '学生AI创意\n成果展示', '心理健康\n教育创新实践', '教育信息化\n项目申报', '科研课题\n或论文成果', '媒体宣传/\n品牌影响力']:
    dot.node(label, fillcolor='#f4ecf7', fontsize='11')
    dot.edge(s6, label)

# 申请声明
s7 = '申请单位声明'
dot.node(s7, fillcolor='#c0392b')
dot.edge(root, s7)
for label in ['自愿申报承诺', '材料真实有效', '配备专门团队', '配合设备部署\n与数据反馈', '公章+负责人签字']:
    dot.node(label, fillcolor='#fde8e8', fontsize='11')
    dot.edge(s7, label)

# 提交方式
sub = '提交方式'
dot.node(sub, fillcolor='#2c3e50', fontcolor='white', fontsize='11')
dot.edge(root, sub)
dot.node('发送至:\nbd@cdyzyc.com\n（扫描电子版）', fillcolor='#ecf0f1', fontsize='10', fontcolor='#2c3e50')
dot.edge(sub, '发送至:\nbd@cdyzyc.com\n（扫描电子版）')

dot.render('/root/.openclaw/workspace-staging/pc-ceo_assistant/outputs/sbthc_mindmap', cleanup=True)
print('Done')
