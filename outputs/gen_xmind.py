#!/usr/bin/env python3
"""
生成标准 XMind 8 格式 .xmind 文件
本质是 ZIP 压缩包（直接改 .zip 后缀即可解压查看内容）
"""
import zipfile, os, json
from xml.etree.ElementTree import Element, SubElement, tostring

OUTPUT = '/root/.openclaw/workspace-staging/pc-ceo_assistant/outputs/人工智能教育创新应用示范基地申请.xmind'
WORKDIR = '/root/.openclaw/workspace-staging/pc-ceo_assistant/outputs'

# ── 树结构定义 ──────────────────────────────────────────────
tree = {
    'title': '人工智能+教育创新应用示范基地申请',
    'children': [
        {'title': '学校信息', 'children': [
            {'title': '学校名称'},
            {'title': '学校性质（公办/民办）'},
            {'title': '学校地址'},
        ]},
        {'title': '学校基本情况', 'children': [
            {'title': '学校类别（小学/初中/高中/九年一贯制）'},
            {'title': '在校学生数'},
            {'title': '教学班级数'},
        ]},
        {'title': '项目联系人', 'children': [
            {'title': '姓名'},
            {'title': '性别'},
            {'title': '职务'},
            {'title': '联系电话'},
        ]},
        {'title': '网络信息化现状', 'children': [
            {'title': '校园网宽带（100M~1000M+）'},
            {'title': '设备部署地点（教学楼/图书馆/功能室/其他）'},
        ]},
        {'title': '应用重点（可多选）', 'children': [
            {'title': '数字素养与AI应用能力提升'},
            {'title': '学生心理健康关怀'},
            {'title': '家校沟通与家校共育'},
            {'title': '智慧校园创新应用探索'},
            {'title': 'AI主题活动与校园文化建设'},
            {'title': '其他'},
        ]},
        {'title': '预期成果（可多选）', 'children': [
            {'title': '校本AI应用案例（应用模式/经验）'},
            {'title': '校本特色课程'},
            {'title': '学生AI创意成果展示'},
            {'title': '心理健康教育创新实践'},
            {'title': '教育信息化项目申报'},
            {'title': '科研课题或论文成果'},
            {'title': '媒体宣传/品牌影响力'},
        ]},
        {'title': '申请单位声明', 'children': [
            {'title': '自愿申报承诺'},
            {'title': '材料真实有效'},
            {'title': '配备专门团队'},
            {'title': '配合设备部署与数据反馈'},
            {'title': '公章+负责人签字'},
        ]},
        {'title': '提交方式', 'children': [
            {'title': '发送至: bd@cdyzyc.com（扫描电子版）'},
        ]},
    ]
}

# ── XML 构建 ──────────────────────────────────────────────
root_el = Element('xmap-content', {'version': '1.0.0'})

meta = SubElement(root_el, 'metadata')
gen = SubElement(meta, 'generator')
gen.set('name', 'Python/XMind Generator')
gen.set('version', '1.0')

summ = SubElement(meta, 'summary')
l_el = SubElement(summ, 'lang', {'xml:lang': 'zh_CN'})
title_el = SubElement(l_el, 'title')
title_el.text = tree['title']

counter = [0]
def next_id():
    counter[0] += 1
    return f'topic_{counter[0]}'

def build_topic(parent_el, node):
    attrs = {
        'id': next_id(),
        'timestamp': '2026-04-22T10:00:00.000+08:00',
        'title': node['title']
    }
    t = SubElement(parent_el, 'topic', attrs)
    if 'children' in node:
        for child in node['children']:
            build_topic(t, child)

map_el = SubElement(root_el, 'map')
build_topic(map_el, tree)

content_xml = '<?xml version="1.0" encoding="UTF-8"?>\n' + tostring(root_el, encoding='unicode')

# ── ZIP ──────────────────────────────────────────────
PNG_PATH = f'{WORKDIR}/mindmap_xmind_style.png'

manifest_xml = '''<?xml version="1.0" encoding="UTF-8"?>
<manifest>
  <validation-versions>
    <validation-version name="creator" version="1.0"/>
  </validation-versions>
</manifest>'''

with zipfile.ZipFile(OUTPUT, 'w', zipfile.ZIP_DEFLATED) as zf:
    zf.writestr('META-INF/manifest.xml', manifest_xml)
    zf.writestr('metadata.json', json.dumps({
        'creator': {'name': 'AI Assistant', 'version': '1.0'},
        'dateCreated': '2026-04-22T10:00:00.000+08:00',
        'dateModified': '2026-04-22T10:00:00.000+08:00',
    }, indent=2))
    zf.writestr('content.xml', content_xml)
    zf.writestr('content.json', json.dumps(tree, ensure_ascii=False, indent=2))
    if os.path.exists(PNG_PATH):
        zf.write(PNG_PATH, 'images/mindmap_preview.png')

size = os.path.getsize(OUTPUT)
print(f'XMind file: {OUTPUT}')
print(f'Size: {size:,} bytes')
print(f'Preview PNG: {PNG_PATH}')
