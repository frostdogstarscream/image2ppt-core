"""Authoritative atomic SVG extension packager."""
import json
import os
from pathlib import Path
from uuid import uuid4
def attach_svg_blips_to_pptx(pptx_path: Path, ir_paths: list[str | Path]) -> int:
    """Attach Office SVG extensions without replacing the PNG fallback."""
    pptx_path = Path(pptx_path)
    import xml.etree.ElementTree as ET
    import zipfile
    namespaces = {'p': 'http://schemas.openxmlformats.org/presentationml/2006/main', 'a': 'http://schemas.openxmlformats.org/drawingml/2006/main', 'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships', 'asvg': 'http://schemas.microsoft.com/office/drawing/2016/SVG/main'}
    for prefix, uri in namespaces.items():
        ET.register_namespace(prefix, uri)
    q = lambda prefix, name: '{' + namespaces[prefix] + '}' + name
    with zipfile.ZipFile(pptx_path) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    _validate_svg_targets(entries, namespaces)
    count = 0
    for index, ir_path in enumerate(ir_paths, 1):
        ir_path = Path(ir_path)
        manifest = ir_path.parent / 'vector-assets.json'
        records = json.loads(manifest.read_text('utf-8')) if manifest.is_file() else {}
        ir = json.loads(ir_path.read_text('utf-8-sig')) if ir_path.is_file() else {}
        if records:
            ir = {'assets': [{'id': name, 'path': row['path']} for name, row in records.items()],
                  'nodes': [{'id': name, 'type': 'image', 'asset_id': name} for name in records]}
        disabled_vectors = {asset['id'] for asset in ir.get('assets', []) if asset.get('is_svg_vector') is False}
        assets = {asset['id']: ir_path.parent / asset['path'] for asset in ir.get('assets', [])}
        slide_name = f'ppt/slides/slide{index}.xml'
        rel_name = f'ppt/slides/_rels/slide{index}.xml.rels'
        slide = ET.fromstring(entries[slide_name]); rels = ET.fromstring(entries[rel_name])
        def nodes(items):
            for item in items:
                yield item
                yield from nodes(item.get('children', []))
        for node in nodes(ir.get('nodes', [])):
            if node.get('type') != 'image': continue
            asset_id = node.get('asset_id', node.get('asset'))
            if asset_id in disabled_vectors: continue
            png = assets.get(asset_id)
            if png is None or not png.with_suffix('.svg').exists(): continue
            vector = png.with_suffix('.svg').read_bytes()
            try:
                if ET.fromstring(vector).tag.split('}')[-1] != 'svg': continue
            except ET.ParseError: continue
            for pic in slide.findall('.//p:pic', namespaces):
                properties = pic.find('.//p:cNvPr', namespaces)
                if properties is None or properties.get('name') != node['id']: continue
                blip = pic.find('.//a:blip', namespaces)
                if blip is None: continue
                if node['id'] in records:
                    import hashlib
                    import posixpath
                    row = records[node['id']]
                    if png.resolve().parent != ir_path.parent.resolve() or hashlib.sha256(vector).hexdigest() != row['sha256']:
                        raise ValueError('SVG file binding mismatch')
                    fallback = next(link for link in rels if link.get('Id') == blip.get(q('r', 'embed')))
                    target = posixpath.normpath(posixpath.join('ppt/slides', fallback.get('Target'))).lstrip('/')
                    if hashlib.sha256(entries[target]).hexdigest() != row['png_sha256']:
                        raise ValueError('SVG fallback PNG binding mismatch')
                if blip.find('.//asvg:svgBlip', namespaces) is not None: continue
                import re
                safe_id = re.sub(r'[^a-zA-Z0-9_-]', '_', str(asset_id))
                import hashlib
                media_name = f'svg_s{index}_{safe_id}_' + hashlib.sha256(vector).hexdigest() + '.svg'
                used_ids = {link.get('Id') for link in rels}
                suffix = len(used_ids) + 1
                rid = f'rIdSvg{suffix}'
                while rid in used_ids:
                    suffix += 1
                    rid = f'rIdSvg{suffix}'
                ET.SubElement(rels, '{http://schemas.openxmlformats.org/package/2006/relationships}Relationship', {'Id': rid, 'Type': namespaces['r'] + '/image', 'Target': '../media/' + media_name})
                ext_list = blip.find('a:extLst', namespaces)
                if ext_list is None: ext_list = ET.SubElement(blip, q('a','extLst'))
                ext = ET.SubElement(ext_list,q('a','ext'), {'uri':'{96DAC541-7B7A-43D3-8B79-37D633B846F1}'})
                ET.SubElement(ext,q('asvg','svgBlip'),{q('r','embed'):rid})
                entries['ppt/media/' + media_name] = vector; count += 1
        entries[slide_name] = ET.tostring(slide,encoding='utf-8',xml_declaration=True)
        entries[rel_name] = _default_xml(rels)
    content = ET.fromstring(entries['[Content_Types].xml'])
    if count and not any(e.get('Extension') == 'svg' for e in content):
        ET.SubElement(content,'{http://schemas.openxmlformats.org/package/2006/content-types}Default',{'Extension':'svg','ContentType':'image/svg+xml'})
    entries['[Content_Types].xml'] = _default_xml(content)
    for name, data in entries.items():
        if name.endswith(('.xml', '.rels', '.svg')):
            ET.fromstring(data)
        if name.endswith('.xml.rels') and name.startswith('ppt/slides/'):
            for relationship in ET.fromstring(data):
                if (relationship.get('TargetMode') != 'External'
                        and relationship.get('Type') == namespaces['r'] + '/image'
                        and relationship.get('Target', '').lower().endswith('.svg')):
                    target = relationship.get('Target', '')
                    if not target.startswith('../media/') or 'ppt/' + target[3:] not in entries:
                        raise ValueError('Missing SVG relationship target')
    _validate_svg_targets(entries, namespaces)
    if not count: return 0
    if not any(item.get('Extension') == 'svg' and item.get('ContentType') == 'image/svg+xml' for item in content):
        raise ValueError('Missing SVG content type')
    temporary = pptx_path.with_suffix('.' + uuid4().hex + '.tmp')
    try:
        with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as archive:
            for name,data in entries.items(): archive.writestr(name,data)
        os.replace(temporary,pptx_path)
    finally:
        temporary.unlink(missing_ok=True)
    return count


def _validate_svg_targets(entries, namespaces):
    """Resolve every slide SVG reference, including when its relationship is absent."""
    import posixpath
    import xml.etree.ElementTree as ET
    for name, data in entries.items():
        if not (name.startswith('ppt/slides/slide') and name.endswith('.xml') and name.count('/') == 2):
            continue
        slide = ET.fromstring(data)
        references = slide.findall('.//asvg:svgBlip', namespaces)
        if not references:
            continue
        rel_name = 'ppt/slides/_rels/' + name.rsplit('/', 1)[1] + '.rels'
        relationships = ET.fromstring(entries.get(rel_name, b'<Relationships/>'))
        by_id = {relationship.get('Id'): relationship for relationship in relationships}
        for reference in references:
            relationship_id = reference.get('{' + namespaces['r'] + '}embed', '')
            relationship = by_id.get(relationship_id)
            if not relationship_id.strip() or relationship is None:
                raise ValueError('Missing SVG relationship target')
            target = posixpath.normpath(posixpath.join('ppt/slides', relationship.get('Target', '')))
            if (relationship.get('TargetMode') == 'External'
                    or relationship.get('Type') != namespaces['r'] + '/image'
                    or not target.startswith('ppt/media/') or not target.lower().endswith('.svg')
                    or target not in entries):
                raise ValueError('Missing SVG relationship target')


def _default_xml(root):
    """Serialize package XML without changing ElementTree's global namespace registry."""
    from copy import deepcopy
    import xml.etree.ElementTree as ET
    namespace = root.tag.split('}')[0][1:]
    clean = deepcopy(root)
    for element in clean.iter():
        if element.tag.startswith('{' + namespace + '}'):
            element.tag = element.tag.split('}', 1)[1]
    clean.set('xmlns', namespace)
    return ET.tostring(clean, encoding='utf-8', xml_declaration=True)
