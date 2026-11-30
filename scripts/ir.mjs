import fs from 'node:fs/promises';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { IR_CHART_TYPES, IR_EVIDENCE_KINDS, IR_NODE_TYPES, IR_SHAPE_GEOMETRIES } from './capabilities.mjs';

export const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const expect = (ok, message) => { if (!ok) throw new Error(message); };
const color = value => typeof value === 'string' && /^[0-9a-fA-F]{6}$/.test(value);
const array = value => Array.isArray(value);
const fields = (value, allowed, label) => {
  expect(value && typeof value==='object' && !array(value), `${label} 必须为对象。`);
  const unknown=Object.keys(value).filter(k=>!allowed.split(' ').includes(k));
  expect(!unknown.length, `${label} 未支持字段: ${unknown.join(', ')}。`);
};

export function validateIR(ir) {
  fields(ir,'schema_version source_image source_sha256 canvas background review_status review_notes nodes evidence assets groups unresolved_evidence_ids','SlideIR');
  fields(ir.canvas,'source_px target_px','canvas');
  fields(ir.background,'color asset_id','background');
  if(ir.source_image!==undefined) expect(typeof ir.source_image==='string' && ir.source_image.length>0,'source_image 无效。');
  if(ir.source_sha256!==undefined) expect(typeof ir.source_sha256==='string' && /^[a-f0-9]{64}$/.test(ir.source_sha256),'source_sha256 无效。');
  expect(ir?.schema_version === '0.1', '只支持 SlideIR 0.1。');
  expect(array(ir.canvas?.source_px) && ir.canvas.source_px.length===2 && array(ir.canvas?.target_px) && ir.canvas.target_px.length===2, '缺少有效的源画布与目标画布。');
  const [w,h] = ir.canvas.source_px, [tw,th] = ir.canvas.target_px;
  expect([w,h,tw,th].every(x => Number.isFinite(x) && x >= 1 && x <= 40000), '画布尺寸无效。');
  expect(Math.abs(tw*h/w-th) <= 1, '源图与目标画布比例不同；禁止静默拉伸。');
  expect(tw <= 8192 && th <= 8192, '目标画布超过 8192px。');
  expect(color(ir.background?.color), 'background.color 必须为六位 RGB。');
  expect(['needs_review','source_checked'].includes(ir.review_status), '缺少有效 review_status。');
  expect(array(ir.review_notes) && ir.review_notes.every(x=>typeof x==='string'), 'review_notes 必须为字符串数组。');
  for (const key of ['nodes','evidence','assets','groups']) expect(array(ir[key]), `${key} 必须为数组。`);
  for(const e of ir.evidence) fields(e,'id kind bbox text description','evidence');
  for(const a of ir.assets) {
    fields(a,'id path purpose sha256 contains_evidence_ids description','asset');
    expect(typeof a.path==='string' && a.path.length>0,'asset.path 无效。');
  }
  for(const g of ir.groups) fields(g,'id member_ids','group');
  for(const entry of [...ir.evidence,...ir.assets]) if(entry.description!==undefined) expect(typeof entry.description==='string','description 必须为字符串。');
  for(const node of ir.nodes) {
    expect(IR_NODE_TYPES.includes(node?.type), `${node?.id} 不支持的节点类型 ${node?.type}。`);
    const common='id type bbox z evidence_ids';
    const byType={text:'text font bold color align wrap line_spacing_pt character_spacing_pt runs paragraphs text_override_reason source_text_bbox insets vertical_anchor',
      shape:'geometry fill fill_opacity line corner_radius_px adj_px fill_gradient shadow custom_paths',
      image:'asset_id corner_radius_px clip_geometry crop',
      table:'rows font column_tracks header_row banded_rows row_heights merges cell_styles borders transparent_cells',
      chart:'chart_type title font categories series has_legend legend_position show_data_labels value_format bar_direction bar_grouping bar_layout'};
    fields(node,common+' '+(byType[node?.type]||''),'node');
    if(node.type==='text') {
      fields(node.font,'latin ea size_pt','font');
      if(node.bold!==undefined) expect(typeof node.bold==='boolean',`${node.id} bold 必须为 boolean。`);
      if(node.text_override_reason!==undefined) expect(typeof node.text_override_reason==='string' && node.text_override_reason.trim(),`${node.id} text_override_reason 无效。`);
      if(node.runs!==undefined) {
        expect(array(node.runs) && node.runs.length>0,`${node.id} runs 必须为非空数组。`);
        for(const run of node.runs) {
          fields(run,'text color bold','run');
          if(run.bold!==undefined) expect(typeof run.bold==='boolean',`${node.id} run.bold 必须为 boolean。`);
        }
      }
      if(node.paragraphs!==undefined) {
        expect(array(node.paragraphs) && node.paragraphs.length>0 && node.paragraphs.length<=100,`${node.id} paragraphs 必须为 1—100 段。`);
        expect(node.runs===undefined,`${node.id} paragraphs 与 runs 不能同时使用。`);
        for(const paragraph of node.paragraphs) {
          fields(paragraph,'text font bold color align line_spacing_pt space_before_pt space_after_pt left_indent_px bullet runs','paragraph');
          expect(typeof paragraph.text==='string' && paragraph.text.length>0 && !paragraph.text.includes('\n'),`${node.id} paragraph.text 必须为单行文字。`);
          fields(paragraph.font,'latin ea size_pt','paragraph.font');
          expect(['latin','ea'].every(k=>typeof paragraph.font[k]==='string' && paragraph.font[k].trim()) && Number.isFinite(paragraph.font.size_pt) && paragraph.font.size_pt>0 && paragraph.font.size_pt<=400,`${node.id} paragraph.font 无效。`);
          expect(color(paragraph.color) && typeof paragraph.bold==='boolean',`${node.id} paragraph 颜色或字重无效。`);
          expect(paragraph.align===undefined || ['left','center','right'].includes(paragraph.align),`${node.id} paragraph.align 无效。`);
          for(const key of ['space_before_pt','space_after_pt','left_indent_px']) if(paragraph[key]!==undefined) expect(Number.isFinite(paragraph[key]) && paragraph[key]>=0 && paragraph[key]<=40000,`${node.id} paragraph.${key} 无效。`);
          if(paragraph.line_spacing_pt!==undefined) expect(Number.isFinite(paragraph.line_spacing_pt) && paragraph.line_spacing_pt>0 && paragraph.line_spacing_pt<=40000,`${node.id} paragraph.line_spacing_pt 无效。`);
          if(paragraph.bullet!==undefined) {
            fields(paragraph.bullet,'char color size_pct','paragraph.bullet');
            expect(typeof paragraph.bullet.char==='string' && paragraph.bullet.char.trim().length>=1 && paragraph.bullet.char.length<=4,`${node.id} paragraph.bullet.char 无效。`);
            if(paragraph.bullet.color!==undefined) expect(color(paragraph.bullet.color),`${node.id} paragraph.bullet.color 无效。`);
            if(paragraph.bullet.size_pct!==undefined) expect(Number.isFinite(paragraph.bullet.size_pct) && paragraph.bullet.size_pct>=25 && paragraph.bullet.size_pct<=400,`${node.id} paragraph.bullet.size_pct 无效。`);
          }
          if(paragraph.runs!==undefined) {
            expect(array(paragraph.runs) && paragraph.runs.length>0 && paragraph.runs.map(r=>r.text).join('')===paragraph.text,`${node.id} paragraph.runs 与文字不符。`);
            for(const run of paragraph.runs) {
              fields(run,'text font color bold','paragraph.run');
              expect(typeof run.text==='string' && run.text.length>0 && !run.text.includes('\n'),`${node.id} paragraph.run.text 无效。`);
              if(run.bold!==undefined) expect(typeof run.bold==='boolean',`${node.id} paragraph.run.bold 无效。`);
              if(run.color!==undefined) expect(color(run.color),`${node.id} paragraph.run.color 无效。`);
              if(run.font!==undefined) {
                fields(run.font,'latin ea size_pt','paragraph.run.font');
                expect(['latin','ea'].every(k=>typeof run.font[k]==='string' && run.font[k].trim()) && Number.isFinite(run.font.size_pt) && run.font.size_pt>0 && run.font.size_pt<=400,`${node.id} paragraph.run.font 无效。`);
              }
            }
          }
        }
        expect(node.paragraphs.map(p=>p.text).join('\n')===node.text,`${node.id} paragraphs 与 text 不一致。`);
      }
    }
    if(node.line!==undefined) fields(node.line,'color width_pt opacity dash head_end tail_end','line');
    if(node.fill_gradient!==undefined) {
      fields(node.fill_gradient,'angle_deg stops','fill_gradient');
      expect(array(node.fill_gradient.stops),'gradient.stops 必须为数组。');
      for(const stop of node.fill_gradient.stops) fields(stop,'offset color opacity','gradient.stop');
    }
    if(node.shadow!==undefined) fields(node.shadow,'color opacity blur_px offset_x_px offset_y_px','shadow');
  }
  expect(ir.nodes.length > 0 && ir.nodes.length <= 500, '页面需要 1—500 个节点；准备模板不能直接交付。');
  expect(ir.evidence.length > 0, '必须建立源内容清单。');
  const idCheck = (items, label) => {
    const ids = items.map(x=>x.id);
    expect(ids.every(x=>typeof x==='string' && /^[A-Za-z0-9_-]{1,80}$/.test(x)), `${label} ID 无效。`);
    expect(new Set(ids).size===ids.length, `${label} ID 重复。`);
  };
  idCheck(ir.nodes, '节点'); idCheck(ir.evidence, '证据'); idCheck(ir.assets, '资产'); idCheck(ir.groups, '分组');
  expect(new Set([...ir.nodes,...ir.groups].map(x=>x.id)).size===ir.nodes.length+ir.groups.length, '分组与节点 ID 不能冲突。');
  const boxCheck = (box, id) => {
    expect(array(box) && box.length===4 && box.every(Number.isFinite), `${id} bbox 无效。`);
    const [x,y,bw,bh] = box;
    expect(x>=0 && y>=0 && bw>0 && bh>0 && x+bw<=w+.01 && y+bh<=h+.01, `${id} 超出源画布或尺寸非正。`);
  };
  const evidence = new Map(ir.evidence.map(e=>[e.id,e]));
  for (const e of ir.evidence) {
    boxCheck(e.bbox,e.id);
    expect(IR_EVIDENCE_KINDS.includes(e.kind), `${e.id} 证据类型无效。`);
    if (e.kind==='text') expect(typeof e.text==='string', `${e.id} 缺少源文字。`);
  }
  const owners = new Map(), usedAssets = new Set();
  const claim = (ids, owner) => {
    expect(array(ids), `${owner} 的 evidence_ids 必须为数组。`);
    for (const id of ids) {
      expect(evidence.has(id), `${owner} 引用了不存在的证据 ${id}。`);
      expect(!owners.has(id), `${id} 重复输出：${owners.get(id)} 与 ${owner}。`);
      owners.set(id,owner);
    }
  };
  const assets = new Map(ir.assets.map(a=>[a.id,a]));
  const useAsset = (id,owner) => {
    expect(assets.has(id), `缺少资产 ${id}。`);
    expect(!usedAssets.has(id), `资产 ${id} 被重复使用。`);
    usedAssets.add(id);
    const a=assets.get(id);
    expect(['module','cleaned_background'].includes(a.purpose), `${id} 资产用途无效。`);
    expect(typeof a.sha256==='string' && /^[a-f0-9]{64}$/.test(a.sha256), `${id} 缺少 SHA256。`);
    claim(a.contains_evidence_ids, owner);
  };
  if (ir.background.asset_id) {
    useAsset(ir.background.asset_id,'background');
    expect(assets.get(ir.background.asset_id).purpose==='cleaned_background', '背景资产必须声明 cleaned_background。');
  }
  const zs = new Set();
  for (const node of ir.nodes) {
    expect(IR_NODE_TYPES.includes(node.type), `${node.id} 不支持的节点类型 ${node.type}。`);
    boxCheck(node.bbox,node.id);
    if(node.source_text_bbox!==undefined) boxCheck(node.source_text_bbox,node.id+' source_text_bbox');
    expect(Number.isInteger(node.z) && !zs.has(node.z), `${node.id} z 必须是唯一整数。`); zs.add(node.z);
    claim(node.evidence_ids,node.id);
    if (node.type==='text') {
      expect(typeof node.text==='string' && node.text.length>0, `${node.id} 缺少文字。`);
      expect(node.font && ['latin','ea'].every(k=>typeof node.font[k]==='string' && node.font[k].trim()), `${node.id} 缺少字体。`);
      expect(Number.isFinite(node.font.size_pt) && node.font.size_pt>0 && node.font.size_pt<=400, `${node.id} 字号无效。`);
      expect(color(node.color), `${node.id} 文字颜色无效。`);
      expect(node.align===undefined || ['left','center','right'].includes(node.align), `${node.id} 对齐无效。`);
      expect(node.wrap===undefined || typeof node.wrap==='boolean', `${node.id} wrap 无效。`);
      if (node.line_spacing_pt!==undefined) expect(Number.isFinite(node.line_spacing_pt) && node.line_spacing_pt>0, `${node.id} 行距无效。`);
      if (node.character_spacing_pt!==undefined) expect(Number.isFinite(node.character_spacing_pt) && node.character_spacing_pt>=-10 && node.character_spacing_pt<=20 && !node.runs && !node.paragraphs && !node.text.includes('\n'), `${node.id} 纯文本单行字距无效。`);
      if (node.insets!==undefined) expect(array(node.insets) && node.insets.length===4 && node.insets.every(v=>Number.isFinite(v) && v>=0), `${node.id} insets 必须是四个非负像素值。`);
      if (node.vertical_anchor!==undefined) expect(['top','middle','bottom'].includes(node.vertical_anchor), `${node.id} 垂直锚点无效。`);
      const texts=node.evidence_ids.map(id=>evidence.get(id)).filter(e=>e.kind==='text').map(e=>e.text);
      expect(texts.length>0, `${node.id} 没有源文字证据。`);
      if (texts.join('\n')!==node.text) expect(typeof node.text_override_reason==='string' && node.text_override_reason.trim(), `${node.id} 改写源文字但未说明原因。`);
      if (node.runs) {
        expect(!node.text.includes('\n') && array(node.runs) && node.runs.map(r=>r.text).join('')===node.text, `${node.id} runs 必须是与 text 一致的单行。`);
        expect(node.runs.every(r=>typeof r.text==='string' && (r.color===undefined || color(r.color))), `${node.id} run 无效。`);
      }
    } else if (node.type==='shape') {
      expect(IR_SHAPE_GEOMETRIES.includes(node.geometry), `${node.id} 形状不支持。`);
      expect(node.fill==='none' || color(node.fill), `${node.id} 填充无效。`);
      if (node.fill_opacity!==undefined) {
        expect(node.fill!=='none', `${node.id} fill 为 none 时不得设置 fill_opacity。`);
        expect(Number.isFinite(node.fill_opacity) && node.fill_opacity>=0 && node.fill_opacity<=1, `${node.id} fill_opacity 无效。`);
      }
      if (node.line) {
        expect(color(node.line.color) && Number.isFinite(node.line.width_pt) && node.line.width_pt>=0, `${node.id} 线条无效。`);
        if (node.line.opacity!==undefined) expect(Number.isFinite(node.line.opacity) && node.line.opacity>=0 && node.line.opacity<=1, `${node.id} line.opacity 无效。`);
        if (node.line.dash!==undefined) expect(['solid','dash','dot'].includes(node.line.dash), `${node.id} line.dash 无效。`);
        if (node.line.head_end!==undefined) expect(['none','triangle','stealth','oval'].includes(node.line.head_end), `${node.id} line.head_end 无效。`);
        if (node.line.tail_end!==undefined) expect(['none','triangle','stealth','oval'].includes(node.line.tail_end), `${node.id} line.tail_end 无效。`);
      }
      if (node.corner_radius_px!==undefined) expect(Number.isFinite(node.corner_radius_px) && node.corner_radius_px>=0 && node.corner_radius_px<=Math.min(node.bbox[2],node.bbox[3])/2, `${node.id} 圆角半径无效。`);
      if (node.adj_px!==undefined) expect(Number.isFinite(node.adj_px) && node.adj_px>=0 && node.adj_px<=Math.max(node.bbox[2],node.bbox[3]), `${node.id} adj_px 无效。`);
      if (node.fill_gradient) {
        const g=node.fill_gradient;
        expect(Number.isFinite(g.angle_deg) && array(g.stops) && g.stops.length>=2 && g.stops.length<=8, `${node.id} 渐变无效。`);
        expect(g.stops.every(s=>Number.isFinite(s.offset) && s.offset>=0 && s.offset<=100000 && color(s.color) && (s.opacity===undefined || (Number.isFinite(s.opacity) && s.opacity>=0 && s.opacity<=1))), `${node.id} 渐变色标无效。`);
        expect(g.stops[0].offset===0 && g.stops.at(-1).offset===100000 && g.stops.every((s,i)=>!i || s.offset>g.stops[i-1].offset), `${node.id} 渐变色标顺序无效。`);
      }
      if (node.shadow!==undefined) {
        const s=node.shadow;
        expect(color(s.color) && Number.isFinite(s.opacity) && s.opacity>=0 && s.opacity<=1
          && Number.isFinite(s.blur_px) && s.blur_px>=0 && s.blur_px<=120
          && Number.isFinite(s.offset_x_px) && Math.abs(s.offset_x_px)<=120
          && Number.isFinite(s.offset_y_px) && Math.abs(s.offset_y_px)<=120, `${node.id} shadow 无效。`);
      }
      if (node.geometry==='custom') {
        expect(array(node.custom_paths) && node.custom_paths.length>=1 && node.custom_paths.length<=64, `${node.id} custom 形状需要 1—64 条 custom_paths。`);
        for (const p of node.custom_paths) {
          fields(p,'width height commands','custom_path');
          expect(Number.isFinite(p.width) && p.width>0 && p.width<=40000 && Number.isFinite(p.height) && p.height>0 && p.height<=40000, `${node.id} custom_path 尺寸无效。`);
          expect(array(p.commands) && p.commands.length>=2 && p.commands.length<=2000, `${node.id} custom_path.commands 无效。`);
          for (const cmd of p.commands) {
            expect(cmd && typeof cmd==='object' && !array(cmd) && ['moveTo','lineTo','cubicBezierTo','close'].includes(cmd.type), `${node.id} custom_path command 类型无效。`);
            if (cmd.type==='close') {
              fields(cmd,'type','custom_command');
            } else if (cmd.type==='cubicBezierTo') {
              fields(cmd,'type x1 y1 x2 y2 x y','custom_command');
              expect(['x1','y1','x2','y2','x','y'].every(k=>Number.isFinite(cmd[k])), `${node.id} cubicBezierTo 坐标无效。`);
            } else {
              fields(cmd,'type x y','custom_command');
              expect(Number.isFinite(cmd.x) && Number.isFinite(cmd.y), `${node.id} ${cmd.type} 坐标无效。`);
            }
          }
        }
      } else {
        expect(node.custom_paths===undefined, `${node.id} 仅 geometry="custom" 可声明 custom_paths。`);
      }
    } else if (node.type==='table') {
      // Bounds mirror native_table_arithmetic_gate.py so a hand-authored IR can
      // never produce a table the finalizer's gate will refuse.
      const rows=node.rows;
      expect(array(rows) && rows.length>=1 && rows.length<=2000, `${node.id} 表格行数须为 1—2000。`);
      const cols=rows[0].length;
      expect(Number.isInteger(cols) && cols>=1 && cols<=100, `${node.id} 表格列数须为 1—100。`);
      expect(rows.every(r=>array(r) && r.length===cols), `${node.id} 表格各行长度必须一致。`);
      expect(rows.every(r=>r.every(c=>(typeof c==='string' && c.length<=2048) || (typeof c==='number' && Number.isFinite(c)))),
        `${node.id} 单元格须为字符串（≤2048 字符）或有限数字。`);
      // A table must declare its font: the engine would otherwise default the
      // cells to Calibri, which is not an approved family and fails the layout
      // validator after a successful build.
      expect(node.font && ['latin','ea'].every(k=>typeof node.font[k]==='string' && node.font[k].trim()), `${node.id} 缺少字体。`);
      expect(Number.isFinite(node.font.size_pt) && node.font.size_pt>0 && node.font.size_pt<=400, `${node.id} 字号无效。`);
      fields(node.font,'latin ea size_pt','font');
      if (node.column_tracks!==undefined) {
        expect(array(node.column_tracks) && node.column_tracks.length===cols, `${node.id} column_tracks 长度必须等于列数。`);
        for (const track of node.column_tracks) {
          expect(track && typeof track==='object' && !array(track), `${node.id} column_track 必须为对象。`);
          fields(track,'mode value','column_track');
          expect(['fr','fixed'].includes(track.mode) && Number.isFinite(track.value) && track.value>0, `${node.id} column_track 无效。`);
        }
      }
      if (node.header_row!==undefined) expect(typeof node.header_row==='boolean', `${node.id} header_row 必须为 boolean。`);
      if (node.banded_rows!==undefined) expect(typeof node.banded_rows==='boolean', `${node.id} banded_rows 必须为 boolean。`);
      if (node.transparent_cells!==undefined) expect(typeof node.transparent_cells==='boolean', `${node.id} transparent_cells 无效。`);
      if (node.row_heights!==undefined) {
        expect(array(node.row_heights) && node.row_heights.length===rows.length && node.row_heights.every(v=>Number.isFinite(v) && v>0), `${node.id} row_heights 无效。`);
        expect(Math.abs(node.row_heights.reduce((a,b)=>a+b,0)-node.bbox[3]*ir.canvas.target_px[1]/ir.canvas.source_px[1])<=0.01, `${node.id} row_heights 总高不匹配。`);
      }
      const occupied=new Set();
      if (node.merges!==undefined) {
        expect(array(node.merges), `${node.id} merges 无效。`);
        for (const m of node.merges) {
          fields(m,'row column row_span column_span','table merge');
          expect(['row','column','row_span','column_span'].every(k=>Number.isInteger(m[k])) && m.row>=0 && m.column>=0 && m.row_span>=1 && m.column_span>=1 && m.row_span*m.column_span>1 && m.row+m.row_span<=rows.length && m.column+m.column_span<=cols, `${node.id} merge 越界或无效。`);
          for(let r=m.row;r<m.row+m.row_span;r++) for(let c=m.column;c<m.column+m.column_span;c++) {
            const key=`${r}:${c}`;
            expect(!occupied.has(key), `${node.id} merge 重叠。`);occupied.add(key);
            expect((r===m.row && c===m.column) || rows[r][c]==='', `${node.id} merge 覆盖的单元格必须为空。`);
          }
        }
      }
      if (node.cell_styles!==undefined) {
        expect(array(node.cell_styles), `${node.id} cell_styles 无效。`);
        const styled=new Set();
        for(const s of node.cell_styles) {
          fields(s,'row column fill color bold insets font_size_pt align line_spacing_pt character_spacing_pt','cell style');
          if(s.insets!==undefined) expect(array(s.insets) && s.insets.length===4 && s.insets.every(v=>Number.isFinite(v)&&v>=0), `${node.id} 单元格边距无效。`);
          if(s.font_size_pt!==undefined) expect(Number.isFinite(s.font_size_pt)&&s.font_size_pt>0&&s.font_size_pt<=400, `${node.id} 单元格字号无效。`);
          if(s.line_spacing_pt!==undefined) expect(Number.isFinite(s.line_spacing_pt)&&s.line_spacing_pt>0&&s.line_spacing_pt<=800, `${node.id} 单元格行距无效。`);
          if(s.character_spacing_pt!==undefined) expect(Number.isFinite(s.character_spacing_pt)&&s.character_spacing_pt>=-10&&s.character_spacing_pt<=20, `${node.id} 单元格字符间距无效。`);
          if(s.align!==undefined) expect(['left','center','right'].includes(s.align), `${node.id} 单元格对齐无效。`);
          expect(Number.isInteger(s.row) && Number.isInteger(s.column) && s.row>=0 && s.column>=0 && s.row<rows.length && s.column<cols, `${node.id} cell style 越界。`);
          const key=`${s.row}:${s.column}`;expect(!styled.has(key), `${node.id} cell style 重复。`);styled.add(key);
          if(s.fill!==undefined) expect(color(s.fill), `${node.id} cell fill 无效。`);
          if(s.color!==undefined) expect(color(s.color), `${node.id} cell color 无效。`);
          if(s.bold!==undefined) expect(typeof s.bold==='boolean', `${node.id} cell bold 无效。`);
        }
      }
      if (node.borders!==undefined) {
        fields(node.borders,'color width_pt','table.borders');
        expect(color(node.borders.color) && Number.isFinite(node.borders.width_pt) && node.borders.width_pt>0 && node.borders.width_pt<=12, `${node.id} borders 无效。`);
      }
    } else if (node.type==='chart') {
      expect(IR_CHART_TYPES.includes(node.chart_type), `${node.id} 图表类型不支持。`);
      // The delivered package's title gate fails an empty title or the engine's
      // "Chart title" placeholder. An absent title is fine, so it stays optional —
      // but when one is given it must be a real one.
      if (node.title!==undefined) {
        expect(typeof node.title==='string' && node.title.trim().length>0, `${node.id} title 不得为空。`);
        expect(node.title.trim().toLowerCase().replace(/\s+/g,' ')!=='chart title', `${node.id} title 不能是占位符 "Chart title"。`);
      }
      // Like a table, a chart must declare its font: its text otherwise inherits
      // the theme's Calibri, which no build approves.
      expect(node.font && ['latin','ea'].every(k=>typeof node.font[k]==='string' && node.font[k].trim()), `${node.id} 缺少字体。`);
      expect(Number.isFinite(node.font.size_pt) && node.font.size_pt>0 && node.font.size_pt<=400, `${node.id} 字号无效。`);
      fields(node.font,'latin ea size_pt','font');
      expect(array(node.categories) && node.categories.length>=1 && node.categories.length<=1000, `${node.id} categories 须为 1—1000 项。`);
      expect(node.categories.every(c=>typeof c==='string' && c.length<=2000), `${node.id} category 须为不超过 2000 字符的字符串。`);
      expect(array(node.series) && node.series.length>=1 && node.series.length<=128, `${node.id} series 须为 1—128 条。`);
      let points=0;
      for (const s of node.series) {
        expect(s && typeof s==='object' && !array(s), `${node.id} series 项必须为对象。`);
        fields(s,'name values color','series');
        expect(typeof s.name==='string' && s.name.trim().length>0 && s.name.length<=2000, `${node.id} series 缺少名称。`);
        if (s.color!==undefined) expect(color(s.color), `${node.id} series.color 无效。`);
        expect(array(s.values) && s.values.length===node.categories.length, `${node.id} series values 长度必须等于 categories 长度。`);
        expect(s.values.every(v=>(typeof v==='number' && Number.isFinite(v)) || v===null), `${node.id} series values 须为有限数字或 null。`);
        points+=s.values.length;
      }
      expect(points<=100000, `${node.id} 图表数据点过多。`);
      if (node.has_legend!==undefined) expect(typeof node.has_legend==='boolean', `${node.id} has_legend 必须为 boolean。`);
      if (node.legend_position!==undefined) expect(['left','top','topRight','right','bottom'].includes(node.legend_position), `${node.id} legend_position 无效。`);
      if (node.show_data_labels!==undefined) expect(typeof node.show_data_labels==='boolean', `${node.id} show_data_labels 必须为 boolean。`);
      if (node.value_format!==undefined) expect(typeof node.value_format==='string' && node.value_format.trim().length>0 && node.value_format.length<=64, `${node.id} value_format 无效。`);
      if (node.bar_direction!==undefined) expect(['column','bar'].includes(node.bar_direction), `${node.id} bar_direction 无效。`);
      if (node.bar_grouping!==undefined) expect(['clustered','stacked','percentStacked'].includes(node.bar_grouping), `${node.id} bar_grouping 无效。`);
      if (node.bar_layout!==undefined) {
        const layout=node.bar_layout;
        fields(layout,'plot maximum gap_width point_colors point_gradients label_color category_color label_size_pt label_bold','bar layout');
        expect(node.chart_type==='bar' && node.bar_direction==='bar' && node.series.length===1, `${node.id} 横条布局须有一个数据系列。`);
        expect(array(layout.plot) && layout.plot.length===4 && layout.plot.every(v=>Number.isFinite(v)&&v>=0&&v<=1) &&
          layout.plot[2]>0 && layout.plot[3]>0 && layout.plot[0]+layout.plot[2]<=1.0001 && layout.plot[1]+layout.plot[3]<=1.0001, `${node.id} 绘图区无效。`);
        expect(Number.isFinite(layout.maximum)&&layout.maximum>0 && Number.isInteger(layout.gap_width)&&layout.gap_width>=0&&layout.gap_width<=500, `${node.id} 横条比例无效。`);
        expect(array(layout.point_colors) && layout.point_colors.length===node.categories.length && layout.point_colors.every(color) && color(layout.label_color) && color(layout.category_color), `${node.id} 横条配色无效。`);
        expect(Number.isFinite(layout.label_size_pt)&&layout.label_size_pt>0&&layout.label_size_pt<=400, `${node.id} 数据标签字号无效。`);
        if(layout.label_bold!==undefined) expect(typeof layout.label_bold==='boolean', `${node.id} 数据标签字重无效。`);
        if(layout.point_gradients!==undefined) {
          expect(array(layout.point_gradients) && layout.point_gradients.length===node.categories.length, `${node.id} 横条渐变数量无效。`);
          for(const gradient of layout.point_gradients) {
            if(gradient===null) continue;
            fields(gradient,'angle_deg colors','point gradient');
            expect([0,90].includes(gradient.angle_deg) && array(gradient.colors) && gradient.colors.length===2 && gradient.colors.every(color), `${node.id} 横条渐变无效。`);
          }
        }
      }
    } else if (node.type==='image') {
      useAsset(node.asset_id,node.id);
      if (node.corner_radius_px!==undefined) expect(Number.isFinite(node.corner_radius_px) && node.corner_radius_px>=0 && node.corner_radius_px<=Math.min(node.bbox[2],node.bbox[3])/2, `${node.id} 圆角半径无效。`);
      if (node.clip_geometry!==undefined) expect(['rect','roundRect','ellipse'].includes(node.clip_geometry), `${node.id} clip_geometry 无效。`);
      if (node.crop!==undefined) {
        expect(array(node.crop) && node.crop.length===4 && node.crop.every(v=>Number.isFinite(v) && v>=0 && v<1) && node.crop[0]+node.crop[2]<0.98 && node.crop[1]+node.crop[3]<0.98, `${node.id} crop 无效。`);
      }
    }
  }
  expect(ir.nodes.filter(n=>n.type==='table').length<=100, '一页最多 100 个表格。');
  expect(ir.nodes.filter(n=>n.type==='chart').length<=25, '一页最多 25 个图表。');
  expect(usedAssets.size===assets.size, '存在未使用资产；请移除旧资产声明。');
  const unresolved = ir.unresolved_evidence_ids || [];
  claim(unresolved,'unresolved');
  expect(!unresolved.length || ir.review_status==='needs_review', '有未处理证据时必须 needs_review。');
  expect(owners.size===evidence.size, '存在未分配输出的源内容。');
  const ordered=[...ir.nodes].sort((a,b)=>a.z-b.z), grouped=new Set();
  const nodeIndex=new Map(ordered.map((n,i)=>[n.id,i]));
  const groupLeaves=new Map();
  for (const group of ir.groups) {
    expect(array(group.member_ids) && group.member_ids.length>=2, `${group.id} 至少需要两个成员。`);
    expect(new Set(group.member_ids).size===group.member_ids.length, `${group.id} 成员重复。`);
    const leaves=[];
    for (const id of group.member_ids) {
      expect(nodeIndex.has(id) || groupLeaves.has(id), `${group.id} 成员不存在。`);
      expect(!grouped.has(id), `${id} 属于多个分组。`);
      grouped.add(id);
      if (nodeIndex.has(id)) leaves.push(nodeIndex.get(id));
      else leaves.push(...groupLeaves.get(id));
    }
    const sorted=[...leaves].sort((a,b)=>a-b);
    expect(sorted.at(-1)-sorted[0]+1===sorted.length, `${group.id} 成员在 z 顺序中不连续，不能保持原遮挡顺序。`);
    groupLeaves.set(group.id, leaves);
  }
  return {ordered, assets, owners, warnings: [
    ...ir.review_notes,
    ...ir.nodes.filter(n=>n.text_override_reason).map(n=>`${n.id}: ${n.text_override_reason}`),
    ...(unresolved.length ? [`未处理源内容: ${unresolved.join(', ')}`] : [])
  ]};
}

export async function localFile(base, relative) {
  expect(typeof relative==='string' && relative.length>0 && !path.isAbsolute(relative) && !/^[A-Za-z][A-Za-z0-9+.-]*:/.test(relative), '资产路径必须为相对本地路径。');
  const root=await fs.realpath(base), file=await fs.realpath(path.resolve(base,relative));
  const rel=path.relative(root,file);
  expect(rel && !rel.startsWith('..') && !path.isAbsolute(rel), '资产路径逃逸运行目录。');
  return file;
}

export async function loadIR(file) {
  file=path.resolve(file);
  const bytes=await fs.readFile(file), ir=JSON.parse(bytes.toString('utf8').replace(/^\uFEFF/,''));
  const info=validateIR(ir), base=path.dirname(file);
  const source=await localFile(base,ir.source_image);
  const sourceBytes=await fs.readFile(source);
  expect(sha256(sourceBytes)===ir.source_sha256, '源页面 SHA256 不一致。');
  expect(sourceBytes.length>=24 && sourceBytes.subarray(0,8).equals(Buffer.from([137,80,78,71,13,10,26,10])), 'source_image 必须为 prepare 生成的 PNG 页面。');
  expect(sourceBytes.readUInt32BE(16)===ir.canvas.source_px[0] && sourceBytes.readUInt32BE(20)===ir.canvas.source_px[1], 'IR 源画布尺寸与实际 PNG 不一致。');
  for (const asset of ir.assets) {
    const assetFile=await localFile(base,asset.path);
    expect(['.png','.jpg','.jpeg'].includes(path.extname(assetFile).toLowerCase()), '只嵌入 PNG/JPEG 资产。');
    expect(sha256(await fs.readFile(assetFile))===asset.sha256, `${asset.id} 资产 SHA256 不一致。`);
    asset._file=assetFile;
  }
  return {ir,info,file,base,source,ir_sha256:sha256(bytes)};
}

export const AUTHORING_FILE='authoring.json';

// Authoring sidecar: binds an author to one exact IR revision. Absent is allowed
// (runs prepared before the sidecar existed); present but stale is a hard
// failure, because the IR was edited after it was recorded.
export async function assertAuthoring(file) {
  file=path.resolve(file);
  const record=path.join(path.dirname(file),AUTHORING_FILE);
  let bytes;
  try { bytes=await fs.readFile(record); }
  catch (error) { if (error.code==='ENOENT') return null; throw error; }
  const text=bytes.toString('utf8');
  let authoring;
  try { authoring=JSON.parse(text.charCodeAt(0)===0xFEFF?text.slice(1):text); }
  catch { throw new Error(AUTHORING_FILE+' 不是合法 JSON。'); }
  const recorded=authoring?.ir_sha256;
  if (typeof recorded!=='string' || !/^[a-f0-9]{64}$/.test(recorded)) throw new Error(AUTHORING_FILE+' 缺少有效的 ir_sha256。');
  const actual=sha256(await fs.readFile(file));
  if (recorded!==actual) {
    throw new Error(AUTHORING_FILE+' 与当前 IR 不符：记录 '+recorded.slice(0,12)+'，实际 '+actual.slice(0,12)+'。完成 IR 后请重新记录 authoring。');
  }
  return authoring;
}

