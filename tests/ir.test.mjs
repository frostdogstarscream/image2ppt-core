import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import { fileURLToPath } from 'node:url';
import { assertAuthoring, loadIR, localFile, sha256, validateIR } from '../scripts/ir.mjs';
import { COMPILER, IR_NODE_TYPES, IR_SHAPE_GEOMETRIES, capabilities } from '../scripts/capabilities.mjs';
import { declaredFontFamilies } from '../scripts/slide.mjs';

function fixture() {
  return {schema_version:'0.1',canvas:{source_px:[1280,720],target_px:[1280,720]},background:{color:'FFFFFF'},
    review_status:'needs_review',review_notes:[],assets:[],groups:[],
    evidence:[{id:'ev-title',kind:'text',bbox:[20,20,500,80],text:'收入增长 18%'}],
    nodes:[{id:'title',type:'text',bbox:[20,20,500,80],z:1,evidence_ids:['ev-title'],text:'收入增长 18%',font:{latin:'Arial',ea:'Microsoft YaHei',size_pt:24},color:'222222'}]};
}

test('plain single-line labels retain finite native tracking separately from paragraph styles',()=>{
  const ir=fixture(), label=ir.nodes[0];
  label.character_spacing_pt=1.25;
  assert.doesNotThrow(()=>validateIR(ir));
  label.character_spacing_pt=Infinity;
  assert.throws(()=>validateIR(ir),/字距/);
  label.character_spacing_pt=1;
  label.runs=[{text:label.text,bold:true}];
  assert.throws(()=>validateIR(ir),/字距/);
});

test('paragraphs preserve independent styles with matching source evidence',()=>{
  const x=fixture(),n=x.nodes[0];
  n.text='第一行\n第二行'; x.evidence[0].text=n.text;
  n.paragraphs=['第一行','第二行'].map((text,i)=>({text,font:{latin:'Arial',ea:i?'宋体':'黑体',size_pt:i?16:20},color:i?'445566':'112233',bold:!!i,space_after_pt:0}));
  n.paragraphs[0].runs=[{text:'第一',bold:true},{text:'行',font:{latin:'Arial',ea:'等线',size_pt:22}}];
  assert.doesNotThrow(()=>validateIR(x));
  assert.deepEqual(new Set(declaredFontFamilies(x)),new Set(['Arial','Microsoft YaHei','黑体','宋体','等线']));
});

test('paragraphs reject lost text, invalid styles and ambiguous run forms',()=>{
  const make=()=>{const x=fixture(),n=x.nodes[0];n.paragraphs=[{text:n.text,font:n.font,color:n.color,bold:false}];return x;};
  for(const mutate of [x=>x.nodes[0].paragraphs[0].text='丢失文字',x=>x.nodes[0].paragraphs[0].font.size_pt=0,
    x=>x.nodes[0].paragraphs[0].color='bad',x=>x.nodes[0].paragraphs[0].bold='false',
    x=>x.nodes[0].paragraphs[0].space_before_pt=-1,x=>x.nodes[0].paragraphs[0].runs=[],
    x=>x.nodes[0].runs=[{text:x.nodes[0].text}],x=>x.nodes[0].paragraphs[0].rotation=90]) {
    const x=make(); mutate(x); assert.throws(()=>validateIR(x));
  }
});

test('rejects duplicate node IDs with the exact business diagnostic',()=>{const x=fixture();x.nodes.push({...structuredClone(x.nodes[0]),z:2});assert.throws(()=>validateIR(x),/节点 ID 重复/);});
test('requires boolean node and run bold',()=>{
  for(const value of ['false',0,null]) {
    const x=fixture();x.nodes[0].bold=value;assert.throws(()=>validateIR(x),/bold 必须为 boolean/);
    delete x.nodes[0].bold;x.nodes[0].runs=[{text:x.nodes[0].text,bold:value}];assert.throws(()=>validateIR(x),/run.bold 必须为 boolean/);
  }
  const x=fixture();x.nodes[0].bold=false;x.nodes[0].runs=[{text:x.nodes[0].text,bold:true}];assert.doesNotThrow(()=>validateIR(x));
});
test('rejects unknown semantic fields at each boundary',()=>{
  for(const change of [x=>x.rotation=45,x=>x.canvas.dpi=96,x=>x.background.opacity=0.5,x=>x.nodes[0].rotation=45,x=>x.nodes[0].font.weight=700,
    x=>x.nodes[0].runs=[{text:x.nodes[0].text,italic:true}],x=>x.evidence[0].confidence=0.5]) {
    const x=fixture();change(x);assert.throws(()=>validateIR(x),/未支持字段/);
  }
});
test('rejects null or empty runs instead of silently ignoring them',()=>{
  for(const value of [null,[],false]) {const x=fixture();x.nodes[0].runs=value;assert.throws(()=>validateIR(x),/runs 必须为非空数组/);}
});

test('keeps source text and evidence ownership',()=>assert.equal(validateIR(fixture()).owners.get('ev-title'),'title'));
test('rejects silent number rewriting',()=>{const x=fixture();x.nodes[0].text='收入增长 81%';assert.throws(()=>validateIR(x),/改写源文字/);});
test('records intentional text changes',()=>{const x=fixture();x.nodes[0].text='收入增长 20%';x.nodes[0].text_override_reason='编辑测试';assert.match(validateIR(x).warnings[0],/编辑测试/);});
test('rejects source text repeated in a preserved image',()=>{const x=fixture();x.assets=[{id:'a',path:'a.png',sha256:'0'.repeat(64),purpose:'module',contains_evidence_ids:['ev-title']}];x.nodes.push({id:'image',type:'image',bbox:[20,20,500,80],z:2,evidence_ids:[],asset_id:'a'});assert.throws(()=>validateIR(x),/重复输出/);});
test('rejects omitted source content',()=>{const x=fixture();x.evidence.push({id:'forgotten',kind:'text',bbox:[20,200,400,50],text:'负号 -7%'});assert.throws(()=>validateIR(x),/未分配输出/);});
test('rejects arbitrary types and nonfinite coordinates',()=>{const x=fixture();x.nodes[0].type='execute';assert.throws(()=>validateIR(x),/不支持/);x.nodes[0].type='text';x.nodes[0].bbox[0]=Infinity;assert.throws(()=>validateIR(x),/bbox 无效/);});
test('accepts text insets and vertical anchor with strict bounds',()=>{
  const x=fixture();x.nodes[0].insets=[4,2,4,2];x.nodes[0].vertical_anchor='middle';assert.doesNotThrow(()=>validateIR(x));
  for(const value of [[1,2,3],[-1,0,0,0],['4',0,0,0],4]) {const y=fixture();y.nodes[0].insets=value;assert.throws(()=>validateIR(y),/insets 必须是四个非负像素值/);}
  for(const value of ['center','ctr','']) {const y=fixture();y.nodes[0].vertical_anchor=value;assert.throws(()=>validateIR(y),/垂直锚点无效/);}
});
test('rejects canvas stretching and out of bounds',()=>{const x=fixture();x.canvas.target_px=[1280,800];assert.throws(()=>validateIR(x),/禁止静默拉伸/);x.canvas.target_px=[1280,720];x.nodes[0].bbox[0]=1200;assert.throws(()=>validateIR(x),/超出源画布/);});
test('rejects duplicate z and unresolved content declared checked',()=>{const x=fixture();x.nodes.push({...structuredClone(x.nodes[0]),id:'other',evidence_ids:[]});assert.throws(()=>validateIR(x),/z 必须/);const y=fixture();y.evidence.push({id:'uncertain',kind:'text',bbox:[20,200,400,50],text:'?'});y.unresolved_evidence_ids=['uncertain'];y.review_status='source_checked';assert.throws(()=>validateIR(y),/needs_review/);});
test('rejects noncontiguous and multiply owned group members',()=>{const x=fixture();for(let i=2;i<=3;i++){x.evidence.push({id:'e'+i,kind:'shape',bbox:[20,200,40,40]});x.nodes.push({id:'n'+i,type:'shape',bbox:[20,200,40,40],z:i,evidence_ids:['e'+i],geometry:'rect',fill:'FFFFFF'});}x.groups=[{id:'g',member_ids:['title','n3']}];assert.throws(()=>validateIR(x),/不连续/);x.groups=[{id:'g',member_ids:['title','n2']},{id:'g2',member_ids:['n2','n3']}];assert.throws(()=>validateIR(x),/多个分组/);});
test('blocks local traversal and remote asset paths',async()=>{const temp=await fs.mkdtemp(path.join(os.tmpdir(),'image2ppt-test-'));await fs.mkdir(path.join(temp,'run'));await fs.writeFile(path.join(temp,'outside.png'),'fixture');await assert.rejects(localFile(path.join(temp,'run'),'../outside.png'),/逃逸/);await assert.rejects(localFile(path.join(temp,'run'),'https://example.com/a.png'),/本地路径/);});
test('loads the preserved synthetic input and its asset hashes',async()=>{const d=await loadIR(fileURLToPath(new URL('../examples/synthetic/slideir.json',import.meta.url)));assert.equal(d.ir.nodes.length,7);assert.equal(d.ir.groups.length,1);});
test('rejects wrong source dimensions and stale source hashes',async()=>{const original=new URL('../examples/synthetic/',import.meta.url);const temp=await fs.mkdtemp(path.join(os.tmpdir(),'image2ppt-input-'));await fs.cp(original,temp,{recursive:true});const file=path.join(temp,'slideir.json'),ir=JSON.parse(await fs.readFile(file,'utf8'));ir.canvas.source_px=[2560,1440];await fs.writeFile(file,JSON.stringify(ir));await assert.rejects(loadIR(file),/实际 PNG/);ir.canvas.source_px=[1280,720];ir.source_sha256='0'.repeat(64);await fs.writeFile(file,JSON.stringify(ir));await assert.rejects(loadIR(file),/SHA256/);});
test('accepts editable rounded gradients and rejects malformed stops',()=>{const x=fixture();x.nodes[0]={id:'panel',type:'shape',bbox:[20,20,500,80],z:1,evidence_ids:['ev-title'],geometry:'roundRect',fill:'FFF8FA',corner_radius_px:7,fill_gradient:{angle_deg:90,stops:[{offset:0,color:'FFF8FA'},{offset:100000,color:'FFF0F4'}]}};assert.doesNotThrow(()=>validateIR(x));x.nodes[0].fill_gradient.stops[1].offset=0;assert.throws(()=>validateIR(x),/色标顺序/);x.nodes[0].corner_radius_px=100;assert.throws(()=>validateIR(x),/圆角/);});

test('authoring sidecar is optional but must describe the exact IR bytes',async()=>{
  const temp=await fs.mkdtemp(path.join(os.tmpdir(),'image2ppt-authoring-'));
  const ir=path.join(temp,'slideir.json'),record=path.join(temp,'authoring.json');
  await fs.writeFile(ir,'{"schema_version":"0.1"}');
  const stamp=async value=>fs.writeFile(record,JSON.stringify({ir_sha256:value}));
  assert.equal(await assertAuthoring(ir),null,'a missing sidecar predates the record');
  const real=sha256(await fs.readFile(ir));
  await stamp(real); assert.equal((await assertAuthoring(ir)).ir_sha256,real);
  await stamp('0'.repeat(64));
  await assert.rejects(assertAuthoring(ir),/与当前 IR 不符/);
  await stamp('not-a-hash');
  await assert.rejects(assertAuthoring(ir),/有效的 ir_sha256/);
  await fs.writeFile(record,'{oops');
  await assert.rejects(assertAuthoring(ir),/不是合法 JSON/);
});

// Only the installed Codex copy is generated. Both skill sources describe the same protocol.
test('skill copies stay byte-identical to their maintained sources',async()=>{
  const pairs=[
    ['../skills/image2ppt/SKILL.md','../.agents/skills/image2ppt/SKILL.md'],
    ['../skills/image2ppt/references/slideir.md','../.agents/skills/image2ppt/references/slideir.md'],
    ['../skills/image2ppt/references/core.md','../.agents/skills/image2ppt/references/core.md'],
    ['../skills/image2ppt/references/native-product.md','../.agents/skills/image2ppt/references/native-product.md'],
    ['../skills/image2ppt/agents/openai.yaml','../.agents/skills/image2ppt/agents/openai.yaml'],
  ];
  for(const [left,right] of pairs){
    const a=await fs.readFile(fileURLToPath(new URL(left,import.meta.url)));
    const b=await fs.readFile(fileURLToPath(new URL(right,import.meta.url)));
    assert.ok(a.equals(b),`${left} 与 ${right} 不再逐字节一致；改完维护源后请同步镜像`);
  }
  await fs.access(new URL('../scripts/fidelity_gate.py',import.meta.url));
});

test('independent skill references describe the same SlideIR example', async () => {
  const examples = [];
  for (const flavor of ['image2ppt', 'image2ppt-claude']) {
    const url = new URL(`../skills/${flavor}/references/slideir.md`, import.meta.url);
    const reference = await fs.readFile(url, 'utf8');
    const example = reference.match(/```json\s*([\s\S]*?)```/);
    assert.ok(example, `Missing SlideIR example in ${flavor}`);
    examples.push(JSON.parse(example[1]));
  }
  assert.deepEqual(examples[0], examples[1]);
});

// A table node. The bounds below mirror native_table_arithmetic_gate.py, so an
// IR that validates here cannot produce a table the finalizer later refuses.
function tableFixture(overrides={}) {
  const x=fixture();
  x.evidence.push({id:'ev-tbl',kind:'shape',bbox:[20,120,500,120]});
  x.nodes.push({id:'tbl',type:'table',bbox:[20,120,500,120],z:2,evidence_ids:['ev-tbl'],
    rows:[['指标','本期'],['收入','1240']],
    font:{latin:'Arial',ea:'Microsoft YaHei',size_pt:14},...overrides});
  return x;
}

test('a table node validates and keeps its own evidence',()=>{
  assert.equal(validateIR(tableFixture()).owners.get('ev-tbl'),'tbl');
});

test('a table node no longer falls through to the image-asset path',()=>{
  // The branch chain used to end in `else useAsset(node.asset_id,...)`, which
  // dereferenced an undefined asset_id for any other node type.
  assert.doesNotThrow(()=>validateIR(tableFixture()));
});

test('table bounds mirror the finalizer gate',()=>{
  const long=tableFixture(); long.nodes.at(-1).rows[0][0]='x'.repeat(2049);
  assert.throws(()=>validateIR(long),/单元格/);
  const cols=tableFixture(); cols.nodes.at(-1).rows=[Array.from({length:101},()=>'c')];
  assert.throws(()=>validateIR(cols),/列数/);
  const ragged=tableFixture(); ragged.nodes.at(-1).rows=[['a','b'],['c']];
  assert.throws(()=>validateIR(ragged),/各行长度/);
  const empty=tableFixture(); empty.nodes.at(-1).rows=[];
  assert.throws(()=>validateIR(empty),/行数/);
});

test('a table must declare its font and well-formed column tracks',()=>{
  const noFont=tableFixture(); delete noFont.nodes.at(-1).font;
  assert.throws(()=>validateIR(noFont),/缺少字体/);
  const badTrack=tableFixture(); badTrack.nodes.at(-1).column_tracks=[{mode:'pct',value:1},{mode:'fr',value:1}];
  assert.throws(()=>validateIR(badTrack),/column_track/);
  const short=tableFixture(); short.nodes.at(-1).column_tracks=[{mode:'fr',value:1}];
  assert.throws(()=>validateIR(short),/column_tracks 长度/);
});

test('a table node rejects unknown fields like every other node type',()=>{
  const x=tableFixture(); x.nodes.at(-1).merge=true;
  assert.throws(()=>validateIR(x),/未支持字段/);
});

test('table merges preserve cell text and reject overlap or lost content',()=>{
  const x=tableFixture({rows:[['合并标题',''],['收入','1240']],row_heights:[40,80],merges:[{row:0,column:0,row_span:1,column_span:2}],cell_styles:[{row:0,column:0,fill:'F0F0F0',color:'000000',bold:true}]});
  assert.doesNotThrow(()=>validateIR(x));
  x.nodes.at(-1).rows[0][1]='不能覆盖';assert.throws(()=>validateIR(x),/必须为空/);
  x.nodes.at(-1).rows[0][1]='';x.nodes.at(-1).merges.push({row:0,column:0,row_span:2,column_span:1});assert.throws(()=>validateIR(x),/重叠/);
});

test('table row heights and cell styles have strict bounds',()=>{
  for(const values of [[60,'60'],[60,61],[0,120],[60]]) assert.throws(()=>validateIR(tableFixture({row_heights:values})),/row_heights/);
  for(const s of [{row:2,column:0},{row:0,column:0,bold:1},{row:0,column:0,fill:'bad'}]) assert.throws(()=>validateIR(tableFixture({cell_styles:[s]})),/cell/);
});

function chartFixture(overrides={}) {
  const x=fixture();
  x.evidence.push({id:'ev-ch',kind:'shape',bbox:[20,120,500,200]});
  x.nodes.push({id:'ch',type:'chart',bbox:[20,120,500,200],z:2,evidence_ids:['ev-ch'],
    chart_type:'bar',title:'各季度营收',categories:['春','夏'],series:[{name:'营收',values:[1,2]}],
    font:{latin:'Arial',ea:'Microsoft YaHei',size_pt:14},...overrides});
  return x;
}

test('a chart node validates and keeps its own evidence',()=>{
  assert.equal(validateIR(chartFixture()).owners.get('ev-ch'),'ch');
});

test('a chart title must be real when present',()=>{
  // The delivered package fails an empty title or the engine's placeholder.
  const empty=chartFixture(); empty.nodes.at(-1).title='   ';
  assert.throws(()=>validateIR(empty),/title 不得为空/);
  const placeholder=chartFixture(); placeholder.nodes.at(-1).title='Chart Title';
  assert.throws(()=>validateIR(placeholder),/占位符/);
  // Absent is allowed: the engine then emits no title element at all.
  const absent=chartFixture(); delete absent.nodes.at(-1).title;
  assert.doesNotThrow(()=>validateIR(absent));
});

test('chart data must be internally consistent',()=>{
  const mismatch=chartFixture(); mismatch.nodes.at(-1).series[0].values=[1,2,3];
  assert.throws(()=>validateIR(mismatch),/长度必须等于/);
  const noName=chartFixture(); noName.nodes.at(-1).series[0].name='';
  assert.throws(()=>validateIR(noName),/series 缺少名称/);
  const badType=chartFixture(); badType.nodes.at(-1).chart_type='treemap';
  assert.throws(()=>validateIR(badType),/图表类型不支持/);
  const noFont=chartFixture(); delete noFont.nodes.at(-1).font;
  assert.throws(()=>validateIR(noFont),/缺少字体/);
});

test('a chart node rejects unknown fields',()=>{
  const x=chartFixture(); x.nodes.at(-1).stacked=true;
  assert.throws(()=>validateIR(x),/未支持字段/);
});

// A capability list is only honest if it is derived from the code rather than
// maintained beside it. These three hold the derivation together: the IR schema
// follows the flags, the flags follow the builder, and every native flag lands
// in exactly one doctor list. The dangerous drift is a capability that exists in
// code but not in the list — the skill then rasterises something it could have
// rebuilt, silently.
test('compiler capability flags agree with the code that implements them',async()=>{
  const builder=await fs.readFile(fileURLToPath(new URL('../scripts/slide.mjs',import.meta.url)),'utf8');
  for(const [flag,marker] of [['native_tables','tables.add'],['native_charts','charts.add']]){
    assert.equal(COMPILER[flag],builder.includes(marker),
      `${flag} 声明为 ${COMPILER[flag]}，但 slide.mjs ${builder.includes(marker)?'含':'不含'} ${marker}；能力表必须与实现同步`);
  }
});

// The shape catalogue is a contract between the validator and the protocol
// reference. Widening one without the other either rejects a shape the author
// was told to use, or advertises one the compiler will refuse.
test('the documented shape geometries match the ones the IR accepts',async()=>{
  const doc=await fs.readFile(fileURLToPath(new URL('../skills/image2ppt/references/slideir.md',import.meta.url)),'utf8');
  for(const geometry of IR_SHAPE_GEOMETRIES){
    assert.match(doc,new RegExp('`'+geometry+'`'),`slideir.md 未记录几何 ${geometry}`);
  }
});

// Dropping these silently would put the flow-diagram class back out of reach,
// which is the regression this catalogue was widened to fix.
test('the flow-diagram geometries stay in the catalogue',()=>{
  for(const geometry of ['chevron','pentagon','rightArrow','leftArrow']){
    assert.ok(IR_SHAPE_GEOMETRIES.includes(geometry),`${geometry} 必须保留在形状白名单里`);
  }
});

test('the IR node types derive from the capability flags',()=>{
  assert.ok(IR_NODE_TYPES.includes('text'));
  assert.equal(IR_NODE_TYPES.includes('table'),COMPILER.native_tables);
  assert.equal(IR_NODE_TYPES.includes('chart'),COMPILER.native_charts);
});

test('every native capability lands in exactly one doctor list',()=>{
  const {supported,not_implemented}=capabilities();
  for(const flag of ['native_tables','native_charts']){
    assert.notEqual(supported.includes(flag),not_implemented.includes(flag),`${flag} 必须恰好出现在一张表里`);
  }
  assert.equal(new Set(supported).size,supported.length,'supported 不应重复');
  assert.equal(new Set(not_implemented).size,not_implemented.length,'not_implemented 不应重复');
});

// The policy must not silently revert to cropping whole complex regions. Two
// wordings have caused that, and both must stay gone: the original
// unconditioned instruction, and the escape hatch that let one resisting
// sub-region collapse an entire region back into a single crop.
test('the skill asks for per-sub-region decomposition, not whole-region crops',async()=>{
  const files=['../skills/image2ppt/SKILL.md','../skills/image2ppt-claude/SKILL.md'];
  for(const file of files){
    const text=await fs.readFile(fileURLToPath(new URL(file,import.meta.url)),'utf8');
    assert.doesNotMatch(text,/Keep complex visual modules as cropped images/,'整块裁图的无条件规则不得回归');
    assert.doesNotMatch(text,/Only when the background itself cannot be rebuilt does the whole region/,'整块保留的逃生舱不得回归');
    if(file.includes('image2ppt/SKILL.md')){
      assert.match(text,/product\.native_synthesis\.reconstruct_deck_native/,'Codex 使用自动产品入口');
      assert.match(text,/Do not hand-author SlideIR/,'不得用手工 IR 替代自动规划');
      assert.match(text,/Split safe subregions/,'安全子区域独立重建');
      assert.match(text,/Font sharing is not a pixel dependency/,'样式不得扩大像素回退范围');
      assert.match(text,/visual integrity and editability separately/,'视觉与编辑化分别验收');
      assert.match(text,/actual PowerPoint/,'保留实际文件验收');
      continue;
    }
    assert.match(text,/[Dd]ecompos/,`${file} 应保留下拆解要求`);
    assert.match(text,/sub-region/,`${file} 应按子区域判定`);
    assert.match(text,/part native and part crop/,`${file} 应说明半原生半裁剪是正常结果`);
    // Decomposition without the gate produced a deck measurably worse than the
    // crops it replaced; the gate is what keeps a rebuild honest.
    assert.match(text,/fidelity_gate/,`${file} 应要求用保真度闸门判定每一块重建`);
  }
});

test('accepts P1 extended shape, image, table, and chart properties and rejects invalid values',()=>{
  const x=fixture();
  x.assets=[{id:'pic',path:'pic.png',sha256:'1'.repeat(64),purpose:'module',contains_evidence_ids:['ev-pic']}];
  x.evidence.push(
    {id:'ev-sh',kind:'shape',bbox:[40,120,200,100]},
    {id:'ev-ln',kind:'shape',bbox:[40,240,200,10]},
    {id:'ev-cu',kind:'shape',bbox:[280,120,80,80]},
    {id:'ev-pic',kind:'image',bbox:[400,120,160,120]},
    {id:'ev-tbl2',kind:'shape',bbox:[40,280,400,120]},
    {id:'ev-ch2',kind:'shape',bbox:[480,280,400,180]},
  );
  x.nodes.push(
    {id:'card',type:'shape',bbox:[40,120,200,100],z:2,evidence_ids:['ev-sh'],geometry:'roundRect',fill:'FFFFFF',fill_opacity:0.9,corner_radius_px:10,line:{color:'CCDDEE',width_pt:1,opacity:0.8,dash:'solid'},shadow:{color:'112233',opacity:0.15,blur_px:8,offset_x_px:0,offset_y_px:3}},
    {id:'conn',type:'shape',bbox:[40,240,200,10],z:3,evidence_ids:['ev-ln'],geometry:'straightConnector1',fill:'none',line:{color:'2266DD',width_pt:2,dash:'dash',head_end:'oval',tail_end:'triangle'}},
    {id:'vec',type:'shape',bbox:[280,120,80,80],z:4,evidence_ids:['ev-cu'],geometry:'custom',fill:'2288EE',custom_paths:[{width:80,height:80,commands:[{type:'moveTo',x:0,y:80},{type:'cubicBezierTo',x1:20,y1:0,x2:60,y2:0,x:80,y:80},{type:'close'}]}]},
    {id:'img2',type:'image',bbox:[400,120,160,120],z:5,asset_id:'pic',evidence_ids:[],corner_radius_px:14,clip_geometry:'roundRect',crop:[0.05,0.05,0.05,0.05]},
    {id:'tbl2',type:'table',bbox:[40,280,400,120],z:6,evidence_ids:['ev-tbl2'],rows:[['项','值'],['A','10']],font:{latin:'Arial',ea:'Microsoft YaHei',size_pt:12},borders:{color:'CCCCCC',width_pt:0.75}},
    {id:'ch2',type:'chart',bbox:[480,280,400,180],z:7,evidence_ids:['ev-ch2'],chart_type:'bar',categories:['A','B'],series:[{name:'S1',values:[0.2,0.5],color:'2266DD'}],font:{latin:'Arial',ea:'Microsoft YaHei',size_pt:12},show_data_labels:true,value_format:'0%',bar_direction:'column',bar_grouping:'clustered'},
  );
  assert.doesNotThrow(()=>validateIR(x));

  const badAlpha=structuredClone(x); badAlpha.nodes[1].fill_opacity=1.5;
  assert.throws(()=>validateIR(badAlpha),/fill_opacity/);
  const badShadow=structuredClone(x); badShadow.nodes[1].shadow.blur_px=200;
  assert.throws(()=>validateIR(badShadow),/shadow/);
  const noPaths=structuredClone(x); delete noPaths.nodes[3].custom_paths;
  assert.throws(()=>validateIR(noPaths),/custom_paths/);
  const extraPaths=structuredClone(x); extraPaths.nodes[1].custom_paths=extraPaths.nodes[3].custom_paths;
  assert.throws(()=>validateIR(extraPaths),/仅 geometry="custom"/);
  const badCrop=structuredClone(x); badCrop.nodes[4].crop=[0.6,0,0.5,0];
  assert.throws(()=>validateIR(badCrop),/crop/);
  const badFmt=structuredClone(x); badFmt.nodes[6].value_format='';
  assert.throws(()=>validateIR(badFmt),/value_format/);
});

test('accepts homePlate/adj_px, paragraph bullets, and nested groups',()=>{
  const x=fixture();
  x.evidence.push(
    {id:'ev-hp',kind:'shape',bbox:[20,120,260,60]},
    {id:'ev-badge',kind:'shape',bbox:[24,130,30,30]},
    {id:'ev-lbl',kind:'text',bbox:[60,132,120,26],text:'项目清单'},
  );
  x.nodes.push(
    {id:'hp',type:'shape',bbox:[20,120,260,60],z:2,evidence_ids:['ev-hp'],geometry:'homePlate',adj_px:28,fill:'0068D6'},
    {id:'badge',type:'shape',bbox:[24,130,30,30],z:3,evidence_ids:['ev-badge'],geometry:'roundRect',corner_radius_px:6,fill:'FFFFFF'},
    {id:'lbl',type:'text',bbox:[60,132,120,26],z:4,evidence_ids:['ev-lbl'],text:'项目清单',font:{latin:'Arial',ea:'Microsoft YaHei',size_pt:14},color:'FFFFFF'},
  );
  x.nodes[0].paragraphs=[{
    text:'收入增长 18%',
    font:{latin:'Arial',ea:'Microsoft YaHei',size_pt:24},
    color:'222222',
    bold:false,
    left_indent_px:18,
    bullet:{char:'•',color:'0068D6',size_pct:100},
  }];
  x.groups=[
    {id:'inner_g',member_ids:['badge','lbl']},
    {id:'outer_g',member_ids:['hp','inner_g']},
  ];
  assert.doesNotThrow(()=>validateIR(x));

  const badAdj=structuredClone(x); badAdj.nodes[1].adj_px=999;
  assert.throws(()=>validateIR(badAdj),/adj_px/);
  const badBu=structuredClone(x); badBu.nodes[0].paragraphs[0].bullet.char='';
  assert.throws(()=>validateIR(badBu),/bullet\.char/);
  const badNest=structuredClone(x); badNest.groups=[{id:'outer_g',member_ids:['hp','inner_g']},{id:'inner_g',member_ids:['badge','lbl']}];
  assert.throws(()=>validateIR(badNest),/成员不存在/);
});

