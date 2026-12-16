"""Build the self-contained R4 operator explorer from the two archived raw inputs.

Run python3 scripts/explore_r4.py from the checkout. No network or third-party packages.
The archive is pinned: abort on any modification, missing trial or route inconsistency.
"""
import csv
from collections import defaultdict
import hashlib
import io
import json
from math import isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = 'RTX4060_R4_20261215T180053Z-431'
SOURCE = ROOT/'benchmarks'/'rtx4060'/RUN
OUT = ROOT/'docs'/'round4-audit'/'explorer.html'
HASH = dict(test_raw='45db8be226299aa2a5c5dc86a927a66bbed9dd1b667ddfcf860e754956b5ca57',
            test_matrices='8ea9005c318ad2ffb49507b3d59bf74fbdaabc43f595af6a1151234b9e4190d9')
SYNTHETIC = {'upwind','coupled4','zipf','stencil19','cube8','rect_mixed',
             'interp6','fanout8192','block256k','tail512k','poisson1m'}
LARGE = {'block256k','tail512k','poisson1m','amazon0312','web-NotreDame',
         'web-Google-in','roadNet-PA'}
METHODS = ('adaptive_v4','width_v4','budget_v4','adaptive_v3','width_v3',
           'v4_custom','v4_no_new','cusparse','packed_cusparse','cusparse2',
           'balance','compact','tile','stripe','warp_row','csr','csr4',
           'packed_csr','packed_csr4','split','ge_crc','spmv')
WIDTHS, REUSE = (1,4,16,32,64,128), (1,8,32)


def read(name):
    data = (SOURCE/(name+'.csv')).read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(data).hexdigest()!=HASH[name]:
        raise ValueError(f'Unexpected data in {name}')
    return csv.DictReader(io.StringIO(data.decode()))


def extract():
    matrices = []
    for r in read('test_matrices'):
        name = r['matrix']
        length = int(float(r['longest']))
        matrices.append(dict(name=name,rows=int(r['rows']),cols=int(r['cols']),nnz=int(r['nnz']),
                             cv=round(float(r['cv']),4),longest=length,large=name in LARGE,
                             tail=length>=256 and float(r['cv'])>=1.5,public=name not in SYNTHETIC))
    matrices.sort(key=lambda m:-m['rows'])
    if len({m['name'] for m in matrices})!=31:
        raise ValueError('Incomplete matrix list')
    groups = defaultdict(dict)
    for r in read('test_raw'):
        n = int(r['N'])
        key = r['matrix'],int(r['k']),n,r['method']
        trial = int(r['trial'])
        if trial in groups[key]:
            raise ValueError(f'Duplicate trial {key}')
        # The wall-clock source uses integer nanoseconds. Store aggregate
        # call time for lossless reconstruction of per-call milliseconds.
        total,prep,call = float(r['total_ms']),float(r['prepare_ms']),float(r['call_ms'])*n
        if not all(isfinite(t) and t>0 for t in (total,prep,call)) or abs(total-prep-call)>1e-8:
            raise ValueError(f'Timing mismatch {key}')
        groups[key][trial] = (round(total*1e6),round(prep*1e6),round(call*1e6),r['chosen'])

    def aggregate(key):
        trials = groups.pop(key)
        if set(trials)!=set(range(9)) or len({x[3] for x in trials.values()})!=1:
            raise ValueError(f'Incomplete group or changing kernel {key}')
        tot,prep,call = [sorted(x[i] for x in trials.values()) for i in range(3)]
        return [tot[4],prep[4],call[4],METHODS.index(trials[0][3]),tot[2],tot[6]]

    data = [aggregate((a['name'],k,n,m)) for a in matrices for k in WIDTHS
            for n in REUSE for m in METHODS]
    if groups:
        raise ValueError('Unexpected measurements')
    return dict(A=matrices,K=WIDTHS,N=REUSE,M=METHODS,D=data)


TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>GPU SpMM 第四轮 · 矩阵与选核实测</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f6;color:#15334a;font:14px/1.6 system-ui,-apple-system,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1390px;margin:auto;padding:26px 3vw 46px}h1,h2,p{margin:0}h1{letter-spacing:-.03em;font-size:clamp(23px,3.3vw,35px);line-height:1.4}h2{font-size:17px;line-height:1.45}header{border-top:4px solid #155b67;padding:17px 0;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}
small,label,.note{color:#506779;font-size:12px}header small{letter-spacing:.08em;font-weight:650}header p{color:#425d71;font-size:13px}
section,aside{background:white;border:1px solid #d9e1e5;border-radius:13px;padding:17px}label{display:block;font-weight:550;min-width:0}
input,select,button{font:inherit;color:inherit}select,button{cursor:pointer}select{display:block;width:100%;padding:7px;border-radius:7px;border:1px solid #cdd9de;background:white;color:#1a394d;font-size:13px;font-weight:500;margin-top:3px}
:focus-visible{outline:3px solid #335dd7;outline-offset:1px}button{font-size:13px;background:white;border-radius:7px;border:1px solid #cdd9de;padding:5px 12px}button:hover{background:#eaf5f5}
#presets,.line{display:flex;align-items:center;gap:8px;flex-wrap:wrap}#presets{padding-bottom:14px;margin-bottom:13px;border-bottom:1px solid #e7edef}#reset{margin-left:auto}
#presets button.active{background:#124b56;color:white;border-color:#124b56}
.controls{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px 16px}
.stats{display:grid;grid-template-columns:repeat(5,1fr);gap:13px;margin:16px 0}
.stats>div{background:white;border:1px solid #d9e1e5;padding:12px 16px;border-radius:12px}.stats>div:first-child{background:#13384a;color:white}.stats>div:first-child small{color:#c3dfe6}.stats b{display:block;font-size:clamp(19px,2.1vw,28px);font-weight:650;line-height:1.45}
.grid{display:grid;grid-template-columns:minmax(0,1.65fr) minmax(340px,1fr);align-items:start;gap:16px}
aside{position:sticky;top:12px;max-height:calc(100vh - 24px);overflow:auto}.between{justify-content:space-between}.scroll{overflow:auto}table{width:100%;font-size:12px;border-spacing:3px 4px;line-height:1.5}
th{font-weight:530;color:#445d71;text-align:center;white-space:nowrap}th:first-child{text-align:left}
td{text-align:right}th,td{padding:5px 3px}#heat td,#heat th{padding:0;text-align:center}#heat th:first-child{text-align:left;position:sticky;left:0;background:#fff;z-index:1;min-width:113px}
#heat button{border-radius:5px;padding:6px 5px;display:block;width:100%;font-size:12px;min-width:53px;border:0}
#heat .mark,#heat button:hover{box-shadow:inset 0 0 0 2px #13293a}
#heat .rowMean{font-weight:700;color:#113549;min-width:50px}
#heat .highlight{color:#007568;font-weight:750}
.legend{display:flex;align-items:center;gap:6px;font-size:11px;color:#456172}
.ramp{width:92px;height:10px;border-radius:6px;background:linear-gradient(to right,#b7501a,#fbedda,#f0f4f5,#c8eee4,#047366)}
#detail p{margin:6px 0 10px}#detail table{border-collapse:collapse}#detail th,#detail td{border-bottom:1px solid #e3eaee;text-align:right}#detail th:first-child{text-align:left}#detail h2{font-size:21px}
#detail h3{display:flex;justify-content:space-between;align-items:center;font-size:13px;margin:10px 0 3px;padding:8px 10px;background:#f3f6f8;border-radius:5px}.up{color:#007365}.down{color:#9a4211}
#detail .path td{font-weight:650}.headnote{margin-top:9px;margin-bottom:9px}footer{margin-top:20px;padding:12px 2px;color:#4d6676;font-size:12px;border-top:1px solid #d3dfe2;overflow-wrap:anywhere}
#detail .mini{font-size:11px;color:#506779}.intro{font-size:13px;color:#315568;margin-top:8px}.tag{color:#0b726a;font-size:11px;margin-left:5px}
@media(max-width:980px){.grid{grid-template-columns:100%}aside{position:static;max-height:none;scroll-margin-top:10px}#back{display:inline-block!important}.controls{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:650px){.stats{grid-template-columns:1fr 1fr;gap:7px}.stats>div{padding:9px 12px}.stats>div:first-child{grid-column:span 2}main{padding:12px}.controls{gap:10px 8px}section,aside{padding:12px}#heat th:first-child{min-width:106px}#presets button{padding:4px 8px;font-size:12px}#reset{margin-left:0}.legend{width:100%}header p{font-size:12px}}
@media print{main{max-width:none;padding:0}.grid{display:block}aside{position:static;max-height:none;break-inside:avoid}#presets,button#back{display:none!important}#heat button{padding:2px 4px}*{print-color-adjust:exact}}
</style>
<main>
<header><div><small>RTX 4060 LAPTOP GPU　/　第四轮实验</small><h1>SpMM 在哪些输入上更快？</h1></div>
<p>31 个矩阵　·　22 种方法　·　110,484 条计时<br>FP32　/　WSL2　/　各组 9 轮交错测量</p></header>
<noscript>请启用 JavaScript 查看本地内嵌数据。</noscript>
<section>
<div id="presets"><button data-case="main">整体对库</button><button data-case="fixed">固定 tile 对库</button><button data-case="choice">调度贡献</button><button data-case="older">同场 V3 对照</button><button data-case="once">大矩阵单次调用</button><button data-case="tail">长尾复用 32 次</button><button id="reset">重置筛选</button></div>
<div class="controls">
<label>候选方法<select id="cand"></select></label>
<label>对照方法<select id="base"></select></label>
<label>矩阵范围<select id="scope"></select></label>
<label>矩阵名称<select id="matrix"></select></label>
<label>稠密列宽 k<select id="width"></select></label>
<label>复用次数 N<select id="reuse"></select></label>
<label>计时口径<select id="metric"></select></label>
<label>矩阵排序<select id="order"></select></label>
</div><p id="context" class="intro"></p>
</section>
<div id="stats" class="stats" aria-live="polite"></div>
<div class="grid">
<section id="map">
<div class="line between"><h2>矩阵与列宽的加速比</h2><div class="legend">较慢 <span class="ramp"></span> 较快　·　1× 持平</div></div>
<p class="note headnote" id="caption"></p>
<div class="scroll"><table id="heat"></table></div>
<p class="note">“大”标记第四轮新增的矩阵。格内数字均为倍数，使用未舍入数据计算胜负。横向滑动可查看完整表格。</p>
</section>
<aside id="detail"></aside>
</div>
<footer>
<p>组的定义为矩阵、列宽 k 和复用次数 N 的一个组合。每组先取双方各 9 轮的中位耗时，以对照除以候选。跨组加速比取等权几何平均，不能直接解读为所有任务的总省时比例。</p>
<p>主指标含选核、计划、A 上传、分配与 N 次实际调用，两份 B 已驻留 GPU。调用段包含输出分配与主机提交开销。分项分别取中位数，不能直接相加还原总耗时。长尾按最长行至少 256 且行长变异系数至少 1.5 统计。</p>
<p>来源　__RUN__　·　test_raw.csv / test_matrices.csv　·　仅含算子实验，全部数据离线内嵌。</p>
</footer></main>
<script>
const {A,K,N,M,D}=__PAYLOAD__;
const $=id=>document.getElementById(id);
const num=x=>x.toLocaleString('en-US'), mult=x=>x.toFixed(3)+'×';
const ms=x=>(x/1e6).toFixed(x<1e5?5:x<1e6?4:3);
const gm=v=>Math.exp(v.reduce((s,x)=>s+Math.log(x),0)/v.length);
const methodTitles={adaptive_v4:'V4 自适应',width_v4:'V4 仅列宽',budget_v4:'V4 列宽与复用',adaptive_v3:'V3 自适应',width_v3:'V3 仅列宽',v4_custom:'V4 禁用库',v4_no_new:'V4 移除两种新核',cusparse:'cuSPARSE 默认',packed_cusparse:'cuSPARSE 打包版',cusparse2:'cuSPARSE ALG2',ge_crc:'GE-SpMM 行缓存复现',spmv:'逐列 SpMV'};
const label=m=>methodTitles[m]||m;
const scopes={
  all:['全部 31 个',a=>true],large:['新增大矩阵 7 个',a=>a.large],
  largePub:['新增公开矩阵 4 个',a=>a.large&&a.public],largeSyn:['新增合成矩阵 3 个',a=>a.large&&!a.public],
  old:['原 24 个矩阵',a=>!a.large],pub:['全部公开矩阵',a=>a.public],syn:['全部合成矩阵',a=>!a.public],
  tail:['长尾矩阵',a=>a.tail],ordinary:['其余矩阵',a=>!a.tail],million:['百万行及以上',a=>a.rows>=1e6]};
const defaults={cand:'adaptive_v4',base:'cusparse',scope:'all',matrix:'all',width:'multi',reuse:'all',metric:'0',order:'rows'};
const presets={main:{},fixed:{cand:'tile'},choice:{base:'width_v4'},older:{base:'adaptive_v3'},once:{scope:'large',reuse:'1'},tail:{scope:'tail',reuse:'32',base:'width_v4'}};
const metrics=['含准备总耗时','计划与上传','单次调用'];
const state=()=>Object.fromEntries(Object.keys(defaults).map(id=>[id,$(id).value]));
function options(id,pairs){$(id).innerHTML=pairs.map(([value,name])=>'<option value="'+value+'">'+name+'</option>').join('')}
function matrixList(scope){
  options('matrix',[['all','本范围全部'],...A.filter(scopes[scope][1]).map(a=>[a.name,a.name])]);
  $('matrix').value='all';
}
function value(row,metric,n){return metric==='2'?row[2]/n:row[+metric]}
function at(a,k,n,m){
  return D[((A.indexOf(a)*K.length+K.indexOf(k))*N.length+N.indexOf(n))*M.length+M.indexOf(m)];
}
function query(q){
  const widths=K.filter(k=>q.width==='all'||(q.width==='multi'&&k>1)||(q.width==='old'&&k>1&&k<=64)||k===+q.width);
  const counts=N.filter(n=>q.reuse==='all'||n===+q.reuse);
  const groups=[];
  const rows=A.filter(a=>scopes[q.scope][1](a)&&(q.matrix==='all'||a.name===q.matrix)).map(a=>{
    const cells=widths.map(k=>{
      const list=counts.map(n=>{
        const c=at(a,k,n,q.cand),b=at(a,k,n,q.base);
        const speed=value(b,q.metric,n)/value(c,q.metric,n);
        const g={c,b,n,speed};
        groups.push(g); return g;
      });
      return {a,k,list,speed:gm(list.map(g=>g.speed))};
    });
    return {a,cells,speed:gm(cells.map(x=>x.speed))};
  });
  rows.sort((r,s)=>q.order==='speed'?s.speed-r.speed:q.order==='slow'?r.speed-s.speed:q.order==='name'?r.a.name.localeCompare(s.a.name):s.a.rows-r.a.rows);
  const ratios=groups.map(g=>g.speed);
  return {widths,counts,rows,groups,mean:gm(ratios),wins:ratios.filter(x=>x>1).length,mid:ratios.filter(x=>x>=1.5).length,fast:ratios.filter(x=>x>=2).length};
}
function color(r){
  const l=Math.log2(r),a=Math.min(1,Math.abs(l));
  const from=[241,245,246],to=l>=0?[0,108,96]:[178,76,24];
  const fill=from.map((x,i)=>Math.round(x+(to[i]-x)*a)).join(',');
  return 'background:rgb('+fill+');color:'+(a>.72?'#fff':'#102f43');
}
let model=null,selectedName='roadNet-PA',selectedWidth=128;
function detail(cell,q){
  const {a,k,list,speed}=cell;
  const lines=list.map(({c,b,n,speed:r})=>{
    const pair=(title,t,unit='')=>'<tr><th>'+title+'</th><td>'+t(c)+unit+'</td><td>'+t(b)+unit+'</td></tr>';
    const times=metrics.map((name,i)=>pair(name,row=>ms(value(row,String(i),n)))).join('');
    return '<h3><span>复用 '+n+' 次</span><span class="'+(r>=1?'up':'down')+'">'+mult(r)+'</span></h3>'+
      '<table><thead><tr><th>耗时（ms）</th><th>候选</th><th>对照</th></tr></thead><tbody>'+
      '<tr class="path"><th>实际路径</th><td>'+M[c[3]]+'</td><td>'+M[b[3]]+'</td></tr>'+
      times+pair('相对四分位距',row=>((row[5]-row[4])*100/row[0]).toFixed(1),'%')+
      '</tbody></table>';
  }).join('');
  return '<div class="line between"><h2>'+a.name+'</h2><b class="'+(speed>=1?'up':'down')+'">'+mult(speed)+'</b></div>'+
    '<p class="note">'+(a.public?'公开':'合成')+'　'+num(a.rows)+' × '+num(a.cols)+'　·　'+num(a.nnz)+' 个非零元<br>最长行 '+num(a.longest)+' 项　·　行长变异系数 '+a.cv.toFixed(2)+'</p>'+
    '<div><b>k = '+k+'</b>　'+metrics[+q.metric]+'</div><div class="note">候选 '+q.cand+'　 /　对照 '+q.base+'</div>'+lines+
    '<p class="mini">表内时间为各分项中位数。相对四分位距为总耗时的四分位距除以中位数，越大表示组内波动越大。</p>'+
    '<button style="display:none" id="back">返回矩阵图 ↑</button>';
}
function focusCell(cell,scroll){
  selectedName=cell.a.name;selectedWidth=cell.k;
  $('detail').innerHTML=detail(cell,state());
  $('back').onclick=()=>$('map').scrollIntoView({block:'start'});
  document.querySelectorAll('#heat button').forEach(b=>{
    const match=b.dataset.name===selectedName && +b.dataset.k===selectedWidth;
    b.classList.toggle('mark',match);b.setAttribute('aria-pressed',String(match));
  });
  document.querySelectorAll('#heat th[data-name]').forEach(b=>b.classList.toggle('highlight',b.dataset.name===selectedName));
  if(scroll&&window.matchMedia('(max-width:980px)').matches)$('detail').scrollIntoView({block:'start'});
}
function render(){
  const q=state();model=query(q);
  const {rows,groups,widths,counts,mean,wins,mid,fast}=model;
  const card=(name,v,note)=>'<div><small>'+name+'</small><b>'+v+'</b><small>'+note+'</small></div>';
  const metricsLabel=metrics[+q.metric];
  $('stats').innerHTML=card('几何平均加速比',mult(mean),metricsLabel)+
    card('匹配组合',num(groups.length),rows.length+' 矩阵 × '+widths.length+' 列宽 × '+counts.length+' 复用档')+
    card('候选更快',wins+' / '+groups.length,'占比 '+(100*wins/groups.length).toFixed(1)+'%')+
    card('达到 1.5×',mid+' / '+groups.length,'占比 '+(100*mid/groups.length).toFixed(1)+'%')+
    card('达到 2×',fast+' / '+groups.length,'占比 '+(100*fast/groups.length).toFixed(1)+'%');
  const msg=q.cand===q.base?'双方是同一方法。':q.cand==='adaptive_v4'&&q.base==='width_v4'?
    '两者可选同样的十种方案，用于量化调度贡献。':q.cand==='adaptive_v4'&&q.base==='cusparse'?
    '此项衡量相对默认库的整体收益，包含实现和调度差异。':'对比均来自本轮同场交错记录。';
  $('context').textContent=label(q.cand)+' 对 '+label(q.base)+'　·　对照耗时 ÷ 候选耗时，大于 1 表示候选更快。'+msg;
  $('caption').textContent='点击色块查看该矩阵的实际选核与耗时。'+(counts.length>1?'格内为三种复用次数的几何平均。':'每格对应一组，共 9 轮。');
  document.querySelectorAll('[data-case]').forEach(b=>{
    const p={...defaults,...presets[b.dataset.case]};
    b.classList.toggle('active',Object.keys(p).every(k=>k==='order'||q[k]===p[k]));
  });
  $('heat').innerHTML='<thead><tr><th>矩阵</th>'+widths.map(k=>'<th>k = '+k+'</th>').join('')+'<th>几何均值</th></tr></thead><tbody>'+
      rows.map(({a,cells,speed})=>'<tr><th scope="row" data-name="'+a.name+'">'+a.name+(a.large?'<span class="tag">大</span>':'')+'</th>'+
        cells.map(x=>'<td><button style="'+color(x.speed)+'" data-name="'+a.name+'" data-k="'+x.k+
          '" aria-label="'+a.name+'，列宽 '+x.k+'，'+mult(x.speed)+'">'+x.speed.toFixed(3)+'</button></td>').join('')+
          '<td class="rowMean">'+speed.toFixed(3)+'</td></tr>').join('')+'</tbody>';
  const row=rows.find(r=>r.a.name===selectedName)||rows[0];
  focusCell(row.cells.find(c=>c.k===selectedWidth)||row.cells[0],false);
}
function setPreset(id){
  const q={...defaults,...presets[id]};
  matrixList(q.scope);for(const k of Object.keys(q))$(k).value=q[k];
  selectedName=id==='tail'?'fanout8192':id==='once'?'block256k':'roadNet-PA';
  selectedWidth=id==='tail'?64:id==='once'?16:128;
  render();
}
function boot(){
  for(const key of ['cand','base']) options(key,M.map(m=>[m,label(m)]));
  options('scope',Object.entries(scopes).map(([k,r])=>[k,r[0]]));
  options('width',[['multi','多列（4–128）'],['old','原多列（4–64）'],['all','全部（含单列）'],...K.map(k=>[k,k===1?'单列（1）':k+' 列'])]);
  options('reuse',[['all','全部 3 档'],...N.map(n=>[n,n+' 次'])]);
  options('metric',metrics.map((m,i)=>[i,m]));
  options('order',[['rows','行数从大到小'],['speed','加速比从高到低'],['slow','加速比从低到高'],['name','名称顺序']]);
  for(const key of Object.keys(defaults))$(key).onchange=()=>{
    if(key==='scope')matrixList($('scope').value);
    render();
  };
  document.querySelectorAll('[data-case]').forEach(b=>b.onclick=()=>setPreset(b.dataset.case));
  $('reset').onclick=()=>setPreset('main');
  $('heat').onclick=e=>{
    const b=e.target.closest('button');if(!b)return;
    const row=model.rows.find(r=>r.a.name===b.dataset.name);
    focusCell(row.cells.find(c=>c.k===+b.dataset.k),true);
  };
  setPreset('main');
}
boot();
</script></html>
"""


def main():
    payload=json.dumps(extract(),separators=(',',':')).replace('<',r'\u003c')
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(TEMPLATE.replace('__RUN__',RUN).replace('__PAYLOAD__',payload),encoding='utf8')
    print('Built',OUT.name,'from 110,484 R4 measurements')


if __name__=='__main__':
    main()
