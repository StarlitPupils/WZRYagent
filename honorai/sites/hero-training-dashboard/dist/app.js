'use strict';
const $ = q => document.querySelector(q);
const state = {data:null, game:null, camp:'all', hero:'all', focus:null, view:'overview', revision:null,followLatest:true};
const fmt = (v,d=1) => v===null || v===undefined || !Number.isFinite(Number(v)) ? '—' : Number(v).toLocaleString('zh-CN',{maximumFractionDigits:d,minimumFractionDigits:d});
const pct = (v,d=1) => v===null || v===undefined ? '—' : fmt(v*100,d)+'%';
const integer = v => fmt(v,0);
const esc = v => String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const duration = ms => ms===null || ms===undefined ? '—' : Math.floor(ms/60000)+':'+String(Math.floor(ms/1000)%60).padStart(2,'0');
const date = t => new Date(t*1000).toLocaleString('zh-CN',{month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',hour12:false});
const num = v => v===null || v===undefined ? '<span class="number-muted">—</span>' : esc(v);
const pm = p => p?.replay?.metrics ?? {};
const avatar = p => `<span class="avatar hero-${Number(p.hero_id)}" aria-hidden="true">${esc(p.hero_name[0])}</span>`;
function side(p,g=state.game){return g?.self_camp==null?(p.camp===1?'蓝方':p.camp===2?'红方':'阵营未知'):p.camp===g.self_camp?'我方':'敌方'}
function isEnemy(p,g=state.game){return g?.self_camp==null?p.camp===2:p.camp!==g.self_camp}
function result(g){return !g.winner_verified?'结果未核实':g.self_camp==null?(g.winner_camp===1?'蓝方获胜':'红方获胜'):g.winner_camp===g.self_camp?'胜利':'失利'}
function currentPlayers(){return state.game?.players.filter(p=>(state.camp==='all'||(state.camp==='friendly'?!isEnemy(p):isEnemy(p)))&&(state.hero==='all'||String(p.hero_id)===state.hero))??[]}
function focused(){return state.game?.players.find(p=>p.actor_key===state.focus)??currentPlayers()[0]}
function chooseFocus(){const rows=currentPlayers();if(!rows.some(p=>p.actor_key===state.focus))state.focus=(rows.find(p=>p.hero_id===107&&isEnemy(p))??rows.find(p=>p.replay)??rows[0])?.actor_key??null;}
function selectedGame(){return state.data?.games.find(g=>g.id===state.game?.id)??state.data?.games[0]??null}

function populate(){
  const games=state.data.games;
  $('[data-camp="friendly"]').textContent=state.game?.self_camp==null?'蓝方':'我方';
  $('[data-camp="enemy"]').textContent=state.game?.self_camp==null?'红方':'敌方';
  $('#match-select').innerHTML=games.map((g,i)=>`<option value="${esc(g.id)}">${i===0?'最新 · ':''}${esc(date(g.closed_unix_s))} · ${esc(result(g))} · 对局 ${String(games.length-i).padStart(2,'0')}</option>`).join('')||'<option>暂无已结束的对局</option>';
  if(state.game)$('#match-select').value=state.game.id;
  const heroes=new Map((state.game?.players??[]).map(p=>[String(p.hero_id),p.hero_name]));
  $('#hero-select').innerHTML='<option value="all">全部英雄</option>'+[...heroes].map(([id,name])=>`<option value="${id}">${esc(name)}</option>`).join('');
  if(!heroes.has(state.hero))state.hero='all';$('#hero-select').value=state.hero;
}

function render(){
  const g=state.game;if(!g){
    $('#match-summary').textContent='尚无已关闭对局。比赛结束后会自动归档。';
    $('#focus-identity').textContent='等待对局归档';$('#kpis').innerHTML='';$('#hero-count').textContent='0';
    $('#hero-table thead').innerHTML='';$('#hero-table tbody').innerHTML='';$('#detail-grid').innerHTML='';
    $('#quality-details').innerHTML='';$('#sample-total').textContent='';$('#trend-caption').textContent='';
    $('#trend-chart').innerHTML='<div class="empty">首局结束后，开始展示英雄成长趋势</div>';
    $('#checkpoint-badge').textContent='等待数据';return;
  }
  chooseFocus();const p=focused();
  $('#match-summary').innerHTML=`<span class="match-result ${g.winner_verified&&g.self_camp!=null?(g.winner_camp===g.self_camp?'win':'loss'):''}">${esc(result(g))}</span><span>${esc(date(g.closed_unix_s))}</span><span class="summary-divider"></span><span>有效观测 ${duration(g.duration_observed_ms)}</span><span class="summary-divider"></span><span>${integer(g.frames)} 帧</span><span class="tag ${g.complete_coverage?'':'warn'}">${g.complete_coverage?'完整覆盖':'含截段 / 覆盖未完整'}</span><span class="tag">${g.segments} 个记录段</span>`;
  $('#hero-count').textContent=currentPlayers().length;
  $('#sample-total').textContent=`本局 ${g.players.length} 名英雄 · ${g.capture_gaps} 处已记录采集缺口`;
  renderTable();if(!p){$('#focus-identity').textContent='当前筛选没有英雄';$('#kpis').innerHTML='';return;}
  const m=pm(p),s=p.statistics;
  $('#focus-identity').innerHTML=avatar(p)+`<strong>${esc(p.hero_name)}</strong><span class="camp-badge ${isEnemy(p)?'enemy':''}">${side(p)}${p.self?' · 本账号':''}</span><span class="subtle">${esc(p.role)}</span>`;
  const cards=[
    ['观测存活占比',pct(p.alive_fraction),'observed','观测',`${duration(s.alive_observed_ms)} / ${duration(s.valid_transition_ms)} 有效区间`],
    ['经济字段增量 / 分钟',fmt(s.gold_per_observed_minute,0),'observed','观测',`有效经济观测 ${duration(s.gold_observed_ms)}`],
    ['移动方向预测准确率',pct(m.direction_accuracy),'','回放',m.samples?`${integer(m.direction_labeled_samples??m.samples)} 个已标注窗口`:'未获得有效模型回放'],
    ['技能效果槽位准确率',pct(m.effect_slot_given_event?.accuracy),'','回放',m.effect_slot_given_event?.samples?`${integer(m.effect_slot_given_event.samples)} 个效果事件窗口`:'无条件效果标签 · 非命中率']
  ];
  $('#kpis').innerHTML=cards.map(([label,value,cls,source,note])=>`<article class="kpi"><div class="kpi-top">${label}<span class="metric-source ${cls}">${source}</span></div><div class="kpi-value">${value}</div><div class="kpi-bottom">${note}</div></article>`).join('');
  renderTrend(p);renderQuality(p);renderDetails(p);
}

const views={
  overview:[['位置 / 身份',p=>esc(p.role)],['方向准确率',p=>pct(pm(p).direction_accuracy)],['角误差 ↓',p=>pm(p).moving_mean_angle_error_degrees==null?'—':fmt(pm(p).moving_mean_angle_error_degrees)+'°'],['存活占比',p=>pct(p.alive_fraction)],['经济增量 / 分',p=>fmt(p.statistics.gold_per_observed_minute,0)],['配合迹象',p=>integer(p.same_target_coordination_proxy_pairs)+' 次'],['冷却冲突',p=>pct(p.cooldown_conflict_fraction)]],
  decision:[['方向准确率',p=>pct(pm(p).direction_accuracy)],['角误差 ↓',p=>pm(p).moving_mean_angle_error_degrees==null?'—':fmt(pm(p).moving_mean_angle_error_degrees)+'°'],['转向响应',p=>pct(pm(p).direction_change_response?.accuracy)],['宏平均召回',p=>pct(pm(p).direction_macro_recall)],['平均置信度',p=>pct(pm(p).mean_direction_confidence)],['ECE ↓',p=>pct(pm(p).direction_ece_10_bins,2)],['标注样本',p=>integer(pm(p).direction_labeled_samples)]],
  survival:[['死亡转变',p=>integer(p.statistics.observed_deaths)],['观测存活占比',p=>pct(p.alive_fraction)],['经济增量 / 分',p=>fmt(p.statistics.gold_per_observed_minute,0)],['血量下降量',p=>fmt(p.statistics.hp_loss_fraction_observed,2)+' 倍满血'],['塔区停留',p=>pct(p.statistics.tower_exclusion_fraction)],['有效时长',p=>duration(p.statistics.valid_transition_ms)]],
  skill:[['效果事件 · 1/2/3',p=>Object.values(p.effect_events_by_slot).map(integer).join(' / ')],['效果槽位准确率',p=>pct(pm(p).effect_slot_given_event?.accuracy)],['效果 NLL ↓',p=>fmt(pm(p).effect_slot_given_event?.negative_log_likelihood,3)],['同目标配合迹象',p=>integer(p.same_target_coordination_proxy_pairs)+' 次'],['队友邻近度',p=>pct(p.statistics.near_ally_fraction)],['真实命中率',()=>'<span class="number-muted">未核实</span>']],
  quality:[['英雄观测数',p=>integer(p.statistics.observations)],['有效区间',p=>duration(p.statistics.valid_transition_ms)],['冷却冲突',p=>pct(p.cooldown_conflict_fraction)],['快速反向迹象',p=>pct(p.motion_proxy?.rapid_reversal_fraction)],['输入回执',p=>p.self?integer(Object.entries(p.operations).filter(([k])=>k.startsWith('acknowledged_')).reduce((n,[,v])=>n+v,0)):'—'],['运输失败',p=>integer(p.transport_failures)],['回放分区',p=>partition(p.replay?.partition)]]
};
function partition(p){return ({train:'训练数据',validation:'验证数据',test:'测试数据',unassigned:'未分区'})[p]??'未评估'}
function renderTable(){
  const columns=views[state.view];$('#hero-table thead').innerHTML='<tr><th>英雄 / 阵营</th>'+columns.map(([name])=>`<th>${name}</th>`).join('')+'</tr>';
  $('#hero-table tbody').innerHTML=currentPlayers().map(p=>`<tr data-actor="${esc(p.actor_key)}" tabindex="0" role="button" aria-label="查看${side(p)}${esc(p.hero_name)}完整指标" class="${p.actor_key===state.focus?'focused':''}"><td><div class="table-hero">${avatar(p)}<span><b>${esc(p.hero_name)}</b><small>${side(p)}${p.self?' · 本账号':' · 观察对象'} · ID ${p.hero_id}</small></span></div></td>${columns.map(([,value])=>`<td>${value(p)}</td>`).join('')}</tr>`).join('')||`<tr><td colspan="${columns.length+1}">此筛选暂无英雄</td></tr>`;
}

function renderQuality(p){
  const m=pm(p),g=state.game,s=p.statistics;
  const rows=[['有效英雄观测',integer(s.observations)+' 帧'],['冷却来源冲突',pct(p.cooldown_conflict_fraction)],['置信度校准 ECE ↓',pct(m.direction_ece_10_bins,2)],['回放数据分区',partition(p.replay?.partition)],['结算结果证据',g.winner_verified?'已核实':'未核实']];
  $('#quality-details').innerHTML=rows.map(([k,v],i)=>`<div class="quality-row"><span>${k}</span><strong>${esc(v)}</strong></div>${i===1?`<div class="quality-track"><svg viewBox="0 0 100 4" preserveAspectRatio="none" aria-label="冷却来源冲突比例"><rect width="${Math.min(100,Math.max(0,(p.cooldown_conflict_fraction??0)*100))}" height="4" fill="#d8be97"/></svg></div>`:''}`).join('');
}

function renderTrend(p){
  const metric=$('#trend-metric').value;
  const configs={gold:[q=>q.statistics.gold_per_observed_minute,'经济字段正增量 / 有效观测分钟',v=>fmt(v,0)],direction:[q=>pm(q).direction_accuracy,'冻结检查点回放 · 准确率',v=>pct(v,0)],angle:[q=>pm(q).moving_mean_angle_error_degrees,'冻结检查点回放 · 越低越好',v=>fmt(v,0)+'°'],survival:[q=>q.alive_fraction,'有效观测区间内的存活比例',v=>pct(v,0)],cooperation:[q=>q.statistics.near_ally_fraction,'邻近队友是迹象，不能当作助攻',v=>pct(v,0)],quality:[q=>q.cooldown_conflict_fraction,'英雄帧存在冷却冲突的比例 · 越低越好',v=>pct(v,0)]};
  const [getValue,description,formatValue]=configs[metric];const sameSide=side(p);
  const records=state.data.games.slice().reverse().map((g,i)=>{const hero=g.players.find(q=>q.hero_id===p.hero_id&&side(q,g)===sameSide);return {label:'对局 '+String(i+1).padStart(2,'0'),date:date(g.closed_unix_s),value:hero?getValue(hero):null,game:g,hero}}).filter(r=>r.hero).slice(-12);
  const known=records.filter(r=>r.value!==null&&r.value!==undefined&&Number.isFinite(r.value));
  $('#trend-description').textContent=`${p.hero_name} · ${sameSide} · ${description}`;
  $('#trend-caption').innerHTML=`<span><span class="dot"></span>${esc(p.hero_name)} · ${known.length} 局有可用数据</span><span>不同检查点的回放仅作诊断对照</span>`;
  if(!known.length){$('#trend-chart').innerHTML='<div class="empty">暂时没有此指标的有效记录<br>未知值不会连成 0 值曲线</div>';return;}
  const width=620,height=185,left=46,right=15,top=12,bottom=30;let lo=Math.min(...known.map(r=>r.value)),hi=Math.max(...known.map(r=>r.value));
  if(hi===lo){hi+=Math.max(.01,Math.abs(hi)*.15);lo=Math.max(0,lo-Math.max(.01,Math.abs(lo)*.15));}else {const pad=(hi-lo)*.18;lo=Math.max(0,lo-pad);hi+=pad;}
  const x=i=>left+(records.length===1?(width-left-right)/2:i*(width-left-right)/(records.length-1));const y=v=>top+(hi-v)/(hi-lo)*(height-top-bottom);
  let chart='';for(let i=0;i<4;i++){let v=lo+(hi-lo)*i/3,py=y(v);chart+=`<line class="chart-grid" x1="${left}" y1="${py}" x2="${width-right}" y2="${py}"/><text x="${left-9}" y="${py+3}" text-anchor="end">${esc(formatValue(v))}</text>`;}
  let run=[];const paths=[];records.forEach((r,i)=>{if(r.value===null||r.value===undefined){if(run.length)paths.push(run);run=[];}else run.push([x(i),y(r.value)]);});if(run.length)paths.push(run);
  paths.forEach(points=>{if(points.length>1){const line=points.map((pt,i)=>(i?'L':'M')+pt.join(',')).join(' ');chart+=`<path class="chart-area" d="${line} L${points.at(-1)[0]},${height-bottom} L${points[0][0]},${height-bottom} Z"/><path class="chart-line" d="${line}"/>`;}});
  records.forEach((r,i)=>{chart+=`<text x="${x(i)}" y="${height-8}" text-anchor="middle">${esc(r.label)}</text>`;if(r.value!==null&&r.value!==undefined)chart+=`<circle class="chart-point" cx="${x(i)}" cy="${y(r.value)}" r="3.4"><title>${esc(r.date+' · '+formatValue(r.value))}</title></circle>`;});
  $('#trend-chart').innerHTML=`<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(p.hero_name)}历局${esc(description)}趋势">${chart}</svg>`;
}

function detail(label,value,note=''){return `<div class="detail-item"><dt>${esc(label)}</dt><dd>${esc(value)}${note?`<small>${esc(note)}</small>`:''}</dd></div>`}
function renderDetails(p){
  const s=p.statistics,m=pm(p),pair=m.paired_previous_direction_comparison??{},effect=m.effect_slot_given_event??{};
  const skill=m.skill_transition_proxies??{};const op=p.operations??{};const requested=Object.entries(op).filter(([k])=>k.startsWith('requested_')).reduce((n,[,v])=>n+v,0);const acknowledged=Object.entries(op).filter(([k])=>k.startsWith('acknowledged_')).reduce((n,[,v])=>n+v,0);
  $('#detail-title').textContent=`${p.hero_name} · ${side(p)}完整指标`;
  $('#checkpoint-badge').textContent=p.checkpoint_sha256?`回放权重 ${p.checkpoint_sha256.slice(0,12)} · ${partition(p.replay?.partition)}`:'模型回放暂无可用证据';
  const groups=[
    ['移动与决策',[
      ['方向准确率',pct(m.direction_accuracy),`${integer(m.direction_labeled_samples??m.samples)} 个已标注窗口`],
      ['移动方向平均角误差',m.moving_mean_angle_error_degrees==null?'—':fmt(m.moving_mean_angle_error_degrees,2)+'°','仅真实标签为移动的样本'],
      ['移动类别准确率',pct(m.moving_direction_accuracy),''],['停止召回率',pct(m.stopped_recall),''],
      ['方向宏平均召回',pct(m.direction_macro_recall),'只对出现的方向类别取平均'],
      ['转向响应准确率',pct(m.direction_change_response?.accuracy),`${integer(m.direction_change_response?.samples)} 个转向窗口`],
      ['宏意图代理准确率',pct(m.macro_intent_proxy?.accuracy),`${integer(m.macro_intent_proxy?.samples)} 个有标签窗口`]
    ]],
    ['置信度与惯性对照',[
      ['平均方向置信度',pct(m.mean_direction_confidence),'模型概率，不是胜率'],['方向 NLL ↓',fmt(m.direction_negative_log_likelihood,3),''],['置信度校准 ECE ↓',pct(m.direction_ece_10_bins,2),'10 桶校准误差'],
      ['配对模型 / 惯性准确率',`${pct(pair.model_accuracy)} / ${pct(pair.baseline_accuracy)}`,`${integer(pair.samples)} 个完全相同样本`],
      ['较惯性基线提升',pair.model_minus_baseline==null?'—':(pair.model_minus_baseline>=0?'+':'')+fmt(pair.model_minus_baseline*100,2)+' 个百分点',''],
      ['模型是否实际控制该英雄','否','冻结检查点回放诊断'],['回放来源',p.replay?partition(p.replay.partition):'未评估',p.replay?'可能含训练数据；非前瞻实战结果':p.replay_unknown_reason]
    ]],
    ['生存与经济',[
      ['可见死亡转变',integer(s.observed_deaths),'不替代结算死亡数'],['有效区间存活占比',pct(p.alive_fraction),duration(s.alive_observed_ms)+' / '+duration(s.valid_transition_ms)],
      ['经济字段正增量 / 分钟',fmt(s.gold_per_observed_minute,1),duration(s.gold_observed_ms)+' 有效经济观测'],
      ['累计经济字段正增量',fmt(s.incoming_gold_delta,0),'不将字段回退/跳变算作收入'],['累计血量下降',fmt(s.hp_loss_fraction_observed,2)+' 倍满血',duration(s.hp_observed_ms)+' 有效血量观测'],
      ['塔排除区停留占比',pct(s.tower_exclusion_fraction),duration(s.tower_geometry_observed_ms)+' 有塔几何证据区间'],['位移 / 有效秒',fmt(p.movement_raw_per_second,1),'原始坐标单位；含未知强制位移风险']
    ]],
    ['技能效果与配合',[
      ['技能 1 / 2 / 3 效果事件',Object.values(p.effect_events_by_slot).map(integer).join(' / '),'新 Buff 且技能来源和槽位匹配'],
      ['条件效果槽位准确率',pct(effect.accuracy),`${integer(effect.samples)} 个出现效果的窗口`],['效果分布 NLL ↓',fmt(effect.negative_log_likelihood,3),'不是释放概率或命中率'],
      ['同目标配合迹象',integer(p.same_target_coordination_proxy_pairs)+' 次','队友效果后 2 秒内出现同目标效果'],['邻近队友占比',pct(s.near_ally_fraction),duration(s.ally_geometry_observed_ms)+' 有队友几何证据区间'],
      ['恢复 / 回城 / 召唤师技能迹象',['RECOVER','RECALL','SUMMONER'].map(k=>integer(p.utility_proxy_events?.[k])).join(' / '),'分别记录冷却或回城状态代理，不保证真实输入'],
      ['真实技能命中率','未核实',''],['真实助攻 / 击杀归属','未核实','']
    ]],
    ['操作稳定性与冷却代理',[
      ['己方请求 / 回执',p.self?`${integer(requested)} / ${integer(acknowledged)}`:'未知','对方真实输入未直接捕获'],
      ['输入运输失败',integer(p.transport_failures),'回执不等于游戏接受'],
      ['输入回执耗时 p50 / p95',p.operation_stability?`${fmt(p.operation_stability.ack_latency_p50_ms,1)} / ${fmt(p.operation_stability.ack_latency_p95_ms,1)} ms`:'未知',`${integer(p.operation_stability?.ack_latency_samples)} 个带计时的输入请求；不是端到端延迟`],
      ['采集至触控命令开始 p50 / p95',p.operation_stability?.input_start_latency_samples?`${fmt(p.operation_stability.request_to_input_start_p50_ms,1)} / ${fmt(p.operation_stability.request_to_input_start_p95_ms,1)} ms`:'未知',`${integer(p.operation_stability?.input_start_latency_samples)} 个设备开始通知样本；目标 <150 ms，不包含长按/拖动持续时间`],
      ['采集请求至完成回执 p50 / p95',p.operation_stability?.request_to_ack_samples?`${fmt(p.operation_stability.request_to_ack_p50_ms,1)} / ${fmt(p.operation_stability.request_to_ack_p95_ms,1)} ms`:'未知',`${integer(p.operation_stability?.request_to_ack_samples)} 个完整计时样本；包含手势持续时间，不等于游戏动作生效`],
      ['连续轮盘保持占比',pct(p.operation_stability?.continuous_hold_fraction),`${integer(p.operation_stability?.movement_requests)} 个移动请求`],
      ['神经移动辅助 · 应用 / 评估',p.operation_stability?.neural_advice_evaluated!=null?`${integer(p.operation_stability.neural_advice_applied)} / ${integer(p.operation_stability.neural_advice_evaluated)}`:'未知','仅指有回执的有限移动辅助；未接管技能，不代表实战能力已提升'],
      ['相邻轨迹方向改变占比',pct(p.motion_proxy?.direction_change_fraction),`${integer(p.motion_proxy?.transitions)} 个连续方向对`],
      ['300 ms 内大幅反向迹象',pct(p.motion_proxy?.rapid_reversal_fraction),'位移方向变化 ≥135°；不是实际按键抖动'],
      ...[1,2,3,5,6].map(slot=>[`槽位 ${slot} 跃迁精确率 / 召回`,`${pct(skill[slot]?.precision)} / ${pct(skill[slot]?.recall)}`,skill[slot]?`TP ${skill[slot].true_positive} · FP ${skill[slot].false_positive} · FN ${skill[slot].false_negative}`:'无可靠冷却跃迁标签']),
      ['真实按键抖动 / 连招时序','未核实','不从轨迹推断精确按键序列']
    ]],
    ['数据质量与覆盖',[
      ['去重英雄观测帧',integer(s.observations),'以对象 ID / 序列 / 英雄 / 阵营区分'],['有效转移时长',duration(s.valid_transition_ms),'连续间隔须在 0–1500 ms'],
      ['英雄冷却冲突占比',pct(p.cooldown_conflict_fraction),integer(s.cooldown_conflict_observations)+' 帧存在来源冲突'],['本局已记录采集缺口',integer(state.game.capture_gaps),'缺口保留于原始记录'],
      ['完整起止覆盖',state.game.complete_coverage?'是':'未完整 / 未核实',''],['结算结果证据',state.game.winner_verified?'已核实':'未核实',''],['重复截段处理',p.overlapping_segments_excluded?'已排除重叠片段':'未发现需排除的重叠','多段回放使用最大样本段，不混平均值']
    ]]
  ];
  $('#detail-grid').innerHTML=groups.map(([name,items])=>`<article class="detail-group"><h3>${esc(name)}</h3><dl>${items.map(v=>detail(...v)).join('')}</dl></article>`).join('');
}

async function refresh(){
  try{
    const response=await fetch('/api/dashboard',{cache:'no-cache'});if(!response.ok)throw new Error('统计尚在准备');
    const data=await response.json();const revision=data.updated_unix_s;
    if(state.revision!==revision){state.data=data;state.game=state.followLatest?data.games[0]:selectedGame();state.revision=revision;populate();render();}
    $('#page-message').hidden=true;$('#sync-dot').classList.remove('warning');$('#sync-text').textContent='本地记录已同步';$('#updated-at').textContent='更新于 '+date(data.updated_unix_s);
  }catch(error){$('#sync-dot').classList.add('warning');$('#sync-text').textContent='等待统计服务';$('#page-message').hidden=false;$('#page-message').textContent=state.data?'连接暂时中断，保留最后一份完整统计。':'正在生成逐英雄统计。首次回读完整录像可能需要几分钟，页面会自动更新。';}
  try{
    const response=await fetch('/api/status',{cache:'no-cache'});if(!response.ok)return;const live=await response.json();
    if(live.input_transport_blocked || live.control_status==='input_disabled_after_transport_failure'){
      $('#sync-text').textContent='触摸控制暂停 · 采集仍在继续';$('#sync-dot').classList.add('warning');
      $('#page-message').hidden=false;$('#page-message').textContent='局内触摸通信异常，控制保护已暂停发送操作。采集和训练记录继续；不能将这段记录视为 AI 正常控制下的实战表现。';
    }
    else if(live.capture_status==='capture_gap'){
      $('#sync-text').textContent='采集未连接 · 等待模拟器恢复';$('#sync-dot').classList.add('warning');
      $('#page-message').hidden=false;$('#page-message').textContent='当前没有有效采集连接，局内控制未启用，全链路延迟暂不可测。历史对局仍可查看，恢复后会继续记录。';
    }
    else if(live.capture_age_s>10){$('#sync-text').textContent='采集状态暂未更新';$('#sync-dot').classList.add('warning');}
    else if(live.game_time_s!=null)$('#sync-text').textContent=`正在对局 ${duration(live.game_time_s*1000)} · 结束后归档`;
    else if(live.build?.status==='building_match')$('#sync-text').textContent='正在补齐逐英雄回放指标';
  }catch{}
}

$('#today').textContent=new Date().toLocaleDateString('zh-CN',{year:'numeric',month:'long',day:'numeric'});
$('#match-select').addEventListener('change',e=>{state.game=state.data.games.find(g=>g.id===e.target.value);state.followLatest=state.game?.id===state.data.games[0]?.id;state.focus=null;populate();render()});
$('#hero-select').addEventListener('change',e=>{state.hero=e.target.value;state.focus=null;render()});
document.querySelectorAll('[data-camp]').forEach(button=>button.addEventListener('click',()=>{state.camp=button.dataset.camp;document.querySelectorAll('[data-camp]').forEach(b=>b.classList.toggle('selected',b===button));state.focus=null;render()}));
document.querySelectorAll('[data-view]').forEach(button=>button.addEventListener('click',()=>{state.view=button.dataset.view;document.querySelectorAll('[data-view]').forEach(b=>b.classList.toggle('selected',b===button));renderTable()}));
function selectActor(target){const row=target.closest('tr[data-actor]');if(row){state.focus=row.dataset.actor;render()}}
$('#hero-table').addEventListener('click',e=>selectActor(e.target));$('#hero-table').addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();selectActor(e.target)}});
$('#trend-metric').addEventListener('change',()=>focused()&&renderTrend(focused()));
document.querySelectorAll('[data-section]').forEach(button=>button.addEventListener('click',()=>{document.querySelectorAll('[data-section]').forEach(b=>b.classList.toggle('active',b===button));$('#crumb').textContent=button.textContent.replace(/\d+/g,'').trim();document.getElementById(button.dataset.section).scrollIntoView({behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'instant':'smooth'});}));
$('#export-button').addEventListener('click',()=>{if(!state.game)return;const blob=new Blob([JSON.stringify(state.game,null,2)],{type:'application/json;charset=utf-8'});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download=`hero-match-${state.game.id}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),5000)});
refresh();setInterval(refresh,10000);
