'use strict';
(() => {
  const el = s => document.querySelector(s);
  const safe = v => String(v ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const number = (v, d=0) => v == null || !Number.isFinite(Number(v)) ? '—' : Number(v).toLocaleString('zh-CN',{maximumFractionDigits:d});
  const percent = v => v == null ? '—' : number(v*100,1)+'%';
  const bytes = v => v == null ? '—' : v >= 1024**3 ? number(v/1024**3,2)+' GiB' : number(v/1024**2,1)+' MiB';
  const when = (t,seconds=false) => t ? new Date(t*1000).toLocaleString('zh-CN',{month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',...(seconds?{second:'2-digit'}:{}),hour12:false}) : '时间未记录';
  const basename = v => String(v ?? '').split(/[\\/]/).at(-1);
  let data=null, chosen=null, busy=false, inventoryRevision=null;
  const models = () => data?.inventory?.models ?? [];
  const model = () => models().find(m=>m.id===chosen) ?? models().find(m=>m.current) ?? models()[0];
  const split = () => el('#partition-select').value;
  const metric = m => m?.[split()] ?? {};
  const roles=['对抗','打野','中路','发育','游走','位置未定'];
  const heroLabel=id=>{const value=data?.diagnostics?.hero_names?.[id];return Array.isArray(value)?value.join(' / '):value??`英雄 ${id}`;};
  const actionNames={MOVE:'移动',ATTACK:'普攻',SKILL_1:'技能 1',SKILL_2:'技能 2',SKILL_3:'技能 3',RECOVER:'恢复',RECALL:'回城',SUMMONER:'召唤师技能',NOOP:'无操作'};
  function box(label,value,note,cls='') {return `<article class="lab-kpi ${cls}"><span>${safe(label)}</span><strong>${value}</strong><small>${note}</small></article>`;}
  function empty(message){return `<div class="research-empty">${safe(message)}</div>`;}
  function bar(value,max=1,cls='blue'){const w=value==null?0:Math.max(0,Math.min(100,value/max*100));return `<svg class="value-bar ${cls}" viewBox="0 0 100 6" preserveAspectRatio="none" aria-hidden="true"><rect class="track" width="100" height="6" rx="3"/><rect class="fill" width="${w}" height="6" rx="3"/></svg>`;}
  function prettyName(m){
    if(m.current&&m.id.startsWith('weighted-observer-'))return '职业优先 · 历史混合候选';
    if(m.current&&m.id.startsWith('professional-'))return '职业回放 · 最新候选';
    if(m.id==='recurrent-candidate'||m.id==='cooperative-candidate')return m.name;
    if(m.id.startsWith('nine-hero-'))return `九英雄时序 · 批次 ${m.batch??'未记录'}`;
    if(m.id.startsWith('advanced-observer-'))return `高级人机观测 · 批次 ${m.batch??'未记录'}`;
    return m.id.replace('nine-hero-','九英雄 · ').replace('professional-shadow-gpu-','职业旁路 · ').replace('automatic-','动作模仿 · ');
  }
  function renderTop(){
    const raw=data.live.raw, analysis=data.live.analysis, inv=data.inventory;
    const age=data.live.raw_age_s, stale=age==null||age>10;
    const online=!stale&&raw.status==='capturing';
    const current=models().find(m=>m.current)??models().find(m=>m.schema?.startsWith('native-observer-temporal'));
    el('#research-dot').classList.toggle('warning',!online);
    el('#research-sync').textContent=online?'原始采集在线':raw.status==='waiting_for_spectator_match'?'局外等待 · 已暂停记录':raw.status==='capture_gap'?'采集未连接 · 等待模拟器就绪':'采集状态待恢复';
    el('#research-time').textContent='读取于 '+when(data.checked_unix_s,true)+' · 5 秒自动更新';
    if(!inv){el('#research-notice').hidden=false;el('#research-notice').textContent=data.inventory_error?'清单读取异常：'+data.inventory_error:'正在首次扫描模型与记录清单，实时采集状态先行显示。';return;}
    const queue=analysis.analysis_queue_delay_ms;
    const warnings=[];
    if(raw.status==='capture_gap')warnings.push('当前没有有效采集连接，静止防护不以这段离线时间计时；历史记录和离线训练保留');
    if(stale)warnings.push('原始采集状态已 '+number(age,1)+' 秒未更新');
    if(data.live.analysis_age_s==null||data.live.analysis_age_s>10)warnings.push('分析进程状态已过期，以下为最后一次记录');
    if(queue>1000)warnings.push('分析队列落后约 '+number(queue/1000,1)+' 秒；原始采集与分析进度分别显示');
    if(data.inventory_error)warnings.push('清单刷新失败，保留上一份完整清单');
    el('#research-notice').hidden=!warnings.length;el('#research-notice').textContent=warnings.join('。')+(warnings.length?'。':'');
    const neural=models().filter(m=>m.family==='时序观测网络');
    const held=neural.find(m=>m.test?.direction_accuracy!=null);
    el('#lab-kpis').innerHTML=[
      box('当前原始采集',`${number(online?raw.actual_capture_hz:null,1)}<em> 次 / 秒</em>`,`目标 ${number(raw.target_capture_hz??data.training?.target_capture_hz)} Hz · ${online?'最近实测窗口':'等待恢复连接'}`,'accent'),
      box('最近完成模型记录',number(current?.samples),current?`${number(current.windows.train)} 个训练窗口 · ${current.device??'设备未记录'}`:'等待完成报告'),
      box('已有时序模型测试准确率',percent(held?.test?.direction_accuracy),held?`${safe(when(held.completed_unix_s))} · 方向标签 · ${number(held.test.direction_labeled_samples)} 样本`:'尚无可用测试报告'),
      box('采集与训练记录容量',bytes(inv.disk.unique_file_bytes),`剩余 ${bytes(inv.disk.volume_free_bytes)} · 去重文件逻辑字节`)
    ].join('');
    el('#pipeline-strip').innerHTML=[
      ['采集',`${number(raw.frames)} 帧`,online?'HKS / HKE / HKV / HKM 四通道':raw.status==='waiting_for_spectator_match'?'局外不落盘 · 2 Hz 开局探测':'等待有效采集连接',online?'ok':'warn'],
      ['分析',`${number(analysis.frames)} 帧`,queue==null?'队列延迟未记录':`队列落后 ${number(queue/1000,1)} 秒`,queue>1000?'warn':'ok'],
      ['训练',data.training_live?.owner_running?'GPU 训练进行中':current?'候选已生成':'等待训练报告',data.training_live?.owner_running?`第 ${number(data.training_live.progress?.epoch)} / ${number(data.training_live.progress?.epochs)} 轮 · 未接管游戏`:current?.warm_started===false?'本次从初始化训练 · 旁路评估':'逐批次记录与检查点','neutral'],
      ['控制',data.game_inputs_enabled?'局内控制已启用':'观战只读',data.game_inputs_enabled?'以运行配置为准':'当前不向游戏发送操作','neutral']
    ].map(([title,value,note,cls],i)=>`<div class="pipeline-stage"><span class="stage-number">0${i+1}</span><div><small>${title}</small><strong><i class="health-dot ${cls}"></i>${safe(value)}</strong><p>${safe(note)}</p></div>${i<3?'<span class="pipeline-arrow">→</span>':''}</div>`).join('');
  }
  function renderTrainingRun(){
    const live=data.training_live??{},p=live.progress??{},prep=p.preparation??{},m=live.mixture??{};
    const stages={training:'训练中',prepared_training_rows:'训练数据已就绪',completed_shadow_only:'本轮已完成',loading_primary:'加载新资料',loading_history:'加载历史资料'};
    const total=p.train_windows,visited=p.visited_train_windows,epoch=p.epoch,epochs=p.epochs;
    el('#training-run-caption').textContent=live.output_name??'尚无当前训练任务';
    el('#training-run-state').textContent=live.completion_verified?'本轮已完成':live.owner_running?(live.stale?'进度更新较慢':stages[p.stage]??'准备训练'):'未运行 · 保留最后进度';
    const fraction=live.completion_verified?1:epoch&&epochs&&total&&visited!=null?Math.max(0,Math.min(1,(epoch-1+visited/total)/epochs)):null;
    const progress=el('#training-run-progress');progress.querySelector('span').style.width=(fraction==null?0:fraction*100)+'%';
    if(fraction==null)progress.removeAttribute('aria-valuenow');else progress.setAttribute('aria-valuenow',Math.round(fraction*100));
    const mass=m.effective_mass_after_role_balance??m.target_training_mass??{};
    el('#training-run-metrics').innerHTML=[
      `<div class="evaluation-card"><span>本轮进度</span><strong>${live.completion_verified?number(live.completed_epochs)+' 轮完成':epoch?number(epoch)+' / '+number(epochs):'准备中'}</strong><small>${live.completion_verified?'选用第 '+number(live.selected_epoch)+' 轮':'本轮窗口访问 '+number(visited)+' / '+number(total)}</small></div>`,
      `<div class="evaluation-card"><span>本批去重记录</span><strong>${number(prep.rows??p.samples)}</strong><small>${number(total)} 个训练窗口</small></div>`,
      `<div class="evaluation-card"><span>训练吞吐</span><strong>${number(p.train_windows_per_second)}<em> 窗口 / 秒</em></strong><small>${safe(p.architecture??data.training?.architecture??'架构未记录')} · ${safe(p.precision??data.training?.precision??'精度未记录')}</small></div>`,
      `<div class="evaluation-card"><span>基础训练权重</span><strong>${percent(mass.professional)} / ${percent(mass.historical)}</strong><small>职业 / 历史 · 各输出头还受未知掩码影响</small></div>`
    ].join('');
    el('#training-run-note').textContent=live.completion_verified?'本轮结果已核验发布；下方按完成报告比较模型表现。':
      (live.stale?'最后进度更新于 '+number(live.age_s,0)+' 秒前。':'每 5 秒自动更新。')+' 进度表示训练窗口访问量；模型能力以完成后的同分区评估为准。';
  }
  function lineChart(epochs){
    const series=[{key:'training_loss',label:'训练损失',cls:'blue'},{key:'validation_loss',label:'验证损失',cls:'teal'}];
    const values=epochs.flatMap(e=>series.map(s=>e[s.key])).filter(v=>Number.isFinite(v));
    if(!values.length)return empty('本报告未记录逐轮损失，保留为未知。');
    const W=620,H=220,L=46,R=23,T=19,B=34;
    let lo=Math.min(...values),hi=Math.max(...values);const pad=Math.max((hi-lo)*.2,.02);lo=Math.max(0,lo-pad);hi+=pad;
    const x=i=>L+(epochs.length===1?(W-L-R)/2:i*(W-L-R)/(epochs.length-1));
    const y=v=>T+(hi-v)/(hi-lo)*(H-T-B);
    let svg='';for(let i=0;i<4;i++){const v=lo+(hi-lo)*i/3;svg+=`<line class="chart-grid" x1="${L}" x2="${W-R}" y1="${y(v)}" y2="${y(v)}"/><text x="${L-9}" y="${y(v)+4}" text-anchor="end">${number(v,2)}</text>`;}
    for(const s of series){let points=[];const flush=()=>{if(points.length>1)svg+=`<polyline class="loss-line ${s.cls}" points="${points.join(' ')}"/>`;points=[];};epochs.forEach((e,i)=>{const v=e[s.key];if(!Number.isFinite(v)){flush();return;}points.push(`${x(i)},${y(v)}`);svg+=`<circle class="loss-point ${s.cls}" cx="${x(i)}" cy="${y(v)}" r="4"><title>Epoch ${e.epoch} · ${s.label} ${number(v,5)}</title></circle>`;});flush();}
    epochs.forEach((e,i)=>{if(epochs.length<=12||i===0||i===epochs.length-1||i%Math.ceil(epochs.length/10)===0)svg+=`<text x="${x(i)}" y="${H-10}" text-anchor="middle">E${e.epoch}</text>`;});
    return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="训练与验证损失按轮次变化">${svg}</svg>`;
  }
  function renderModel(){
    const m=model();if(!m)return;chosen=m.id;el('#model-select').value=m.id;
    const e=metric(m), test=split()==='test'?'测试集':'验证集';
    el('#model-overview').innerHTML=`<div class="model-identity"><div class="model-glyph">N<span>↗</span></div><div><span class="section-label">${safe(m.family)} ${m.current?' / CURRENT CANDIDATE':''}</span><h3>${safe(prettyName(m))}</h3><p>${safe(m.schema??'历史模型报告')} · ${number(m.parameters)} 参数 · ${safe(m.device??'设备未记录')}</p></div><span class="model-state">${m.controls_device?'报告标记已控制':'旁路候选 · 未接管'}</span></div><div class="model-facts"><div><span>训练${safe(m.count_unit??'窗口')}</span><b>${number(m.windows.train)}</b></div><div><span>验证${safe(m.count_unit??'窗口')}</span><b>${number(m.windows.validation)}</b></div><div><span>测试${safe(m.count_unit??'窗口')}</span><b>${number(m.windows.test)}</b></div><div><span>选用轮次</span><b>${number(m.selected_epoch)}</b></div><div><span>训练及轮次验证耗时</span><b>${m.training_seconds==null?'—':number(m.training_seconds,2)+' 秒'}</b></div></div><details class="model-provenance"><summary>来源、权重与接入限制</summary><p>报告：<code>${safe(m.report_path)}</code></p><p>权重：<code>${safe(m.checkpoint_path??'报告未提供权重位置')}</code></p><p>SHA256：<code>${safe(m.checkpoint_sha256??'报告未提供哈希')}</code></p><p>${m.warm_started===false?'本次未热启动；从初始化训练。':m.warm_started===true?'从已有权重继续训练。':'热启动情况未记录。'} ${safe(m.split_note??'同一观战会话按整组分区，防止相邻片段跨训练与评估分区。')}</p><p>接入限制：${safe((m.rejections??[]).join(' · ')||'需完成独立验收后再判断')}</p>${m.aliases.length?`<p>相同权重的报告别名：${safe(m.aliases.join('、'))}</p>`:''}</details>`;
    el('#loss-chart').innerHTML=lineChart(m.epochs);
    const first=m.epochs.find(e=>Number.isFinite(e.training_loss)),last=m.epochs.filter(e=>Number.isFinite(e.training_loss)).at(-1);
    const reduction=first&&last&&first.training_loss>0?(first.training_loss-last.training_loss)/first.training_loss:null;
    el('#loss-caption').innerHTML=`<span><i class="legend-dot blue"></i>训练 <i class="legend-dot teal"></i>验证</span><span>${first?`${number(first.training_loss,3)} → ${number(last.training_loss,3)} · ${reduction>=0?'下降':'上升'} ${percent(Math.abs(reduction))}`:'逐轮曲线暂不可用'}<small>训练拟合变化不等于泛化能力提升</small></span>`;
    const available=Object.keys(e).length && !e.status;
    el('#evaluation-caption').textContent=`${test} · ${m.evaluation_origin&&split()==='test'?m.evaluation_origin:m.split_note??'整局 / 观战会话分组'} · ${number(e.samples??e.time_rows??m.windows[split()])} ${m.count_unit??'窗口'}`;
    const cards=[
      ['方向准确率',percent(e.direction_accuracy),`${number(e.direction_labeled_samples)} 个方向标签`],
      ['移动方向角误差 ↓',(e.moving_mean_angle_error_degrees??e.direction_mean_angle_error_deg)==null?'—':number(e.moving_mean_angle_error_degrees??e.direction_mean_angle_error_deg,2)+'°','实际标签为移动的样本；历史动作模型口径不同'],
      ['置信度校准 ECE ↓',percent(e.direction_ece_10_bins),'概率校准误差 · 10 桶'],
      ['转向响应准确率',percent(e.direction_change_response?.accuracy),`${number(e.direction_change_response?.samples)} 个转向窗口`],
      ['宏意图 / 动作准确率',percent(e.macro_intent_proxy?.accuracy??e.action_accuracy),e.macro_intent_proxy?'宏意图代理标签':'历史动作标签，不是方向准确率'],
      ['条件效果槽位准确率',percent(e.effect_slot_given_event?.accuracy),`${number(e.effect_slot_given_event?.samples)} 个效果事件窗口 · 非命中率`],
    ];
    el('#evaluation-grid').innerHTML=(available?'':`<div class="evaluation-missing">${test}没有独立样本，保留「—」。本模型暂不能证明泛化提升。</div>`)+cards.map(([k,v,n])=>`<article><span>${safe(k)}</span><strong>${v}</strong><small>${safe(n)}</small></article>`).join('');
    renderRoles(m,e);renderSkills(m,e);renderSources(m);
    document.querySelectorAll('#model-registry tr[data-model]').forEach(r=>r.classList.toggle('focused',r.dataset.model===m.id));
  }
  function renderRoles(m,e){
    const by=e.direction_accuracy_by_role??{}, pairs=e.paired_comparison_by_role??{};
    const aggregate=e.paired_previous_direction_comparison;
    let html=aggregate?`<div class="paired-summary"><span>同样本较惯性基线</span><strong>${aggregate.model_minus_baseline>=0?'+':''}${number(aggregate.model_minus_baseline*100,2)}<small> 个百分点</small></strong><p>${number(aggregate.samples)} 配对样本 · 模型 ${percent(aggregate.model_accuracy)} / 基线 ${percent(aggregate.baseline_accuracy)}</p></div>`:'';
    if(Object.keys(by).length){html+='<div class="bar-legend"><i class="legend-dot blue"></i>模型准确率 <i class="legend-dot grey"></i>配对惯性基线（有证据时）</div>';
      html+=Object.entries(by).sort(([a],[b])=>Number(a)-Number(b)).map(([r,v])=>`<div class="role-row"><span>${roles[r]??'未知'}</span><div>${bar(pairs[r]?.model_accuracy??v.accuracy)}${pairs[r]?bar(pairs[r].baseline_accuracy,1,'grey'):''}</div><b>${percent(pairs[r]?.model_accuracy??v.accuracy)}</b><small>n=${number(pairs[r]?.samples??v.samples)}${pairs[r]?' · 配对提升 '+number(pairs[r].model_minus_baseline*100,2)+' pp':' · 全部有效方向标签'}</small></div>`).join('');
      // Aggregate direction and paired direction use different sample subsets.
      html+='<p class="evidence-note">有配对证据时，两条柱均使用完全相同的配对子集；无配对证据时，仅展示全部有效方向标签的模型准确率。</p>';
    } else if(e.per_action){html+=Object.entries(e.per_action).filter(([,v])=>v.support).map(([k,v])=>`<div class="metric-line"><span>${safe(actionNames[k]??k)}召回</span><b>${percent(v.recall)}</b><small>n=${number(v.support)}</small></div>`).join('');}
    else if(m.feature_comparison?.rich){html+='<p class="evidence-note">同一批带丰富特征的历史样本，传统与丰富特征模型对照；不同于时序网络任务。</p>'+Object.entries(m.feature_comparison).map(([k,v])=>`<div class="metric-line"><span>${safe(k)} · 动作准确率</span><b>${percent(v.test?.action_accuracy)}</b><small>测试集</small></div>`).join('');}
    const before=m.before_training?.[split()]??{};
    const deltas=[['方向准确率','direction_accuracy',true],['方向 NLL ↓','direction_negative_log_likelihood',false],['动作准确率','action_accuracy',true],['动作 NLL ↓','action_nll',false],['方向 ECE ↓','direction_ece_10_bins',true]];
    const rows=deltas.filter(([,k])=>before[k]!=null&&e[k]!=null);
    if(rows.length)html+='<div class="before-after"><h4>本批训练前 → 训练后 · 同一评估分区</h4>'+rows.map(([label,k,p])=>`<div class="metric-line"><span>${label}</span><b>${p?percent(before[k]):number(before[k],3)} → ${p?percent(e[k]):number(e[k],3)}</b></div>`).join('')+'</div>';
    el('#role-comparison').innerHTML=html||empty('该评估分区尚无分路与基线数据。');
  }
  function renderSkills(m,e){
    const skills=e.skill_transition_proxies??{};
    let html=Object.entries(skills).filter(([,v])=>v.true_positive+v.false_positive+v.false_negative>0).map(([slot,v])=>`<div class="metric-line"><span>槽位 ${safe(slot)} · 冷却跃迁</span><b>P ${percent(v.precision)}</b><small>R ${percent(v.recall)} · TP ${number(v.true_positive)} / FP ${number(v.false_positive)} / FN ${number(v.false_negative)}</small></div>`).join('');
    if(!html&&m.skill_positives?.length)html='<p class="evidence-note">当前批次技能跃迁训练标签（正 / 负），尚无独立评估。</p>'+m.skill_slots.map((slot,i)=>({slot,pos:m.skill_positives[i],neg:m.skill_negatives[i]})).filter(v=>v.pos||v.neg).map(v=>`<div class="metric-line"><span>槽位 ${v.slot}</span><b>${number(v.pos)} / ${number(v.neg)}</b><small>训练标签</small></div>`).join('');
    html+=`<div class="skill-evidence"><span>可归属效果事件 <b>${number(m.effect_events)}</b></span><span>效果训练窗口 <b>${number(m.effect_windows)}</b></span></div><p class="evidence-note">冷却跃迁是操作代理，Buff 效果槽位是条件分类；均不等于真实按键或命中率。生存、经济与配合迹象见下方逐英雄统计。</p>`;
    el('#skill-learning').innerHTML=html;
  }
  function renderRegistry(){
    const q=el('#model-search').value.trim().toLowerCase(), rows=models().filter(m=>(m.name+' '+m.family+' '+prettyName(m)).toLowerCase().includes(q));
    el('#model-count').textContent=models().length;
    el('#model-registry tbody').innerHTML=rows.map(m=>{const e=m.test??{}, legacy=m.feature_comparison?.rich?.test;return `<tr data-model="${safe(m.id)}" tabindex="0" role="button" aria-label="查看${safe(prettyName(m))}" class="${m.id===chosen?'focused':''}"><td><b>${safe(prettyName(m))}</b><small class="registry-date">${when(m.completed_unix_s)}${m.current?' · 当前候选':''}</small></td><td>${safe(m.family)}</td><td>${number(m.windows.train)} / ${number(m.windows.validation)} / ${number(m.windows.test)}<small class="registry-date">${safe(m.count_unit??'窗口')}</small></td><td>${percent(e.direction_accuracy??e.action_accuracy??legacy?.action_accuracy)}<small class="registry-date">${e.direction_accuracy!=null?'测试集 · 方向':e.action_accuracy!=null?'时间切分 · 动作':legacy?'历史测试集 · rich 动作':'无独立评估'}</small></td><td><span class="tag">${m.controls_device?'曾控制（报告）':'旁路候选'}</span></td></tr>`;}).join('')||'<tr><td colspan="5">没有匹配模型</td></tr>';
    const artifacts=data.inventory.artifacts;
    el('#artifact-summary').textContent=`辅助观测器文件 · ${artifacts.length} 项（优先显示当前运行，缺失时保留历史索引）`;
    el('#artifact-list').innerHTML=artifacts.map(a=>`<div class="artifact-row"><b>${safe(a.name)}</b><span>${safe(a.family)} · ${bytes(a.bytes)}</span><code>${safe(a.path)}</code></div>`).join('')||empty('尚无辅助模型索引。');
  }
  function renderRoadmap(){
    const current=models().find(m=>m.current), cooperative=models().find(m=>m.id==='cooperative-candidate');
    const stages=[
      ['01','采集与归档',data.live.raw.frames?'已建立':'待验证',`${number(data.live.raw.frames)} 原始帧；四通道记录。数据质量需逐局持续核验。`],
      ['02','GPU 时序模仿',current?'已训练':'待训练',current?`${number(current.parameters)} 参数 · ${number(current.samples)} 样本。当前权重仅旁路使用。`:'等待有效训练报告。'],
      ['03','独立评估与校准',current?.windows.test>0?'已有评估':'当前候选待补齐','已有历史模型验证、测试报告；当前职业候选需独立比赛数据与转向、技能、校准验收。'],
      ['04','五智能体协同',cooperative?'离线候选已训练':'框架待验收','共享 GRU Actor + 中央 Critic。当前为离线协同模仿，独立对局效果与在线 rollout 尚待验收。'],
      ['05','策略接入与 MAPPO',data.mappo_rollouts_ready?'有 rollout 准备证据':'未达成','需策略来源一致的在线轨迹、奖励与受控实战对照。观战数据不能作为 on-policy MAPPO 轨迹。']
    ];
    el('#milestones').innerHTML=stages.map(([n,title,status,note],i)=>`<article class="milestone ${i<2?'done':i===2?'current':'future'}"><span class="milestone-num">${n}</span><span class="tag">${safe(status)}</span><h3>${title}</h3><p>${safe(note)}</p></article>`).join('');
    el('#next-evidence').innerHTML=`<div><span class="section-label">NEXT EVIDENCE</span><h3>下一阶段需要的是泛化证据</h3><p>新增互不重叠的职业比赛，按整场观战会话划分训练、验证和测试；同时比较转向、角误差、技能精确率 / 召回与置信度校准，再评估策略接入。</p></div><div class="evidence-chip"><b>${current?.windows.test>0?'已有':'待补齐'}</b><span>最新候选独立测试</span></div><div class="evidence-chip"><b>${data.mappo_rollouts_ready?'已准备':'未准备'}</b><span>在线 MAPPO 轨迹</span></div>`;
  }
  function renderSources(m){
    const sources=(m?.sources??[]).filter(s=>s.rows>0).sort((a,b)=>b.rows-a.rows), max=Math.max(1,...sources.map(s=>s.rows));
    el('#source-bars').innerHTML=sources.length?sources.map(s=>`<div class="source-row"><span title="${safe(s.source)}">${safe(basename(s.source))}</span><b>${number(s.rows)}</b>${bar(s.rows,max)}</div>`).join(''):empty('该模型报告未提供来源行数。');
    const mixture=m?.experience_replay?.effective_mass_after_role_balance;
    if(mixture)el('#source-bars').insertAdjacentHTML('afterbegin',`<p class="evidence-note">训练窗口基础权重：职业 ${percent(mixture.professional)} · 历史 ${percent(mixture.historical)}。未知监督掩码与转向权重另行生效；不代表数据数量占比。</p>`);
  }
  function renderData(){
    const raw=data.live.raw,a=data.live.analysis,m=model(),d=data.inventory.disk;
    el('#inventory-updated').textContent='清单更新 '+when(data.inventory.checked_unix_s)+(data.inventory_refreshing?' · 刷新中':' · 每 60 秒刷新');
    el('#data-flow').innerHTML=[['原始四通道帧',raw.frames,'当前原始采集运行'],['分析观测帧',a.frames,'当前分析运行 · 可存在积压'],['模型加载样本',m?.samples,'所选模型单批次 · 非总累计'],['训练窗口',m?.windows.train,'重叠时序窗口 · 非独立帧']].map(([label,value,note],i)=>`<article><span class="flow-index">0${i+1}</span><strong>${number(value)}</strong><b>${safe(label)}</b><small>${safe(note)}</small></article>`).join('');
    const max=Math.max(1,...Object.values(d.categories));
    el('#disk-chart').innerHTML=`<div class="disk-total"><strong>${bytes(d.unique_file_bytes)}</strong><span>当前 runs 目录</span></div>`+Object.entries(d.categories).sort(([,a],[,b])=>b-a).map(([name,value])=>`<div class="source-row"><span>${safe(name)}</span><b>${bytes(value)}</b>${bar(value,max,'teal')}</div>`).join('')+`<p class="evidence-note">${number(d.unique_files)} 个去重文件 · ${number(d.duplicate_hardlinks)} 个重复硬链接已排除。剩余 ${bytes(d.volume_free_bytes)} / 分区总量 ${bytes(d.volume_total_bytes)}。统计为文件逻辑字节，不等同系统“占用空间”。${d.unreadable_files?'未读文件 '+d.unreadable_files+' 个，统计可能偏低。':''}</p>`;
    renderVolumes();renderIntegrity();
  }
  function renderVolumes(){
    const rows=data.inventory.volume_runs.filter(r=>r.kind===el('#volume-kind').value).slice(0,8),max=Math.max(1,...rows.map(r=>r.frames));
    el('#volume-bars').innerHTML=rows.map(r=>`<div class="volume-row"><div><b title="${safe(r.source)}">${safe(r.name)}</b><small>${when(r.checked_unix_s)} · ${r.kind} · ${number(r.gaps)} 处缺口</small></div><div>${bar(r.frames,max)}<small>${number(r.frames)} 帧</small></div><strong>${r.hz==null?'未记录频率':number(r.hz,2)+' Hz'}<small>目标 ${number(r.target_hz)} Hz</small></strong></div>`).join('')||empty('此类型暂无可比较记录。');
  }
  function renderIntegrity(){
    const audit=data.audit,guard=data.live.analysis.capture_integrity??{},selection=data.selection;
    const stale=data.live.analysis_age_s==null||data.live.analysis_age_s>10;
    const rows=[
      ['最近一次全局核验',audit.latest?.status==='passed'?'通过':audit.latest?.status??'未记录',`${number(audit.checks_this_match)} 次 / 本局 · 历史告警 ${number(audit.alerts)} 次`],
      ['长时间静止防护',data.live.analysis.status==='capture_gap'?'采集未连接，暂停检测':stale?'状态过期':guard.learning_blocked?'学习已阻断':guard.status==='unavailable'?'局外 / 时钟不可用，暂停检测':guard.status==='watching'?'持续监测':guard.status??'未知','每阵营 ≥3 人 · 原始采集时间 20 秒；历史分析异常不弹当前警告'],
      ['屏幕坐标独立真值',audit.screen_ground_truth_verified?'已验证':'尚未完整验证','跨通道一致不等于十人位置与实际画面完全一致'],
      ['当前训练片段核验',selection.all_three_audits_passed?'三次核验通过':'未提供精选核验证据',selection.validation_split_available===false?'当前精选数据没有独立验证集':'以所选数据报告为准']
    ];
    el('#integrity-summary').innerHTML=rows.map(([k,v,n])=>`<article><span>${safe(k)}</span><strong>${safe(v)}</strong><p>${safe(n)}</p></article>`).join('');
  }
  function renderDiagnostics(){
    const motion=data.diagnostics?.motion??{},requests=data.diagnostics?.requests??{};
    const names={166:'亚瑟',107:'赵云',106:'小乔',133:'狄仁杰',175:'钟馗'};
    const heroName=id=>names[id]??heroLabel(id);
    const scenes={remain_stopped:'保持静止',straight:'保持移动方向',start_moving:'静止 → 移动',stop_moving:'移动 → 静止',turn_small_22_5_to_45_degrees:'转向 22.5°–45°',turn_large_over_45_degrees:'转向 >45°',history_unknown:'上一段方向未知',direction_unknown:'本段方向未知'};
    const select=el('#diagnostic-hero'),chosenPair=select.value,valid=motion.matches_current_checkpoint===true;
    const pairs=valid?(motion.validation?.hero_roles??[]):[];
    const options='<option value="all">全部英雄 / 分路</option>'+pairs.map(r=>`<option value="${safe(r.key)}">${safe(heroName(r.hero_id))} · ${safe(roles[r.role_id])} · ${number(r.stats.samples)} 样本</option>`).join('');
    if(select.innerHTML!==options){select.innerHTML=options;if(pairs.some(p=>p.key===chosenPair))select.value=chosenPair;}
    select.disabled=!valid;
    el('#motion-diagnostic-caption').textContent=valid?`历史验证集 · ${when(motion.checked_unix_s)} · 权重 ${motion.checkpoint_sha256.slice(0,12)} · 不使用测试集调参`:motion.checkpoint_sha256?'权重已变化，等待当前候选重新诊断；历史结果不复用':'正在准备逐英雄与逐场景诊断';
    if(valid){
      const pair=pairs.find(p=>p.key===select.value),stats=pair?.stats??motion.validation.all;
      el('#motion-diagnostic-summary').innerHTML=[['同一配对子集',number(stats.samples)],['模型方向准确率',percent(stats.model_accuracy)],['方向延续基线',percent(stats.baseline_accuracy)],['相对基线（百分点）',stats.model_minus_baseline==null?'—':number(stats.model_minus_baseline*100,2)]].map(([k,v])=>`<article><span>${safe(k)}</span><strong>${safe(v)}</strong></article>`).join('');
      const sceneRows=pair?(motion.validation.hero_role_scenes[pair.key]??[]):motion.validation.scenes;
      el('#motion-diagnostic-scenes').innerHTML=sceneRows.map(r=>`<tr><td>${safe(scenes[r.scene]??r.scene)}</td><td>${number(r.stats.observations)} / ${number(r.stats.samples)}</td><td>${percent(r.stats.model_accuracy)}</td><td>${percent(r.stats.baseline_accuracy)}</td><td>${number(r.stats.persistence_mistakes)}</td><td>${number(r.stats.corrected_changes)}</td></tr>`).join('');
      const missing=(motion.validation.fixed_roster_coverage??[]).filter(r=>!r.samples).map(r=>`${heroName(r.hero_id)} / ${roles[r.role_id]}`);
      el('#motion-diagnostic-note').textContent=`延续方向本可正确、模型却预测错误：${number(stats.persistence_mistakes)} 次；模型正确预测了方向变化：${number(stats.corrected_changes)} 次。两者共同决定与基线的差距。场景依据实际后续位移作事后归类，不是模型的提前输入；职业训练探针 ${number(motion.professional_training_probe_windows)} 个窗口不作为独立泛化证据。${missing.length?' 固定阵容尚无验证样本：'+missing.join('、')+'。':''}`;
    }else{
      el('#motion-diagnostic-summary').innerHTML=empty('尚无与当前权重匹配的诊断报告。');
      el('#motion-diagnostic-scenes').innerHTML='<tr><td colspan="6">等待核验通过的报告</td></tr>';
      el('#motion-diagnostic-note').textContent='诊断输出必须与已完成模型的原评估结果一致，才能显示。';
    }
    const c=requests.counts;
    el('#request-diagnostic-summary').innerHTML=c?[['保存件中的请求',number(c.observed_requests)],['同帧英雄与区间',number(c.requests_with_exact_actor_and_frame)],['请求类别证据',number(c.requests_with_kind_evidence)],['世界方向可用',number(c['evidence_mask:world_direction'])]].map(([k,v])=>`<article><span>${safe(k)}</span><strong>${safe(v)}</strong></article>`).join(''):empty('等待操作请求字段审计。');
    el('#request-diagnostic-heroes').innerHTML=Object.entries(requests.by_hero??{}).map(([id,r])=>`<tr><td>${safe(id==='owner_unknown'?'归属未知':heroName(id))}</td><td>${number(r.observed_requests)}</td><td>${number(r.request_kind_evidence)}</td><td>${number(r['mask:direction_raw']??0)}</td><td>${number(r['mask:target_identity']??0)}</td><td>${number(r['mask:world_direction']??0)}</td></tr>`).join('')||'<tr><td colspan="6">尚无审计结果</td></tr>';
  }
  function renderFreshEvaluation(){
    const pct=v=>v==null?'—':number(v*100,2)+'%';
    const f=data.diagnostics?.fresh_evaluation??{},entries=Object.values(f.models??{});
    const current=entries.find(m=>m.checkpoint_sha256===f.current_checkpoint_sha256),old=entries.find(m=>m!==current);
    const valid=current&&f.matches_current_checkpoint===true&&f.all_three_audits_passed===true&&f.checkpoint_files_unchanged===true&&f.optimizer_updates===0;
    if(!valid){
      el('#fresh-evaluation-summary').innerHTML=empty('等待与当前权重匹配、核验通过的独立验证结果。');
      el('#fresh-evaluation-models').innerHTML='<tr><td colspan="6">尚无可展示结果</td></tr>';
      el('#fresh-evaluation-heroes').innerHTML='';el('#fresh-evaluation-note').textContent='本批不用于更新模型权重。';return;
    }
    const paired=current.overall.paired_previous_direction_comparison??{};
    el('#fresh-evaluation-caption').textContent=`${when(f.completed_unix_s)} · 新采集分组 · ${number(f.windows)} 个时序窗口 · 三轮核验通过`;
    el('#fresh-evaluation-summary').innerHTML=[['同一配对子集',number(paired.samples)],['当前模型',pct(paired.model_accuracy)],['方向延续基线',pct(paired.baseline_accuracy)],['相对基线（百分点）',number(paired.model_minus_baseline*100,2)]].map(([k,v])=>`<article><span>${safe(k)}</span><strong>${safe(v)}</strong></article>`).join('');
    el('#fresh-evaluation-models').innerHTML=[current,...entries.filter(m=>m!==current)].map(m=>{
      const p=m.overall.paired_previous_direction_comparison??{},s=m.overall;
      return `<tr><td>${m===current?'当前 · 职业优先混合':'旧 · 职业回放候选'}<br><small>${safe(m.checkpoint_sha256.slice(0,12))}</small></td><td>${pct(p.model_accuracy)}</td><td>${number(p.model_minus_baseline*100,2)} 个百分点</td><td>${number(s.moving_mean_angle_error_degrees,2)}°</td><td>${pct(s.direction_change_response?.accuracy)}</td><td>${pct(s.effect_slot_given_event?.accuracy)}</td></tr>`;
    }).join('');
    el('#fresh-evaluation-heroes').innerHTML=Object.entries(current.by_hero??{}).sort(([a],[b])=>Number(a)-Number(b)).map(([id,s])=>{
      const p=s.paired_previous_direction_comparison??{},previous=old?.by_hero?.[id]?.paired_previous_direction_comparison;
      const name=f.hero_names?.[id],label=Array.isArray(name)?name.join(' / '):name;
      return `<tr><td>${safe(label??'英雄')} · ${safe(id)}</td><td>${number(p.samples)}</td><td>${pct(p.model_accuracy)}</td><td>${pct(previous?.model_accuracy)}</td><td>${pct(p.baseline_accuracy)}</td><td>${number(s.moving_mean_angle_error_degrees,2)}°</td></tr>`;
    }).join('');
    el('#fresh-evaluation-note').textContent=`${number(f.selected_matches?.length)} 个合格连续片段；${f.complete_start_to_end_verified?'开局至结束完整':'中途接入，不能视为完整对局'}。本采集分组未出现在候选的训练报告中，原始比赛跨历史库去重${f.original_match_identity_disjoint_verified?'已核实':'尚未核实'}。方向与技能均为状态代理指标，条件效果槽位不等于施法或命中；未进行梯度更新。`;
  }
  function renderCorrector(){
    const pct=v=>v==null?'—':number(v*100,2)+'%';
    const supplied=data.diagnostics?.corrector??{},p=data.diagnostics?.corrector_progress??{};
    const c=supplied.matches_current_checkpoint===false?{}:supplied;
    const stages={loading_frozen_training_snapshot:'重建已封存训练样本',building_windows:'构建连续历史窗口',preparing_teacher_inference:'准备主网络输入',frozen_teacher_inference:'生成冻结主网络预测',training_residual:'训练方向纠错分支',completed_offline_candidate:'离线实验完成'};
    el('#corrector-stage').textContent=(stages[p.stage]??'等待实验进度')+(p.sources_loaded?` · ${p.sources_loaded} / ${p.total_sources} 个来源`:'')+(p.epoch?` · 第 ${p.epoch} / ${p.epochs} 轮`:'');
    el('#corrector-summary').innerHTML=[['训练窗口',number(c.training_windows??p.training_windows)],['历史验证窗口',number(c.validation_windows??p.validation_windows)],['纠错分支参数',number(c.parameters)],['游戏控制','未启用']].map(([k,v])=>`<article><span>${safe(k)}</span><strong>${safe(v)}</strong></article>`).join('');
    const rows=[['冻结主网络',c.teacher_validation],[c.variant?'初始化分支（无方向先验）':'初始化分支（历史方向先验）',c.initial_validation],['训练后纠错分支',c.selected_validation]];
    const trialNames={'no-prior-turn-aware':'转向加权对照','circular-residual':'圆周角误差对照','event-circular-residual':'起停 / 转向辅助对照'};
    for(const trial of c.ablations??[]){
      if(trial.name===c.variant?.name)continue;
      rows.push([trialNames[trial.name]??trial.name,{all:trial.score}]);
    }
    el('#corrector-comparison').innerHTML=rows.filter(([,s])=>s).map(([name,s])=>`<tr><td>${safe(name)}</td><td>${pct(s.all.paired_accuracy)}</td><td>${pct(s.all.baseline_accuracy)}</td><td>${pct(s.all.change_accuracy)}</td><td>${number(s.all.moving_angle_error_degrees,2)}°</td></tr>`).join('')||'<tr><td colspan="5">实验进行中，尚无完成成绩</td></tr>';
    el('#corrector-heroes').innerHTML=Object.entries(c.selected_validation?.by_hero??{}).map(([id,s])=>`<tr><td>${safe(heroLabel(id))} · ${safe(id)}</td><td>${number(s.paired)}</td><td>${pct(c.teacher_validation?.by_hero?.[id]?.paired_accuracy)}</td><td>${pct(s.paired_accuracy)}</td><td>${pct(s.baseline_accuracy)}</td><td>${pct(s.change_accuracy)}</td><td>${number(s.moving_angle_error_degrees,2)}°</td></tr>`).join('')||'<tr><td colspan="7">完成验证后显示逐英雄成绩</td></tr>';
    const reasons={does_not_exceed_previous_direction_baseline:'仍未超过方向延续基线',retains_less_than_90_percent_teacher_correct_changes:'正确方向变化保留不足主网的 90%',moving_angle_error_regressed:'移动角误差退步'};
    el('#corrector-note').textContent=c.promotion?`${c.promotion.passed?'历史验证筛选通过，仍需新的冻结验收':'暂不晋升：'+c.promotion.reasons.map(r=>reasons[r]??r).join('；')}。职业 / 历史训练权重为 80% / 20%；新职业验证与测试批次未用于本轮实验。历史验证用于选轮，不是新的职业泛化证明。`: '只训练小型纠错分支，主网络权重保持冻结；未知方向不作为静止标签。本实验不能直接替换游戏控制模型。';
    if(supplied.matches_current_checkpoint===false)el('#corrector-note').textContent='主网络权重已变化，等待与新权重配套的纠错实验；旧分支不能直接复用。';
  }
  function renderMotionScenes(){
    const d=data.diagnostics?.motion_objectives??{};const valid=d.matches_current_checkpoint===true&&d.frozen_metrics_exactly_reproduced===true;
    const selected=el('#motion-objective-model'),hero=el('#motion-objective-hero');
    const names={'circular-residual':'圆周角误差分支','event-circular-residual':'起停 / 转向辅助分支'};
    const scenes={remain_stopped:'保持静止',start_moving:'静止 → 移动',straight:'保持方向',small_turn:'小转向（1–2 档）',large_turn:'大转向（>2 档）',stop_moving:'移动 → 静止'};
    const models=valid?(d.models??[]):[],oldModel=selected.value,oldHero=hero.value;
    const options=models.map(m=>`<option value="${safe(m.name)}">${safe(names[m.name]??m.name)}</option>`).join('');
    if(selected.innerHTML!==options){selected.innerHTML=options;if(models.some(m=>m.name===oldModel))selected.value=oldModel;}
    const m=models.find(x=>x.name===selected.value)??models[0];
    const ids=m?Object.keys(m.by_hero_scenes):[];
    const heroOptions='<option value="all">全部英雄</option>'+ids.map(id=>`<option value="${safe(id)}">${safe(heroLabel(id))}</option>`).join('');
    if(hero.innerHTML!==heroOptions){hero.innerHTML=heroOptions;if(ids.includes(oldHero))hero.value=oldHero;}
    if(!m){el('#motion-objective-scenes').innerHTML='<tr><td colspan="6">等待与当前主网匹配的冻结场景诊断</td></tr>';return;}
    const scores=hero.value==='all'?m.scenes:m.by_hero_scenes[hero.value],base=hero.value==='all'?d.teacher_scenes:d.teacher_by_hero_scenes[hero.value];
    const count=hero.value==='all'?m.score.all.paired:m.score.by_hero?.[hero.value]?.paired;
    const angle=v=>v==null?'—':number(v,2)+'°';
    el('#motion-objective-caption').textContent=`历史验证集 · ${hero.value==='all'?'全部英雄':heroLabel(hero.value)} · ${number(count)} 个可配对窗口 · 原硬标签与分母保持不变`;
    el('#motion-objective-scenes').innerHTML=Object.entries(scores).map(([key,s])=>`<tr><td>${safe(scenes[key]??key)}</td><td>${number(s.paired)}</td><td>${percent(base?.[key]?.paired_accuracy)}</td><td>${percent(s.paired_accuracy)}</td><td>${angle(base?.[key]?.moving_angle_error_degrees)}</td><td>${angle(s.moving_angle_error_degrees)}</td></tr>`).join('');
    el('#motion-objective-note').textContent='场景按实际后续位移标签作事后分类，不作为提前输入。一个方向档为 22.5°；只差一档不能证明坐标抖动或真实转向。表内均为运动状态代理指标，不是按键或命中率；新职业验证和测试批次未用于本实验。';
  }
  function renderAll(){renderTop();renderTrainingRun();renderDiagnostics();renderFreshEvaluation();renderCorrector();renderMotionScenes();if(!data.inventory)return;renderRegistry();renderModel();renderRoadmap();renderData();}
  async function refresh(){
    if(busy||document.hidden)return;busy=true;
    try{const response=await fetch('/api/research',{cache:'no-cache',signal:AbortSignal.timeout(15000)});if(!response.ok)throw Error('HTTP '+response.status);data=await response.json();
      if(data.inventory?.checked_unix_s!==inventoryRevision){inventoryRevision=data.inventory?.checked_unix_s;el('#model-select').innerHTML=models().map(m=>`<option value="${safe(m.id)}">${safe(prettyName(m))} · ${when(m.completed_unix_s)}</option>`).join('');if(!models().some(m=>m.id===chosen))chosen=(models().find(m=>m.current)??models()[0])?.id;renderAll();}
      else {renderTop();renderTrainingRun();renderDiagnostics();renderFreshEvaluation();renderCorrector();renderMotionScenes();if(data.inventory){renderIntegrity();renderData();}}
    }catch(error){el('#research-dot').classList.add('warning');el('#research-sync').textContent='研究快照暂不可用';el('#research-notice').hidden=false;el('#research-notice').textContent='研究接口暂不可用，保留上次显示的快照。'+String(error.message);}
    finally{busy=false;}
  }
  function selectModel(id){chosen=id;renderModel();renderData();}
  el('#model-select').addEventListener('change',e=>selectModel(e.target.value));
  el('#partition-select').addEventListener('change',()=>renderModel());
  el('#model-search').addEventListener('input',renderRegistry);
  el('#volume-kind').addEventListener('change',renderVolumes);
  el('#diagnostic-hero').addEventListener('change',renderDiagnostics);
  el('#motion-objective-model').addEventListener('change',renderMotionScenes);
  el('#motion-objective-hero').addEventListener('change',renderMotionScenes);
  el('#model-registry').addEventListener('click',e=>{const r=e.target.closest('[data-model]');if(r)selectModel(r.dataset.model);});
  el('#model-registry').addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){const r=e.target.closest('[data-model]');if(r){e.preventDefault();selectModel(r.dataset.model);}}});
  el('#research-export').addEventListener('click',()=>{if(!data)return;const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json;charset=utf-8'}));const a=document.createElement('a');a.href=url;a.download='honor-research-'+new Date().toISOString().slice(0,10)+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),5000);});
  document.addEventListener('visibilitychange',()=>{if(!document.hidden)refresh();});
  refresh();setInterval(refresh,5000);
})();
