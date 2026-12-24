'use strict';
(() => {
 const panel=document.querySelector('.control-panel'),message=document.querySelector('#control-message');
 let token='',pending=false;
 const names={starting:'正在启动',stopping:'正在中止',stopped:'已中止 · 资源已释放',running:'链路运行中',error:'需要处理',existing_services:'已有工程服务'};
 const modes={spectator:'观战训练',five_bot:'五实例人机训练'};
 const roleNames={clash:'对抗路',jungle:'打野',mid:'中路',farm:'发育路',roam:'辅助'};
 const taskNames={clear_assigned_lane:'清理本路兵线',follow_assigned_wave:'跟随本路兵线',stage_assigned_lane:'前往本路己方防御点',hold_lane_frontier:'保持本路站位',defend_lane:'处理本路近身威胁',bounded_support_after_clear:'清线后短程支援',farm_own_jungle:'清理己方半区野怪',wait_jungle_spawn:'等待可读取的己方野怪',bounded_jungle_engagement:'安全范围内抓人',escort_carry:'跟随发育路保护',peel_for_carry:'处理威胁射手的敌人',wait_carry_identity:'等待射手身份恢复',hold_carry_tower_boundary:'停在敌塔危险区外',wait_assigned_lane_evidence:'等待本路位置证据',disengage:'撤离与保命',jungle_disengage:'打野撤离',wait_health:'等待有效血量'};
 const reasonNames={enemy_wave_in_assigned_lane:'本路有敌方兵线',observed_friendly_wave_on_assigned_lane:'跟随当前可见的本路己方兵线',observed_allied_lane_structure:'前往可见的本路己方防御点',recent_same_match_observed_wave_position:'保持最近确认过的兵线位置',nearby_lane_threat_not_global_chase:'处理本路附近威胁',lane_clear_nearby_ally_supported_opportunity:'本路线已清，附近队友有支援机会',observed_own_half_neutral_only:'优先本方半区已读取到的野怪',no_readable_own_jungle_resource:'暂无有效己方野怪',enemy_threatens_fixed_farming_role:'敌人靠近发育路队友',follow_fixed_farming_role_without_taking_neutrals:'围绕固定发育路队友保护',farming_role_missing_or_ambiguous:'发育路身份暂不可用',carry_inside_enemy_tower_exclusion:'队友进入敌塔危险区，停止跟进',low_health_or_observed_local_disadvantage:'血量不足或附近人数不利',no_observed_lane_wave_or_allied_structure:'等待确认本路兵线与防御位置'};
 const dutyList=document.createElement('div');dutyList.className='role-duty-list';dutyList.hidden=true;panel.append(dutyList);
 async function refresh(){
  try{
   const res=await fetch('/api/control',{cache:'no-store'});if(!res.ok)throw Error('控制服务暂不可用');const value=await res.json();token=value.token;
   document.querySelector('#control-state').textContent=(names[value.state]??value.state)+(value.mode&&value.state==='running'?' · '+modes[value.mode]:'');
   message.textContent=value.message??'两种模式互斥。中止退出工程后台进程，保留网页和历史记录。';
   message.classList.toggle('control-error',value.state==='error');
   panel.querySelectorAll('[data-pipeline]').forEach(b=>{b.disabled=pending||value.busy;b.classList.toggle('mode-active',value.state==='running'&&value.mode===b.dataset.pipeline);});
   document.querySelector('#control-workers').textContent=`工程后台进程 ${value.workers.length} 个 · 模拟器始终由你操作`+(value.forced_pids?.length?` · ${value.forced_pids.length} 个进程超时后已退出，未完成批次保留旧模型`:'');
   dutyList.replaceChildren();const duties=value.role_duties??{};dutyList.hidden=!Object.keys(duties).length;
   for(const slot of ['clash','jungle','mid','farm','roam']){
    const row=duties[slot];if(!row)continue;const item=document.createElement('div'),title=document.createElement('strong'),detail=document.createElement('span');
    title.textContent=roleNames[slot];detail.textContent=row.fresh===false?'状态已过期，等待新数据':(row.task?(taskNames[row.task]??'等待职责决策'):'计划：'+(taskNames[row.assigned?.task]??'等待职责决策'))+(reasonNames[row.assigned?.basis]?' · '+reasonNames[row.assigned.basis]:'');
    if(row.fresh!==false&&row.position_health?.status==='blocked_incomplete_positions'){
     const camps=row.position_health.camps??{};
     detail.textContent='坐标读取不完整，操作与在线学习已暂停 · '+[1,2].map(c=>`阵营${c} ${camps[c]?.readable??0}/${camps[c]?.observed??0}人可读`).join(' · ');
    }
    item.append(title,detail);dutyList.append(item);
   }
  }catch(error){message.textContent=error.message;message.classList.add('control-error');}
 }
 panel.addEventListener('click',async e=>{
  const button=e.target.closest('[data-pipeline]');if(!button||pending)return;
  pending=true;panel.querySelectorAll('button').forEach(b=>b.disabled=true);message.textContent=button.dataset.pipeline==='stop'?'正在保存记录并释放资源…':'正在检查模拟器与链路配置…';
  try{
   if(!token)await refresh();
   const response=await fetch('/api/control',{method:'POST',headers:{'Content-Type':'application/json','X-Honor-Control-Token':token},body:JSON.stringify({action:button.dataset.pipeline})});
   if(!response.ok){let error=await response.json();throw Error(error.error??'操作未完成');}
  }catch(error){message.textContent=error.message;}
  finally{pending=false;await refresh();}
 });
 refresh();setInterval(()=>{if(!document.hidden)refresh();},2000);
})();
