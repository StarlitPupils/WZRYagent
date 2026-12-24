// DOM-only verification of the role status panel; no browser or game actions.
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const source=fs.readFileSync('sites/hero-training-dashboard/dist/control.js','utf8');
const element=()=>({textContent:'',hidden:false,children:[],classList:{toggle() {},add() {}},
 append(...nodes){this.children.push(...nodes)},replaceChildren(){this.children=[]},querySelectorAll(){return []},addEventListener(){}});
async function check(value){
 const panel=element(),nodes=new Map([['.control-panel',panel],['#control-message',element()],['#control-state',element()],['#control-workers',element()]]);
 const document={hidden:false,querySelector:key=>nodes.get(key),createElement:element};
 vm.runInNewContext(source,{document,fetch:async()=>({ok:true,json:async()=>value}),setInterval(){}});
 await new Promise(resolve=>setImmediate(resolve));
 return panel.children[0];
}
(async()=>{
 const base={state:'running',mode:'five_bot',workers:[],role_duties:{mid:{fresh:true,task:'clear_assigned_lane',assigned:{basis:'enemy_wave_in_assigned_lane'}}}};
 let panel=await check(base);assert.equal(panel.hidden,false);assert.equal(panel.children[0].children[0].textContent,'中路');
 assert(panel.children[0].children[1].textContent.includes('清理本路兵线'));assert(panel.children[0].children[1].textContent.includes('本路有敌方兵线'));
 base.role_duties.mid.fresh=false;panel=await check(base);assert(panel.children[0].children[1].textContent.includes('状态已过期'));
 base.role_duties.mid={fresh:true,assigned:{task:'escort_carry'}};panel=await check(base);assert(panel.children[0].children[1].textContent.startsWith('计划：'));
 base.role_duties.mid.position_health={status:'blocked_incomplete_positions',camps:{1:{readable:5,observed:5},2:{readable:4,observed:5}}};
 panel=await check(base);assert(panel.children[0].children[1].textContent.includes('操作与在线学习已暂停'));assert(panel.children[0].children[1].textContent.includes('4/5'));
 panel=await check({state:'stopped',workers:[]});assert.equal(panel.hidden,true);
 process.stdout.write(JSON.stringify({schema:'role-duty-panel-check-v1',checks:5,passed:true})+'\n');
})().catch(error=>{process.stderr.write(String(error));process.exitCode=1});
