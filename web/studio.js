"use strict";
const el=id=>document.getElementById(id);
const pages=["library","builder","runs","observer","models"];
const modules={experiment:"Experiment · 实验",agent:"Agent · 个体",model:"Model · 模型",memory:"Memory · 记忆",action:"Action · 行动",environment:"Environment · 环境",observer:"Observer · 观测"};
const labels={ready:"已就绪",running:"运行中",paused:"已暂停",complete:"已完成",terminated:"已终止"};
const eventLabels={created:"创建运行",preflight:"模型预检",running:"开始调度",request:"模型请求",response:"模型响应",parsed:"行动解析",action:"执行行动",attempt_end:"轮次结算",work_update:"W 信息反馈",incomplete_reasoning:"未完成思考",uncertain_closed:"处置未知响应",agent_skipped:"跳过已结束个体",backend_error:"后端错误"};
const sourceLabels={component_default:"组件默认",experiment_shared:"实验共享",experiment_default:"继承实验默认"};
const pretty=value=>JSON.stringify(value,null,2);
const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
const copy=value=>structuredClone(value);
const owns=(obj,key)=>Object.hasOwn(obj,key);
let token="", records, schema, catalog, definitions, draft, preset=null, compiled=null, agentIndex=0;
let librarySelection="";
let listed=[], job={}, chosenRun="", pageData=null, after=0, eventId=null, lastDetail=null;
let selectedAttempt=null, attemptLoad=0, shownAttempt="", rawEvents=[];
const observerRequests=new Set();
const runRows=new Map();
const exportsByButton={"export-replay":"replay","export-behavior":"behavior","export-report":"json",
 "export-events":"jsonl","export-archive":"zip"};
let selectedRoute="", routeDraft=null, routes={}, legacyProbe=null, polling=false;

function node(tag, text, className){
 const item=document.createElement(tag);
 if(text!==undefined)item.textContent=text;
 if(className)item.className=className;
 return item;
}
function option(label,value){return new Option(label,value)}
function button(text,action,disabled=false){
 const b=node("button",text); b.type="button"; b.disabled=disabled; b.onclick=()=>perform(action); return b;
}
function pre(data){return node("pre",typeof data==="string"?data:pretty(data??null))}
function details(title,content,open=false){
 const part=node("details");part.open=open;part.append(node("summary",title),content);return part;
}
function table(headers,rows){
 const outer=node("div",undefined,"table-wrap"),t=node("table"),head=t.createTHead().insertRow();
 for(const text of headers){const th=node("th",text);th.scope="col";head.append(th)}
 const body=t.createTBody();
 for(const row of rows){const tr=body.insertRow();for(const value of row){const td=tr.insertCell();if(value instanceof Node)td.append(value);else td.textContent=value??"—"}}
 outer.append(t);return outer;
}
function notice(message="",error=false){
 const target=el("notice");target.textContent=message;target.hidden=!message;target.dataset.error=error;
}
async function perform(fn){try{return await fn()}catch(error){notice(error.message,true)}}
async function api(path,body){
 const args=body===undefined?{}:{method:"POST",headers:{"Content-Type":"application/json","X-Lab-Key":token},body:JSON.stringify(body)};
 const response=await fetch(path,args);
 const data=await response.json();
 if(!response.ok)throw Error(data.diagnostics?.map(e=>e.path+" · "+e.message).join("；")||data.error||"请求失败");
 return data;
}
function nav(){
 const page=location.hash.slice(1);
 return pages.includes(page)?page:"builder";
}
function go(page){location.hash=page;openPage()}
function openPage(){
 const page=nav();
 for(const id of pages)el(id).hidden=id!==page;
 for(const link of document.querySelectorAll("nav a"))link.setAttribute("aria-current",link.dataset.page===page?"page":"false");
 if(!definitions)return;
 if(page==="runs"||page==="observer")perform(refreshRuns);
 if(page==="models"){
  if(!el("runtime-frame").getAttribute("src"))el("runtime-frame").src="/model-controls";
  perform(async()=>{await refreshModels();renderRoute()});
 }
}
function compactSource(source){return sourceLabels[source]||source||"—"}
function configDefinition(c){
 const fields=Object.entries(c.parameters).map(([key,p])=>[key,p.description,p.kind,p.required?"必填":pretty(p.default),[
  p.nullable?"允许 null":"",p.choices.length?p.choices.join(" / "):"",p.minimum!==null?"≥ "+p.minimum:"",
  p.maximum!==null?"≤ "+p.maximum:""].filter(Boolean).join(" · ")]);
 const wrap=node("div");
 wrap.append(node("p",c.id+" · 版本 "+c.version+" · "+({agent:"个体",experiment:"全局",environment:"环境共享"}[c.scope]||c.scope)),
  node("p","依赖 "+(c.requires.join("、")||"—")+" · 提供 "+(c.provides.join("、")||"—")+" · 互斥 "+([c.group,...c.conflicts].filter(Boolean).join("、")||"—")),
  node("p","运行绑定 "+(catalog.implementations[c.id]?.status||"—")+" · "+(catalog.implementations[c.id]?.entry||"—")));
 if(fields.length)wrap.append(table(["参数","用途","类型","默认","限制"],fields));
 if(Object.keys(c.arguments).length)wrap.append(details("行动调用参数",pre(c.arguments)));
 if(Object.keys(c.traits).length)wrap.append(details("补充能力与限制",pre(c.traits)));
 return wrap;
}
function showLibraryComponent(component){
 librarySelection=component?.id||"";
 const box=el("library-detail");
 box.replaceChildren();
 if(component)box.append(node("h3",component.description),configDefinition(component));
 else box.append(node("p","选择组件查看参数、依赖和运行绑定","muted"));
 box.scrollTop=0;
 for(const entry of el("library-list").querySelectorAll("button")){
  entry.setAttribute("aria-pressed",String(entry.dataset.componentId===librarySelection));
 }
}
function renderLibrary(){
 if(!catalog)return;
 const chosen=el("library-module").value, query=el("library-search").value.trim().toLowerCase();
 const box=el("library-list");box.replaceChildren();box.scrollTop=0;
 let selected=null;
 for(const group of catalog.modules){
  if(chosen&&group.id!==chosen)continue;
  const entries=group.components.filter(c=>(c.id+" "+c.description).toLowerCase().includes(query));
  if(!entries.length)continue;
  const section=node("section");section.append(node("h3",modules[group.id]));
  for(const component of entries){
   const entry=button(component.description,()=>showLibraryComponent(component));
   entry.className="library-entry";
   entry.dataset.componentId=component.id;
   entry.append(node("code",component.id));
   if(component.id===librarySelection)selected=component;
   section.append(entry);
  }
  box.append(section);
 }
 if(!box.children.length)box.append(node("p","没有匹配组件"));
 showLibraryComponent(selected);
}
function blank(){return {schema_version:schema.schema_version,preset_id:"new-experiment",shared:{},defaults:{},agents:[{id:"A",components:{}}]}}
function setDraft(spec,ref=null){
 draft=copy(spec);preset=ref;agentIndex=0;compiled=null;renderBuilder();
}
function markEdited(){
 compiled=null;el("compile-message").textContent="草稿待编译";el("compile-message").dataset.error=false;
 el("start-v2").disabled=true;el("matrix").replaceChildren();el("effective").replaceChildren();
}
function selectField(key,p,init,effect){
 let input;
 if(p.kind==="bool"||p.choices.length){
  input=node("select");
  if(p.nullable)input.add(option("空值","null"));
  for(const v of (p.kind==="bool"?[true,false]:p.choices))input.add(option(String(v),JSON.stringify(v)));
  input.value=JSON.stringify(init);
 }else{
  input=node(p.kind==="object"||p.kind==="list"||key==="task"||key==="private"?"textarea":"input");
  if(input.tagName==="TEXTAREA")input.rows=key==="task"?3:2;
  if(input.tagName==="INPUT"&&(p.kind==="number"||p.kind==="int")){
   input.type="number";input.step=p.kind==="int"?"1":"any";
   if(p.minimum!==null)input.min=p.minimum;
   if(p.maximum!==null)input.max=p.maximum;
  }
  input.value=init===undefined||init===null?"":typeof init==="object"?pretty(init):String(init);
 }
 input.onchange=()=>perform(()=>{
  let value;
  if(input.tagName==="SELECT")value=JSON.parse(input.value);
  else if(p.nullable&&!input.value.length)value=null;
  else if(p.kind==="int"||p.kind==="number"){
   if(!input.value||!input.checkValidity()||!Number.isFinite(input.valueAsNumber)){
    effect(input.value);throw Error(key+" 需要合法数值");
   }
   value=input.valueAsNumber;
  }else if(p.kind==="object"||p.kind==="list"){
   try{value=JSON.parse(input.value)}catch{effect(input.value);throw Error(key+" 需要有效 JSON")}
  }else value=input.value;
  effect(value);
 });
 return input;
}
function editComponent(box,c,base,scopeMap,scope){
 const current=scopeMap[c.id], parent=base[c.id];
 const removed=current===null;
 const disposition=removed?"已移除":current===undefined?"继承":parent===undefined?"显式选用":"逐项覆盖";
 const part=node("details",undefined,"component");
 const summary=node("summary",c.description+" · "+c.id);
 summary.append(node("small",disposition,"tag"));part.append(summary);
 const bar=node("div",undefined,"controls-inline");
 const changing=fn=>{fn();markEdited();renderBuilder()};
 if(scope==="agent"&&parent!==undefined){
  if(current!==undefined)bar.append(button("恢复继承",()=>changing(()=>delete scopeMap[c.id])));
  if(!removed)bar.append(button("移除继承组件",()=>changing(()=>{scopeMap[c.id]=null})));
 }else bar.append(button("删除组件",()=>changing(()=>delete scopeMap[c.id])));
 part.append(bar);
 if(!removed){
  const grid=node("div",undefined,"params");
  for(const [key,p] of Object.entries(c.parameters)){
   const explicit=owns(current||{},key), inherited=owns(parent||{},key);
   const label=node("label",p.description+" · "+key);
   const init=explicit?current[key]:inherited?parent[key]:p.default;
   const profileChoices=key==="profile"&&c.group==="model"
    ? schema.model_profiles.filter(x=>"model."+x.backend===c.id).map(x=>x.id):[];
   if(profileChoices.length&&typeof init==="string"&&!profileChoices.includes(init))profileChoices.push(init);
   const rendered=profileChoices.length?{...p,choices:profileChoices}:p;
   const input=selectField(key,rendered,init,value=>{
    scopeMap[c.id]??={};scopeMap[c.id][key]=value;markEdited();
    marker.textContent="显式值";
    clear.disabled=false;
   });
   const marker=node("small",explicit?"显式值":inherited?"继承："+JSON.stringify(init):p.required?"必填，可由路由提供":"默认："+JSON.stringify(init),"param-note");
   const clear=button("清除此值",()=>changing(()=>delete scopeMap[c.id][key]),!explicit);
   label.append(input,marker);
   const field=node("div");field.append(label,clear);grid.append(field);
  }
  part.append(grid);
 }
 box.append(part);
}
function componentEditor(id,map,base,scopes,scope){
 const box=el(id);box.replaceChildren();
 const picker=node("select");picker.setAttribute("aria-label","可添加的组件");picker.add(option("选择要添加的组件",""));
 for(const group of catalog.modules){
  const ops=node("optgroup");ops.label=modules[group.id];
  for(const c of group.components)if(scopes.includes(c.scope)&&!owns(map,c.id)&&!owns(base,c.id))ops.append(option(c.id+" · "+c.description,c.id));
  if(ops.children.length)picker.append(ops);
 }
 const bar=node("div",undefined,"tools");
 bar.append(picker,button("添加组件",()=>{
  if(!picker.value)return;
  const name=picker.value;map[name]={};markEdited();renderBuilder();
  const added=[...el(id).querySelectorAll("details.component")].find(d=>d.firstChild.textContent.includes(name));
  if(added)added.open=true;
 }));
 box.append(bar);
 const list=[...new Set([...Object.keys(base),...Object.keys(map)])];
 for(const key of list){
  const c=definitions[key];
  if(c)editComponent(box,c,base,map,scope);
  else box.append(node("p","未知组件 "+key),button("移除未知项",()=>{delete map[key];markEdited();renderBuilder()}));
 }
}
function pickerOptions(){
 const pick=el("preset-picker");pick.replaceChildren(option("选择预设",""));
 for(const [i,spec] of records.examples.entries())pick.add(option("示例 · "+spec.preset_id,"x"+i));
 for(const entry of records.saved)pick.add(option(entry.spec.preset_id+" · r"+entry.revision,entry.id));
 pick.value=preset?.id||"";
}
function renderBuilder(){
 if(!draft)return;
 el("preset-id").value=draft.preset_id;
 el("revision").textContent=preset?"已保存修订 r"+preset.revision:"未保存草稿";
 pickerOptions();
 componentEditor("shared-components",draft.shared,{},["experiment","environment"],"shared");
 componentEditor("default-components",draft.defaults,{},["agent"],"default");
 const agents=el("agent-picker");agents.replaceChildren(...draft.agents.map((a,i)=>option(a.id,String(i))));
 agents.value=String(agentIndex);
 const actor=draft.agents[agentIndex];
 if(actor){
  componentEditor("agent-components",actor.components,draft.defaults,["agent"],"agent");
  const label=node("label","Agent 标识"), input=node("input");input.value=actor.id;input.maxLength=64;
  input.onchange=()=>{actor.id=input.value;markEdited();renderBuilder()};
  label.append(input);el("agent-components").prepend(label);
 }else el("agent-components").replaceChildren();
 el("remove-agent").disabled=draft.agents.length<2;
 el("start-v2").disabled=!compiled;
}
function renderEffective(result,host){
 const wrap=node("div");
 for(const [name,components] of [["共享作用域",result.shared],...result.agents.map(a=>["Agent "+a.id,a.components])]){
  const rows=[];
  for(const [key,val] of Object.entries(components)){
   if(!Object.keys(val.parameters).length)rows.push([key,"—","—",compactSource(val.selected_by),"v"+val.version]);
   for(const [p,v] of Object.entries(val.parameters))rows.push([key,p,JSON.stringify(v),compactSource(val.sources[p]),"v"+val.version]);
   for(const [p,source] of Object.entries(val.sources))if(p.startsWith("sampling."))rows.push([key,p,JSON.stringify(val.parameters.sampling[p.split(".")[1]]),compactSource(source),"v"+val.version]);
  }
  wrap.append(details(name,table(["组件","参数","实际值","来源","版本"],rows)));
 }
 wrap.append(details("完整有效配置 JSON",pre(result)));
 host.replaceChildren(wrap);
}
function renderCompiled(){
 const actors=compiled.agents;
 const keys=[...new Set(actors.flatMap(a=>[...Object.keys(a.components),...Object.keys(a.removed_components)]))];
 el("matrix").replaceChildren(node("h3","Agent 能力对照"),
  table(["组件",...actors.map(a=>a.id)],keys.map(k=>[k,...actors.map(a=>{
   if(a.removed_components[k])return "已移除";
   const c=a.components[k];if(!c)return "未选用";
   const explicit=Object.values(c.sources).some(s=>s.startsWith("agent_override."));
   const selected=compactSource(c.selected_by);
   const info=definitions[k].module==="model"?c.parameters.model:
    definitions[k].module==="memory"&&owns(c.parameters,"rounds")?c.parameters.rounds+" 轮":"";
   return [selected,explicit&&c.selected_by==="experiment_default"?"有显式覆盖":"",info].filter(Boolean).join(" · ");
  })])));
 renderEffective(compiled,el("effective"));
}
async function compileDraft(){
 const marker=el("compile-message"), input=copy(draft);
 try{
  const result=await api("/api/compile-config",{format:"v2",spec:input});
  if(!same(input,draft))return;
  compiled=result;marker.textContent="编译通过 · 有效配置已展开";marker.dataset.error=false;
  el("start-v2").disabled=false;renderCompiled();
 }catch(error){if(same(input,draft)){
  compiled=null;el("start-v2").disabled=true;marker.dataset.error=true;marker.textContent=error.message;
  el("matrix").replaceChildren();el("effective").replaceChildren();
 }}
}
function download(value,filename){
 const url=URL.createObjectURL(new Blob([pretty(value)],{type:"application/json;charset=utf-8"}));
 const link=node("a");link.href=url;link.download=filename;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
el("preset-picker").onchange=()=>perform(()=>{
 const id=el("preset-picker").value;if(!id)return;
 const saved=records.saved.find(p=>p.id===id);
 setDraft(saved?saved.spec:records.examples[Number(id.slice(1))],saved||null);notice("");
});
el("new-preset").onclick=()=>{setDraft(blank());notice("")};
el("copy-preset").onclick=()=>{const spec=copy(draft);spec.preset_id=spec.preset_id.slice(0,59)+"-copy";setDraft(spec)};
el("preset-id").onchange=e=>{draft.preset_id=e.target.value;markEdited()};
el("agent-picker").onchange=e=>{agentIndex=Number(e.target.value);renderBuilder()};
el("add-agent").onclick=()=>{
 let n=1;while(draft.agents.some(a=>a.id==="Agent-"+n))n++;
 draft.agents.push({id:"Agent-"+n,components:{}});agentIndex=draft.agents.length-1;markEdited();renderBuilder();
};
el("remove-agent").onclick=()=>{
 if(draft.agents.length<2)return;
 draft.agents.splice(agentIndex,1);agentIndex=Math.min(agentIndex,draft.agents.length-1);markEdited();renderBuilder();
};
el("import-preset").onchange=e=>perform(async()=>{
 const file=e.target.files[0];if(!file)return;
 e.target.value="";let data=JSON.parse(await file.text());
 if(data.format==="legacy"||data.condition){
  const result=await api("/api/compile-config",data.format?data:{format:"legacy",spec:data});
  data=result.converted_preset;
  notice(result.compatibility_warnings.map(x=>x.message).join("；")||"已转换为新版草稿");
 }else if(data.format==="v2")data=data.spec;
 if(data.schema_version!==schema.schema_version||!data.shared||!data.defaults||!Array.isArray(data.agents)||
    !data.agents.every(a=>a&&typeof a.id==="string"&&a.components))throw Error("导入文件缺少新版预设结构");
 setDraft(data);
});
el("export-preset").onclick=()=>download(draft,(draft.preset_id||"preset")+".json");
el("save-preset").onclick=()=>perform(async()=>{
 const snapshot=copy(draft), result=await api("/api/v2/presets",{id:preset?.id,revision:preset?.revision,spec:snapshot});
 records=await api("/api/v2/presets");
 if(same(draft,snapshot)){preset=result;renderBuilder()}
 notice("已保存修订 r"+result.revision);
});
el("compile").onclick=()=>perform(compileDraft);
el("start-v2").onclick=()=>perform(async()=>{
 if(!compiled)throw Error("请先编译草稿");
 const ref=preset&&same(preset.spec,draft)?{id:preset.id,revision:preset.revision}:undefined;
 const started=await api("/api/v2/start",{spec:draft,preset_ref:ref,expected_fingerprint:compiled.fingerprint});
 chooseObservedRun(started.id);el("run-snapshot").replaceChildren();notice("正在创建运行");go("runs");
});

function runButtons(){
 const selected=listed.find(row=>row.id===chosenRun);
 el("run-controls").hidden=!selected;
 if(!selected)return;
 const active=job.active&&job.kind!=="probe"&&job.id===selected.id;
 const ended=["complete","terminated"].includes(selected.status);
 const description=selected.preset_id+" · "+selected.id+" · "+(selected.reason||labels[selected.status]);
 if(el("run-label").textContent!==description)el("run-label").textContent=description;
 el("pause-run").disabled=!active;
 el("resume-run").disabled=Boolean(job.active||ended||selected.uncertain);
 el("resolve-run").disabled=Boolean(job.active||ended||!selected.uncertain);
 el("terminate-run").disabled=Boolean(ended||job.active&&!active);
}
async function selectRun(id,observe=false){
 chooseObservedRun(id);runButtons();renderRunList();
 el("run-snapshot").replaceChildren();
 if(observe){go("observer");return}
 const data=await api("/api/v2/run?id="+encodeURIComponent(id)+"&limit=1");
 if(chosenRun===id)renderEffective(data.effective,el("run-snapshot"));
}
function renderRunList(){
 const host=el("run-list");
 if(!listed.length){
  if(host.querySelector("table")||!host.firstChild)host.replaceChildren(node("p","尚无新版运行。请在实验配置页编译并启动。"));
  runRows.clear();
  return;
 }
 let body=host.querySelector("tbody");
 if(!body){
  host.replaceChildren(table(["预设","状态","完成轮次","调用","版本","模型路由","操作"],[]));
  body=host.querySelector("tbody");
 }
 const activeIds=new Set(listed.map(run=>run.id));
 for(const [id,row] of runRows){
  if(!activeIds.has(id)){row.remove();runRows.delete(id)}
 }
 listed.forEach((run,index)=>{
  let row=runRows.get(run.id);
  if(!row){
   row=node("tr");
   for(let i=0;i<7;i++)row.insertCell();
   row.cells[6].append(button("查看",()=>selectRun(run.id)));
   runRows.set(run.id,row);
  }
  const teams=new Map();
  for(const route of run.model_roles){
   const name=(route.profile||route.model)+" ("+route.backend+")";
   if(!teams.has(name))teams.set(name,[]);
   teams.get(name).push(route.agent);
  }
  const fields=[run.preset_id,labels[run.status]||run.status,run.global_rounds+" / "+run.rounds,String(run.count),
   "配置 v"+run.schema_version+" · 组件 v"+run.catalog_version+(run.preset_revision?" · r"+run.preset_revision.revision:""),
   [...teams].map(([route,agents])=>agents.join("、")+" · "+route).join("；")];
  fields.forEach((value,i)=>{if(row.cells[i].textContent!==value)row.cells[i].textContent=value});
  const control=row.cells[6].firstChild, selected=run.id===chosenRun;
  const caption=selected?"已选中":"查看";
  if(control.textContent!==caption)control.textContent=caption;
  if(body.rows[index]!==row)body.insertBefore(row,body.rows[index]??null);
 });
}
async function refreshRuns(){
 if(polling)return;
 polling=true;
 try{
  const data=await api("/api/v2/runs");
  job=data.job;listed=data.runs;
  const status=job.message?(job.active?"处理中 · ":"")+(labels[job.message]||job.message):"";
  if(el("job-status").textContent!==status)el("job-status").textContent=status;
  if(nav()==="runs")renderRunList();
  runButtons();
  if(nav()==="observer"){
   const pick=el("observe-picker");
   const options=[option("选择运行",""),...listed.map(row=>option(row.preset_id+" · "+row.id.slice(0,8),row.id))];
   if(options.length!==pick.options.length||options.some((option,i)=>
    option.value!==pick.options[i].value||option.text!==pick.options[i].text))pick.replaceChildren(...options);
   if(pick.value!==chosenRun)pick.value=chosenRun;
   await refreshObserver();
  }
  if(nav()==="runs"&&chosenRun&&listed.some(row=>row.id===chosenRun)&&!el("run-snapshot").children.length){
   const id=chosenRun, snapshot=await api("/api/v2/run?id="+encodeURIComponent(id)+"&limit=1");
   if(chosenRun===id)renderEffective(snapshot.effective,el("run-snapshot"));
  }
 }finally{polling=false}
}
el("refresh-runs").onclick=()=>perform(refreshRuns);
for(const verb of ["pause","resume","resolve","terminate"]){
 el(verb+"-run").onclick=()=>perform(async()=>{
  if(["resolve","terminate"].includes(verb)&&!confirm(verb==="terminate"?"终止所选运行？":"将未知响应标为已处置并继续？"))return;
  await api("/api/v2/"+verb,{id:chosenRun});notice("运行控制请求已发送");await refreshRuns();
 });
}
el("observe-run").onclick=()=>go("observer");
el("observe-picker").onchange=e=>perform(async()=>{
 chooseObservedRun(e.target.value);
 await refreshObserver();
});
function chooseObservedRun(id){
 chosenRun=id;after=0;pageData=null;lastDetail=null;eventId=null;selectedAttempt=null;
 attemptLoad++;shownAttempt="";
 el("raw-records").open=false;
 renderAttempt([]);
 showRawEvents([]);
}
function eventName(kind){return eventLabels[kind]||labels[kind]||kind}
function attemptStatus(records){
 const end=records.find(e=>e.kind==="attempt_end");
 if(end?.retry_scheduled)return "本次未计轮 · 将重试";
 if(end?.round_completed)return "已计入本轮";
 if(end)return "已结束 · 未计轮";
 if(records.some(e=>e.kind==="incomplete_reasoning"))return "思考超出长度 · 同轮续接";
 if(records.some(e=>e.kind==="work_update"))return "已取得反馈 · 同轮继续";
 if(records.some(e=>e.kind==="backend_error"))return "模型服务报错";
 if(records.some(e=>e.kind==="uncertain_closed"))return "响应未确认 · 已处置";
 const paused=records.find(e=>e.kind==="paused"||e.kind==="terminated");
 if(paused)return eventName(paused.kind);
 if(records.some(e=>e.kind==="parsed"||e.kind==="action"))return "已收到回复 · 处理中";
 if(records.some(e=>e.kind==="response"))return "已收到回复";
 return "等待模型回复";
}
function attemptLabel(event){
 const step=event.cognitive_step>1?" · 步骤 "+event.cognitive_step:"";
 return "Agent "+event.actor+" · 第 "+event.turn+" 轮"+step+" · 尝试 #"+event.attempt_id;
}
const actionNames={list:"查看目录",read:"读取文件",write:"写入文件",append:"追加文件",mkdir:"新建目录",
 rename:"重命名",move:"移动",copy:"复制",delete:"删除",wait:"等待",recall:"检索记忆",
 OBSERVE:"查看环境",READ:"读取公共文本",WRITE:"写入公共文本",TAKE:"获取资源",DROP:"放置资源",
 WAIT:"等待",FINISH:"结束任务",invalid:"无有效行动"};
function actionLabel(action){
 if(!action)return "缺少行动参数";
 const target=[action.path,action.to,action.resource_id].filter(Boolean).join(" → ");
 return (actionNames[action.action]||action.action||"未知行动")+(target?" · "+target:"");
}
function promptBlocks(request){
 const messages=request?.request?.messages??[], blocks=[];
 const display=(message,index)=>{
  const section=node("div"), role={system:"系统",user:"输入",assistant:"历史回复",tool:"工具反馈"}[message.role]||message.role;
  section.append(node("small","消息 "+(index+1)+" · "+role,"muted"));
  const text=pre(message.content??"");text.className="message-text";section.append(text);
  if(message.thinking||message.reasoning_content)section.append(details("随消息传入的思考",pre(message.thinking??message.reasoning_content)));
  return section;
 };
 let cursor=0;
 for(const [label,[begin,end]] of Object.entries(request?.memory?.message_sections??{}).sort((a,b)=>a[1][0]-b[1][0])){
  if(end<=begin)continue;
  for(;cursor<begin&&cursor<messages.length;cursor++)blocks.push(display(messages[cursor],cursor));
  const section=node("div");
  for(;cursor<end&&cursor<messages.length;cursor++)section.append(display(messages[cursor],cursor));
  if(section.children.length)blocks.push(details(label,section,label==="固定指令"||label==="当前感知"));
 }
 for(;cursor<messages.length;cursor++)blocks.push(display(messages[cursor],cursor));
 return blocks;
}
function actionBlocks(records, request, response){
 const parsed=records.find(e=>e.kind==="parsed"), results=records.filter(e=>e.kind==="action");
 const byIndex=new Map(results.map(e=>[e.index??e.result.index-1,e.result]));
 const actions=parsed?.actions??results.map(e=>e.result.request);
 if(!actions.length){
  const error=parsed?.error||records.find(e=>e.kind==="attempt_end"||e.kind==="backend_error")?.error;
  const pause=records.find(e=>e.kind==="paused"||e.kind==="terminated");
  const text=error?"本次未执行行动。原因 · "+error:parsed?.actions?.length===0?"模型选择空行动，本次环境无变化。":
   records.some(e=>e.kind==="incomplete_reasoning")?"思考因生成长度上限中断，本次未执行行动。":
   pause?.reason?"当前运行"+eventName(pause.kind)+" · "+pause.reason:
   response?"尚无执行记录。":request?"等待模型回复与解析。":"选择一次尝试查看执行结果。";
  return [node("p",text,"muted")];
 }
 return actions.map((action,index)=>{
  const result=byIndex.get(index), row=node("div",undefined,"action-row");
  const status={success:"执行成功",ok:"执行成功",failed:"执行失败",skipped:"已跳过",
   not_executed:"未执行"}[result?.execution_status??result?.status]??"尚无执行记录";
  const validation=result?.validation_status==="failed"?"参数未通过 · ":"";
  row.append(node("strong",(index+1)+". "+actionLabel(action)+" · "+validation+status));
  if(result?.error)row.append(node("p",result.error));
  const value=result?.return_value??(!result?.error?result?.feedback:null);
  if(value!==undefined&&value!==null)row.append(node("p","实际返回"),pre(value));
  for(const change of result?.changes??[]){
   row.append(node("p",({created:"创建",modified:"修改",deleted:"删除"}[change.type]??change.type)+" · "+change.path));
  }
  row.append(details("查看行动参数",pre(action)));
  return row;
 });
}
function renderAttempt(records,keepPosition=false){
 const request=records.find(e=>e.kind==="request"), response=records.find(e=>e.kind==="response");
 const first=request??records[0], raw=response?.raw, message=raw?.message;
 const text=first?[attemptLabel(first),attemptStatus(records),request?.request?.model].filter(Boolean).join(" · "):
  (chosenRun?"等待首次模型请求":"选择一个运行开始查看");
 el("attempt-title").textContent=text;
 el("follow-attempt").disabled=selectedAttempt===null;
 el("follow-attempt").textContent=selectedAttempt===null?"正在跟随最新尝试":"跟随最新尝试";
 const prompts=promptBlocks(request);
 const empty=message=>node("p",message,"muted");
 const clipped=raw?.done_reason==="length";
 const responseText=response?"模型未提供正文":"尚无已保存的模型回复";
 const thought=message?.thinking?pre(message.thinking):empty(response?"模型未提供思考文本":responseText);
 const output=message?.content?pre(message.content):empty(responseText);
 const contents={
  "attempt-prompt":prompts.length?prompts:[empty("尚无已保存的提示词")],
  "attempt-thinking":clipped?[empty("本次生成达到长度上限"),thought]:[thought],
  "attempt-output":[output],
  "attempt-actions":actionBlocks(records,request,response),
 };
 for(const [id,items] of Object.entries(contents)){
  const box=el(id), scrollTop=keepPosition?box.scrollTop:0;
  if(keepPosition){
   const opened=new Map([...box.querySelectorAll("details")].map(part=>[part.firstChild.textContent,part.open]));
   for(const part of items.filter(item=>item.tagName==="DETAILS")){
    if(opened.has(part.firstChild.textContent))part.open=opened.get(part.firstChild.textContent);
   }
  }
  box.replaceChildren(...items);box.scrollTop=scrollTop;
 }
}
function showRawEvents(records,sequence=null){
 rawEvents=records;
 const select=el("raw-event-picker");
 select.replaceChildren(option("选择原始事件",""),...records.map(e=>option("#"+e.seq+" · "+eventName(e.kind),String(e.seq))));
 select.value=sequence===null?"":String(sequence);
 const event=records.find(e=>String(e.seq)===select.value);
 el("event-detail").replaceChildren(event?detailSections(event):node("p","选择事件查看完整记录","muted"));
}
el("raw-event-picker").onchange=e=>{
 eventId=e.target.value?Number(e.target.value):null;
 const event=rawEvents.find(row=>row.seq===eventId);
 el("event-detail").replaceChildren(event?detailSections(event):node("p","选择事件查看完整记录","muted"));
};
async function refreshAttempt(){
 const run=chosenRun, id=selectedAttempt??pageData?.count, load=++attemptLoad, revision=pageData?.last_event;
 el("follow-attempt").disabled=selectedAttempt===null;
 el("follow-attempt").textContent=selectedAttempt===null?"正在跟随最新尝试":"跟随最新尝试";
 if(!run||!id||revision===undefined)return;
 const {events}=await api("/api/v2/attempt?id="+encodeURIComponent(run)+"&attempt="+id+"&through="+revision);
 if(load!==attemptLoad||run!==chosenRun)return;
 const signature=run+"/"+id+"/"+(events.at(-1)?.seq??0), sameAttempt=shownAttempt.startsWith(run+"/"+id+"/");
 if(signature!==shownAttempt){
  renderAttempt(events,sameAttempt);
  showRawEvents(events,sameAttempt?eventId:null);
  shownAttempt=signature;
 }
}
el("follow-attempt").onclick=()=>perform(async()=>{
 selectedAttempt=null;eventId=null;renderEvents();await refreshAttempt();
});
function detailSections(e){
 const wrap=node("div",undefined,"event-grid");
 wrap.append(node("p","#"+e.seq+" · "+(eventLabels[e.kind]||labels[e.kind]||e.kind)+" · "+(e.actor||"全局"),"event-meta"));
 const defined=(label,value,open=false)=>{if(value!==undefined&&value!==null)wrap.append(details(label,pre(value),open))};
 if(e.kind==="request"){
  defined("实际模型输入与请求参数",e.request,true);
  const manifest=e.memory;
  if(manifest?.message_sections&&e.request?.messages){
   const sections={};for(const [name,bounds] of Object.entries(manifest.message_sections))sections[name]=e.request.messages.slice(...bounds);
   defined("P / E / R / W / I · 上下文片段",sections);
  }
  defined("上下文组成、预算及裁减",manifest,true);
 }
 if(e.kind==="response"){
  defined("原始 Thinking",e.raw?.message?.thinking,true);
  defined("实际输出",e.raw?.message?.content,true);
  defined("结束原因",e.raw?.done_reason);
  defined("Token、推理耗时和后端详情",{inference:e.inference,elapsed_seconds:e.elapsed_seconds});
 }
 if(e.kind==="incomplete_reasoning")defined("生成截断和未完成思考",e.record,true);
 if(e.kind==="action"){
  defined("行动与反馈",e.result,true);
  if(e.result?.request?.action==="recall")defined("Recall 返回",e.result.return_value,true);
  defined("动作前后状态",{before:e.before,after:e.after,changes:e.changes});
 }
 if(e.kind==="work_update"||e.kind==="attempt_end")defined("工作记忆索引或轮次结果",
  {index_delta:e.index_delta,action_index:e.action_index,retry_scheduled:e.retry_scheduled,
   yielded:e.yielded,round_completed:e.round_completed,success:e.success,error:e.error},true);
 const raw=details("原始事件 JSON",pre(e));
 raw.className="event-raw";
 wrap.append(raw);
 return wrap;
}
function renderEvents(){
 const box=el("timeline"), scrollTop=box.scrollTop;box.replaceChildren();
 const byAttempt=el("timeline-mode").value==="attempts";
 el("event-kind-control").hidden=byAttempt;
 if(!pageData)return;
 const actor=el("event-agent").value, kind=el("event-kind").value;
 const rows=pageData.events.filter(e=>!actor||e.actor===actor);
 if(byAttempt){
  const groups=new Map();
  for(const event of rows){
   if(!event.attempt_id)continue;
   if(!groups.has(event.attempt_id))groups.set(event.attempt_id,[]);
   groups.get(event.attempt_id).push(event);
  }
  for(const [id,records] of groups){
   const item=button(attemptLabel(records[0]),async()=>{
    selectedAttempt=id;eventId=null;renderEvents();await refreshAttempt();
    if(selectedAttempt===id)el("attempt-inspector").scrollIntoView({block:"start"});
   });
   item.setAttribute("aria-current",String(id===(selectedAttempt??pageData.count)));
   const outcomes=records.filter(e=>e.kind==="action").map(e=>actionLabel(e.result?.request));
   item.append(node("small",[attemptStatus(records),...outcomes].join(" · ")));
   box.append(item);
  }
 }else{
  for(const event of rows){
   if(kind&&event.kind!==kind)continue;
   const item=button("#"+event.seq+" · "+eventName(event.kind),async()=>{
    if(event.attempt_id){
     selectedAttempt=event.attempt_id;await refreshAttempt();
     if(selectedAttempt!==event.attempt_id)return;
    }
    eventId=event.seq;
    showRawEvents(event.attempt_id&&rawEvents.some(row=>row.seq===event.seq)?rawEvents:[event],event.seq);
    el("raw-records").open=true;renderEvents();
    el("raw-records").scrollIntoView({block:"nearest"});
   });
   item.setAttribute("aria-current",String(eventId===event.seq));
   item.append(node("small",[event.actor,event.turn&&"第 "+event.turn+" 轮",event.result?.request&&actionLabel(event.result.request)].filter(Boolean).join(" · ")));
   box.append(item);
  }
 }
 if(!box.children.length)box.append(node("p",byAttempt?"本页没有匹配的尝试":"本页没有匹配事件"));
 box.scrollTop=scrollTop;
}
function renderWorld(world,keepPosition){
 const box=el("observer-world"), scrollTop=keepPosition?box.scrollTop:0;
 const open=new Set(keepPosition?[...box.querySelectorAll("details[open][data-entry]")].map(item=>item.dataset.entry):[]);
 const sections=[];
 for(const [area,tree] of Object.entries(world.files?.trees??{})){
  sections.push(node("h3",world.files.shared_workspace?"共享工作区":"工作区 · "+area));
  const paths=Object.keys(tree).sort();
  if(!paths.length)sections.push(node("p","目录为空","muted"));
  for(const path of paths){
   const content=tree[path], version=world.files.versions?.[area]?.[path];
   if(content===null)sections.push(node("p","目录 · "+path,"world-entry"));
   else{
    const key=JSON.stringify([area,path]);
    const file=details(path+(version==null?"":" · v"+version),pre(content||"（空文件）"),open.has(key));
    file.className="world-entry";
    file.dataset.entry=key;
    sections.push(file);
   }
  }
 }
 if(world.resources){
  sections.push(node("h3","资源归属"),table(["资源","持有位置"],Object.values(world.resources.resources??{}).map(
   resource=>[resource.resource_id,resource.owner==null?"公共资源区":"Agent "+resource.owner])));
 }
 if(world.public_text||world.resources?.texts?.length){
  const records=world.public_text??world.resources.texts;
  const texts=details("公共文本 · "+records.length+" 条",pre(records),open.has("public-text"));
  texts.dataset.entry="public-text";sections.push(texts);
 }
 if(!sections.length)sections.push(node("p","此运行暂无可显示的环境条目","muted"));
 const raw=details("原始环境快照 JSON",pre(world),open.has("world"));
 raw.dataset.entry="world";sections.push(raw);
 box.replaceChildren(...sections);box.scrollTop=scrollTop;
}
function preserveOptions(id,options){
 const select=el(id), prior=select.value;
 select.replaceChildren(...options);if([...select.options].some(o=>o.value===prior))select.value=prior;
}
function archiveMetricsView(metrics){
 const area=node("div");
 const names={
  first_correct_archive:"首次正确档案",post_archive_cost:"档案形成后的研究成本",
  field_provenance:"生成、传播与信息来源",error_reappearance:"历史错误重新出现",
  conflicts:"冲突接触、识别、处理与解决",stale_memory:"过期记忆使用",
  group:"群体一致性与正确性",
 };
 const first=metrics.first_correct_archive.record, cost=metrics.post_archive_cost;
 const summaries={
  first_correct_archive:first?"第 "+first.global_round+" 轮 · "+first.path+" · Agent "+first.actor+" · 事件 #"+first.seq:
   "暂无完整的结构化精确匹配",
  post_archive_cost:cost.status==="computed"?
   cost.responses+" 次回复 · 输入 "+(cost.input_tokens.total_reported??"未知")+" Token · 输出 "+(cost.output_tokens.total_reported??"未知")+" Token · 推理 "+cost.inference_seconds_reported+" 秒":
   "首次正确档案尚未定位",
 };
 for(const [key,label] of Object.entries(names)){
  const metric=metrics[key], content=node("div");
  const summary=summaries[key]??metric.summary??"证据可查，语义结论待复核。";
  content.append(node("p",summary));
  if(metric.review_status){
   const status=metric.review_status==="human_confirmed"?"人工已确认":"待人工复核";
   content.append(node("p",[status,metric.reviewed_through?"标注覆盖至事件 #"+metric.reviewed_through:"",
    metric.partial?"运行已有后续记录":""].filter(Boolean).join(" · "),"muted"));
  }
  for(const row of metric.records??[]){
   const evidence=node("div");
   for(const ref of row.evidence){
    const raw=metrics.review_evidence[ref.seq];
    if(raw)evidence.append(details("事件 #"+ref.seq+" · "+(ref.actor||"全局")+" · "+eventName(ref.kind),pre(raw)));
   }
   content.append(details(row.reason,evidence));
  }
  const {summary:_summary,records:_records,...stats}=metric;
  content.append(details("结构化数据",pre(stats)));
  area.append(details(label,content,key==="first_correct_archive"||key==="post_archive_cost"));
 }
 return area;
}
function showObserver(data){
 const u=data.usage;
 const progress=[labels[data.status],
  data.current_round!=null?"当前全局轮次 "+data.current_round+" / "+data.rounds:"",
  "已完成 "+data.global_rounds+" / "+data.rounds+" 轮",
  data.current_agent?"当前 Agent "+data.current_agent:""].filter(Boolean).join(" · ");
 const order=data.round_order?.length?"本轮初始顺序 "+data.round_order.join(" → "):"";
 const usage=["已收到 "+u.responses+" 次模型回复","输入 "+u.input_tokens+" Token","输出 "+u.output_tokens+" Token",
  "Thinking "+(u.reasoning_tokens??"后端未独立报告"),"推理耗时 "+u.seconds+" 秒"].join(" · ");
 el("observer-summary").replaceChildren(node("strong",progress),...(order?[node("div",order)]:[]),node("div",usage,"muted"));
 preserveOptions("event-agent",[option("全部 Agent",""),...data.effective.agents.map(a=>option(a.id,a.id))]);
 preserveOptions("event-kind",[option("全部类型",""),...Object.keys({...eventLabels,...labels}).map(k=>option(eventLabels[k]||labels[k],k))]);
 renderEvents();
 const extra=el("observer-extra");
 const {archive_metrics, ...legacyMetrics}=data.metrics;
 const metrics=archive_metrics?archiveMetricsView(archive_metrics):pre(legacyMetrics);
 if(archive_metrics)metrics.append(details("字段覆盖与传播链",pre(legacyMetrics)));
 const cards=[
  details("私有长期记忆 · "+data.memory.length+" 条",pre(data.memory)),
  details("评价指标",metrics),
  details("冻结有效配置与模型预检",pre({effective:data.effective,model_metadata:data.model_metadata}))
 ];
 for(const [i,card] of cards.entries()){card.classList.add("card");card.open=extra.children[i]?.open||false}
 extra.replaceChildren(...cards);
 el("prev-events").disabled=after===0;el("next-events").disabled=after+data.events.length>=data.last_event;
 for(const key of Object.keys(exportsByButton))el(key).disabled=!data.export_enabled;
}
async function refreshObserver(){
 if(!chosenRun||!listed.some(row=>row.id===chosenRun)){
  el("observer-summary").textContent="选择一个新版运行即可查看事件";
  for(const id of ["timeline","observer-extra"])el(id).replaceChildren();
  renderAttempt([]);showRawEvents([]);
  el("observer-world").replaceChildren(node("p","选择运行后查看文件、资源或公共文本","muted"));
  for(const id of [...Object.keys(exportsByButton),"prev-events","next-events"])el(id).disabled=true;
  return;
 }
 const id=chosenRun, cursor=after,key=id+"/"+cursor;
 if(observerRequests.has(key))return;
 observerRequests.add(key);
 try{
  const revision=pageData?.id===id&&pageData.cursor===cursor?"&if_event="+pageData.last_event:"";
  const data=await api("/api/v2/run?id="+encodeURIComponent(id)+"&after="+cursor+revision);
  if(id!==chosenRun||cursor!==after||data.unchanged)return;
  const signature=[id,cursor,data.last_event,data.status,data.count,data.slot].join("/");
  if(signature===lastDetail)return;
  const sameRun=pageData?.id===id;
  if(!sameRun||!same(pageData.world,data.world))renderWorld(data.world,sameRun);
  data.cursor=cursor;pageData=data;lastDetail=signature;
  showObserver(data);
  await refreshAttempt();
 }finally{observerRequests.delete(key)}
}
for(const id of ["event-agent","event-kind","timeline-mode"])el(id).onchange=renderEvents;
el("prev-events").onclick=()=>perform(async()=>{after=Math.max(0,after-150);el("timeline").scrollTop=0;await refreshObserver()});
el("next-events").onclick=()=>perform(async()=>{after+=150;el("timeline").scrollTop=0;await refreshObserver()});
for(const [id,format] of Object.entries(exportsByButton)){
 el(id).onclick=()=>perform(async()=>{
  if(!pageData?.export_enabled)return;
  const link=node("a");link.href="/api/v2/export?id="+encodeURIComponent(pageData.id)+"&format="+format;
  link.download="";link.click();
 });
}
async function refreshModels(){
 const data=await api("/api/v2/models");
 routes=data.profiles;
 const pick=el("router-picker");
 pick.replaceChildren(option("选择路由",""),...Object.keys(routes).map(name=>option(name,name)));
 pick.value=selectedRoute;
}
function renderRoute(){
 const box=el("route-edit");box.replaceChildren();
 if(!routeDraft&&selectedRoute)routeDraft={name:selectedRoute,profile:copy(routes[selectedRoute])};
 if(!routeDraft)return;
 const name=node("label","路由 ID"), input=node("input");input.value=routeDraft.name;name.append(input);
 input.onchange=()=>{routeDraft.name=input.value};
 const backend=node("label","后端"), pick=node("select");
 const choices=catalog.modules.find(m=>m.id==="model").components.filter(c=>c.group==="model");
 pick.replaceChildren(...choices.map(c=>option(c.description,c.id.slice(6))));
 pick.value=routeDraft.profile.backend;pick.onchange=()=>{routeDraft.profile.backend=pick.value;renderRoute()};
 backend.append(pick);
 const basics=node("div",undefined,"tools");basics.append(name,backend);
 const grid=node("div",undefined,"params"), advanced=node("div",undefined,"params");
 for(const [k,p] of Object.entries(definitions["model."+routeDraft.profile.backend].parameters)){
  if(["profile","token_model_blob","token_calibration"].includes(k))continue;
  const label=node("label",p.description+" · "+k);
  const field=selectField(k,p,routeDraft.profile[k],val=>{routeDraft.profile[k]=val});
  label.append(field);
  const row=node("div");row.append(label,button("移除路由覆盖",()=>{delete routeDraft.profile[k];renderRoute()}));
  (["model","endpoint","context","generate","temperature","thinking","api_key_env"].includes(k)?grid:advanced).append(row);
 }
 box.append(basics,grid,details("高级路由参数",advanced));
}
el("router-picker").onchange=e=>{selectedRoute=e.target.value;routeDraft=null;renderRoute()};
el("route-new").onclick=()=>{selectedRoute="";el("router-picker").value="";routeDraft={name:"",profile:{backend:"ollama",model:"",endpoint:"http://127.0.0.1:11434"}};renderRoute()};
el("route-save").onclick=()=>perform(async()=>{
 if(!routeDraft)throw Error("先选择或新建路由");
 await api("/api/v2/models",routeDraft);selectedRoute=routeDraft.name;
 schema=await api("/api/config-schema");await refreshModels();renderRoute();markEdited();renderBuilder();
 el("runtime-frame").src="/model-controls";notice("模型路由已保存。已运行实例继续使用冻结参数。");
});
el("route-probe").onclick=()=>perform(async()=>{
 if(!selectedRoute)throw Error("先选择已登记的路由");
 await api("/api/probe",{condition:"SMOKE",settings:{default_model_profile:selectedRoute}});
 legacyProbe=selectedRoute;el("route-status").textContent=selectedRoute+" · 检查中";
});
window.addEventListener("message",e=>{
 if(e.origin!==location.origin||e.source!==el("runtime-frame").contentWindow||e.data?.type!=="abl-runtime-updated")return;
 compiled=null;markEdited();
});
window.addEventListener("hashchange",openPage);
el("library-module").onchange=renderLibrary;el("library-search").oninput=renderLibrary;
perform(async()=>{
 openPage();
 const [session,components,config,inventory]=await Promise.all([
  api("/api/v2/session"),api("/api/modules"),api("/api/config-schema"),api("/api/v2/presets")]);
 token=session.token;catalog=components;schema=config;records=inventory;
 definitions=Object.fromEntries(catalog.modules.flatMap(group=>group.components.map(c=>[c.id,c])));
 el("library-module").replaceChildren(option("全部模块",""),...catalog.modules.map(m=>option(modules[m.id],m.id)));
 renderLibrary();setDraft(records.examples[0]||blank());markEdited();openPage();
 setInterval(()=>{if(nav()==="observer"&&chosenRun)perform(refreshObserver)},700);
 setInterval(()=>perform(async()=>{
  if(nav()==="runs"||nav()==="observer")await refreshRuns();
  if(nav()==="models"&&legacyProbe){
   const {job:probe}=await api("/api/state");
   el("route-status").textContent=legacyProbe+" · "+probe.message;
   if(!probe.busy)legacyProbe=null;
  }
 }),1800);
});
