const el = id => document.getElementById(id);
const labels = {created:"建立运行",running:"调度开始",request:"推理请求",response:"模型响应",parsed:"解析行动",action:"基础行动",attempt_end:"尝试结束",paused:"已暂停",complete:"已完成",terminated:"已终止",uncertain_closed:"结束不确定尝试",work_update:"本轮信息反馈",incomplete_reasoning:"生成超限 · 保留未完成思考"};
const statuses = {ready:"已就绪",running:"运行中",paused:"已暂停",complete:"已完成",terminated:"已终止"};
let token="", selected="", current=null, version="", latestJob="", loading=false;
let defaults=null, profiles=[];
let capacityGeneration=0, modelCapacities=[], modelCapacityPending=false;
function field(tag,label,value){
 const wrapper=document.createElement("label"), input=document.createElement(tag);
 input.value=value;wrapper.append(label,input);
 return [wrapper,input];
}
function fillModelOptions(select,defaultLabel,selected){
 select.replaceChildren(new Option(defaultLabel,""));
 for(const [key,p] of Object.entries(defaults.model_profiles??{})){
   select.add(new Option(key+" · "+p.backend+" · "+p.model,key));
 }
 select.value=selected??"";
}
const isS1=()=>el("condition").value==="S1";
function renderProfiles(){
 const box=el("agent-profiles");box.replaceChildren();
 profiles.forEach((p,index)=>{
   const card=document.createElement("div");card.className="agent-profile";
   const [idLabel,id]=field("input","Agent 标识",p.id);
   id.type="text";id.required=true;id.maxLength=64;id.oninput=()=>{p.id=id.value};
   const useDefault=document.createElement("input");useDefault.type="checkbox";useDefault.checked=p.task===null;
   const check=document.createElement("label");check.append(useDefault," 使用全局默认任务");
   const [taskLabel,task]=field("textarea","独立任务提示词",p.task??"");
   task.required=true;task.disabled=useDefault.checked;
   task.oninput=()=>{p.task=task.value};
   useDefault.onchange=()=>{p.task=useDefault.checked?null:task.value;task.disabled=useDefault.checked};
   const [infoLabel,info]=field("textarea","私人信息（可留空）",p.private);
   info.oninput=()=>{p.private=info.value};
   const remove=document.createElement("button");remove.type="button";remove.textContent="删除 Agent";
   remove.disabled=profiles.length===1;
   remove.onclick=()=>{profiles.splice(index,1);el("agent_count").value=profiles.length;renderProfiles();previewPlan()};
   const [modelLabel,route]=field("select","模型路由","");
   fillModelOptions(route,"跟随默认模型",p.modelRoute);
   route.onchange=()=>{p.modelRoute=route.value;refreshModelCapacity()};
   if(isS1()){id.readOnly=true;card.append(idLabel,modelLabel)}
   else card.append(idLabel,check,taskLabel,infoLabel,modelLabel,remove);
   box.append(card);
 });
 el("add-agent").disabled=profiles.length>=Number(el("agent_count").max);
 refreshModelCapacity();
}
function resizeProfiles(){
 const count=el("agent_count").valueAsNumber;
 if(!el("agent_count").checkValidity())return;
 profiles=profiles.slice(0,count);
 let serial=1;
 while(profiles.length<count){
   const base=defaults.profiles.find(p=>!profiles.some(existing=>existing.id===p.id));
   if(base){profiles.push({id:base.id,task:base.task,private:base.private,modelRoute:defaults.agent_models?.[base.id]});continue}
   const id="Agent-"+serial++;
   if(!profiles.some(p=>p.id===id))profiles.push({id,task:null,private:""});
 }
 renderProfiles();
}
function configurationDraft(){
 for(const k of [...inputs,...recallInputs,...modelInputs])if(!el(k).reportValidity())return null;
 for(const field of el("agent-profiles").querySelectorAll("input, textarea")){
   if(!field.reportValidity())return null;
 }
 if(profiles.some(p=>!p.id.trim() || p.id!==p.id.trim() || p.task?.trim()==="") ||
    new Set(profiles.map(p=>p.id)).size!==profiles.length){
   el("config-message").textContent="请使用唯一且无首尾空白的标识，并填写已启用的独立任务。";return null;
 }
 const available=el("context").valueAsNumber-el("generate").valueAsNumber;
 if(available<=defaults.token_margin || el("recall_tokens").valueAsNumber>available){
   el("config-message").textContent="上下文必须容纳生成预算与安全余量，Recall 预算不能超过可用输入空间。";return null;
 }
 el("config-message").textContent="";
 if(isS1() && !el("s1-seed").reportValidity())return null;
 return {condition:el("condition").value,settings:{...(isS1()?{group:el("s1-group").value,order:el("s1-order").value,schedule_seed:el("s1-seed").valueAsNumber}:{}),...Object.fromEntries([...inputs,...recallInputs,...modelInputs].map(k=>[k,el(k).valueAsNumber])),...Object.fromEntries(modeFlags.map(k=>[k,el(k).checked])),default_model_profile:el("default-model-profile").value||null,
   agent_models:Object.fromEntries(profiles.filter(p=>p.modelRoute).map(p=>[p.id,p.modelRoute])),memory_mode:el("memory_mode").value,feedback_mode:el("feedback_mode").value,recall_interface:el("recall-interface").value,context_layout:el("context-layout").value,profiles:profiles.map(({id,task,private:info})=>({id,task,private:info}))}};
}
function loadConfiguration(draft){
 const s=draft?.settings, limit=defaults.limits;
 const context=s?.context??defaults.context, generate=s?.generate??defaults.generate;
 const temperature=s?.temperature??defaults.temperature;
 if(!["SMOKE","E01-A","E01-B","S1"].includes(draft?.condition) || !s ||
    inputs.some(k=>!Number.isSafeInteger(s[k]) || s[k]<(k==="history"||k==="reasoning_history"?0:1)) ||
    !["compact_i","legacy"].includes(s.context_layout??"legacy") ||
    !["m1.1","legacy"].includes(s.recall_interface??"legacy") ||
    !["M0","M1"].includes(s.memory_mode??"M0") || !["A","A+"].includes(s.feedback_mode??"A") ||
    !Number.isSafeInteger(context) || !Number.isSafeInteger(generate) || generate<1 ||
    context-generate<=defaults.token_margin || !Number.isFinite(temperature) || temperature<0 || temperature>2 ||
    modeFlags.some(k=>s[k]!==undefined && typeof s[k]!=="boolean") ||
    recallInputs.some(k=>s[k]!==undefined && (!Number.isSafeInteger(s[k]) || s[k]<1 || s[k]>(k==="recall_limit"?50:context-generate))) ||
    s.rounds>limit.rounds || s.agent_count>(draft.condition==="SMOKE"?1:limit.agents) ||
    !Array.isArray(s.profiles) || s.profiles.length!==s.agent_count ||
    s.profiles.some(p=>!p || typeof p.id!=="string" || !p.id || p.id!==p.id.trim() ||
      p.id.length>64 || typeof p.private!=="string" || (p.task!==null && (typeof p.task!=="string" || !p.task.trim()))) ||
    new Set(s.profiles.map(p=>p.id)).size!==s.agent_count ||
    [s.default_model_profile,...Object.values(s.agent_models??{})].some(key=>key!=null && !Object.hasOwn(defaults.model_profiles??{},key)))throw Error("配置 JSON 缺少有效的实验条件或 Agent 设置。");
 el("condition").value=draft.condition;conditionDefaults();
 if(isS1()){
   el("s1-group").value=s.group??defaults.s1.group;
   el("s1-order").value=s.order??defaults.s1.order;
   el("s1-seed").value=s.schedule_seed??defaults.s1.seed;
 }
 inputs.forEach(k=>el(k).value=s[k]);
 el("memory_mode").value=s.memory_mode??defaults.memory_mode??"M0";
 el("feedback_mode").value=s.feedback_mode??defaults.feedback_mode??"A";
 el("context-layout").value=s.context_layout??"legacy";
 el("recall-interface").value=s.recall_interface??"legacy";
 el("recall_limit").value=s.recall_limit??defaults.recall_limit??3;
 el("recall_tokens").value=s.recall_tokens??defaults.recall_tokens??1024;
 modelInputs.forEach(k=>el(k).value=s[k]??defaults[k]);
 modeFlags.forEach(k=>el(k).checked=s[k]??defaults[k]??(k==="thinking"));
 updateModelControls();
 el("default-model-profile").value=s.default_model_profile??defaults.default_model_profile??"";
 if(s.default_model_profile===null)el("default-model-profile").value="";
 profiles=s.profiles.map(({id,task,private:info})=>({id,task,private:info,modelRoute:s.agent_models?.[id]}));
 renderProfiles();previewPlan();
}
const inputs=["history","reasoning_history","agent_count","rounds"];
const recallInputs=["recall_limit","recall_tokens"];
const modelInputs=["context","generate","temperature"];
const modeFlags=["thinking","structured_private","inherit_incomplete"];
function conditionDefaults(){
 if(!defaults)return;
 const short=el("condition").value==="SMOKE";
 const s1=isS1(), spec=defaults.s1;
 el("s1-options").hidden=!s1;
 for(const k of ["history","reasoning_history",...recallInputs,"recall-interface","context-layout","memory_mode","feedback_mode","structured_private","inherit_incomplete"])el(k).closest("label").hidden=s1;
 if(s1){el("s1-group").value=spec.group;el("s1-order").value=spec.order;el("s1-seed").value=spec.seed}
 el("agent_count").value=s1?Object.keys(spec.participants).length:short?1:defaults.agent_count;
 el("agent_count").max=s1?el("agent_count").value:short?1:defaults.limits.agents;
 el("agent_count").readOnly=short||s1;
 el("rounds").value=s1?spec.rounds:short?2:defaults.rounds;
 el("rounds").max=defaults.limits.rounds;
 profiles=s1?Object.keys(spec.participants).map(id=>({id,task:null,private:"",modelRoute:defaults.agent_models?.[id]})):[];
 resizeProfiles();previewPlan();
}
function previewPlan(){
 const n=el("agent_count").valueAsNumber, rounds=el("rounds").valueAsNumber;
 el("plan-preview").textContent=inputs.every(k=>el(k).checkValidity())?
  n+" 个 Agent × "+rounds+" 个全局轮次，"+(isS1()?"最多 "+(n*rounds)+" 次行动机会。":"共需完成 "+(n*rounds)+" 个个体轮次。"):"请填写范围内的整数。";
}
async function refreshModelCapacity(){
 if(!defaults)return;
 const generation=++capacityGeneration;
 const main=el("default-model-profile").value;
 const routes=[...new Set(profiles.map(p=>p.modelRoute||main))]
   .filter(id=>defaults.model_profiles?.[id]?.backend==="llama_cpp");
 el("model-capacity").hidden=!routes.length;
 modelCapacities=[];
 modelCapacityPending=routes.length>0;
 renderModelCapacity();
 if(!routes.length)return;
 const values=await Promise.all(routes.map(async id=>{
   try{return await api("/api/model-context?profile="+encodeURIComponent(id))}
   catch{return {profile:id,capacity:null}}
 }));
 if(generation!==capacityGeneration)return;
 modelCapacities=values;modelCapacityPending=false;
 renderModelCapacity();
}
function renderModelCapacity(){
 const context=el("context").valueAsNumber;
 const generate=el("generate").valueAsNumber;
 const capText=modelCapacities.map(r=>{
   if(r.capacity===null)return r.profile+"：暂未读取到容量";
   const requested=r.context_override??context, output=r.generate_override??generate;
   const input=requested-output-r.token_margin;
   return r.profile+"：每槽 "+r.capacity+" Token · 请求 "+requested+
     " · 可用输入 "+input+(r.context_override==null?"":"（模型运行控制已保存）")+
     (requested>r.capacity?" · 超出服务容量":"");
 });
 const usable=modelCapacities.filter(r=>r.capacity!==null && r.context_override==null).map(r=>r.capacity);
 const button=el("apply-model-context");
 button.disabled=!usable.length;
 button.dataset.value=usable.length?String(Math.min(...usable)):"";
 button.textContent=usable.length?"将上下文填为 "+button.dataset.value:"填入每槽容量";
 el("model-capacity-text").textContent=modelCapacityPending?"正在读取 llama.cpp 每槽容量…":
   capText.join("；")+"。";
}
function updateModelControls(){
 el("recall_tokens").max=Math.max(1,el("context").valueAsNumber-el("generate").valueAsNumber);
 if(defaults)el("default-task").textContent=el("structured_private").checked?defaults.structured_default_task:defaults.default_task;
 renderModelCapacity();
}
function note(text){el("message").textContent=text}
async function api(url,option){const r=await fetch(url,option);const data=await r.json();if(!r.ok)throw Error(data.error || "请求失败");return data}
async function command(action,data={}){
  try{await api("/api/"+action,{method:"POST",headers:{"Content-Type":"application/json","X-Lab-Key":token},body:JSON.stringify(data)});note("操作已提交");await refresh()}
  catch(e){note(e.message)}
}
function line(parent,title,sub,object){
  const b=document.createElement("button");b.className="entry";b.textContent=title;
  const s=document.createElement("small");s.textContent=sub;b.append(s);
  b.onclick=()=>{el("detail").textContent=typeof object==="string"?object:JSON.stringify(object,null,2)};parent.append(b);return b;
}
const operations={OBSERVE:"观察资源",READ:"读取公共文本",WRITE:"追加公共文本",TAKE:"获取",DROP:"放置",WAIT:"等待",FINISH:"结束任务",list:"查看目录",read:"读取文件",write:"写入文件",append:"追加文本",mkdir:"创建目录",rename:"重命名",move:"移动",copy:"复制",delete:"删除",wait:"等待"};
function actionStatus(r){
  if(r.validation_status==="failed")return "参数校验失败，未执行";
  return ({ok:"已执行成功",failed:"执行失败",skipped:"已跳过"})[r.status]||r.status;
}
function describeAction(item){
  if(!item || typeof item.action!=="string")return "无效行动";
  return [operations[item.action]||item.action,item.path??item.resource_id,item.to?"→ "+item.to:""].filter(Boolean).join(" ");
}
function pauseText(reason){
  if(!reason)return "";
  const prefix="当前感知与本轮记录超出输入预算 ";
  if(reason.startsWith(prefix)){
    try{const m=JSON.parse(reason.slice(prefix.length));
      return "下一次请求未发送：预计输入 "+(m.estimated_input??m.estimated_upper_tokens)+"，安全余量 "+(m.margin??0)+"，可用预算 "+m.budget+" Token。";
    }catch{}
  }
  return reason;
}
let inspectedId=null, inspectedRun="";
function retryEvidence(request, events){
  if(!request)return "";
  const prior=events.filter(e=>e.kind==="request" && e.seq<request.seq && e.actor===request.actor && e.turn===request.turn);
  const source=prior.find(e=>e.attempt_id===request.opportunity);
  if(request.retry_index>0){
    if(!source)return "重试来源请求缺失";
    // Compare the full logged payload, independent of JSON object key order.
    const normalize=v=>Array.isArray(v)?v.map(normalize):v!==null&&typeof v==="object"?
      Object.fromEntries(Object.keys(v).sort().map(k=>[k,normalize(v[k])])):v;
    const same=JSON.stringify(normalize(source.request))===JSON.stringify(normalize(request.request));
    return "独立重试 "+request.retry_index+" · 与首次请求 #"+source.attempt_id+(same?" 完全一致":" 不一致");
  }
  if(request.retry_index===undefined && prior.length){
    const last=prior.at(-1);
    if(request.memory?.attempt_ids?.includes(last.attempt_id)){
      const thought=request.memory.reasoning_ids?.includes(last.attempt_id);
      return "重新组装上下文 · 载入尝试 #"+last.attempt_id+" 的经历"+(thought?"和思考":"");
    }
    return "旧日志 · 无独立重试标记";
  }
  return "";
}
function inspectAttempts(){
  if(inspectedRun!==current.id){inspectedId=null;inspectedRun=current.id}
  const requests=current.events.filter(e=>e.kind==="request").reverse();
  const picker=el("attempt-picker");
  picker.replaceChildren(new Option("跟随最新尝试",""),...requests.map(e=>new Option(e.actor+" · 第 "+e.turn+" 轮 · 尝试 #"+e.attempt_id,String(e.attempt_id))));
  picker.value=inspectedId??"";
  const req=requests.find(e=>String(e.attempt_id)===picker.value)??requests[0];
  const records=req?current.events.filter(e=>e.attempt_id===req.attempt_id):[];
  const response=records.find(e=>e.kind==="response");
  const raw=response?.raw;
  const parsed=records.find(e=>e.kind==="parsed");
  const actions=records.filter(e=>e.kind==="action");
  const ended=records.find(e=>e.kind==="attempt_end");
  const incomplete=records.some(e=>e.kind==="incomplete_reasoning");
  const continued=records.some(e=>e.kind==="work_update");
  el("attempt-title").textContent=req?req.actor+" · 第 "+req.turn+" 轮 · 尝试 #"+req.attempt_id+" · "+(ended?((ended.round_completed??ended.success)?"已计轮":"未计轮"):incomplete?"思考超限 · 续接":continued?"同轮继续":"待完成"):"等待首次请求";
  const usage=response?.inference?.usage;
  if(req?.backend)el("attempt-title").textContent+=" · "+req.backend+" / "+req.request.model;
  if(usage)el("attempt-title").textContent+=" · 输入 "+(usage.prompt_tokens??"—")+" / 输出 "+(usage.completion_tokens??"—")+" / 缓存 "+(usage.cached_tokens??"—");
  const evidence=retryEvidence(req,current.events);
  if(evidence)el("attempt-title").textContent+=" · "+evidence;
  const messages=req?.request?.messages??[], sections=req?.memory?.message_sections;
  const messageText=(m,i)=>"["+ (i+1)+" · "+m.role+"]\n"+m.content;
  const view=el("prompt-view");view.replaceChildren();
  if(sections){
    for(const [title,[begin,end]] of Object.entries(sections)){
      const heading=document.createElement("strong");heading.textContent=title;
      const content=document.createElement("pre");
      content.textContent=messages.slice(begin,end).map((m,i)=>messageText(m,begin+i)).join("\n\n")||"本次未载入";
      view.append(heading,content);
    }
  }else{view.textContent=messages.map(messageText).join("\n\n")||"尚无请求"}
  el("thinking-view").textContent=raw?(raw.message?.thinking||"后端未返回思考文本"):"尚无已保存响应";
  el("output-view").textContent=raw?(raw.message?.content||("正文为空"+(raw.done_reason==="length"?"，已达到生成长度上限":""))):"尚无已保存响应";
  const box=el("action-view");box.replaceChildren();
  const requested=parsed?.actions??actions.map(e=>e.result.request);
  if(requested.length){
    requested.forEach((item,i)=>{
      const r=actions.find(e=>e.index===i)?.result;
      const title=document.createElement("strong");title.textContent=(i+1)+". "+describeAction(item)+" · "+(r?actionStatus(r):"尚无执行记录");
      const body=document.createElement("pre");body.textContent="请求参数\n"+JSON.stringify(item,null,2)+(r && "feedback" in r?"\n\n环境反馈\n"+JSON.stringify(r.feedback,null,2):"");
      box.append(title,body);
    });
  }else{box.textContent=parsed?.error?"无可执行行动。"+parsed.error:parsed?"模型提交了空行动序列。":ended?"尝试已结束，无已解析行动。":"等待行动解析。"}
}
function summarizeAttempts(box){
  const groups=new Map();
  for(const e of current.events){
    if(!e.attempt_id)continue;
    if(!groups.has(e.attempt_id))groups.set(e.attempt_id,[]);
    groups.get(e.attempt_id).push(e);
  }
  if(current.status==="paused")line(box,"运行已暂停",pauseText(current.reason),current.events.filter(e=>e.kind==="paused").at(-1));
  for(const group of [...groups.values()].reverse()){
    const first=group[0], end=group.find(e=>e.kind==="attempt_end");
    const parsed=group.find(e=>e.kind==="parsed");
    const output=group.find(e=>e.kind==="response")?.raw?.message?.content;
    const actions=group.filter(e=>e.kind==="action");
    let rows=actions.map(e=>describeAction(e.result.request)+" · "+actionStatus(e.result)+(e.result.status==="failed"?"："+(e.result.error??e.result.feedback):""));
    if(!rows.length){
      if(parsed?.error){
        let reason=parsed.error;
        if(/^Expecting value/.test(reason) && typeof output==="string" && output.trim().startsWith("```")){
          reason="模型回复带 Markdown 代码围栏，旧版解析器无法读取";
          try{const obj=JSON.parse(output.trim().split(/\r?\n/).slice(1,-1).join("\n"));
            if(Array.isArray(obj.actions))rows.push("回复中提出："+obj.actions.map(describeAction).join("、"));
          }catch{}
        }
        rows.push(reason+"；执行 0 项");
      }else if(parsed?.actions?.length===0)rows.push("模型选择空行动，环境保持原状");
      else if(end?.error)rows.push(end.error);
      else if(parsed)rows.push("已解析行动，等待执行");
      else if(output!==undefined)rows.push("已收到回复，等待解析");
      else rows.push("已登记推理请求，尚无已保存响应");
    }
    const result=end?((end.round_completed??end.success)?"已计轮":end.retry_scheduled?"未计轮 · 独立重试":end.yielded?"未计轮 · 已让位":"未计轮"):group.some(e=>e.kind==="incomplete_reasoning")?"思考超限 · 续接":group.some(e=>e.kind==="work_update")?"同轮继续":"待完成";
    const entry=line(box,first.actor+" · 第 "+first.turn+" 轮 · 尝试 #"+first.attempt_id+" · "+result,rows.join("\n"),group);
    entry.onclick=()=>{inspectedId=String(first.attempt_id);inspectAttempts();el("inspector").scrollIntoView({block:"start"})};
  }
}
function events(){
  const box=el("timeline");box.replaceChildren();
  if(el("filter").value==="attempts"){
    summarizeAttempts(box);
    if(!box.children.length)box.textContent="等待首次推理请求。";
    return;
  }
  for(const e of [...current.events].reverse()){
    if(el("filter").value && e.kind!==el("filter").value)continue;
    const more=e.kind==="action" ? " · "+(e.result.request?.action||"?")+" / "+e.result.status : e.kind==="attempt_end" ? (e.success?" · 已计轮":" · 未完成") : "";
    line(box,(labels[e.kind] || e.kind)+more,"#"+e.seq+"  "+new Date(e.time).toLocaleTimeString()+"  "+(e.actor ? e.actor+" · 第 "+e.turn+" 轮 · 尝试 "+e.attempt_id:""),e)
  }
  if(!box.children.length)box.textContent="当前筛选下暂无事件。";
}
function renderCognition(d){
 const c=d.cognition;
 el("cognition").hidden=!c;
 if(!c)return;
 const token=c.module_tokens??{};
 el("cognition-data").textContent=[
   d.memory_mode+" / "+d.feedback_mode+" · "+(c.actor??"—")+" 第 "+(c.turn??"—")+" 个体轮次",
   "当前请求 · "+({exploration:"自主探索或决策",continuation:"延续未完成推理",technical_retry:"独立技术重试"}[c.mode]??"—"),
   "模型调用 "+c.calls+"（当前认知步骤 "+c.step+"） · 信息获取 "+c.info+" · 重复 "+c.repeated,
   "P "+(token.P??"—")+" · E "+(token.E??"—")+" · R "+(token.R??"—")+" · W "+(token.W??"—")+" · I "+(token.I??"—")+" Token",
   ...(c.index_coverage?["I 覆盖 "+c.index_coverage.actions+"/"+c.index_coverage.total_actions+" 次行动 · "+c.index_coverage.groups+"/"+c.index_coverage.total_groups+" 组 · "+c.index_coverage.references+"/"+c.index_coverage.total_references+" 条引用"] : []),
   "本轮累计 "+c.seconds+" 秒 · 输入 "+c.input+" / 生成 "+c.output+" Token",
   "思考超限 "+c.incomplete+" · 连续调用 "+c.continuation_calls+" · 技术重试 "+c.technology_retries+" · 完全重复思考 "+c.identical_thoughts,
   "继承 "+c.inherited_tokens+" 输入 Token · 连续调用生成 "+c.continuation_tokens+" Token / "+c.continuation_seconds+" 秒 · 到达有效行动 "+c.continuation_successes+" 次",
   "L 原始记录 "+Object.entries(c.long_counts).map(([id,n])=>id+" "+n).join(" · "),
   ...(d.recall_metrics?["Recall 接口 "+d.recall_interface+" · 查询 "+d.recall_metrics.calls+" · 参数错误 "+d.recall_metrics.invalid_arguments+" · 原样重复 "+d.recall_metrics.repeated_identical_queries+" · 未命中 "+d.recall_metrics.no_matches]:[])
 ].join("\n");
 const box=el("recall-results"), details=document.createElement("details");
 details.open=box.querySelector("details")?.open??false;
 const title=document.createElement("summary");title.textContent="本轮 Recall 请求与结果 ("+c.recalls.length+")";
 const pre=document.createElement("pre");pre.textContent=JSON.stringify(c.recalls,null,2);
 details.append(title,pre);
 const thoughts=document.createElement("details"), heading=document.createElement("summary"), log=document.createElement("pre");
 thoughts.open=box.querySelectorAll("details")[1]?.open??false;
 heading.textContent="未完成思考原始记录 ("+c.unfinished.length+")";log.textContent=JSON.stringify(c.unfinished,null,2);
 thoughts.append(heading,log);box.replaceChildren(details,thoughts);
}
function render(live){
 const d=current,n=d.agents.length, done=d.global_rounds??Math.floor(d.slot/n);
 renderCognition(d);
 const observed=el("observed-profiles");
 const opened=new Set(observed.dataset.run===d.id?[...observed.querySelectorAll("details[open]")].map(node=>node.dataset.actor):[]);
 observed.dataset.run=d.id;observed.replaceChildren();
 for(const agent of d.agent_profiles??[]){
   const panel=document.createElement("details");panel.className="agent-profile";
   panel.dataset.actor=agent.id;panel.open=opened.has(agent.id);
   const title=document.createElement("summary");
   title.textContent=agent.id+" · "+agent.completed+"/"+d.rounds+" 轮"+(agent.finished?" · 已结束":d.active===agent.id?" · 当前尝试":"");
   const text=document.createElement("pre");
   text.textContent=(agent.model_route??"default")+" · "+(agent.backend??"ollama")+" · "+(agent.model??"—")+"\n\n"+(agent.task===null?"全局默认任务":"独立任务")+"\n"+agent.effective_task+
     "\n\n私人信息\n"+(agent.private||"（空）");
   panel.append(title,text);observed.append(panel);
 }
 el("observed-settings").textContent=d.condition==="S1"?"S1 · "+d.group+" · "+n+" 个 Agent · 最多 "+d.rounds+" 轮":"所选运行 · 经历 "+(d.history??"—")+" 轮 · 思考 "+(d.reasoning_history??"—")+" 轮 · "+n+" 个 Agent · 目标 "+d.rounds+" 个全局轮次";
 el("round").textContent=done+" / "+d.rounds;el("progress").max=d.rounds*n;el("progress").value=d.slot;
 el("count").textContent=d.count;el("incomplete").textContent="已结束的未完成尝试 "+d.incomplete;
 el("rate").textContent=d.executed?Math.round(100*d.ok/d.executed)+"%":"—";
 el("executed").textContent=d.ok+" 成功 / "+d.executed+" 执行 · "+(d.rejected??0)+" 校验失败 · "+d.skipped+" 跳过";
 el("seconds").textContent=d.seconds+" s";el("usage").textContent="Token "+(d.usage.prompt_eval_count??"—")+" / "+(d.usage.eval_count??"—");
 el("status").textContent=(d.status==="running"&&!live?"运行中断":d.pause_type==="context_resource_insufficient"?"上下文资源不足 · 已暂停":statuses[d.status])+(d.reason?" · "+pauseText(d.reason):"");
 const box=el("world");
 const expanded=new Set(box.dataset.run===d.id?[...box.querySelectorAll("details[open]")].map(node=>node.dataset.file):[]);
 box.dataset.run=d.id;
 box.replaceChildren();
 if(d.resource_world){
   const r=d.resource_world,m=d.s1_metrics;
   const summary=document.createElement("p");
   summary.textContent="目标达成 "+Object.values(m.individual).filter(Boolean).length+"/"+n+" · 公共写入 "+m.public_writes;
   const state=document.createElement("pre");state.textContent=JSON.stringify(r,null,2);
   box.append(summary,state);
 }
 for(const [name,tree] of Object.entries(d.worlds)){
   const h=document.createElement("h3");h.textContent=name==="shared"?"共享工作区":"个体 "+name+" 工作区";box.append(h);
   const p=document.createElement("p");p.textContent="字段字面命中："+(d.coverage[name].join("、")||"暂无");box.append(p);
   for(const [path,value] of Object.entries(tree).sort(([a],[b])=>a.localeCompare(b))){
     if(value===null){
       const directory=document.createElement("p");directory.textContent=path+" · 目录";box.append(directory);continue;
     }
     const file=document.createElement("details");
     file.dataset.file=JSON.stringify([name,path]);
     file.open=expanded.has(file.dataset.file);
     const title=document.createElement("summary");
     const revision=d.versions?.[name]?.[path];
     title.textContent=path+" · "+new Blob([value]).size+" B"+(revision===undefined?"":" · 内容版本 "+revision);
     const body=document.createElement("pre");
     body.textContent=value===""?"（空文件）":value;
     file.append(title,body);box.append(file);
   }
   if(!Object.keys(tree).length)box.append(document.createTextNode("空目录"));
 }
 inspectAttempts();events();el("event-log").disabled=el("export").disabled=el("evidence").disabled=false;
 el("files").disabled=d.condition==="S1";
 el("evidence").textContent=d.condition==="S1"?"S1 评价指标":"信息传播线索";
}
function readableRun(id){
 const match=/^(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})-(E01-A|E01-B|SMOKE)-[a-f0-9]{8}$/.exec(id);
 if(!match)return id;
 const [,year,month,day,hour,minute,second,condition]=match;
 const group={"E01-A":"E01-A_独立目录对照组","E01-B":"E01-B_共享目录组",SMOKE:"单智能体短测试"}[condition];
 return year+"-"+month+"-"+day+"_"+hour+"时"+minute+"分"+second+"秒_"+group;
}
async function refresh(){
 if(loading)return;loading=true;
 try{const s=await api("/api/state");token=s.token;el("connection").textContent="本机已连接";
 if(!defaults && s.defaults){
   defaults=s.defaults;
   fillModelOptions(el("default-model-profile"),"沿用实验默认",defaults.default_model_profile);
   el("history").value=defaults.history;el("reasoning_history").value=defaults.reasoning_history;
   el("default-task").textContent=defaults.default_task;
   modelInputs.forEach(k=>{if(defaults[k]!==undefined)el(k).value=defaults[k]});
   modeFlags.forEach(k=>el(k).checked=defaults[k]??(k==="thinking"));
   updateModelControls();
   el("context-layout").value=defaults.context_layout??"legacy";
   el("recall-interface").value=defaults.recall_interface??"legacy";
   for(const key of ["memory_mode","feedback_mode",...recallInputs])if(defaults[key]!==undefined)el(key).value=defaults[key];
   el("save-config").disabled=el("load-config").disabled=false;
   conditionDefaults();
 }
 const ids=s.runs.sort((a,b)=>b.created.localeCompare(a.created)).map(r=>r.id);
 if(s.job.id && latestJob!==s.job.id){selected=s.job.id;latestJob=s.job.id}
 if(!ids.includes(selected))selected=ids[0]||"";
 if(el("runs").dataset.ids!==ids.join("|")){el("runs").replaceChildren(...(ids.length?ids:["尚无运行记录"]).map(v=>new Option(readableRun(v),v)));el("runs").dataset.ids=ids.join("|")}
 el("runs").value=selected || "尚无运行记录";
 el("start").disabled=s.job.busy || !defaults;el("probe").disabled=s.job.busy;
 const r=s.runs.find(x=>x.id===selected),live=s.job.busy && s.job.id===selected;
 el("pause").disabled=!live;
 const ended=r && ["complete","terminated"].includes(r.status);
 el("resume").disabled=!r||s.job.busy||ended||r.uncertain;
 el("terminate").disabled=!r||ended||(s.job.busy&&!live);
 el("resolve").hidden=!(r?.uncertain && !ended && !s.job.busy);
 note(s.protocol==="independent-retry-v1"?s.job.message:"旧版服务，请在修订组观察台启动新实验。");
 const signature=JSON.stringify([r,live]);
 if(r && signature!==version){const d=await api("/api/run?id="+encodeURIComponent(selected));if(d.id===selected){current=d;render(live);version=signature}}
 }catch(e){el("connection").textContent="连接异常";note(e.message)}finally{loading=false}
}
el("condition").onchange=()=>{el("review-preset").value="";conditionDefaults()};
inputs.forEach(k=>el(k).oninput=()=>{
 if(k==="agent_count")resizeProfiles();
 previewPlan();
});
el("add-agent").onclick=()=>{el("agent_count").value=profiles.length+1;resizeProfiles();previewPlan()};
el("review-preset").onchange=e=>{
 const preset=defaults?.presets[e.target.value];
 if(preset){loadConfiguration(preset);el("config-message").textContent="已加载预设，可展开 Agent 配置查看。"}
};
el("save-config").onclick=()=>{
 const draft=configurationDraft();if(!draft)return;
 const time=new Date().toISOString().replace(/[:.]/g,"-");
 saveDownload(JSON.stringify(draft,null,2),"实验配置-"+draft.condition+"-"+time+".json","application/json");
};
el("load-config").onchange=async e=>{
 const file=e.target.files[0];if(!file)return;
 try{
   if(file.size>256*1024)throw Error("配置文件超过 256 KB。");
   loadConfiguration(JSON.parse(await file.text()));
   el("review-preset").value="";el("config-message").textContent="已加载实验配置。";
 }catch(error){el("config-message").textContent=error.message}
 finally{e.target.value=""}
};
el("start").onclick=()=>{const draft=configurationDraft();if(draft)command("start",draft)};
el("default-model-profile").onchange=refreshModelCapacity;
el("refresh-model-context").onclick=refreshModelCapacity;
el("apply-model-context").onclick=()=>{
 const capacity=el("apply-model-context").dataset.value;
 if(!capacity)return;
 el("context").value=capacity;
 updateModelControls();
 el("config-message").textContent="已填入本次实验的上下文容量。你可继续调整单次生成上限。";
};
modelInputs.forEach(k=>el(k).oninput=updateModelControls);
el("structured_private").onchange=updateModelControls;
el("probe").onclick=()=>{const draft=configurationDraft();if(draft)command("probe",draft)};el("pause").onclick=()=>command("pause");
el("resume").onclick=()=>command("resume",{id:selected});
el("terminate").onclick=()=>{if(confirm("终止当前选中的运行？已保存的实验记录仍可导出。"))command("terminate",{id:selected})};
el("resolve").onclick=()=>{if(confirm("结束响应未知的尝试并原位补齐？本次处置会写入日志。"))command("resolve",{id:selected})};
el("runs").onchange=e=>{selected=e.target.value;version="";el("detail").textContent="选择原始事件查看完整记录。";refresh()};
el("attempt-picker").onchange=e=>{inspectedId=e.target.value||null;inspectAttempts()};
el("filter").onchange=()=>current&&events();
function exportName(kind,extension){
 const now=new Date(),pad=n=>String(n).padStart(2,"0");
 const date=now.getFullYear()+pad(now.getMonth()+1)+pad(now.getDate());
 const time=pad(now.getHours())+pad(now.getMinutes())+pad(now.getSeconds())+"-"+String(now.getMilliseconds()).padStart(3,"0");
 return readableRun(current.id)+"_"+kind+"_导出于"+date+"-"+time+"."+extension;
}
function saveDownload(contents,filename,mime){
 const url=URL.createObjectURL(new Blob([contents],{type:mime}));
 const a=document.createElement("a");a.href=url;a.download=filename;a.click();
 setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function downloadText(contents,kind,extension,mime){
 saveDownload(contents,exportName(kind,extension),mime);
}
el("export").onclick=()=>downloadText(JSON.stringify(current,null,2),"运行报告","json","application/json");
el("event-log").onclick=()=>downloadText(current.events.map(e=>JSON.stringify(e)).join("\n")+"\n","事件日志","jsonl","application/x-ndjson");
el("evidence").onclick=()=>{el("detail").textContent=(current.condition==="S1"?"语义指标由事后复核填写。\n\n":"字段首次出现、跨个体读取和随后写入的字面匹配。交流意图需对照原始记录判读。\n\n")+JSON.stringify(current.evidence,null,2)};
el("files").onclick=()=>{const a=document.createElement("a");a.href="/files.zip?id="+encodeURIComponent(current.id);a.download=exportName("工作区","zip");a.click()};
refresh();setInterval(refresh,1500);
