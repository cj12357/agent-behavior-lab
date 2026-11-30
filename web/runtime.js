(() => {
 const request = el("runtime-request-form"), startup = el("runtime-startup-form");
 const panel = el("runtime-panel"), profile = el("runtime-profile");
 const labels = {
  total_context:"服务总上下文", slots:"并发槽位", gpu_layers:"GPU Layers",
  flash_attention:"Flash Attention", cache_k:"KV Cache K", cache_v:"KV Cache V", kv_offload:"KV Cache 放在 GPU",
 };
 const dirty = new Set();
 let status, loading = false, posting = false, refreshTimer;
 let lastOperation, notice="";
 const value = (form,k) => {
  const field = form.elements[k];
  if(field.type==="number") return field.valueAsNumber;
  if(field.type==="checkbox") return field.checked;
  return field.value;
 };
 function fill(form, data){
  if(dirty.has(form)) return;
  for(const [name,val] of Object.entries(data)){
   const field=form.elements[name];
   if(field.type==="checkbox") field.checked=val;
   else field.value=val;
  }
 }
 function preview(){
  const budget=value(request,"context"), output=value(request,"generate"), reserve=status?.token_margin ?? 0;
  const slot=profile.value==="cuda-gemma4" ? status?.actual.slot_context : null;
  el("runtime-request-budget").textContent=Number.isFinite(budget-output)
   ? "可用输入 " + (budget-output-reserve) + " Token（已扣输出和安全余量 " + reserve + "）" +
     (slot && budget>slot ? " · 当前每槽容量不足" : "") : "";
  const total=value(startup,"total_context"), slots=value(startup,"slots");
  el("runtime-slot-preview").textContent=total>0 && slots>0
   ? (total%slots===0 ? "配置每槽 " + (total/slots) + " Token" : "服务总上下文须能被槽位数整除") : "";
 }
 function show(data){
  status=data;
  const actual=data.actual, startupValues=actual.launch_args ?? {};
  if(lastOperation && !data.operation) refreshModelCapacity();
  lastOperation=data.operation;
  const phase=data.operation ? ({start:"正在启动",stop:"正在停止",restart:"正在重启"})[data.operation] :
   actual.healthy ? (actual.managed?"运行中 · 观察台管理":"运行中 · 外部启动") :
   actual.health==="model_mismatch"?"模型不匹配":"服务未就绪";
  el("runtime-summary").textContent="CUDA · "+phase;
  el("runtime-state").textContent=[data.locked && !data.operation ? "实验或模型预检占用中，配置已锁定" : "",
    data.routes[profile.value || "cuda-gemma4"]?.saved?"已保存当前所选路由的请求参数":"请求参数沿用实验表单及路由默认值",
    data.error && "操作失败："+data.error,data.rollback,notice].filter(Boolean).join(" · ");
  el("runtime-capacity").textContent=actual.healthy ?
   "实测总上下文 "+(actual.total_context??"未知")+" · 最小单槽 "+(actual.slot_context??"未知")+
   " · 槽位 "+(actual.slots??"未知")+" · 推理中 "+(actual.in_flight??"未知")+
   (actual.pid?" · PID "+actual.pid:"") : "等待 llama-server 健康检查";
  const active=data.active_request, server=actual.request_defaults;
  const sample=val=>typeof val==="number" ? Number(val.toFixed(4)) : "—";
  el("runtime-active-request").textContent=active ?
   "本观察台正在使用的 CUDA 请求 · 上下文 "+active.context+" · 最大输出 "+active.generate+
   " · Temperature "+active.temperature+" · Top K "+(active.top_k??"后端默认")+
   " · Top P "+(active.top_p??"后端默认")+" · Thinking "+(active.thinking?"开启":"关闭") :
   server && Object.keys(server).length ?
    "服务报告的请求默认值 · Temperature "+sample(server.temperature)+
    " · Top K "+sample(server.top_k)+" · Top P "+sample(server.top_p)+
    " · 最大输出 "+(server.n_predict===-1?"不限":sample(server.n_predict))+"（实验可覆盖）" : "";
  for(const key of ["cache_k","cache_v"]){
   const select=startup.elements[key];
   if(!select.options.length) for(const kind of data.cache_types) select.add(new Option(kind,kind));
  }
  if(!profile.options.length) for(const name of Object.keys(data.routes)) profile.add(new Option(name,name));
  const settings=data.routes[profile.value].settings;
  for(const field of request.elements) if(field.name) field.closest("label").hidden=!(field.name in settings);
  fill(request,settings);
  fill(startup,data.pending ?? data.current);
  const table=el("runtime-config-values");
  const display=(val,missing) => typeof val==="boolean" ? (val?"开启":"关闭") : val??missing;
  table.replaceChildren(...Object.entries(labels).map(([k,label])=>{
   const row=document.createElement("tr");
   const th=document.createElement("th");
   th.scope="row"; th.textContent=label; row.append(th);
   const measured=["total_context","slots"].includes(k);
   const running=measured?actual[k]:startupValues[k];
   row.insertCell().textContent=display(data.current[k],"—");
   row.insertCell().textContent=display(data.pending?.[k],"—");
   row.insertCell().textContent=display(running,actual.healthy?"未报告":"—")+
    (!measured && running!=null?"（启动参数）":"");
   return row;
  }));
  for(const [id,log,fallback] of [
   ["runtime-manager-log",data.runtime_log,"暂无操作记录"],
   ["runtime-service-log",data.service_log,"暂无观察台捕获的服务输出"],
   ["runtime-failed-log",data.failed_service_log,""],
  ]){
   const view=el(id), atEnd=view.scrollHeight-view.scrollTop-view.clientHeight<16;
   if(view.textContent!==(log||fallback)){
    view.textContent=log||fallback;
    if(atEnd) view.scrollTop=view.scrollHeight;
   }
  }
  el("runtime-failed").hidden=!data.failed_service_log;
  preview();
  available();
 }
 function available(){
  const busy=posting || !status || status.locked;
  const actual=status?.actual;
  for(const form of [request,startup]) form.querySelector("fieldset").disabled=busy;
  el("runtime-reset").disabled=!status?.routes[profile.value]?.saved;
  el("runtime-start").disabled=busy || actual.healthy || actual.health==="model_mismatch";
  el("runtime-stop").disabled=busy || !actual.healthy || actual.in_flight!==0 || actual.ownership==="unverified";
  el("runtime-restart").disabled=busy || (actual.healthy &&
    (actual.in_flight!==0 || actual.ownership==="unverified"));
 }
 async function refreshRuntime(){
  if(loading || posting) return;
  loading=true;
  try{show(await api("/api/runtime"))}
  catch(e){status=null;el("runtime-state").textContent=e.message;available()}
  finally{loading=false}
 }
 async function submit(action,form){
  notice="";
  posting=true; available();
  try{
   const settings=form?Object.fromEntries([...form.elements]
    .filter(field=>field.name && !field.closest("label").hidden).map(field=>[field.name,value(form,field.name)])):undefined;
   await api("/api/runtime",{
    method:"POST",headers:{"Content-Type":"application/json","X-Lab-Key":token},
    body:JSON.stringify({action,settings,profile:profile.value}),
   });
   if(form) dirty.delete(form);
   if(action==="reset_request") dirty.delete(request);
  }catch(e){
   notice=e.message;
   el("runtime-state").textContent=notice;
   return;
  }finally{posting=false;available()}
  await refreshRuntime();
  if(action!=="save_startup") await refreshModelCapacity();
 }
 for(const [form,action] of [[request,"save_request"],[startup,"save_startup"]]){
  form.addEventListener("input",()=>{dirty.add(form);preview()});
  form.addEventListener("submit",e=>{e.preventDefault();submit(action,form)});
 }
 profile.onchange=()=>{
  dirty.delete(request);
  if(status) show(status);
 };
 el("runtime-reset").onclick=()=>submit("reset_request");
 for(const action of ["start","stop","restart"]){
  el("runtime-"+action).onclick=()=>{
   if(action!=="stop" && dirty.has(startup)){
    el("runtime-state").textContent="请先保存编辑中的服务启动参数。";
    return;
   }
   submit(action);
  };
 }
 el("runtime-check").onclick=refreshRuntime;
 panel.addEventListener("toggle",()=>{
  clearInterval(refreshTimer);
  if(panel.open){refreshRuntime();refreshTimer=setInterval(refreshRuntime,3000)}
 });
})();
