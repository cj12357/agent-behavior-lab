const el=id=>document.getElementById(id);
async function api(url,options){
 const response=await fetch(url,options);
 const body=await response.json();
 if(!response.ok)throw Error(body.error||"请求失败");
 return body;
}
let token="";
function refreshModelCapacity(){window.parent.postMessage({type:"abl-runtime-updated"},location.origin)}
api("/api/v2/session").then(d=>{
 token=d.token;
 const panel=el("runtime-panel");
 panel.open=false;panel.open=true;el("runtime-check").click();
}).catch(e=>{
 el("runtime-state").textContent=e.message;
});
