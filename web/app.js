"use strict";
const $=id=>document.getElementById(id);
const qa=sel=>[...document.querySelectorAll(sel)];
const state={page:"analyze",mode:"upload",file:null,preview:null,stream:null,live:false,token:0,busy:false,result:null,review:[],history:[],mediaToken:0};
const reviewOptions=["Not reviewed","Correct","Wrong material","Out of scope","Duplicate / part","False detection"];
const categories=["Recyclable","Organic","Hazardous","Residual","Uncertain"];
const el=(tag,text,cls)=>{const node=document.createElement(tag);if(text!==undefined)node.textContent=text;if(cls)node.className=cls;return node;};
function msg(text="",kind=""){const n=$("message");n.hidden=!text;n.textContent=text;n.className="message "+kind;}
function enabled(){
  $("to-compare").disabled=!state.file||state.busy||state.live;
  const cameraReady=!!state.stream&&$("camera").readyState>=2;
  $("analyze-button").disabled=state.busy||!$("model").value|| (state.mode==="live"?!cameraReady:!state.file);
  if(state.live){$("analyze-button").disabled=false;$("analyze-button").textContent="Stop live analysis";}
  else $("analyze-button").textContent=state.mode==="live"?"Start live analysis →":"Analyze waste →";
  for(const id of ["model","device","threshold"])$(id).disabled=state.busy||state.live;
  $("capture").disabled=!cameraReady||state.busy;
  $("camera-start").disabled=state.busy||!!state.stream||!navigator.mediaDevices;
}
async function loadModels(){
  try{
    const res=await fetch("/api/models");if(!res.ok)throw Error("Could not load models");
    const data=await res.json();
    $("model").replaceChildren();
    for(const model of data.models){const o=el("option",model);o.value=model;$("model").append(o);}
    if(!data.models.length){$("model").append(el("option","No trained checkpoint"));$("model").firstChild.value="";msg("No trained checkpoint found. Finish baseline training or place trusted best.pt in models/.","warning");}
    $("api-status").textContent=data.models.length ? data.models.length + (data.models.length===1 ? " model ready" : " models ready") : "No model";
    $("api-dot").classList.toggle("off",!data.models.length);
  }catch(e){$("api-status").textContent="Server unavailable";$("api-dot").classList.add("off");msg(e.message,"error");}
  enabled();
}
function releasePreview(){if(state.preview)URL.revokeObjectURL(state.preview);state.preview=null;}
function clearResult(){
  state.result=null;state.review=[];$("output-image").hidden=true;$("output-image").removeAttribute("src");$("output-placeholder").hidden=false;
  $("result-state").textContent="Awaiting input";
  for(const k of ["total","recyclable","organic","uncertain","time"])$("m-"+k).textContent="—";
  $("detections").replaceChildren();const row=el("tr"),cell=el("td","Analyze an image to see individual detections.","empty-row");cell.colSpan=5;row.append(cell);$("detections").append(row);
  for(const id of ["download-image","download-results","download-review"])$(id).disabled=true;
}
function cancelAnalysis(){state.token++;state.live=false;state.busy=false;}
function stopCamera(){
  const wasLive=state.live;
  state.mediaToken++;cancelAnalysis();
  if(state.stream){state.stream.getTracks().forEach(t=>t.stop());state.stream=null;}
  $("camera").srcObject=null;$("camera").hidden=true;$("camera-start").hidden=state.mode==="upload";$("camera-stop").hidden=true;$("capture").hidden=true;
  $("camera-placeholder").hidden=state.mode==="upload"||!!state.file;enabled();
  if(wasLive){
    $("result-state").textContent="Live analysis stopped";
    $("download-review").disabled=true;
    msg("Live analysis stopped. Camera off.");
  }
}
function setMode(mode){
  stopCamera();releasePreview();state.mode=mode;state.file=null;$("file").value="";
  for(const b of qa("[data-mode]")){b.classList.toggle("active",b.dataset.mode===mode);b.setAttribute("aria-pressed",b.dataset.mode===mode);}
  $("source-label").textContent={upload:"Upload",snapshot:"Camera snapshot",live:"Live video"}[mode];
  $("input-image").hidden=true;$("input-image").removeAttribute("src");$("dropzone").hidden=mode!=="upload";$("camera-placeholder").hidden=mode==="upload";$("camera-start").hidden=mode==="upload";clearResult();clearComparison();msg();enabled();
}
function setFile(file){
  if(!file)return;
  if(file.size>20*1024*1024){msg("Choose an image smaller than 20 MB.","error");return;}
  if(!/^image\/(jpeg|png|webp)$/.test(file.type)){msg("Choose a JPEG, PNG or WEBP image.","error");return;}
  cancelAnalysis();releasePreview();state.file=file;state.preview=URL.createObjectURL(file);
  $("input-image").src=state.preview;$("input-image").hidden=false;$("dropzone").hidden=true;$("camera-placeholder").hidden=true;$("camera").hidden=true;clearResult();clearComparison();msg();enabled();
}
async function startCamera(){
  if(!navigator.mediaDevices?.getUserMedia){msg("Camera requires a supported browser on localhost.","error");return;}
  const mediaToken=++state.mediaToken;
  try{
    const stream=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:1280},height:{ideal:720}},audio:false});
    if(mediaToken!==state.mediaToken||state.mode==="upload"||state.page!=="analyze"){stream.getTracks().forEach(t=>t.stop());return;}
    state.stream=stream;
    for(const track of stream.getVideoTracks()) track.addEventListener("ended",()=>{
      if(state.stream===stream){stopCamera();msg("Camera disconnected.","warning");}
    });
    $("camera").srcObject=stream;$("camera").hidden=false;$("input-image").hidden=true;$("camera-placeholder").hidden=true;$("camera-start").hidden=true;$("camera-stop").hidden=false;$("capture").hidden=state.mode!=="snapshot";msg();enabled();
  }catch(e){msg("Camera could not start: "+e.message,"error");enabled();}
}
function frameBlob(maxWidth=1280){
  return new Promise((resolve,reject)=>{
    const video=$("camera");if(!video.videoWidth)return reject(Error("Camera is not ready."));
    const ratio=Math.min(1,maxWidth/video.videoWidth),canvas=document.createElement("canvas");
    canvas.width=Math.round(video.videoWidth*ratio);canvas.height=Math.round(video.videoHeight*ratio);
    canvas.getContext("2d").drawImage(video,0,0,canvas.width,canvas.height);
    canvas.toBlob(blob=>blob?resolve(blob):reject(Error("Could not capture frame.")),"image/jpeg",.9);
  });
}
async function capture(){
  const token=state.mediaToken;
  try{const blob=await frameBlob();if(token!==state.mediaToken)return;setFile(new File([blob],"snapshot.jpg",{type:"image/jpeg"}));stopCamera();}
  catch(e){msg(e.message,"error");}
}
function renderResult(result,live=false){
  state.result=result;state.review=result.rows.map(()=>"Not reviewed");
  $("output-image").src=result.image;$("output-image").hidden=false;$("output-placeholder").hidden=true;$("result-state").textContent=live?"Live analysis":"Analysis complete";
  $("m-total").textContent=result.rows.length;$("m-recyclable").textContent=result.counts.Recyclable;$("m-organic").textContent=result.counts.Organic;$("m-uncertain").textContent=result.counts.Uncertain;$("m-time").textContent=result.processing_ms.toFixed(0)+" ms";
  const tbody=$("detections");tbody.replaceChildren();
  if(!result.rows.length){const r=el("tr"),c=el("td","No detections above the current detection threshold.","empty-row");c.colSpan=5;r.append(c);tbody.append(r);}
  result.rows.forEach((r,i)=>{
    const tr=el("tr");tr.append(el("td","#"+(i+1)),el("td",r.label),el("td",(r.confidence*100).toFixed(1)+"%","confidence"));
    const cat=el("td");cat.append(el("span",r.category,"tag "+r.category));tr.append(cat);
    const review=el("td");const select=el("select",undefined,"review-select");select.setAttribute("aria-label","Review detection "+(i+1));select.disabled=live;
    for(const option of reviewOptions){const o=el("option",option);o.value=option;select.append(o);}
    select.addEventListener("change",()=>{state.review[i]=select.value;});review.append(select);tr.append(review);tbody.append(tr);
  });
  $("download-image").disabled=false;$("download-results").disabled=false;$("download-review").disabled=live||!result.rows.length;
  if(!result.rows.length)msg("No objects detected. This does not establish that the image contains no waste.","warning");
  else if(!live)msg("Review every prediction, including high-confidence results. Suggestions are not verified disposal instructions.","warning");
}
async function requestAnalysis(blob,token,live){
  if(!blob||!$("model").value)throw Error("Choose an image and an available model.");
  const query=new URLSearchParams({model:$("model").value,device:$("device").value,threshold:(+$("threshold").value/100).toString()});
  const response=await fetch("/api/analyze?"+query,{method:"POST",headers:{"Content-Type":"application/octet-stream"},body:blob});
  const data=await response.json();
  if(!response.ok)throw Error(typeof data.detail==="string"?data.detail:"Invalid analysis request");
  if(token!==state.token)return;
  renderResult(data,live);
  if(!live){
    const materials={};for(const r of data.rows)materials[r.label]=(materials[r.label]||0)+1;
    state.history.push({time:new Date().toISOString(),model:data.model,device:data.device,source:state.mode,threshold:data.threshold,detection_threshold:data.detection_threshold,total:data.rows.length,counts:{...data.counts},materials,ms:data.processing_ms});
    if(state.history.length>200)state.history.shift();
  }
}
async function analyze(){
  if(state.live){stopCamera();return;}
  if(state.busy)return;
  const live=state.mode==="live";
  const token=++state.token;state.busy=true;state.live=live;clearResult();msg(live?"Live analysis running. Stop before changing settings.":"Analyzing image…");enabled();
  try{
    if(live){
      while(state.live&&token===state.token){
        const blob=await frameBlob(640);if(token!==state.token)break;
        await requestAnalysis(blob,token,true);
        await new Promise(r=>setTimeout(r,100));
      }
    }else await requestAnalysis(state.file,token,false);
  }catch(e){if(token===state.token){if(live)stopCamera();msg(e.message,"error");$("result-state").textContent="Analysis failed";}}
  finally{if(token===state.token){state.busy=false;state.live=false;enabled();}}
}
function csv(rows){return rows.map(row=>row.map(x=>'"'+String(x??"").replaceAll('"','""')+'"').join(",")).join("\r\n");}
function download(content,name,mime){const url=URL.createObjectURL(new Blob([content],{type:mime}));const a=el("a");a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
function downloadResults(includeReview){
  if(!state.result)return;
  const data=state.result;
  const headers=["object_id","class_id","predicted_material","confidence","x1","y1","x2","y2","suggested_category","decision_reason","model","device","decision_threshold","detection_threshold"];
  if(includeReview)headers.push("human_review");
  const rows=data.rows.map((r,i)=>{const row=[i+1,r.class_id,r.label,r.confidence,...r.bbox,r.category,r.reason,data.model,data.device,data.threshold,data.detection_threshold];if(includeReview)row.push(state.review[i]);return row;});
  download(csv([headers,...rows]),includeReview?"prediction_review.csv":"waste_detection.csv","text/csv;charset=utf-8");
}
function chart(target,counts){
  const node=$(target);node.replaceChildren();const entries=Object.entries(counts);if(!entries.length||!entries.some(([,v])=>v)){node.append(el("p","No detections recorded.","muted"));return;}
  const max=Math.max(...entries.map(x=>x[1]),1);for(const [name,value] of entries){const row=el("div",undefined,"chart-row");row.append(el("span",name));const bar=el("div",undefined,"bar"),fill=el("div");fill.style.width=100*value/max+"%";bar.append(fill);row.append(bar,el("span",value,"chart-value"));node.append(row);}
}
function dashboard(){
  const total=state.history.reduce((sum,r)=>sum+r.total,0),counts=Object.fromEntries(categories.map(c=>[c,0])),materials={};
  for(const r of state.history){for(const c of categories)counts[c]+=r.counts[c]||0;for(const [m,n] of Object.entries(r.materials))materials[m]=(materials[m]||0)+n;}
  const times=state.history.map(r=>r.ms).sort((a,b)=>a-b);const mid=Math.floor(times.length/2);const median=times.length?(times.length%2?times[mid]:(times[mid-1]+times[mid])/2):null;
  $("dashboard-metrics").replaceChildren();
  for(const [label,value] of [["Scans",state.history.length],["Detections",total],["Needs review",counts.Uncertain],["Median processing",median===null?"—":median.toFixed(0)+" ms"]]){const card=el("div",undefined,"metric card");card.append(el("span",label),el("strong",value));$("dashboard-metrics").append(card);}
  chart("category-chart",counts);chart("material-chart",materials);
  const tbody=$("history");tbody.replaceChildren();
  if(!state.history.length){const r=el("tr"),c=el("td","No scans yet. Start with Waste detection.","empty-row");c.colSpan=7;r.append(c);tbody.append(r);}
  for(const h of [...state.history].reverse()){const r=el("tr");for(const v of [new Date(h.time).toLocaleString(),h.model,h.source,h.device==="cpu"?"CPU":"GPU",h.total,h.counts.Uncertain,h.ms.toFixed(0)+" ms"])r.append(el("td",v));tbody.append(r);}
  $("export-history").disabled=!state.history.length;$("clear-history").disabled=!state.history.length;
}
function navigate(page){
  if(!["analyze","compare","dashboard","guide"].includes(page))page="analyze";
  if(page!=="analyze"){
    if(state.live||state.busy){clearResult();msg();}
    stopCamera();
  }
  if(page!=="compare"&&comparison.controller)clearComparison();
  state.page=page;for(const p of qa(".page"))p.hidden=p.id!==page;for(const b of qa("[data-page]")){b.classList.toggle("active",b.dataset.page===page);b.setAttribute("aria-current",b.dataset.page===page?"page":"false");}$("page-name").textContent={analyze:"Waste detection",compare:"Compare models",dashboard:"Session analytics",guide:"Sorting guide"}[page];if(page==="dashboard")dashboard();}
for(const b of qa("[data-page]"))b.addEventListener("click",()=>navigate(b.dataset.page));
for(const b of qa("[data-mode]"))b.addEventListener("click",()=>setMode(b.dataset.mode));
document.querySelector(".brand").addEventListener("click",e=>{e.preventDefault();navigate("analyze");});
$("threshold").addEventListener("input",()=>{$("threshold-value").textContent=$("threshold").value+"%";clearResult();});
for(const id of ["model","device"])$(id).addEventListener("change",()=>{clearResult();enabled();});
$("file").addEventListener("change",e=>setFile(e.target.files[0]));
for(const event of ["dragenter","dragover"])$("dropzone").addEventListener(event,e=>{e.preventDefault();$("dropzone").classList.add("drag");});
for(const event of ["dragleave","drop"])$("dropzone").addEventListener(event,e=>{e.preventDefault();$("dropzone").classList.remove("drag");});
$("dropzone").addEventListener("drop",e=>setFile(e.dataTransfer.files[0]));
$("reset").addEventListener("click",()=>setMode(state.mode));
$("camera-start").addEventListener("click",startCamera);$("camera-stop").addEventListener("click",stopCamera);$("capture").addEventListener("click",capture);$("camera").addEventListener("loadeddata",enabled);
$("analyze-button").addEventListener("click",analyze);
$("download-image").addEventListener("click",()=>{if(state.result){const a=el("a");a.href=state.result.image;a.download="waste_detection.png";a.click();}});
$("download-results").addEventListener("click",()=>downloadResults(false));$("download-review").addEventListener("click",()=>downloadResults(true));
$("export-history").addEventListener("click",()=>{const rows=state.history.map(h=>[h.time,h.model,h.device,h.source,h.threshold,h.detection_threshold,h.total,h.ms,...categories.map(c=>h.counts[c]||0)]);download(csv([["time_utc","model","device","source","decision_threshold","detection_threshold","detections","processing_ms",...categories],...rows]),"scan_history.csv","text/csv;charset=utf-8");});
$("clear-history").addEventListener("click",()=>{if(confirm("Clear all scan summaries from this session?")){state.history=[];dashboard();}});
window.addEventListener("pagehide",stopCamera);
