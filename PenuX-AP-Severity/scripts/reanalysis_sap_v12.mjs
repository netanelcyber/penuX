// Research only: deterministic aggregate exploratory reanalysis, not clinical validation.
import {readFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {join,dirname} from 'node:path';
const specs=[
  {
    "file": "ap_lnn_sanitized.csv",
    "label": "严重程度",
    "features": [
      "白细胞",
      "肌酐",
      "钙",
      "葡萄糖",
      "乳酸脱氢酶",
      "白蛋白",
      "C反应蛋白",
      "红细胞压积"
    ],
    "n": 722,
    "events": 137,
    "doi": "10.1038/s41598-025-01218-5"
  },
  {
    "file": "ap_multiml_sanitized.csv",
    "label": "Diagnostic Result",
    "features": [
      "WBC",
      "Cr",
      "Ca",
      "Glu",
      "LDH",
      "ALB",
      "CRP",
      "HCT"
    ],
    "n": 1289,
    "events": 204,
    "doi": "10.3389/fcimb.2026.1760036"
  }
];
function csv(s){
  const rows=[];let row=[],field="",quoted=false;
  for(let i=0;i<s.length;i++){const c=s[i];if(quoted){if(c==='"'){if(s[i+1]==='"'){field+='"';i++;}else quoted=false;}else field+=c;}else if(c==='"'&&field===""){quoted=true;}else if(c===","){row.push(field);field="";}else if(c==="\n"){row.push(field.replace(/\r$/,""));rows.push(row);row=[];field="";}else field+=c;}
  if(field||row.length){row.push(field.replace(/\r$/,""));rows.push(row);}
  if(quoted)throw Error("Unclosed CSV quote");
  return rows;
}

function shuffle(a,seed){let state=seed>>>0;for(let i=a.length-1;i>0;i--){state=(Math.imul(1664525,state)+1013904223)>>>0;const j=Math.floor(state/4294967296*(i+1));[a[i],a[j]]=[a[j],a[i]];}return a;}

function med(a){const b=a.filter(Number.isFinite).sort((x,y)=>x-y);if(!b.length)return null;const k=b.length>>1;return b.length%2?b[k]:(b[k-1]+b[k])/2;}

function sigmoid(x){return 1/(1+Math.exp(-Math.max(-35,Math.min(35,x))));}

function round(x){return Number.isFinite(x)?Math.round(x*1e6)/1e6:null;}

function wilson(k,n){if(!n)return null;const z=1.95996398454,p=k/n,d=1+z*z/n,c=(p+z*z/(2*n))/d,h=z*Math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d;return [round(Math.max(0,c-h)),round(Math.min(1,c+h))];}

function metrics(y,p){
  const pairs=y.map((v,i)=>[p[i],v]).sort((a,b)=>b[0]-a[0]);const pos=y.reduce((a,b)=>a+b,0),neg=y.length-pos;
  if(!pos||!neg||p.some(v=>!Number.isFinite(v)))throw Error("Missing class or prediction");
  let tp=0,fp=0,auc=0,ap=0,i=0;
  while(i<pairs.length){let j=i,dp=0,dn=0;while(j<pairs.length&&pairs[j][0]===pairs[i][0]){if(pairs[j][1])dp++;else dn++;j++;}
    auc+=dn*(tp+dp/2);tp+=dp;fp+=dn;ap+=(dp/pos)*(tp/(tp+fp));i=j;}
  const cuts=[0.1,0.2,0.3,0.5].map(t=>{let tp=0,tn=0,fp=0,fn=0;y.forEach((v,i)=>{if(p[i]>=t){if(v)tp++;else fp++;}else{if(v)fn++;else tn++;}});
    const se=tp/(tp+fn),sp=tn/(tn+fp);return {threshold:t,tp,tn,fp,fn,sensitivity:round(se),sensitivity_wilson_descriptive: wilson(tp,tp+fn),specificity:round(sp),specificity_wilson_descriptive:wilson(tn,tn+fp),ppv:round(tp/(tp+fp)),npv:round(tn/(tn+fn)),lr_plus:round(se/(1-sp)),lr_minus:round((1-se)/sp)};});
  return {auroc:round(auc/(pos*neg)),average_precision:round(ap),brier:round(p.reduce((s,v,i)=>s+(v-y[i])**2,0)/y.length),mean_predicted_risk:round(p.reduce((a,b)=>a+b,0)/p.length),thresholds:cuts};
}

function analyze(data,spec){
 const [header,...rows]=csv(data);if(new Set(header).size!==header.length||rows.some(r=>r.length!==header.length))throw Error("CSV schema failure");
 const j=header.indexOf(spec.label),idx=spec.features.map(f=>header.indexOf(f));if(j<0||idx.some(i=>i<0))throw Error("Missing columns");
 const y0=rows.map(r=>{if(!["0","1"].includes(r[j].trim()))throw Error("Nonbinary/missing raw label");return 1-Number(r[j]);});
 if(rows.length!==spec.n||y0.reduce((a,b)=>a+b,0)!==spec.events)throw Error("Unexpected count: review provenance before running");
 const groups=new Map(),seen=new Set(),x=[],y=[];let duplicateRows=0;
 rows.forEach((r,k)=>{const key=JSON.stringify(r);if(seen.has(key)){duplicateRows++;return;}seen.add(key);const vals=idx.map(i=>{const v=r[i].trim();return v!==""&&Number.isFinite(Number(v))?Number(v):null;});const g=JSON.stringify(vals);const rowId=x.length;x.push(vals);y.push(y0[k]);if(!groups.has(g))groups.set(g,[]);groups.get(g).push(rowId);});
 // Keep identical selected predictor vectors together, even if their labels differ.
 const bins=[[],[],[]];for(const group of groups.values()){const k=group.reduce((s,i)=>s+y[i],0);bins[k===0?0:k===group.length?1:2].push(group);}
 const folds=Array.from({length:5},()=>[]);let offset=0;bins.forEach((b,k)=>{shuffle(b,42+k);b.forEach((g,i)=>folds[(i+offset)%5].push(...g));offset=(offset+b.length)%5;});
 const pred=Array(x.length).fill(NaN),foldStats=[];
 for(const test of folds){
  const mask=new Set(test),train=x.map((_,i)=>i).filter(i=>!mask.has(i));if(!test.length||!train.length)throw Error("Empty fold");
  const nTrain=train.length,events=train.reduce((s,i)=>s+y[i],0),eventsTest=test.reduce((s,i)=>s+y[i],0);
  if(!events||events===nTrain||!eventsTest||eventsTest===test.length)throw Error("Single class fold");
  const stats=idx.map((_,k)=>{const m=med(train.map(i=>x[i][k]));if(m===null)throw Error("All-missing feature in training fold");const v=train.map(i=>x[i][k]??m);const mu=v.reduce((a,b)=>a+b,0)/nTrain;return {m,mu,sd:Math.sqrt(v.reduce((s,z)=>s+(z-mu)**2,0)/nTrain)||1};});
  const transform=i=>[1,...stats.map((s,k)=>Math.max(-8,Math.min(8,((x[i][k]??s.m)-s.mu)/s.sd))),...stats.map((_,k)=>x[i][k]===null?1:0)];
  const z=train.map(transform),w=Array(z[0].length).fill(0);w[0]=Math.log(events/(nTrain-events));
  for(let step=0;step<600;step++){const grad=Array(w.length).fill(0);for(let a=0;a<z.length;a++){const row=z[a];let score=0;for(let k=0;k<w.length;k++)score+=w[k]*row[k];const err=sigmoid(score)-y[train[a]];for(let k=0;k<w.length;k++)grad[k]+=err*row[k];}for(let k=0;k<w.length;k++)w[k]-=0.05*(grad[k]/nTrain+(k?0.01*w[k]:0));}
  for(const i of test){const row=transform(i);pred[i]=sigmoid(row.reduce((s,v,k)=>s+v*w[k],0));}
  foldStats.push({train:nTrain,test:test.length,test_sap:eventsTest});
 }
 return {dataset:spec.file,source_doi:spec.doi,raw_label_zero_is_sap:true,raw_records:rows.length,raw_sap:spec.events,exact_duplicate_rows_excluded:duplicateRows,analysis_records:y.length,analysis_sap:y.reduce((a,b)=>a+b,0),feature_names:spec.features,missing_counts:Object.fromEntries(spec.features.map((f,k)=>[f,x.filter(r=>r[k]===null).length])),folds:foldStats,metrics:metrics(y,pred)};
}
if(metrics([0,1],[0.1,0.9]).auroc!==1 || metrics([0,1],[0.5,0.5]).auroc!==0.5 || metrics([0,1],[0.5,0.5]).average_precision!==0.5) throw Error('Metric smoke test failed');
const dir=join(dirname(fileURLToPath(import.meta.url)),'..','data','public_sanitized');
const results=specs.map(s=>analyze(readFileSync(join(dir,s.file),'utf8'),s));
console.log(JSON.stringify({status:'exploratory_internal_oof_only',results},null,2));
