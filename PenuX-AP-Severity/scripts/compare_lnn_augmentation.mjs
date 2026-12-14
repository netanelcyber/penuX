// Exploratory static comparison; no time or clinical alpha claims.
import {readFileSync,writeFileSync} from 'node:fs';
import {FEATURES,parseLnn,generate} from './generate_lnn_synthetic.mjs';
function random(seed){let s=seed>>>0;return ()=>{s=(s+0x6D2B79F5)>>>0;let z=Math.imul(s^(s>>>15),s|1);z^=z+Math.imul(z^(z>>>7),z|61);return ((z^(z>>>14))>>>0)/4294967296;};}

function moments(a){const mean=a.reduce((s,v)=>s+v,0)/a.length;return {mean,sd:Math.sqrt(a.reduce((s,v)=>s+(v-mean)**2,0)/(a.length-1)),zero_rate:a.filter(v=>v===0).length/a.length};}

function shuffle(a,seed){const r=random(seed);for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]];}return a;}

function split(rows,k,seed){
 const groups=new Map();rows.forEach((r,i)=>{const key=JSON.stringify(r.x);if(!groups.has(key))groups.set(key,[]);groups.get(key).push(i);});
 const bins=[[],[],[]];for(const g of groups.values()){const n=g.reduce((s,i)=>s+rows[i].y,0);bins[n===0?0:n===g.length?1:2].push(g);}
 const folds=Array.from({length:k},()=>[]);let offset=0;bins.forEach((b,j)=>{shuffle(b,seed+j).forEach((g,i)=>folds[(offset+i)%k].push(...g));offset=(offset+b.length)%k;});
 return folds.map(test=>{const set=new Set(test),train=rows.map((_,i)=>i).filter(i=>!set.has(i));if(![train,test].every(ids=>new Set(ids.map(i=>rows[i].y)).size===2))throw Error("Single-class fold");return {train,test};});
}

function sigmoid(x){return 1/(1+Math.exp(-Math.max(-35,Math.min(35,x))));}

function fit(real,syn){
 const stats=FEATURES.map((_,j)=>moments(real.map(r=>r.x[j])));
 const tr=r=>[1,...r.x.map((v,j)=>Math.max(-8,Math.min(8,(v-stats[j].mean)/(stats[j].sd||1)))),...r.x.map(v=>Number(v===0))];
 const rows=real.concat(syn),x=rows.map(tr),y=rows.map(r=>r.y),d=x[0].length,w=new Float64Array(d),grad=new Float64Array(d);
 const prev=y.reduce((a,b)=>a+b,0)/y.length;w[0]=Math.log(prev/(1-prev));
 for(let it=0;it<600;it++){grad.fill(0);for(let i=0;i<x.length;i++){let s=0;const z=x[i];for(let j=0;j<d;j++)s+=w[j]*z[j];const e=sigmoid(s)-y[i];for(let j=0;j<d;j++)grad[j]+=e*z[j];}for(let j=0;j<d;j++)w[j]-=0.05*(grad[j]/x.length+(j?0.01*w[j]:0));}
 return r=>sigmoid(tr(r).reduce((s,v,j)=>s+v*w[j],0));
}

function counts(y,p,t){let tp=0,fp=0,tn=0,fn=0;for(let i=0;i<y.length;i++){const a=Array.isArray(t)?t[i]:t;if(p[i]>=a){if(y[i])tp++;else fp++;}else if(y[i])fn++;else tn++;}return {tp,fp,tn,fn};}

function fbeta(c,b){return ((1+b*b)*c.tp)/((1+b*b)*c.tp+b*b*c.fn+c.fp||1);}

function threshold(y,p){let best=-1,cut=0;for(let i=1;i<=99;i++){const t=i/100,s=fbeta(counts(y,p,t),4);if(s>=best){best=s;cut=t;}}return cut;}

function metrics(y,p,t){
 const c=counts(y,p,t),pos=c.tp+c.fn,neg=c.tn+c.fp,pa=p.map((v,i)=>[v,y[i]]).sort((a,b)=>b[0]-a[0]);let tp=0,fp=0,auc=0,ap=0;
 for(let i=0;i<pa.length;){let j=i,dp=0,dn=0;while(j<pa.length&&pa[j][0]===pa[i][0]){if(pa[j][1])dp++;else dn++;j++;}auc+=dn*(tp+dp/2);tp+=dp;fp+=dn;ap+=dp/pos*tp/(tp+fp);i=j;}
 return {...c,auroc:auc/(pos*neg),auprc:ap,f4:fbeta(c,4),f2:fbeta(c,2),f1:fbeta(c,1),sensitivity:c.tp/pos,specificity:c.tn/neg,ppv:c.tp+c.fp?c.tp/(c.tp+c.fp):null,npv:c.tn+c.fn?c.tn/(c.tn+c.fn):null,brier:p.reduce((s,v,i)=>s+(v-y[i])**2,0)/p.length,log_loss:-p.reduce((s,v,i)=>{const q=Math.min(1-1e-15,Math.max(1e-15,v));return s+y[i]*Math.log(q)+(1-y[i])*Math.log(1-q);},0)/p.length};
}

function run(parsed){
 const rows=parsed.rows,y=rows.map(r=>r.y),methods=["real_only","real_plus_1500"],p=methods.map(()=>Array(rows.length).fill(NaN)),t=methods.map(()=>Array(rows.length).fill(NaN)),folds=[];
 let generated=0;
 for(const [f,outer] of split(rows,5,42).entries()){
  const train=outer.train.map(i=>rows[i]),test=outer.test.map(i=>rows[i]),innerP=methods.map(()=>Array(train.length).fill(NaN));
  for(const [g,inner] of split(train,3,100+f*10).entries()){
   const it=inner.train.map(i=>train[i]),syn=generate(it,1500,1000+f*10+g);generated+=syn.length;
   for(let m=0;m<2;m++){const predict=fit(it,m?syn:[]);for(const i of inner.test)innerP[m][i]=predict(train[i]);}
  }
  const syn=generate(train,1500,2000+f);generated+=syn.length;
  const fold={fold:f+1,real_train:train.length,real_test:test.length,real_test_sap:test.filter(r=>r.y).length,synthetic_train:syn.length,synthetic_sap:syn.filter(r=>r.y).length};
  for(let m=0;m<2;m++){
   const cut=threshold(train.map(r=>r.y),innerP[m]),predict=fit(train,m?syn:[]);
   for(const i of outer.test){p[m][i]=predict(rows[i]);t[m][i]=cut;}
   fold[methods[m]]={threshold:cut,...metrics(test.map(r=>r.y),outer.test.map(i=>p[m][i]),cut)};
  }folds.push(fold);
 }
 if(p.some(a=>a.some(v=>!Number.isFinite(v))))throw Error("Missing predictions");
 const result=Object.fromEntries(methods.map((m,j)=>[m,metrics(y,p[j],t[j])]));
 return {status:"exploratory_static_internal_nested_cv_only",raw_records:parsed.raw,duplicates_removed:parsed.duplicates,real_records:rows.length,real_sap:y.reduce((a,b)=>a+b,0),features:FEATURES,outer_folds:5,inner_folds:3,synthetic_per_augmented_fit:1500,synthetic_records_generated_across_fits:generated,synthetic_test_records:0,alpha:null,half_hour_performance:null,notes:["Identical 8-feature vectors grouped across folds; patient identities unavailable.","Zeros preserved as observed raw values plus indicators; timing and zero semantics unverified.","Fixed logistic regression with 600 gradient iterations, LR 0.05, L2 0.01, train-real scaling; threshold chosen on inner real out-of-fold F4.","Synthetic generator fit separately on real training rows for every augmented fit, never on outer or inner validation records.","Pooled out-of-fold metrics; not external or clinical validation."],metrics:result,folds};
}
const [input,output]=process.argv.slice(2);
if(!input||!output)throw Error('Usage: node compare_lnn_augmentation.mjs input.csv report.json');
writeFileSync(output,JSON.stringify(run(parseLnn(readFileSync(input,'utf8'))),null,2)+'\n');
