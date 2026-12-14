// Research-only static LNN synthetic augmentation. No inferred timestamps.
import {readFileSync,writeFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';
export const FEATURES=["白细胞","肌酐","钙","葡萄糖","乳酸脱氢酶","白蛋白","C反应蛋白","红细胞压积"];
function parseLnn(csv){
 const [head,...lines]=csv.trim().split(/\r?\n/),h=head.split(",");
 const idx=FEATURES.map(x=>h.indexOf(x)),target=h.indexOf("严重程度");
 if(target<0||idx.some(i=>i<0))throw Error("Missing required columns");
 const uniq=[...new Set(lines)];
 const rows=uniq.map(s=>{const a=s.split(",");if(a.length!==h.length||!["0","1"].includes(a[target])||idx.some(i=>a[i].trim()===""||!Number.isFinite(Number(a[i]))))throw Error("Unexpected schema or missing numeric value");return {x:idx.map(i=>Number(a[i])),y:1-Number(a[target])};});
 if(rows.some(r=>r.x.some(v=>v<0)))throw Error("Unexpected negative raw feature");
 return {rows,raw:lines.length,duplicates:lines.length-uniq.length};
}

function random(seed){let s=seed>>>0;return ()=>{s=(s+0x6D2B79F5)>>>0;let z=Math.imul(s^(s>>>15),s|1);z^=z+Math.imul(z^(z>>>7),z|61);return ((z^(z>>>14))>>>0)/4294967296;};}

function normal(r){return Math.sqrt(-2*Math.log(Math.max(r(),1e-15)))*Math.cos(2*Math.PI*r());}

function ranks(x){const ix=x.map((_,i)=>i).sort((a,b)=>x[a]-x[b]);const out=Array(x.length);for(let j=0;j<ix.length;){let k=j+1;while(k<ix.length&&x[ix[k]]===x[ix[j]])k++;for(let t=j;t<k;t++)out[ix[t]]=(j+k-1)/2;j=k;}return out;}

function moments(a){const mean=a.reduce((s,v)=>s+v,0)/a.length;return {mean,sd:Math.sqrt(a.reduce((s,v)=>s+(v-mean)**2,0)/(a.length-1)),zero_rate:a.filter(v=>v===0).length/a.length};}

function corr(a,b){const ma=moments(a),mb=moments(b);return ma.sd&&mb.sd?a.reduce((s,v,i)=>s+(v-ma.mean)*(b[i]-mb.mean),0)/((a.length-1)*ma.sd*mb.sd):0;}

function cholesky(a){const l=a.map(row=>row.map(()=>0));for(let i=0;i<a.length;i++)for(let j=0;j<=i;j++){let s=a[i][j];for(let k=0;k<j;k++)s-=l[i][k]*l[j][k];if(i===j){if(s<=0)throw Error("Nonpositive covariance");l[i][j]=Math.sqrt(s);}else l[i][j]=s/l[j][j];}return l;}

function generate(train,n=1500,seed=42){
 if(!Number.isInteger(n)||n<2)throw Error("n must be integer >=2");
 const rng=random(seed),d=FEATURES.length,out=[],n1=Math.round(n*train.filter(r=>r.y===1).length/train.length);
 if(n1<1||n1>=n)throw Error("Both classes needed");
 for(const y of [0,1]){
  const rows=train.filter(r=>r.y===y),m=y?n1:n-n1;if(rows.length<3||m<2)throw Error("Insufficient class samples");
  const cols=FEATURES.map((_,j)=>rows.map(r=>r.x[j])),rk=cols.map(ranks);
  // Shrunk Spearman rank correlation is positive definite; correlated Gaussian scores order empirical marginals.
  const l=cholesky(rk.map((a,i)=>rk.map((b,j)=>i===j?1:0.9*corr(a,b))));
  const latent=Array.from({length:m},()=>{const z=FEATURES.map(()=>normal(rng));return l.map((row,i)=>row.slice(0,i+1).reduce((s,v,j)=>s+v*z[j],0));});
  const x=Array.from({length:m},()=>Array(d));
  for(let j=0;j<d;j++){
   const a=cols[j].slice().sort((a,b)=>a-b),zeroCount=a.filter(v=>v===0).length,nz=Math.round(m*zeroCount/a.length),positive=a.filter(v=>v>0);
   const order=latent.map((_,i)=>i).sort((i,k)=>latent[i][j]-latent[k][j]);
   for(let k=0;k<m;k++){
    let v=0;if(k>=nz&&positive.length){const q=(k-nz+0.5)/(m-nz);const p=Math.max(0,Math.min(positive.length-1,q*positive.length-0.5)),lo=Math.floor(p),hi=Math.min(lo+1,positive.length-1);v=positive[lo]+(p-lo)*(positive[hi]-positive[lo]);}
    x[order[k]][j]=Number(v.toFixed(8));
   }
  }
  out.push(...x.map(x=>({x,y})));
 }
 for(let i=out.length-1;i>0;i--){const j=Math.floor(rng()*(i+1));[out[i],out[j]]=[out[j],out[i]];}
 return out;
}

function audit(real,syn){
 const source=new Set(real.map(r=>JSON.stringify(r.x))),keys=syn.map(r=>JSON.stringify(r.x));
 const exact=keys.filter(k=>source.has(k)).length,dup=keys.length-new Set(keys).size;
 const class_stats=[0,1].map(y=>{const a=real.filter(r=>r.y===y),b=syn.filter(r=>r.y===y);
 const ca=FEATURES.map((_,j)=>a.map(r=>r.x[j])),cb=FEATURES.map((_,j)=>b.map(r=>r.x[j]));
 let err=0,pairs=0;for(let i=0;i<ca.length;i++)for(let j=0;j<i;j++){err+=Math.abs(corr(ranks(ca[i]),ranks(ca[j]))-corr(ranks(cb[i]),ranks(cb[j])));pairs++;}
 return {severe:y,real_n:a.length,synthetic_n:b.length,mean_absolute_spearman_difference:err/pairs,features:FEATURES.map((f,j)=>({feature:f,real:moments(ca[j]),synthetic:moments(cb[j])}))};});
 return {exact_source_feature_vectors:exact,duplicate_synthetic_feature_vectors:dup,class_stats};
}
export {parseLnn,generate,audit};
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){
 const [input,output,report,n='1500',seed='42']=process.argv.slice(2);
 if(!input||!output||!report)throw Error('Usage: node generate_lnn_synthetic.mjs TRAIN_ONLY.csv output.csv audit.json [n] [seed]');
 const parsed=parseLnn(readFileSync(input,'utf8')),syn=generate(parsed.rows,Number(n),Number(seed)),checks=audit(parsed.rows,syn);
 if(checks.exact_source_feature_vectors||checks.duplicate_synthetic_feature_vectors)throw Error('Exact vector match; no output written');
 const lines=['synthetic_id,severe,'+FEATURES.join(','),...syn.map((r,i)=>['SYN-LNN-'+String(i+1).padStart(4,'0'),r.y,...r.x].join(','))];
 writeFileSync(output,lines.join('\n')+'\n');
 writeFileSync(report,JSON.stringify({status:'synthetic_static_only',raw_records:parsed.raw,duplicates_removed:parsed.duplicates,seed:Number(seed),...checks},null,2)+'\n');
}
