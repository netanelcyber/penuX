// PenuX first-episode deterioration model. Investigational only.
import {readFileSync,writeFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';
const LABS=["wbc","creatinine","calcium","glucose","ldh","albumin","crp","hematocrit"];
const FEATURES=["wbc","creatinine","calcium","glucose","ldh","albumin","crp","hematocrit","wbc_memory","creatinine_memory","calcium_memory","glucose_memory","ldh_memory","albumin_memory","crp_memory","hematocrit_memory","wbc_slope","creatinine_slope","calcium_slope","glucose_slope","ldh_slope","albumin_slope","crp_slope","hematocrit_slope"];
function memoryUpdate(previous,current,elapsed,k){
 if(![previous,current,elapsed,k].every(Number.isFinite)||elapsed<0||k<=0)throw Error("Invalid observed memory input");
 return current+(previous-current)*Math.exp(-k*elapsed);
}

function flow(mass,rates,dt){
 if(!Number.isFinite(mass)||mass<0||!Number.isFinite(dt)||dt<0||rates.some(x=>!Number.isFinite(x)||x<0))throw Error("Invalid flow");
 const total=rates.reduce((s,x)=>s+x,0);
 if(!Number.isFinite(total))throw Error("Invalid total hazard");
 if(total===0||dt===0)return {stay:mass,exit:rates.map(()=>0)};
 const exitMass=mass*(-Math.expm1(-total*dt));
 return {stay:mass*Math.exp(-total*dt),exit:rates.map(x=>exitMass*(x/total))};
}

function forecast({rates,horizon=72,step=.125,reportEvery=.5,initial="no_failure",age=0,startTime=0}){
 // First-episode semi-Markov state model; time is hours after admission.
 // Rates callback takes elapsed forecast time plus admission time and OF age.
 if(typeof rates!=="function"||![horizon,step,reportEvery,age,startTime].every(Number.isFinite)||horizon<=0||step<=0||step>.5||reportEvery<step||startTime<0||age<0||age>=48||!["no_failure","active_failure"].includes(initial)||Math.abs(reportEvery/step-Math.round(reportEvery/step))>1e-9||Math.abs(horizon/reportEvery-Math.round(horizon/reportEvery))>1e-9||initial==="active_failure"&&age>startTime)throw Error("Invalid forecast grid or initial state");
 const N=Math.round(horizon/step),stride=Math.round(reportEvery/step);
 if(N>20000)throw Error("Grid too large");
 let p0=initial==="no_failure"?1:0,cohorts=initial==="active_failure"?[{age,mass:1}]:[],sap=0,recovery=0,deathBeforeFailure=0,deathDuringFailure=0,dischargeBeforeFailure=0,dischargeDuringFailure=0,onset=initial==="active_failure"?1:0;
 function advance(c,t,dt,next){
  if(c.mass===0)return;
  const travel=Math.min(dt,48-c.age),r=rates({state:"active_failure",time:startTime+t+travel/2,age:c.age+travel/2});
  const f=flow(c.mass,[r.recovery,r.death,r.discharge],travel);
  recovery+=f.exit[0];deathDuringFailure+=f.exit[1];dischargeDuringFailure+=f.exit[2];
  if(c.age+travel>=48-1e-10)sap+=f.stay;
  else if(f.stay>0)next.push({age:c.age+travel,mass:f.stay});
 }
 function snapshot(t){
  const active=cohorts.reduce((s,c)=>s+c.mass,0),total=p0+active+sap+recovery+deathBeforeFailure+deathDuringFailure+dischargeBeforeFailure+dischargeDuringFailure;
  if(Math.abs(total-1)>1e-9)throw Error("Probability mass not conserved: "+total);
  return {hours_ahead:t,no_failure:p0,active_first_failure:active,ever_first_failure:onset,ever_sap:sap,recovery_before_sap:recovery,death_before_failure:deathBeforeFailure,death_during_failure_before_sap:deathDuringFailure,discharge_before_failure:dischargeBeforeFailure,discharge_during_failure_before_sap:dischargeDuringFailure,total};
 }
 const results=[snapshot(0)];
 for(let n=0;n<N;n++){
  const t=n*step,next=[];
  for(const c of cohorts)advance(c,t,step,next);
  if(p0>0){
   const r=rates({state:"no_failure",time:startTime+t+step/2,age:0}),f=flow(p0,[r.organ_failure,r.death,r.discharge],step);
   p0=f.stay;onset+=f.exit[0];deathBeforeFailure+=f.exit[1];dischargeBeforeFailure+=f.exit[2];
   // New failures enter at midpoint of the step (second-order quadrature approximation);
   // then age deterministically along the PDE characteristic.
   advance({age:0,mass:f.exit[0]},t+step/2,step/2,next);
  }
  cohorts=next;
  if((n+1)%stride===0)results.push(snapshot((n+1)*step));
 }
 return results;
}

function fitCauseSpecific(intervals,featureNames,lambda=1,minEventPatients=20){
 // Piecewise exponential survival model, Poisson exposure likelihood.
 // Rows must be verified REAL risk intervals with exact exposure and time-available predictors.
 if(!Array.isArray(intervals)||!intervals.length||!Array.isArray(featureNames)||!featureNames.length||new Set(featureNames).size!==featureNames.length||featureNames.some(k=>!FEATURES.includes(k))||!Number.isFinite(lambda)||lambda<=0||!Number.isInteger(minEventPatients)||minEventPatients<20)throw Error("Invalid training configuration");
 const causes={no_failure:["organ_failure","death","discharge"],active_failure:["recovery","death","discharge"]};
 const groups=new Map();
 for(const r of intervals){
  if(typeof r.patient_id!=="string"||!r.patient_id.trim()||!causes[r.state]||!["none","censored",...causes[r.state],...(r.state==="active_failure"?["sap_boundary"]:[])].includes(r.event)||![r.start_hour,r.exposure_hours,r.age_hours].every(Number.isFinite)||r.start_hour<0||r.exposure_hours<=0||r.age_hours<0||r.state==="no_failure"&&r.age_hours!==0||r.state==="active_failure"&&(r.age_hours>=48||r.age_hours+r.exposure_hours>48+1e-9||r.age_hours>r.start_hour+1e-9)||featureNames.some(k=>typeof r.features?.[k]!=="number"||!Number.isFinite(r.features[k])))throw Error("Invalid audited interval");
  if(r.event==="sap_boundary"&&Math.abs(r.age_hours+r.exposure_hours-48)>1e-8)throw Error("Invalid SAP boundary");
  if(!groups.has(r.patient_id))groups.set(r.patient_id,[]);
  groups.get(r.patient_id).push(r);
 }
 // One audited admission per patient; a first-episode path only.
 for(const g of groups.values()){
  g.sort((a,b)=>a.start_hour-b.start_hour);
  for(let i=1;i<g.length;i++){
   const a=g[i-1],b=g[i],end=a.start_hour+a.exposure_hours;
   if(Math.abs(b.start_hour-end)>1e-8)throw Error("Non-contiguous risk history");
   if(!["none","organ_failure"].includes(a.event))throw Error("Interval after terminal event");
   if(a.event==="organ_failure"?(b.state!=="active_failure"||b.age_hours!==0):(b.state!==a.state||Math.abs(b.age_hours-(a.state==="active_failure"?a.age_hours+a.exposure_hours:0))>1e-8))throw Error("Invalid state transition");
  }
 }
 const model={features:featureNames,lambda,states:{},status:"research_only_not_validated",n_patients:groups.size};
 for(const [state,events] of Object.entries(causes)){
  const rs=intervals.filter(r=>r.state===state);
  if(!rs.length)throw Error("Missing observed state: "+state);
  const names=[...featureNames,"log_admission_hour",...(state==="active_failure"?["log_failure_age"]:[])];
  const raw=rs.map(r=>[...featureNames.map(k=>r.features[k]),Math.log1p(r.start_hour),...(state==="active_failure"?[Math.log1p(r.age_hours)]:[])]);
  const sumExposure=rs.reduce((s,r)=>s+r.exposure_hours,0);
  const means=names.map((_,j)=>raw.reduce((s,x,i)=>s+x[j]*rs[i].exposure_hours,0)/sumExposure);
  const scales=names.map((_,j)=>Math.sqrt(raw.reduce((s,x,i)=>s+(x[j]-means[j])**2*rs[i].exposure_hours,0)/sumExposure)||1);
  const X=raw.map(x=>[1,...x.map((v,j)=>(v-means[j])/scales[j])]),d=X[0].length;
  const fitted={names,means,scales,events:{}};
  for(const cause of events){
   const eventPatients=new Set(rs.filter(r=>r.event===cause).map(r=>r.patient_id)).size;
   const y=rs.map(r=>Number(r.event===cause)),n=y.reduce((s,v)=>s+v,0);
   if(eventPatients<minEventPatients)throw Error("Insufficient observed event patients for "+state+"/"+cause+": "+eventPatients);
   let w=Array(d).fill(0);w[0]=Math.log(n/sumExposure);
   function objective(v,gradient=false){
    let loss=0,g=Array(d).fill(0);
    for(let i=0;i<X.length;i++){
     let z=X[i].reduce((s,x,j)=>s+x*v[j],0);
     if(!Number.isFinite(z)||z>650)return {loss:Infinity,g};
     const mu=rs[i].exposure_hours*Math.exp(z);
     loss+=mu-y[i]*z;
     if(gradient)for(let j=0;j<d;j++)g[j]+=(mu-y[i])*X[i][j];
    }
    for(let j=1;j<d;j++){loss+=lambda*v[j]*v[j]/2;g[j]+=lambda*v[j];}
    return {loss,g};
   }
   // Backtracked gradient descent; refuse unconverged fits.
   let converged=false;
   for(let it=0;it<3000;it++){
    const {loss,g}=objective(w,true),norm=Math.sqrt(g.reduce((s,v)=>s+v*v,0));
    if(!Number.isFinite(loss)||!Number.isFinite(norm))throw Error("Nonfinite fit");
    if(norm/Math.max(1,n)<1e-5){converged=true;break;}
    let step=1/Math.max(1,n),accepted=false;
    for(let j=0;j<40;j++){
     let candidate=w.map((v,k)=>v-step*g[k]);
     if(objective(candidate).loss<=loss-1e-4*step*norm*norm){w=candidate;accepted=true;break;}
     step/=2;
    }
    if(!accepted)break;
   }
   if(!converged)throw Error("Fit did not converge: "+state+"/"+cause);
   fitted.events[cause]={coefficients:w,events:n,event_patients:eventPatients,exposure_hours:sumExposure};
  }
  model.states[state]=fitted;
 }
 return model;
}

function fittedRates(model,observedFeatures){
 // Hold observed predictors fixed over forecast. No actual future covariates.
 if(model?.status!=="research_only_not_validated"||model.features.some(k=>!Number.isFinite(observedFeatures[k])))throw Error("Invalid fitted model or observed features");
 return ({state,time,age})=>{
  const f=model.states[state],raw=[...model.features.map(k=>observedFeatures[k]),Math.log1p(time),...(state==="active_failure"?[Math.log1p(age)]:[])],x=[1,...raw.map((v,j)=>(v-f.means[j])/f.scales[j])];
  return Object.fromEntries(Object.entries(f.events).map(([k,v])=>{const z=x.reduce((s,a,j)=>s+a*v.coefficients[j],0),rate=Math.exp(z);if(!Number.isFinite(rate))throw Error("Unbounded extrapolation");return [k,rate];}));
 };
}

function mathChecks(){
 const checks=[];
 const near=(a,b,tol=1e-9)=>{if(Math.abs(a-b)>tol)throw Error(`Math check failed ${a} vs ${b}`);};
 // These are analytical rate fixtures, not patient records or clinical estimates.
 near(memoryUpdate(4,8,2,.35),8-4*Math.exp(-.7));checks.push("exact constant-input memory solution");
 let a=forecast({horizon:24,rates:()=>({organ_failure:0,death:0,discharge:0,recovery:0})}).at(-1);near(a.no_failure,1);near(a.ever_sap,0);checks.push("zero transition rates");
 const rates=({state})=>state==="no_failure"?{organ_failure:.04,death:.01,discharge:.02}:{recovery:.03,death:.01,discharge:0};
 let r=forecast({horizon:72,rates}),z=r.find(x=>x.hours_ahead===24);
 near(z.no_failure,Math.exp(-.07*24));near(z.ever_first_failure,.04/.07*(1-Math.exp(-.07*24)));
 if(r.some(x=>Math.abs(x.total-1)>1e-9||x.ever_sap<-1e-12))throw Error("Mass");
 if(r.filter(x=>x.hours_ahead<=48).some(x=>x.ever_sap>1e-12))throw Error("Early SAP");
 checks.push("analytical competing-risk incidence and conservation at every output");
 let p=forecast({horizon:48,startTime:0,initial:"active_failure",age:0,rates:()=>({recovery:.03,death:.01,discharge:0})}).at(-1);
 near(p.ever_sap,Math.exp(-.04*48));near(p.active_first_failure,0);checks.push("persistent first failure boundary survival");
 const exact=.04*Math.exp(-.04*48)/.07*(1-Math.exp(-.07*(72-48)));
 near(r.at(-1).ever_sap,exact,1e-5);
 const finer=forecast({horizon:72,step:.0625,rates}).at(-1).ever_sap;
 if(Math.abs(finer-exact)>Math.abs(r.at(-1).ever_sap-exact)+1e-12)throw Error("Convergence");
 checks.push("analytic PDE boundary flux and grid refinement");
 return {checks,passed:checks.length,clinical_records_used:0,clinical_fit_performed:false,clinical_metrics_available:false};
}
export {memoryUpdate,forecast,fitCauseSpecific,fittedRates,mathChecks,FEATURES};
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){
 if(process.argv[2]==='--self-test'){console.log(JSON.stringify(mathChecks(),null,2));}
 else{
  const [input,output]=process.argv.slice(2);
  if(!input||!output)throw Error('Usage: node deterioration_ode_pde.mjs --self-test OR approved-input.json model.json');
  const d=JSON.parse(readFileSync(input,'utf8'));
  if(d.attest_real_data_and_temporal_outcome_audit!==true)throw Error('Approved real longitudinal records and time/outcome audit required');
  const model=fitCauseSpecific(d.intervals,d.features,d.lambda??1,d.min_event_patients??20);
  writeFileSync(output,JSON.stringify(model,null,2)+'\n',{mode:0o600});
 }
}
