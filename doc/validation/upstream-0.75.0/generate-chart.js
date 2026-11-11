const fs = require('fs'), path = require('path');
const dir = __dirname;
const data = JSON.parse(fs.readFileSync(path.join(dir, 'cli-samples.json'), 'utf8'));
const median = values => {
  const a = [...values].sort((a,b)=>a-b);
  return (a[(a.length-1)>>1]+a[a.length>>1])/2;
};
const quantile = (values, q) => {
  const a = [...values].sort((a,b)=>a-b), p=(a.length-1)*q, lo=Math.floor(p);
  return a[lo]+(a[Math.min(lo+1,a.length-1)]-a[lo])*(p-lo);
};
const rows = data.configurations.map(config => {
  const all = data.samples.filter(s=>s.mode===config.mode&&s.workers===config.workers);
  const baseline=all.filter(s=>s.label==='baseline'), candidate=all.filter(s=>s.label==='candidate');
  const ratios=baseline.map(b=>candidate.find(c=>c.pair===b.pair).nanoseconds/b.nanoseconds);
  return {mode:config.mode, workers:config.workers, pairs:baseline.length,
    baselineMs:median(baseline.map(s=>s.nanoseconds))/1e6,
    candidateMs:median(candidate.map(s=>s.nanoseconds))/1e6,
    pairedRatio:median(ratios),
    baselineRssKiB:median(baseline.map(s=>s.maxRssKiB)),
    candidateRssKiB:median(candidate.map(s=>s.maxRssKiB)),
    minRatio:Math.min(...ratios), maxRatio:Math.max(...ratios),
    baselineIqr:[.25,.75].map(q=>quantile(baseline.map(s=>s.nanoseconds),q)/1e6),
    candidateIqr:[.25,.75].map(q=>quantile(candidate.map(s=>s.nanoseconds),q)/1e6)};
});
fs.writeFileSync(path.join(dir,'cli-summary.json'),JSON.stringify(rows,null,2)+'\n');
const scale = Math.ceil(Math.max(...rows.flatMap(r=>[r.baselineIqr[1],r.candidateIqr[1]]))/5)*5;
const label = mode => mode==='ascii'?'ASCII':mode==='unicode'?'Unicode':'ASCII, no frecency';
const marks = rows.map(row=>{
  const delta=(row.pairedRatio-1)*100;
  const details=`Fork ${row.baselineMs.toFixed(3)} ms; merge ${row.candidateMs.toFixed(3)} ms. Median paired change ${delta.toFixed(1)}%.`;
  const bars=['baseline','candidate'].map((version,index)=>{
    const iqr=row[version+'Iqr'];
    return `<span class="bar ${version}" style="width:${row[version+'Ms']/scale*100}%;top:${index*15+5}px"></span><span class="whisker" style="left:${iqr[0]/scale*100}%;width:${(iqr[1]-iqr[0])/scale*100}%;top:${index*15+9}px"></span>`;
  }).join('');
  return `<div class="name">${label(row.mode)}<small>${row.workers} ${row.workers===1?'worker':'workers'}</small></div><div class="plot" title="${details}" role="img" aria-label="${details}">${bars}</div><div class="delta">${delta>=0?'+':''}${delta.toFixed(1)}%</div>`;
}).join('\n');
const html=`<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>fzf 0.75.0 CLI comparison</title><style>
:root{font-family:var(--font-sans,system-ui);color:var(--foreground,CanvasText)}body{margin:0}p{font-size:13px;line-height:1.5;margin:0 0 14px}.grid{display:grid;grid-template-columns:minmax(100px,1fr) minmax(0,3fr) 55px;gap:12px 10px;align-items:center}.name{font-size:12px}.name small{display:block;color:var(--muted-foreground,GrayText);margin-top:3px}.plot{height:38px;position:relative;background-image:linear-gradient(to right,var(--border,GrayText) 1px,transparent 1px);background-size:25% 100%}.bar{position:absolute;height:10px;left:0;border-radius:2px}.baseline{background:var(--chart-1,Highlight)}.candidate{background:var(--chart-2,GrayText)}.whisker{position:absolute;height:0;border-top:2px solid var(--foreground,CanvasText);opacity:.65}.whisker:before,.whisker:after{content:'';position:absolute;top:-4px;height:6px;border-left:1px solid var(--foreground,CanvasText)}.whisker:after{right:0}.delta{font-family:var(--font-mono,monospace);font-size:12px;text-align:right}.legend{font-size:12px;display:flex;gap:14px;align-items:center}.key{display:inline-block;width:11px;height:9px;margin-right:5px}.axis{display:flex;justify-content:space-between;font-size:11px;color:var(--muted-foreground,GrayText)}.note{margin-top:14px;color:var(--muted-foreground,GrayText);font-size:12px}
</style><p>Complete CLI filtering of 8,000 items, including process launch, database loading and score rebuilding when enabled, matching, ordered output, and exit.</p><div class="grid"><span></span><div class="legend"><span><i class="key baseline"></i>Fork</span><span><i class="key candidate"></i>Merged</span></div><span class="axis">Paired Δ</span>${marks}<span></span><div class="axis"><span>0</span><span>${scale/4}</span><span>${scale/2}</span><span>${scale*3/4}</span><span>${scale} ms</span></div><span></span></div><p class="note">16 alternating pairs per row. Bars show median wall time; whiskers show the central half of samples. Hover for values. Δ is the median within-pair change, so it can differ from the ratio of the two bars. Lower time is faster. CPU frequency and unrelated host load were not fixed.</p></html>`;
fs.writeFileSync(path.join(dir,'cli-comparison.html'),html);
console.log('Wrote cli-comparison.html');
