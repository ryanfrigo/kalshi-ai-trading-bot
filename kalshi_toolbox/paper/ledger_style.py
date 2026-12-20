"""Local, script-free paper dashboard styling."""

STYLE = """
* { box-sizing:border-box }
:root { color-scheme:light; --ink:#1c1d1a; --soft:#62635e; --rule:#e5e6df; --orange:#e84b0c }
html { font:15px/1.5 -apple-system,BlinkMacSystemFont,"Helvetica Neue","Segoe UI",Arial,sans-serif; letter-spacing:-.015em; color:var(--ink); background:#fafbf9; font-variant-numeric:tabular-nums }
body,p,h1,h2,dl,dd { margin:0 }
h1,h2,dd,strong { font-weight:600 }
p,time,dt,footer { color:var(--soft) }
.wrap { width:min(1080px,100% - 72px); margin:auto }
header { border-bottom:1px solid var(--rule); background:white }
header .wrap,.brand,.mode,.intro,.top,.legend,.legend span,.metrics div,.pending-card,.pending-card dl { display:flex; align-items:center; justify-content:space-between }
header .wrap { min-height:70px; gap:10px; flex-wrap:wrap }
.brand { font-size:22px; letter-spacing:-.044em; gap:7px; font-weight:670 }
.mode,.badge { font-size:12px; letter-spacing:0; font-weight:550; border-radius:6px; padding:4px 9px; background:#f4f4f1; color:#565650 }
.mode { gap:7px; border-radius:22px; background:#fff4ed; color:#a63105; padding:6px 12px }
.mode:before { content:""; background:var(--orange); border-radius:50%; width:6px; height:6px }
.intro { padding:43px 0 26px; gap:12px; align-items:flex-end }
h1 { font-size:clamp(38px,4.5vw,58px); line-height:1.1; letter-spacing:-.042em }
h1 span { color:#ff5317 }
.intro p { margin-top:9px; font-size:16px }
time { font-size:13px; padding-bottom:2px }
.overview { display:grid; grid-template-columns:minmax(0,1.85fr) minmax(318px,1fr); gap:18px }
.card,.pending-card { min-width:0; background:white; border:1px solid var(--rule); border-radius:16px; box-shadow:0 5px 14px #30281404 }
.card { padding:27px 29px }
h2 { font-size:17px; line-height:1.3; letter-spacing:-.027em }
.top { gap:8px; flex-wrap:wrap }
.top span { font-size:13px; color:var(--soft) }
.value,.count { font-size:clamp(38px,4vw,50px); line-height:1.15; font-weight:575; letter-spacing:-.035em; margin-top:9px; overflow-wrap:anywhere }
.value.waiting { font-size:27px; letter-spacing:-.035em }
.impact { color:#a0390d; font-size:14px; margin:6px 0 0 }
.plot { display:flex; flex-direction:column }
.chart { display:flex; flex:1; gap:14px; min-height:164px; margin:19px 0 4px }
.chart svg { flex:1; width:0; overflow:visible; min-height:164px }
.axis { font:12px/1.4 ui-monospace,"SFMono-Regular",Consolas,monospace; color:var(--soft); display:flex; justify-content:space-between; letter-spacing:-.025em }
.chart .axis { flex-direction:column; padding:6px 0; text-align:right }
.ends { padding-right:85px }
.grid,.zero { fill:none; stroke:#e5e5de; stroke-dasharray:3 4; vector-effect:non-scaling-stroke }
.zero { stroke:#b7b9b0; stroke-dasharray:none }
polyline { fill:none; stroke-width:2.6; stroke-linecap:round; stroke-linejoin:round; vector-effect:non-scaling-stroke }
.legend { margin-top:20px; justify-content:flex-start; gap:5px 23px; flex-wrap:wrap; font-size:13px; color:#4c4d48 }
.legend span { gap:8px }
.legend span:before { content:""; width:20px; border-top:2px dashed #686964 }
.legend span+span:before { border-top:3px solid var(--orange) }
.empty { margin:auto; padding:46px 20px; text-align:center; text-wrap:balance }
.count span { font-size:15px; letter-spacing:-.02em; color:var(--soft); font-weight:400 }
.bar { display:flex; height:9px; overflow:hidden; border-radius:9px; background:#eee; margin:20px 0 }
.counts { display:grid; grid-template-columns:1fr 1fr; gap:9px 24px }
.counts div,.counts dt { display:flex; align-items:center; justify-content:space-between; gap:7px }
.counts dt:before { display:inline-block; content:""; width:8px; height:8px; border-radius:2px }
.bar span:first-child,.counts div:first-child dt:before {background:#16825a}
.bar span:nth-child(2),.counts div:nth-child(2) dt:before {background:#e26648}
.bar span:nth-child(3),.counts div:nth-child(3) dt:before {background:#6e767f}
.bar span:last-child,.counts div:last-child dt:before {background:#c5c7c1}
.counts,.metrics,.pending-card dl { font-size:14px }
.metrics { margin-top:20px }
.metrics div { padding:13px 0; border-top:1px solid var(--rule); gap:12px }
.metrics div:last-child { padding-bottom:0 }
dd { text-align:right; overflow-wrap:anywhere }
.pending-card { margin-top:18px; gap:25px; padding:23px 29px; background:#f4f5f0 }
.pending-card p { font-size:14px; margin-top:5px; max-width:56ch }
.pending-card dl { gap:28px }
.pending-card dl div { min-width:115px }
.pending-card dl div+div { padding-left:28px; border-left:1px solid #d9dad3 }
.pending-card dd { font-size:25px; text-align:left; letter-spacing:-.033em; margin-top:3px }
summary { font-weight:550; cursor:pointer }
summary::marker { color:#8a8a83; font-size:.88em }
summary:hover { color:#b33b0e }
:focus-visible { outline:2px solid #c23f0a; outline-offset:3px }
.explain { font-size:14px; max-width:78ch; margin-top:11px }
.explain summary { padding:11px 0; width:fit-content }
.explain p+p { margin-top:10px }
#history { margin-top:37px }
#history h2 { font-size:29px; letter-spacing:-.033em }
#history p { margin-top:6px; font-size:14px }
.table { padding:0; margin-top:20px; overflow:auto }
table { border-collapse:collapse; width:100%; font-size:14px }
td,th { text-align:left; padding:16px; vertical-align:top; white-space:nowrap }
th { color:var(--soft); background:#f5f6f2; font-size:13px; font-weight:500; padding-block:13px }
td { border-top:1px solid var(--rule) }
td:first-child { color:var(--soft); font-size:13px; padding-top:17px }
td:nth-last-child(-n+2),th:nth-last-child(-n+2) { text-align:right }
td:last-child { font-weight:550 }
.market { min-width:220px; white-space:normal; max-width:395px; overflow-wrap:anywhere }
.note { padding:12px 14px; margin-top:10px; background:#f8f8f6; border-radius:8px; color:#565752; font-size:13px }
.receipt { border-top:1px solid var(--rule); padding-top:8px; margin-top:8px; color:var(--ink); font-weight:550 }
.note b { display:block; color:var(--ink); margin-bottom:6px }
.badge.win { color:#086345; background:#e5f6ec }
.badge.loss { color:#a2311d; background:#fff0eb }
.badge.pending { color:#80500c; background:#fff5dc }
#history .privacy { margin:14px 0 0; font-size:13px }
footer { margin:30px 0; padding:18px 0; font-size:13px; border-top:1px solid var(--rule) }
footer p { margin-top:6px; max-width:86ch }
@media screen and (max-width:1040px) {
  td,th { padding-inline:10px }
  .market { min-width:170px }
}
@media screen and (max-width:960px) {
  .wrap { width:min(100% - 48px,870px) }
  .card { padding:22px }
  .table { padding:0 }
  .pending-card { padding:20px 22px }
  td,th { padding-inline:8px }
  .pending-card dl { gap:15px }
  .pending-card dl div { min-width:96px }
  .pending-card dl div+div { padding-left:15px }
}
@media screen and (max-width:820px) {
  .wrap { width:min(600px,100% - 36px) }
  .intro { flex-wrap:wrap; padding:32px 0 21px; gap:6px }
  .overview { grid-template-columns:minmax(0,1fr); gap:14px }
  .top h2 { font-size:16px }
  .pending-card { flex-direction:column; align-items:stretch; gap:17px; margin-top:14px }
  .pending-card dl div { flex:1; min-width:0 }
  .table { background:none; border:0; border-radius:0; box-shadow:none; overflow:visible }
  thead { position:absolute; clip-path:inset(50%); width:1px; height:1px; overflow:hidden }
  table,tbody { display:block }
  tr { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); padding:18px; gap:15px 10px; border-radius:14px; background:white; border:1px solid var(--rule); margin-bottom:12px }
  td,td:first-child { display:block; padding:0; border:0; white-space:normal; overflow-wrap:anywhere; font-size:14px }
  td:first-child,.market,td[colspan] { grid-column:1/-1 }
  td:first-child { font-size:12px }
  .market { min-width:0; max-width:none; font-size:16px }
  .market summary { padding:8px 0; margin:-8px 0 }
  td[data-label]:before { content:attr(data-label); display:block; font-size:12px; color:var(--soft); margin-bottom:4px; font-weight:400 }
  td:first-child:before { display:inline; margin-right:6px }
  td:nth-last-child(-n+2),td:last-child { text-align:left }
  td:nth-child(3) { grid-column:span 2 }
  td:nth-child(5) { grid-column:1 }
}
@media screen and (max-width:530px) {
  .wrap { width:calc(100% - 32px) }
  header .wrap { min-height:60px }
  .brand { font-size:19px; gap:4px }
  .brand svg { width:22px }
  .mode { padding:5px 9px; font-size:11.5px }
  .intro p { font-size:15px }
  .plot,.breakdown,.pending-card { padding:19px }
  .top { align-items:flex-start }
  .top span { font-size:12px }
  .chart { min-height:142px; gap:10px }
  .chart svg { min-height:142px }
  .axis { font-size:11px }
  .ends { padding-right:65px }
  .legend { gap:4px 15px; font-size:12px; margin-top:14px }
  .legend span { gap:6px }
  .legend span:before { width:15px }
  #history { margin-top:24px }
}
@media screen and (max-width:365px) {
  tr { grid-template-columns:1fr 1fr; padding:15px }
  td:nth-child(3) { grid-column:span 1 }
  td:nth-child(5) { grid-column:1/-1 }
  .counts { gap:9px 16px }
  .top { display:block }
  .top span { display:block; margin-top:4px }
  .mode { font-size:11px; gap:5px }
}
@media print {
  @page { margin:14mm }
  html { background:white; print-color-adjust:exact; -webkit-print-color-adjust:exact }
  .wrap { width:100% }
  header .wrap { min-height:46px }
  #history,.explain { display:none !important }
  .overview { grid-template-columns:minmax(0,1.42fr) minmax(246px,1fr); gap:10px }
  .intro { padding:23px 0 16px }
  h1 { font-size:38px }
  .card,.pending-card { padding:16px 18px; box-shadow:none; break-inside:avoid }
  .counts,.metrics,.pending-card p,.intro p,.impact,time { font-size:12px }
  .metrics div { padding-block:9px }
  .value,.count { font-size:36px }
  .chart,.chart svg { min-height:126px }
  .legend { gap:5px 12px; font-size:12px }
  .pending-card { margin-top:12px; gap:15px }
  .pending-card dl { gap:12px }
  .pending-card dl div { min-width:88px }
  .pending-card dl div+div { padding-left:12px }
  .pending-card dd { font-size:22px }
  footer { margin:18px 0 0; padding-block:12px; font-size:12px }
}
"""
