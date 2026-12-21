"""Self-contained playable board for the demo (served at ``GET /`` by ``api.create_app``)."""

PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GeoChess demo</title>
<style>
:root{--light:#eae6dc;--dark:#7d8c74;--ink:#1d211c;--muted:#5d655a;--accent:#c9822b;--bg:#f6f4ef}
*{box-sizing:border-box}body{margin:0;font:15px/1.45 system-ui,-apple-system,Segoe UI,sans-serif;
background:var(--bg);color:var(--ink)}
main{max-width:980px;margin:0 auto;padding:28px 20px;display:grid;gap:28px;
grid-template-columns:minmax(300px,560px) 1fr}
@media(max-width:820px){main{grid-template-columns:1fr}}
h1{font-size:22px;margin:0 0 4px}.sub{color:var(--muted);margin:0 0 18px;font-size:13px}
#board{display:grid;grid-template-columns:repeat(8,1fr);grid-template-rows:repeat(8,1fr);aspect-ratio:1;border-radius:6px;
overflow:hidden;box-shadow:0 2px 14px #0002;user-select:none}
.sq{display:flex;align-items:center;justify-content:center;font-size:min(7vw,46px);line-height:1;min-height:0;
cursor:pointer;position:relative}
.l{background:var(--light)}.d{background:var(--dark)}
.sel{box-shadow:inset 0 0 0 4px var(--accent)}
.last{background-image:linear-gradient(#f3c34e55,#f3c34e55)}
.tgt::after{content:"";width:26%;height:26%;border-radius:50%;background:#0003;position:absolute}
.chk{background-image:radial-gradient(#e0402f 0,#e0402f00 70%)}
.w{color:#fff;text-shadow:0 0 2px #000,0 0 1px #000}.b{color:#111}
.coord{position:absolute;font-size:10px;color:#0007;left:3px;bottom:1px}
.panel{display:flex;flex-direction:column;gap:14px}
.row{display:flex;gap:8px;flex-wrap:wrap}
button{font:inherit;padding:7px 13px;border-radius:6px;border:1px solid #0002;background:#fff;
cursor:pointer}button:hover{border-color:var(--accent)}
.card{background:#fff;border-radius:8px;padding:12px 14px;border:1px solid #0001}
.card h2{font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);
margin:0 0 8px}
#status{font-weight:600}#moves{font-family:ui-monospace,monospace;font-size:13px;
max-height:180px;overflow:auto;white-space:pre-wrap}
table{width:100%;border-collapse:collapse;font-size:13px}td{padding:3px 0}
td.n{text-align:right;font-variant-numeric:tabular-nums}
.bar{height:6px;background:var(--accent);border-radius:3px}
#evalbar{height:12px;border-radius:6px;background:#2b2e2a;overflow:hidden;border:1px solid #0003}
#evalfill{height:100%;background:#e9e5da;width:50%;transition:width .3s;border-right:2px solid var(--accent)}
</style></head><body><main>
<section><h1>GeoChess</h1>
<p class="sub">Engine: __ENGINE__ &middot; geometry-masked transformer over the 64-square board</p>
<div id="board"></div></section>
<section class="panel">
<div class="row"><button onclick="newGame('white')">New game as White</button>
<button onclick="newGame('black')">New game as Black</button>
<button onclick="flip()">Flip board</button></div>
<div class="card"><h2>Status</h2><div id="status">Your move.</div></div>
<div class="card"><h2>Engine's view (White's chances)</h2><div id="evalbar"><div id="evalfill"></div></div>
<div id="evaltext" class="sub" style="margin:6px 0 0"></div></div>
<div class="card"><h2>Engine's top candidates</h2><table id="top"></table></div>
<div class="card"><h2>Moves</h2><div id="moves"></div></div>
</section></main>
<script>
const GLYPH={K:"\u265A",Q:"\u265B",R:"\u265C",B:"\u265D",N:"\u265E",P:"\u265F"};
let state=null,human="white",flipped=false,sel=null,last=[],history=[],busy=false;
function parse(fen){const rows=fen.split(" ")[0].split("/"),b={};
 rows.forEach((r,i)=>{let f=0;for(const c of r){if(/\d/.test(c))f+=+c;else{
 b["abcdefgh"[f]+(8-i)]=c;f++}}});return b}
function render(){const el=document.getElementById("board");el.innerHTML="";
 const b=parse(state.fen),files="abcdefgh";
 const kingSq=state.check?Object.keys(b).find(s=>b[s]===(state.turn==="white"?"K":"k")):null;
 for(let r=0;r<8;r++)for(let f=0;f<8;f++){
  const rank=flipped?r+1:8-r,file=flipped?7-f:f,sq=files[file]+rank,p=b[sq];
  const d=document.createElement("div");
  d.className="sq "+((file+rank)%2?"d":"l");
  if(last.includes(sq))d.classList.add("last");
  if(sq===sel)d.classList.add("sel");
  if(sq===kingSq)d.classList.add("chk");
  if(sel&&state.legal.some(m=>m.slice(0,2)===sel&&m.slice(2,4)===sq))d.classList.add("tgt");
  if(p){const s=document.createElement("span");s.textContent=GLYPH[p.toUpperCase()];
   s.className=p===p.toUpperCase()?"w":"b";d.appendChild(s)}
  if((flipped?f===7:f===0)){const c=document.createElement("span");c.className="coord";
   c.textContent=rank;d.appendChild(c)}
  d.onclick=()=>click(sq,p);el.appendChild(d)}}
function myTurn(){return state&&!state.result&&state.turn===human&&!busy}
function click(sq,p){if(!myTurn())return;
 const own=p&&((p===p.toUpperCase())===(human==="white"));
 if(sel){let mv=state.legal.filter(m=>m.slice(0,2)===sel&&m.slice(2,4)===sq);
  if(mv.length){const q=mv.find(m=>m.length===5&&m[4]==="q");send(q||mv[0]);return}}
 sel=own?sq:null;render()}
async function post(body){const r=await fetch("/play",{method:"POST",
 headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
 if(!r.ok)throw new Error((await r.json()).detail);return r.json()}
async function send(move){busy=true;sel=null;last=[move.slice(0,2),move.slice(2,4)];
 document.getElementById("status").textContent="Engine is thinking\u2026";render();
 try{const res=await post({fen:state.fen,move});apply(res)}
 catch(e){document.getElementById("status").textContent="Error: "+e.message}
 busy=false;render()}
function apply(res){if(res.human)history.push(res.human);
 if(res.reply){history.push(res.reply.san);last=[res.reply.uci.slice(0,2),res.reply.uci.slice(2,4)];
  showReply(res.reply)}
 state=res;let s;
 if(res.result){s="Game over: "+res.result+" ("+res.reason.replace(/_/g," ")+")"}
 else s=res.turn===human?(res.check?"Check! Your move.":"Your move."):"Engine to move";
 document.getElementById("status").textContent=s;
 let txt="";history.forEach((m,i)=>{if(i%2===0)txt+=(i/2+1)+". ";txt+=m+" "});
 document.getElementById("moves").textContent=txt}
function showReply(r){const t=document.getElementById("top");
 t.innerHTML=r.top.map(m=>`<tr><td>${m.san}</td><td style="width:45%"><div class="bar"
 style="width:${Math.max(2,m.probability*100)}%"></div></td><td class="n">${(m.probability*100)
 .toFixed(1)}%${m.visits!==undefined?" &middot; "+m.visits+" visits":""}</td></tr>`).join("");
 if(r.value!==null&&r.value!==undefined){
  // value is from the engine's (side that just moved) perspective before its move
  const engineWhite=human==="black",v=engineWhite?r.value:-r.value,white=(v+1)/2;
  document.getElementById("evalfill").style.width=(white*100).toFixed(0)+"%";
  document.getElementById("evaltext").textContent=`Expected score for White: ${(white*100)
   .toFixed(0)}% \u00b7 ${r.search_nodes?r.search_nodes+" MCTS simulations":"raw policy"}`+
   ` \u00b7 ${r.milliseconds.toFixed(0)} ms`}
 else document.getElementById("evaltext").textContent="This checkpoint has no value head."}
async function newGame(color){human=color;flipped=color==="black";history=[];last=[];sel=null;
 document.getElementById("top").innerHTML="";busy=true;
 state={fen:"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",legal:[],turn:"white"};
 render();
 if(color==="black"){document.getElementById("status").textContent="Engine is thinking\u2026";
  apply(await post({fen:state.fen}))}
 else apply(await post({fen:state.fen,reply:false}));
 busy=false;render()}
function flip(){flipped=!flipped;render()}
newGame("white");
</script></body></html>
"""
