import http from 'node:http';
import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import { fileURLToPath } from 'node:url';
import { randomBytes, createHash, timingSafeEqual } from 'node:crypto';
import { pipeline } from 'node:stream/promises';
import ssh2 from 'ssh2';
import { waitForSshReady } from './ssh-auth.mjs';
const { Client, utils } = ssh2;
const ROOT=path.dirname(fileURLToPath(import.meta.url)), storage=path.join(ROOT,'.local');
const secret=randomBytes(32).toString('hex'), sessions=new Map(), challenges=new Map(), tickets=new Map();
const TTL=2*60*60*1000, posix=path.posix; let hostKeys={}, keyWrite=Promise.resolve();
const token=()=>randomBytes(24).toString('hex');
const fail=(message,status=400,code='')=>Object.assign(new Error(message),{status,code});
export function remotePath(value){if(typeof value!=='string'||!value.startsWith('/')||value.includes('\0')||value.length>4096)throw fail('请输入服务器上的绝对路径');return posix.normalize(value);}
export function fileName(value){if(typeof value!=='string'||!value||value==='.'||value==='..'||/[\/\\\0]/.test(value)||Buffer.byteLength(value)>255)throw fail('文件名不能为空，且不能包含斜杠、反斜杠或空字符');return value;}
function call(sftp,method,...args){return new Promise((resolve,reject)=>sftp[method](...args,(e,result)=>e?reject(e):resolve(result)));}
function equal(a,b){return typeof a==='string'&&a.length===b.length&&timingSafeEqual(Buffer.from(a),Buffer.from(b));}
async function body(req){let size=0,chunks=[];for await(const c of req){size+=c.length;if(size>65536)throw fail('请求内容过大',413);chunks.push(c);}try{return JSON.parse(Buffer.concat(chunks).toString()||'{}');}catch{throw fail('请求格式错误');}}
function json(res,data,status=200){res.writeHead(status,{'Content-Type':'application/json; charset=utf-8','Cache-Control':'no-store'});res.end(JSON.stringify(data));}
function errorMessage(e){
 if(e.level==='client-authentication'&&e.authMode==='auto'&&e.agentUnavailable)return '本机 SSH Agent 不可用，继续尝试的本地私钥也未能完成登录。请选择“指定私钥”，填写平时连接这台服务器使用的私钥路径（不是 .pub 公钥）；如私钥已加密，再填写私钥口令。无需服务器密码。';
 if(e.level==='client-authentication'&&e.authMode==='key')return '服务器未接受此私钥。请确认选中了平时连接该主机使用的私钥，且对应公钥已在服务器授权。无需填写服务器密码。';
 if(/passphrase|bad decrypt|decrypt.*private|private.*decrypt/i.test(e.message||''))return '私钥已加密或私钥口令不正确。请在“指定私钥”中填写正确的私钥口令；它是解锁私钥的口令，不是服务器登录密码。';
 if(e.level==='agent')return '无法连接本机 SSH Agent。可以选择“指定私钥”直接使用本地私钥文件，无需服务器密码。';
 if(e.level==='client-authentication')return '登录未成功。请核对用户名、密码或密钥授权；自动模式需可用的 SSH Agent 或本地私钥。';
 if(e.code==='ECONNREFUSED')return '连接被拒绝，请检查 SSH 端口与服务状态。';
 if(e.code==='ENOTFOUND')return '无法解析主机地址。';if(e.code==='ETIMEDOUT')return '连接超时，请检查地址、端口与网络。';
 if(e.code===2)return '文件或目录不存在。';if(e.code===3||e.code==='EACCES')return '没有访问权限。';
 if(e.code===4)return '服务器未完成操作：请检查目录权限、目标是否已存在或目录是否为空。';return e.message||'操作失败';
}
function session(req){const s=sessions.get(req.headers['x-session-id']);if(!s||s.closed)throw fail('SSH 连接已断开，请重新连接',401,'SESSION_EXPIRED');s.touched=Date.now();return s;}
function closeSession(s){s.closed=true;sessions.delete(s.id);try{s.client.end();}catch{}}
function localKey(p){return p.startsWith('~/')||p.startsWith('~\\')?path.join(os.homedir(),p.slice(2)):path.resolve(p);}
async function readKey(p){const full=localKey(p),stat=await fs.stat(full);if(!stat.isFile()||stat.size>1048576)throw fail('请选择有效的 SSH 私钥文件（不超过 1 MB）');const key=await fs.readFile(full);if(!key.toString().includes('PRIVATE KEY'))throw fail('该文件不是 SSH 私钥，请勿选择 .pub 公钥文件');return key;}
export function parseSshConfig(text){
 const blocks=[];let current={aliases:['*'],options:{}};blocks.push(current);
 for(const raw of text.split(/\r?\n/)){const line=raw.trim();if(!line||line.startsWith('#'))continue;const m=line.match(/^([^\s=]+)(?:\s*=\s*|\s+)(.+)$/);if(!m)continue;
 const key=m[1].toLowerCase(),value=m[2].replace(/\s+#.*$/,'').replace(/^"(.*)"$/,'$1').trim();
 if(key==='host'){current={aliases:value.split(/\s+/),options:{}};blocks.push(current);}else if(key==='match'){current={aliases:[],options:{}};}else if(!Object.hasOwn(current.options,key))current.options[key]=value;}
 const aliases=[...new Set(blocks.flatMap(b=>b.aliases).filter(a=>!/[*!?%]/.test(a)))];
 return aliases.map(alias=>{const options={};for(const b of blocks)if(b.aliases.includes('*')||b.aliases.includes(alias))for(const[k,v]of Object.entries(b.options))if(!Object.hasOwn(options,k))options[k]=v;
 return{name:alias,host:options.hostname||alias,username:options.user||'',port:Number(options.port)||22,keyPath:options.identityfile||'',agent:options.identityagent||'',auth:'auto',startPath:'',proxyJump:options.proxyjump||options.proxycommand||''};});
}
async function sshProfiles(){try{return parseSshConfig(await fs.readFile(path.join(os.homedir(),'.ssh','config'),'utf8'));}catch{return[];}}
async function localKeyPaths(){
 try{const dir=path.join(os.homedir(),'.ssh');return(await fs.readdir(dir,{withFileTypes:true})).filter(e=>e.isFile()&&!e.name.endsWith('.pub')&&(/^(id_|identity$)/.test(e.name)||/\.(pem|key)$/i.test(e.name))).map(e=>path.join(dir,e.name));}catch{return[];}
}
async function connect(config){
 const host=String(config.host||'').trim(),username=String(config.username||'').trim(),port=Number(config.port||22);
 if(!host||host.length>253||/[\s\0/\\]/.test(host)||!username||/[\r\n\0]/.test(username)||!Number.isInteger(port)||port<1||port>65535)throw fail('请填写有效的主机地址、SSH 端口与用户名');
 if(config.proxyJump)throw fail('当前版本不支持 ProxyJump / ProxyCommand，请填写可直连的主机地址。');
 const auth=config.auth||'auto',settings={host,port,username,readyTimeout:20000,keepaliveInterval:20000,keepaliveCountMax:3};
 if(auth==='password'){if(!config.password)throw fail('请输入登录密码');settings.password=String(config.password);}
 else if(auth==='key'){if(!config.keyPath)throw fail('请输入本机私钥文件路径');settings.privateKey=await readKey(config.keyPath);if(config.passphrase)settings.passphrase=String(config.passphrase);}
 else if(auth==='auto'){
 settings.agent=config.agent||process.env.SSH_AUTH_SOCK||(process.platform==='win32'?'\\\\.\\pipe\\openssh-ssh-agent':undefined);
 const keys=config.keyPath?[config.keyPath]:['id_ed25519','id_ecdsa','id_rsa'].map(n=>path.join(os.homedir(),'.ssh',n)),methods=['none'];if(settings.agent)methods.push('agent');
 for(const p of keys){try{const key=utils.parseKey(await readKey(p),config.passphrase);if(key instanceof Error){if(config.keyPath)throw key;continue;}methods.push({type:'publickey',username,key});}catch(e){if(config.keyPath)throw e;}}
 if(methods.length===1)throw fail('未找到可用的 SSH Agent 或默认私钥。请选择“指定私钥”，填写你平时使用的私钥文件路径；不需要服务器密码。');settings.authHandler=methods;
 }else throw fail('不支持的登录方式');
 const keyId=JSON.stringify([host.toLowerCase(),port]);let challenge=null;
 settings.hostVerifier=raw=>{const fingerprint='SHA256:'+createHash('sha256').update(raw).digest('base64').replace(/=+$/,'');if(hostKeys[keyId]?.fingerprint===fingerprint)return true;
 const challengeId=token();challenge={challengeId,host,port,fingerprint,previous:hostKeys[keyId]?.fingerprint||null};challenges.set(challengeId,{...challenge,keyId,expires:Date.now()+120000});return false;};
 const client=new Client();
 try{
  await waitForSshReady(client,settings,auth);
  const sftp=await call(client,'sftp');
  const home=await call(sftp,'realpath','.'),initial=config.startPath?remotePath(config.startPath):home,resolved=await call(sftp,'realpath',initial),st=await call(sftp,'stat',resolved);if(!st.isDirectory())throw fail('起始路径不是目录');await call(sftp,'readdir',resolved);
  const s={id:token(),client,sftp,home,path:resolved,host,port,username,touched:Date.now(),closed:false};sessions.set(s.id,s);client.on('close',()=>{s.closed=true;sessions.delete(s.id);});return s;
 }catch(e){client.end();throw challenge?Object.assign(fail('请确认服务器主机指纹',409,'HOST_KEY_CONFIRMATION_REQUIRED'),challenge):e;}
}
async function api(req,res,url){
 const route=url.pathname;if(route==='/api/bootstrap'&&req.method==='GET')return json(res,{token:secret,platform:process.platform,sshProfiles:await sshProfiles(),localKeys:await localKeyPaths()});
 if(!equal(req.headers['x-app-token'],secret)&&!(route==='/api/download'&&req.method==='GET'))throw fail('页面令牌失效，请刷新浏览器',403);
 if(route==='/api/connect'&&req.method==='POST'){const s=await connect(await body(req));return json(res,{sessionId:s.id,home:s.home,path:s.path,host:s.host,port:s.port,username:s.username});}
 if(route==='/api/host-key'&&req.method==='POST'){const b=await body(req),ch=challenges.get(b.challengeId);if(!ch||ch.expires<Date.now())throw fail('指纹确认已过期，请重新连接');challenges.delete(b.challengeId);hostKeys[ch.keyId]={fingerprint:ch.fingerprint,at:new Date().toISOString()};
 keyWrite=keyWrite.catch(()=>{}).then(async()=>{await fs.mkdir(storage,{recursive:true});await fs.writeFile(path.join(storage,'known-hosts.tmp'),JSON.stringify(hostKeys,null,2),{mode:0o600});await fs.rename(path.join(storage,'known-hosts.tmp'),path.join(storage,'known-hosts.json'));});await keyWrite;return json(res,{ok:true});}
 if(route==='/api/download'&&req.method==='GET'){const t=tickets.get(url.searchParams.get('ticket'));if(!t||t.expires<Date.now())throw fail('下载链接已过期，请重新下载',410);tickets.delete(url.searchParams.get('ticket'));const s=sessions.get(t.sessionId);if(!s||s.closed)throw fail('SSH 连接已断开',401);s.touched=Date.now();const st=await call(s.sftp,'stat',t.path);if(!st.isFile())throw fail('只能下载普通文件');
 const stream=s.sftp.createReadStream(t.path);stream.once('open',()=>res.writeHead(200,{'Content-Type':'application/octet-stream','Content-Length':st.size,'Content-Disposition':"attachment; filename*=UTF-8''"+encodeURIComponent(posix.basename(t.path)).replace(/['()*]/g,c=>'%'+c.charCodeAt(0).toString(16)),'Cache-Control':'no-store'}));await pipeline(stream,res);return;}
 const s=session(req);
 if(route==='/api/disconnect'&&req.method==='POST'){closeSession(s);return json(res,{ok:true});}
 if(route==='/api/list'&&req.method==='GET'){const requested=remotePath(url.searchParams.get('path')||s.home),real=await call(s.sftp,'realpath',requested),entries=await call(s.sftp,'readdir',real);return json(res,{path:real,entries:entries.filter(f=>f.filename!=='.'&&f.filename!=='..').map(f=>({name:f.filename,type:f.attrs.isDirectory()?'folder':f.attrs.isSymbolicLink()?'symlink':f.attrs.isFile()?'file':'other',size:f.attrs.size,mtime:f.attrs.mtime,mode:f.attrs.mode,uid:f.attrs.uid,gid:f.attrs.gid}))});}
 if(route==='/api/stat'&&req.method==='GET'){const a=await call(s.sftp,'stat',remotePath(url.searchParams.get('path')));return json(res,{type:a.isDirectory()?'folder':a.isFile()?'file':'other',size:a.size,mtime:a.mtime,mode:a.mode,uid:a.uid,gid:a.gid});}
 if(route==='/api/download-ticket'&&req.method==='POST'){const b=await body(req),p=remotePath(b.path),st=await call(s.sftp,'stat',p);if(!st.isFile())throw fail('文件夹请进入后选择文件下载');const t=token();tickets.set(t,{sessionId:s.id,path:p,expires:Date.now()+60000});return json(res,{url:'/api/download?ticket='+t,size:st.size});}
 if(route==='/api/preview'&&req.method==='GET'){const p=remotePath(url.searchParams.get('path')),st=await call(s.sftp,'stat',p);if(!st.isFile())throw fail('请选择普通文件预览');const limit=Number(url.searchParams.get('binary'))===1?8*1024*1024:256*1024;if(st.size>limit&&limit>256*1024)throw fail('图片超过 8 MB，请下载后查看');if(st.size===0){res.writeHead(200,{'Content-Type':'application/octet-stream'});return res.end();}const stream=s.sftp.createReadStream(p,{start:0,end:Math.min(st.size,limit)-1});res.writeHead(200,{'Content-Type':'application/octet-stream','X-Preview-Truncated':String(st.size>limit),'Cache-Control':'no-store'});await pipeline(stream,res);return;}
 if(route==='/api/mkdir'&&req.method==='POST'){const b=await body(req),p=posix.join(remotePath(b.parent),fileName(b.name));await call(s.sftp,'mkdir',p,{mode:0o755});return json(res,{ok:true,path:p});}
 if(route==='/api/rename'&&req.method==='POST'){const b=await body(req),from=remotePath(b.path),target=posix.join(posix.dirname(from),fileName(b.name));if(from==='/')throw fail('不能重命名根目录');if(from===target)return json(res,{ok:true});try{await call(s.sftp,'lstat',target);throw fail('同名目标已存在，未覆盖',409);}catch(e){if(e.code!==2)throw e;}await call(s.sftp,'rename',from,target);return json(res,{ok:true});}
 if(route==='/api/delete'&&req.method==='POST'){const b=await body(req),p=remotePath(b.path);if(p==='/')throw fail('不能删除根目录');const st=await call(s.sftp,'lstat',p);if(st.isDirectory())await call(s.sftp,'rmdir',p);else await call(s.sftp,'unlink',p);return json(res,{ok:true});}
 if(route==='/api/upload'&&req.method==='POST'){const parent=remotePath(url.searchParams.get('path')),name=fileName(url.searchParams.get('name')),destination=posix.join(parent,name),contentLength=Number(req.headers['content-length']);if(!Number.isSafeInteger(contentLength)||contentLength<0)throw fail('上传请求缺少有效文件大小');
 // Exclusive creation protects existing files and symlinks. Never overwrite implicitly.
 const stream=s.sftp.createWriteStream(destination,{flags:'wx',mode:0o644});let opened=false,received=0;
 try{await new Promise((resolve,reject)=>{stream.once('open',()=>{opened=true;resolve();});stream.once('error',reject);});req.on('data',chunk=>{received+=chunk.length;s.touched=Date.now();});await pipeline(req,stream);if(received!==contentLength)throw fail('文件上传不完整，请重试');return json(res,{ok:true,size:received});}catch(e){if(opened)await call(s.sftp,'unlink',destination).catch(()=>{});throw fail(e.code===4?'上传失败：同名文件可能已存在或目录不可写。不会覆盖已有文件。':errorMessage(e));}}
 throw fail('接口不存在',404);
}
const staticFiles={'/':['index.html','text/html; charset=utf-8'],'/app.js':['app.js','text/javascript; charset=utf-8'],'/style.css':['style.css','text/css; charset=utf-8'],'/favicon.svg':['favicon.svg','image/svg+xml']};
export function createServer(){return http.createServer(async(req,res)=>{
 res.setHeader('X-Content-Type-Options','nosniff');res.setHeader('Referrer-Policy','no-referrer');res.setHeader('X-Frame-Options','DENY');res.setHeader('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob:; connect-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'");
 try{const host=req.headers.host||'';if(!/^(127\.0\.0\.1|localhost)(:\d+)?$/.test(host))throw fail('本应用只接受本机访问',403);if(req.headers.origin&&req.headers.origin!=='http://'+host)throw fail('拒绝跨站请求',403);if(req.headers['sec-fetch-site']==='cross-site')throw fail('拒绝跨站请求',403);const url=new URL(req.url,'http://'+host);if(url.pathname.startsWith('/api/'))return await api(req,res,url);const f=staticFiles[url.pathname];if(!f||req.method!=='GET')throw fail('页面不存在',404);const data=await fs.readFile(path.join(ROOT,'public',f[0]));res.writeHead(200,{'Content-Type':f[1],'Cache-Control':'no-cache'});res.end(data);
 }catch(e){if(res.headersSent){res.destroy();return;}const extra=e.code==='HOST_KEY_CONFIRMATION_REQUIRED'?{challengeId:e.challengeId,host:e.host,port:e.port,fingerprint:e.fingerprint,previous:e.previous}:{};json(res,{error:errorMessage(e),code:e.code||'',...extra},e.status||500);}
});}
if(process.argv[1]&&path.resolve(process.argv[1])===fileURLToPath(import.meta.url)){
 try{hostKeys=JSON.parse(await fs.readFile(path.join(storage,'known-hosts.json'),'utf8'));}catch{}
 const port=Number(process.env.PORT||4177);if(!Number.isInteger(port)||port<1||port>65535)throw new Error('PORT 无效');const server=createServer();server.requestTimeout=0;server.headersTimeout=60000;
 server.on('error',e=>{console.error(e.code==='EADDRINUSE'?`端口 ${port} 已被使用，请设置 PORT 后重试。`:e.message);process.exitCode=1;});server.listen(port,'127.0.0.1',()=>console.log(`Amber Files 已启动：http://127.0.0.1:${port}\n仅在本机监听；停止服务请按 Ctrl+C。`));
 const timer=setInterval(()=>{const now=Date.now();for(const s of sessions.values())if(now-s.touched>TTL)closeSession(s);for(const[k,c]of challenges)if(c.expires<now)challenges.delete(k);for(const[k,t]of tickets)if(t.expires<now)tickets.delete(k);},60000);timer.unref();const shutdown=()=>{for(const s of sessions.values())closeSession(s);server.close();};process.on('SIGINT',shutdown);process.on('SIGTERM',shutdown);
}
