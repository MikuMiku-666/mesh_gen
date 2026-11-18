import { test } from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { createServer, fileName, remotePath, parseSshConfig } from '../server.mjs';
test('remote paths must be absolute and cannot contain null bytes',()=>{
  assert.equal(remotePath('/data/../runs/checkpoints'),'/runs/checkpoints');
  for(const p of ['relative','',null,'/etc/\0passwd'])assert.throws(()=>remotePath(p));
});
test('single file names cannot escape their parent',()=>{
  for(const n of ['','..','.','../weights.pt','a/b','a\\b','bad\0name'])assert.throws(()=>fileName(n));
  assert.equal(fileName('中文 模型.pt'),'中文 模型.pt');
});
test('SSH aliases preserve first-value semantics and proxy declarations',()=>{
  const profiles=parseSshConfig('Host worker\n HostName=10.0.0.1\n User alice\n Port 22022\n IdentityFile ~/.ssh/id_ed25519\nHost *\n User fallback\n Port 22\nHost jump-target\n ProxyJump gateway\n');
  assert.equal(profiles.length,2);assert.equal(profiles[0].host,'10.0.0.1');assert.equal(profiles[0].username,'alice');assert.equal(profiles[0].port,22022);assert.equal(profiles[1].proxyJump,'gateway');
});
test('HTTP rejects foreign Host, foreign Origin and missing page tokens',async t=>{
  const server=createServer();server.listen(0,'127.0.0.1');await once(server,'listening');t.after(()=>new Promise(r=>server.close(r)));
  const base='http://127.0.0.1:'+server.address().port;
  const host=await fetch(base+'/',{headers:{Host:'untrusted.example'}});assert.equal(host.status,403);
  const origin=await fetch(base+'/api/connect',{method:'POST',headers:{Origin:'https://untrusted.example','Content-Type':'application/json'},body:'{}'});assert.equal(origin.status,403);
  const api=await fetch(base+'/api/list?path=/');assert.equal(api.status,403);
  const page=await fetch(base+'/');assert.equal(page.status,200);assert.match(page.headers.get('Content-Security-Policy'),/frame-ancestors 'none'/);
});
