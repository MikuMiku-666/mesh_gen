import { test } from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { waitForSshReady } from '../ssh-auth.mjs';

class SimulatedClient extends EventEmitter {
  constructor(next) { super(); this.next=next; this.ended=false; }
  connect(settings) { this.settings=settings; queueMicrotask(()=>this.next(this)); }
  end() { this.ended=true; }
}
test('automatic login survives an unavailable Agent and reaches key authentication', async()=>{
 const client=new SimulatedClient(c=>{
   c.emit('error',Object.assign(new Error('Failed to connect to agent'),{level:'agent'}));
   // ssh2 proceeds to its next authHandler entry only if the app leaves it open.
   if(!c.ended)queueMicrotask(()=>c.emit('ready'));
 });
 const result=await waitForSshReady(client,{authHandler:['agent','publickey']},'auto');
 assert.equal(client.ended,false);assert.equal(result.agentUnavailable,true);
 client.end();
});
test('final authentication failure is still rejected after a recoverable Agent error',async()=>{
 const client=new SimulatedClient(c=>{
   c.emit('error',Object.assign(new Error('Agent is unavailable'),{level:'agent'}));
   c.emit('error',Object.assign(new Error('All configured authentication methods failed'),{level:'client-authentication'}));
 });
 await assert.rejects(waitForSshReady(client,{},'auto'),e=>e.level==='client-authentication'&&e.agentUnavailable&&e.authMode==='auto');
 assert.equal(client.ended,true);
});
test('a network failure is not mistaken for an Agent fallback',async()=>{
 const client=new SimulatedClient(c=>c.emit('error',Object.assign(new Error('refused'),{code:'ECONNREFUSED',level:'client-socket'})));
 await assert.rejects(waitForSshReady(client,{},'auto'),e=>e.code==='ECONNREFUSED');
 assert.equal(client.ended,true);
});
test('host-key rejection is never ignored and passwords do not use the Agent fallback',async()=>{
 for(const [mode,error]of [['auto',{level:'handshake',message:'Host denied'}],['password',{level:'agent',message:'Agent failure'}]]){
  const client=new SimulatedClient(c=>c.emit('error',Object.assign(new Error(error.message),error)));
  await assert.rejects(waitForSshReady(client,{},mode));assert.equal(client.ended,true);
 }
});
