// ssh2 emits recoverable Agent errors before trying the next configured key.
// Only terminal authentication/transport errors should close automatic login.
export function waitForSshReady(client, settings, authMode) {
  return new Promise((resolve, reject) => {
    let settled = false;
    let agentUnavailable = false;
    const stop = error => {
      if (settled) return;
      settled = true;
      error.authMode = authMode;
      error.agentUnavailable = agentUnavailable;
      client.end();
      reject(error);
    };
    client.on('error', error => {
      if (authMode === 'auto' && error.level === 'agent') {
        agentUnavailable = true;
        return;
      }
      stop(error);
    });
    client.once('close', () => stop(new Error('服务器提前关闭了连接')));
    client.once('ready', () => {
      if (settled) return;
      settled = true;
      resolve({ agentUnavailable });
    });
    try { client.connect(settings); } catch (error) { stop(error); }
  });
}
