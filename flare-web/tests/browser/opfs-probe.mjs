// Mirrors the SDK worker's OPFS check (getDirectory, a directory handle,
// listing) and the writable-file API the model store needs, so a browser
// without usable OPFS is reported with the actual error.
try {
  const storage = navigator.storage;
  if (typeof storage?.getDirectory !== 'function') throw new Error('navigator.storage.getDirectory is missing');
  const dir = await (await storage.getDirectory()).getDirectoryHandle('flare-ci-probe', { create: true });
  for await (const _ of dir.keys()) { /* listing must work */ }
  const file = await dir.getFileHandle('probe', { create: true });
  if (typeof file.createWritable !== 'function') throw new Error('FileSystemFileHandle.createWritable is missing');
  const writer = await file.createWritable();
  await writer.write(new Uint8Array([1, 2, 3]));
  await writer.close();
  const size = (await file.getFile()).size;
  await dir.removeEntry('probe');
  postMessage(size === 3 ? { usable: true } : { usable: false, reason: `OPFS read back ${size} of 3 bytes` });
} catch (error) {
  postMessage({ usable: false, reason: `${error?.name ?? 'Error'}: ${error?.message ?? String(error)}` });
}
