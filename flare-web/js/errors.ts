/** Error with a stable machine-readable `code`.
 *
 * Model-management codes: `HTTP`, `NETWORK`, `ABORTED`, `QUOTA`,
 * `STORAGE_UNAVAILABLE`, `SIZE_MISMATCH`, `CHECKSUM`, `MALFORMED_GGUF`,
 * `UNSUPPORTED_MODEL`, `HEADER_TOO_LARGE`. */
export class FlareError extends Error {
  /** `code` is the failed operation for engine requests (e.g. `LOAD`);
   * `reason` then holds the specific code (e.g. `UNSUPPORTED_MODEL`, `QUOTA`). */
  constructor(public code: string, message: string, public reason?: string) { super(message); this.name = 'FlareError'; }
}
