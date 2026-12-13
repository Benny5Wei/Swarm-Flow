// Legacy RGB sample review compatibility only; no collection configuration UI.
// Review consent must match the server-side sample profile, not a global default.
export function visualRetentionRequired(request) {
  return request?.capture?.profile === 'swarmflow_rgb_visual_v1';
}
