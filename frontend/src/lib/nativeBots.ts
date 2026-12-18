// Reserved names of the built-in, pure-Rust bots.
//
// `NATIVE_4P` / `NATIVE_3P` are the embedded Akagi native bots (eligible for
// optional MJOT cloud inference — `isNativeBot` MUST remain strictly these two
// so MJOT routing and existing tests stay untouched).
//
// `JANRI_4P` is the built-in in-process Janri (`v1` & `v2`) engine that loads
// local `.safetensors` weights on Pure-CPU or LibTorch CPU/CUDA.

export const NATIVE_4P = 'akagi-native'
export const NATIVE_3P = 'akagi-native3p'
export const JANRI_4P = 'janri'

export function isNativeBot(name: string): boolean {
  return name === NATIVE_4P || name === NATIVE_3P
}

export function isJanriBot(name: string): boolean {
  return name === JANRI_4P
}

export function isBuiltinBot(name: string): boolean {
  return isNativeBot(name) || isJanriBot(name)
}
