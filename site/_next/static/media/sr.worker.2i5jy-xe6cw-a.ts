// The photo enhancer's worker: loads ONNX Runtime from public/ort (never bundled) and the 4x model, then turns
// RGBA tiles into 4x RGBA tiles whose alpha fades in across the overlap with the tiles drawn before them.
import type * as Ort from "onnxruntime-web";
import { MODEL_SCALE, ramp } from "./plan";

export type WorkerIn =
  | {
      type: "init";
      backend: "webgpu" | "wasm";
      ortUrl: string;
      wasmPaths: string;
      wasm: ArrayBuffer;
      model: ArrayBuffer;
    }
  | {
      type: "run";
      id: number;
      rgba: ArrayBuffer;
      width: number;
      height: number;
      left: number;
      top: number;
    };

export type WorkerOut =
  | { type: "ready" }
  | { type: "tile"; id: number; rgba: ArrayBuffer }
  | { type: "error"; id?: number; message: string };

const scope = self as unknown as Worker;
const reply = (msg: WorkerOut, transfer: Transferable[] = []) =>
  scope.postMessage(msg, transfer);

let ort: typeof Ort;
let session: Ort.InferenceSession;

async function init(msg: Extract<WorkerIn, { type: "init" }>) {
  ort = (await import(
    /* webpackIgnore: true */ /* turbopackIgnore: true */ msg.ortUrl
  )) as typeof Ort;
  ort.env.wasm.wasmPaths = msg.wasmPaths;
  ort.env.wasm.wasmBinary = msg.wasm;
  ort.env.wasm.numThreads = 1;
  ort.env.logLevel = "error";
  session = await ort.InferenceSession.create(new Uint8Array(msg.model), {
    executionProviders: [msg.backend],
    graphOptimizationLevel: "all",
  });
  // A small test run: a GPU that gives back nothing usable fails here, so the page falls back to WASM.
  const probe = new Float32Array(3 * 16 * 16).fill(0.5);
  const out = await session.run({
    input: new ort.Tensor("float32", probe, [1, 3, 16, 16]),
  });
  // Flat grey stays flat grey (about 0.5 everywhere).
  const v = (out.output.data as Float32Array)[32 * 64 + 32];
  if (!Number.isFinite(v) || Math.abs(v - 0.5) > 0.1)
    throw new Error("probe");
}

async function run(msg: Extract<WorkerIn, { type: "run" }>) {
  const { width: w, height: h } = msg;
  const src = new Uint8ClampedArray(msg.rgba);
  const plane = w * h;
  const input = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    input[i] = src[i * 4] / 255;
    input[plane + i] = src[i * 4 + 1] / 255;
    input[2 * plane + i] = src[i * 4 + 2] / 255;
  }
  const result = await session.run({
    input: new ort.Tensor("float32", input, [1, 3, h, w]),
  });
  const data = result.output.data as Float32Array;
  result.output.dispose();
  const W = w * MODEL_SCALE;
  const H = h * MODEL_SCALE;
  const big = W * H;
  const out = new Uint8ClampedArray(big * 4);
  const ax = Float32Array.from({ length: W }, (_, x) => ramp(x, msg.left));
  for (let y = 0; y < H; y++) {
    const ay = ramp(y, msg.top);
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      out[i * 4] = data[i] * 255 + 0.5;
      out[i * 4 + 1] = data[big + i] * 255 + 0.5;
      out[i * 4 + 2] = data[2 * big + i] * 255 + 0.5;
      out[i * 4 + 3] = ay * ax[x] * 255 + 0.5;
    }
  }
  reply({ type: "tile", id: msg.id, rgba: out.buffer }, [out.buffer]);
}

scope.addEventListener("message", (e: MessageEvent<WorkerIn>) => {
  const msg = e.data;
  const job =
    msg.type === "init"
      ? init(msg).then(() => reply({ type: "ready" }))
      : run(msg);
  job.catch((err: unknown) =>
    reply({
      type: "error",
      id: msg.type === "run" ? msg.id : undefined,
      message: err instanceof Error ? err.message : String(err),
    }),
  );
});
