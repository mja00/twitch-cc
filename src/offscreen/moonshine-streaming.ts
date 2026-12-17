import * as ort from "onnxruntime-web/webgpu";

/** The subset of the export's `streaming_config.json` that inference needs. */
interface StreamingConfig {
	encoder_dim: number;
	decoder_dim: number;
	depth: number;
	nheads: number;
	head_dim: number;
	vocab_size: number;
	bos_id: number;
	eos_id: number;
	frame_len: number;
	total_lookahead: number;
	d_model_frontend: number;
	c1: number;
}

export interface MoonshineStreamingFiles {
	config: Uint8Array<ArrayBuffer>;
	tokenizer: Uint8Array<ArrayBuffer>;
	frontendModel: Uint8Array<ArrayBuffer>;
	frontendWeights: Uint8Array<ArrayBuffer>;
	encoder: Uint8Array<ArrayBuffer>;
	adapter: Uint8Array<ArrayBuffer>;
	crossKv: Uint8Array<ArrayBuffer>;
	decoderKv: Uint8Array<ArrayBuffer>;
}

/** Matches Moonshine's own runtime: a generous cap that still stops decoder loops on noise. */
const TOKENS_PER_SECOND = 6.5;
const MAX_TOKENS = 448;
/** Each adapter memory frame covers 20 ms of audio. */
const MEMORY_FRAME_SECONDS = 0.02;
/** The encoder's sliding-window attention looks back 16 frames per layer. */
const LEFT_CONTEXT_PER_LAYER = 16;
const SPACE = "▁";
const TOKENIZER_MAGIC = [0xff, 0xff, 0x42, 0x54, 0x4f, 0x4b];

/** Sessions are shared by every tab and can't run overlapping calls, so work runs in FIFO order. */
let inferenceQueue: Promise<unknown> = Promise.resolve();

/** Parses Moonshine's `tokenizer.bin`: an optional header, then length-prefixed piece bytes per id. */
export function parseTokenizer(data: Uint8Array): Uint8Array[] {
	let offset = 0;
	let count = Number.POSITIVE_INFINITY;
	if (TOKENIZER_MAGIC.every((byte, i) => data[i] === byte)) {
		const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
		count = view.getUint32(TOKENIZER_MAGIC.length + 2, true);
		// Header: magic, version, encoding, count, unknown id.
		offset = TOKENIZER_MAGIC.length + 10;
	}
	const pieces: Uint8Array[] = [];
	while (offset < data.length && pieces.length < count) {
		const first = data[offset++] ?? 0;
		let length = first;
		if (first >= 128) length = (data[offset++] ?? 0) * 128 + first - 128;
		pieces.push(data.subarray(offset, offset + length));
		offset += length;
	}
	return pieces;
}

const textDecoder = new TextDecoder();

export function detokenize(pieces: Uint8Array[], ids: number[]): string {
	const parts: Uint8Array[] = [];
	let length = 0;
	for (const id of ids) {
		const piece = pieces[id];
		if (!piece || piece.length === 0) continue;
		// Special tokens like `<s>` are not text.
		if (piece.length > 2 && piece[0] === 0x3c && piece.at(-1) === 0x3e) {
			continue;
		}
		parts.push(piece);
		length += piece.length;
	}
	const bytes = new Uint8Array(length);
	let offset = 0;
	for (const part of parts) {
		bytes.set(part, offset);
		offset += part.length;
	}
	return textDecoder.decode(bytes).replaceAll(SPACE, " ").trim();
}

function argmax(data: Float32Array, row: number, size: number): number {
	const start = row * size;
	let best = 0;
	let bestScore = data[start] ?? Number.NEGATIVE_INFINITY;
	for (let i = 1; i < size; i++) {
		const score = data[start + i] ?? Number.NEGATIVE_INFINITY;
		if (score > bestScore) {
			bestScore = score;
			best = i;
		}
	}
	return best;
}

function int64(value: number): ort.Tensor {
	return new ort.Tensor("int64", BigInt64Array.of(BigInt(value)), [1]);
}

/** Moonshine v2's six-graph streaming export, shared by every stream. */
export class MoonshineStreamingModel {
	private constructor(
		readonly config: StreamingConfig,
		readonly pieces: Uint8Array[],
		/** The frontend ships its weights as a separate graph whose outputs feed every frontend call. */
		readonly frontendWeights: Record<string, ort.Tensor>,
		readonly frontend: ort.InferenceSession,
		readonly encoder: ort.InferenceSession,
		readonly adapter: ort.InferenceSession,
		readonly crossKv: ort.InferenceSession,
		readonly decoderKv: ort.InferenceSession,
	) {}

	/** The ORT-format graphs are optimized for the CPU provider, so they run on wasm. */
	static async create(
		files: MoonshineStreamingFiles,
	): Promise<MoonshineStreamingModel> {
		const options: ort.InferenceSession.SessionOptions = {
			executionProviders: ["wasm"],
		};
		const weightsSession = await ort.InferenceSession.create(
			files.frontendWeights,
			options,
		);
		const frontendWeights = await weightsSession.run({});
		await weightsSession.release();
		const [frontend, encoder, adapter, crossKv, decoderKv] = await Promise.all(
			[
				files.frontendModel,
				files.encoder,
				files.adapter,
				files.crossKv,
				files.decoderKv,
			].map((graph) => ort.InferenceSession.create(graph, options)),
		);
		if (!frontend || !encoder || !adapter || !crossKv || !decoderKv) {
			throw new Error("Moonshine graphs failed to load");
		}
		return new MoonshineStreamingModel(
			JSON.parse(textDecoder.decode(files.config)) as StreamingConfig,
			parseTokenizer(files.tokenizer),
			frontendWeights,
			frontend,
			encoder,
			adapter,
			crossKv,
			decoderKv,
		);
	}
}

/**
 * One utterance at a time: audio is pushed through the frontend and encoder once, and each
 * update only re-runs the decoder, seeded with the previous transcript so unchanged words verify
 * in a single batched pass.
 */
export class MoonshineStream {
	private segment = -1;
	private samplesFed = 0;
	private frontendState: Record<string, ort.Tensor> = {};
	private features = new Float32Array(0);
	private featureCount = 0;
	private framesEncoded = 0;
	private memory: Float32Array[] = [];
	private memoryLength = 0;
	private cross: { k: ort.Tensor; v: ort.Tensor } | null = null;
	private kSelf!: ort.Tensor;
	private vSelf!: ort.Tensor;
	private lastTokens: number[] = [];

	constructor(private readonly model: MoonshineStreamingModel) {}

	/** `audio` is the whole segment so far; only samples not yet seen are processed. */
	transcribe(
		audio: Float32Array,
		segment: number,
		final: boolean,
	): Promise<string> {
		const run = inferenceQueue.then(async () => {
			if (segment !== this.segment) this.reset(segment);
			await this.feed(audio, final);
			await this.encode(final);
			if (this.memoryLength === 0) return "";
			const tokens = await this.decode();
			this.lastTokens = tokens;
			return detokenize(this.model.pieces, tokens);
		});
		inferenceQueue = run.catch(() => undefined);
		return run;
	}

	private reset(segment: number) {
		const { d_model_frontend, c1 } = this.model.config;
		this.segment = segment;
		this.samplesFed = 0;
		this.frontendState = {
			sample_buffer: new ort.Tensor("float32", new Float32Array(79), [1, 79]),
			sample_len: int64(0),
			conv1_buffer: new ort.Tensor(
				"float32",
				new Float32Array(d_model_frontend * 4),
				[1, d_model_frontend, 4],
			),
			conv2_buffer: new ort.Tensor("float32", new Float32Array(c1 * 4), [
				1,
				c1,
				4,
			]),
			frame_count: int64(0),
		};
		this.features = new Float32Array(0);
		this.featureCount = 0;
		this.framesEncoded = 0;
		this.memory = [];
		this.memoryLength = 0;
		this.cross = null;
		this.lastTokens = [];
	}

	/** The frontend only accepts whole 5 ms frames, so a final update zero-pads its tail. */
	private async feed(audio: Float32Array, final: boolean) {
		const { frame_len, encoder_dim } = this.model.config;
		const fresh = audio.subarray(this.samplesFed);
		const frames = final
			? Math.ceil(fresh.length / frame_len)
			: Math.floor(fresh.length / frame_len);
		if (frames === 0) return;
		const chunk = new Float32Array(frames * frame_len);
		chunk.set(fresh.subarray(0, chunk.length));
		this.samplesFed += chunk.length;

		const output = await this.model.frontend.run({
			...this.model.frontendWeights,
			...this.frontendState,
			audio_chunk: new ort.Tensor("float32", chunk, [1, chunk.length]),
		});
		this.frontendState = {
			sample_buffer: output.sample_buffer_out as ort.Tensor,
			sample_len: output.sample_len_out as ort.Tensor,
			conv1_buffer: output.conv1_buffer_out as ort.Tensor,
			conv2_buffer: output.conv2_buffer_out as ort.Tensor,
			frame_count: output.frame_count_out as ort.Tensor,
		};
		const features = output.features as ort.Tensor;
		const count = features.dims[1] ?? 0;
		if (count > 0) {
			this.featureCount += count;
			this.features = concat(
				[this.features, features.data as Float32Array],
				this.featureCount * encoder_dim,
			);
		}
	}

	/** Frames within the encoder's lookahead of the live edge wait until more audio (or the end) arrives. */
	private async encode(final: boolean) {
		const { encoder_dim, total_lookahead, depth } = this.model.config;
		const stable = final
			? this.featureCount
			: Math.max(0, this.featureCount - total_lookahead);
		const fresh = stable - this.framesEncoded;
		if (fresh <= 0) return;

		const windowStart = Math.max(
			0,
			this.framesEncoded - LEFT_CONTEXT_PER_LAYER * depth,
		);
		const windowSize = this.featureCount - windowStart;
		const { encoded } = await this.model.encoder.run({
			features: new ort.Tensor(
				"float32",
				this.features.subarray(windowStart * encoder_dim),
				[1, windowSize, encoder_dim],
			),
		});
		const start = this.framesEncoded - windowStart;
		const window = (encoded as ort.Tensor).data as Float32Array;
		const { memory } = await this.model.adapter.run({
			encoded: new ort.Tensor(
				"float32",
				window.subarray(start * encoder_dim, (start + fresh) * encoder_dim),
				[1, fresh, encoder_dim],
			),
			pos_offset: int64(this.framesEncoded),
		});
		this.memory.push((memory as ort.Tensor).data as Float32Array);
		this.memoryLength += fresh;
		this.framesEncoded = stable;
		this.cross = null;
	}

	private async decode(): Promise<number[]> {
		const { bos_id, eos_id, vocab_size } = this.model.config;
		const maxTokens = Math.min(
			Math.ceil(this.memoryLength * MEMORY_FRAME_SECONDS * TOKENS_PER_SECOND),
			MAX_TOKENS,
		);
		this.resetSelfCache();

		const result: number[] = [];
		let next: number;
		const draft = this.lastTokens.slice(0, maxTokens);
		if (draft.length > 0) {
			const logits = await this.step([bos_id, ...draft]);
			let agreed = 0;
			while (
				agreed < draft.length &&
				argmax(logits, agreed, vocab_size) === draft[agreed]
			) {
				agreed++;
			}
			result.push(...draft.slice(0, agreed));
			if (agreed === draft.length) {
				next = argmax(logits, agreed, vocab_size);
			} else {
				// The cache now holds rejected draft tokens, so rebuild it from the agreed prefix.
				this.resetSelfCache();
				const replay = await this.step([bos_id, ...result]);
				next = argmax(replay, agreed, vocab_size);
			}
		} else {
			next = argmax(await this.step([bos_id]), 0, vocab_size);
		}

		while (next !== eos_id && result.length < maxTokens) {
			result.push(next);
			next = argmax(await this.step([next]), 0, vocab_size);
		}
		return result;
	}

	private resetSelfCache() {
		const { depth, nheads, head_dim } = this.model.config;
		const empty = new ort.Tensor("float32", new Float32Array(0), [
			depth,
			1,
			nheads,
			0,
			head_dim,
		]);
		this.kSelf = empty;
		this.vSelf = empty;
	}

	/** Runs the decoder over `tokens` after everything already cached and returns their logits. */
	private async step(tokens: number[]): Promise<Float32Array> {
		if (!this.cross) {
			const { decoder_dim } = this.model.config;
			const output = await this.model.crossKv.run({
				memory: new ort.Tensor(
					"float32",
					concat(this.memory, this.memoryLength * decoder_dim),
					[1, this.memoryLength, decoder_dim],
				),
			});
			this.cross = {
				k: output.k_cross as ort.Tensor,
				v: output.v_cross as ort.Tensor,
			};
		}
		const output = await this.model.decoderKv.run(
			{
				token: new ort.Tensor(
					"int64",
					BigInt64Array.from(tokens, (token) => BigInt(token)),
					[1, tokens.length],
				),
				k_self: this.kSelf,
				v_self: this.vSelf,
				out_k_cross: this.cross.k,
				out_v_cross: this.cross.v,
			},
			["logits", "out_k_self", "out_v_self"],
		);
		this.kSelf = output.out_k_self as ort.Tensor;
		this.vSelf = output.out_v_self as ort.Tensor;
		return (output.logits as ort.Tensor).data as Float32Array;
	}
}

function concat(
	chunks: Float32Array[],
	length: number,
): Float32Array<ArrayBuffer> {
	const out = new Float32Array(length);
	let offset = 0;
	for (const chunk of chunks) {
		out.set(chunk, offset);
		offset += chunk.length;
	}
	return out;
}
