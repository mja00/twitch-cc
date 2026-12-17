const CACHE_NAME = "twitch-cc-models";

/** Every engine registers its pinned files, so pruning one engine's old revisions never evicts another's. */
const currentUrls = new Set<string>();

export function keepModelFiles(urls: Iterable<string>) {
	for (const url of urls) currentUrls.add(url);
}

/** Fetches a model file once and serves it from Cache Storage afterwards. */
export async function download(
	url: string,
	onBytes: (loaded: number) => void,
): Promise<Uint8Array<ArrayBuffer>> {
	const cache = await caches.open(CACHE_NAME);
	const cached = await cache.match(url);
	if (cached) {
		const bytes = new Uint8Array(await cached.arrayBuffer());
		onBytes(bytes.length);
		return bytes;
	}

	const response = await fetch(url);
	if (!response.ok || !response.body) {
		throw new Error(`${url} download failed (HTTP ${response.status})`);
	}
	const chunks: Uint8Array[] = [];
	let loaded = 0;
	const reader = response.body.getReader();
	for (;;) {
		const { done, value } = await reader.read();
		if (done) break;
		chunks.push(value);
		loaded += value.length;
		onBytes(loaded);
	}
	const bytes = new Uint8Array(loaded);
	let offset = 0;
	for (const chunk of chunks) {
		bytes.set(chunk, offset);
		offset += chunk.length;
	}
	await cache.put(url, new Response(bytes));
	return bytes;
}

/** Drops files from older pinned revisions, which would otherwise keep hundreds of MB each. */
export async function pruneStaleFiles() {
	const cache = await caches.open(CACHE_NAME);
	for (const request of await cache.keys()) {
		if (!currentUrls.has(request.url)) await cache.delete(request);
	}
}
