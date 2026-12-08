// The bridge reports agy's token counts on the assistant message; when the
// model carries a price (pi's `modelOverrides.<id>.cost`), usage.cost must be
// computed from it the way pi-ai's calculateCost does. Zero-priced models and
// turns without usage stay all-zero.
// Run: npm test

import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "vitest";
import type { Api, AssistantMessage, Model, SimpleStreamOptions, TranscriptContext } from "@earendil-works/pi-ai";
import { normalizeContext } from "@earendil-works/pi-ai";
import { ToolRoundTrips, createStreamSimple } from "../src/provider.js";
import { SessionStore } from "../src/sessions.js";
import type { StreamDriver, DriverTurnRequest, TurnOutcome } from "../src/driver.js";
import type { DriverActivity, TurnHandle } from "../src/driver-types.js";

function modelWith(cost: Model<Api>["cost"]): Model<Api> {
	return {
		id: "gemini-flash",
		name: "Gemini 3.6 Flash (Medium)",
		api: "agy-bridge" as Api,
		provider: "antigravity",
		baseUrl: "agy-bridge://antigravity",
		reasoning: false,
		input: ["text"],
		cost,
		contextWindow: 1_000_000,
		maxTokens: 65_536,
	};
}

const PRICED = modelWith({ input: 2, output: 10, cacheRead: 0.1, cacheWrite: 0 });
const FREE = modelWith({ input: 0, output: 0, cacheRead: 0, cacheWrite: 0 });

const OK: TurnOutcome = {
	status: "OK",
	response: "ok",
	finished: true,
	aborted: false,
	conversationId: "conv-cost",
	modelOutputSeen: true,
	sawResult: true,
};

const USAGE: DriverActivity = {
	type: "usage",
	usage: { input_tokens: 20_000, output_tokens: 500, cache_read_tokens: 10_000, total_tokens: 30_500 },
};

async function finalMessage(model: Model<Api>, activities: DriverActivity[]): Promise<AssistantMessage> {
	const driver = {
		run: async (_opts: DriverTurnRequest) => {
			const queue = [...activities];
			return {
				id: "fake-turn",
				outcome: Promise.resolve(OK),
				next: async () => queue.shift() ?? null,
				pushExternal: () => {},
			} satisfies TurnHandle as unknown as TurnHandle;
		},
	} as unknown as StreamDriver;
	const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-cost-"));
	try {
		const streamSimple = createStreamSimple({
			entries: [{ id: "gemini-flash", full: "gemini-3.6-flash" }],
			store: new SessionStore(path.join(dir, "sessions.json")),
			driver,
			roundTrips: new ToolRoundTrips(driver),
		});
		const context: TranscriptContext = normalizeContext({
			messages: [{ role: "user", content: "hi", timestamp: Date.now() }],
		});
		const stream = streamSimple(model, context, { cwd: dir } as unknown as SimpleStreamOptions);
		let final: AssistantMessage | undefined;
		for await (const ev of stream) {
			if (ev.type === "done") final = ev.message;
		}
		assert.ok(final, "turn must settle with done");
		return final;
	} finally {
		fs.rmSync(dir, { recursive: true, force: true });
	}
}

// pi-ai's calculateCost also stamps `totalFromProvider: false`; only the
// numeric fields are the contract.
function assertZeroCost(cost: AssistantMessage["usage"]["cost"]): void {
	assert.deepEqual(
		{ input: cost.input, output: cost.output, cacheRead: cost.cacheRead, cacheWrite: cost.cacheWrite, total: cost.total },
		{ input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
	);
}

test("a priced model gets usage.cost from the reported tokens", async () => {
	const { usage } = await finalMessage(PRICED, [USAGE]);
	assert.equal(usage.input, 20_000);
	assert.equal(usage.output, 500);
	assert.equal(usage.cacheRead, 10_000);
	assert.equal(usage.totalTokens, 30_500);
	assert.ok(Math.abs(usage.cost.input - 0.04) < 1e-12);
	assert.ok(Math.abs(usage.cost.output - 0.005) < 1e-12);
	assert.ok(Math.abs(usage.cost.cacheRead - 0.001) < 1e-12);
	assert.equal(usage.cost.cacheWrite, 0);
	assert.ok(Math.abs(usage.cost.total - 0.046) < 1e-12);
});

test("a zero-priced model keeps an all-zero cost", async () => {
	const { usage } = await finalMessage(FREE, [USAGE]);
	assert.equal(usage.input, 20_000);
	assertZeroCost(usage.cost);
});

test("a turn without usage keeps zero usage and zero cost", async () => {
	const { usage } = await finalMessage(PRICED, []);
	assert.equal(usage.input, 0);
	assert.equal(usage.output, 0);
	assert.equal(usage.totalTokens, 0);
	assertZeroCost(usage.cost);
});
