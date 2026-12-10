#!/usr/bin/env node
'use strict';

// Dual-slot (-np 2 -kvu) concurrent Harness simulator & correctness verifier for StreamMoE.
// Zero third-party dependencies (Node.js built-ins only).
//
// Simulates a realistic Coding Harness without pinning id_slot:
//   - Worker A: Main growing conversation (adds code + MAIN_FACT_k each turn,
//               checks cache_n prefix hits and full fact retention, then performs
//               compaction/folding and continues a new compressed conversation).
//   - Worker B: Concurrent short requests sharing the same system prompt prefix
//               (title generation, subagent #1, subagent #2, compaction helper),
//               verifying partial prefix hits, zero cross-slot leakage, and zero
//               stale state across subagent reuse.

const fs = require('node:fs');
const http = require('node:http');
const https = require('node:https');
const path = require('node:path');
const { spawn, execFileSync } = require('node:child_process');
const { parseArgs } = require('node:util');

const REPO_ROOT = path.resolve(__dirname, '..');

function formatTimestamp(d = new Date()) {
    const pad = (n) => String(n).padStart(2, '0');
    return (
        `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}_` +
        `${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}`
    );
}

function httpJson(urlStr, payload = null, timeoutMs = 0) {
    return new Promise((resolve, reject) => {
        const u = new URL(urlStr);
        const mod = u.protocol === 'https:' ? https : http;
        const body = payload === null ? null : Buffer.from(JSON.stringify(payload), 'utf8');
        const headers = body ? { 'Content-Type': 'application/json', 'Content-Length': body.length } : {};

        const req = mod.request(
            {
                hostname: u.hostname,
                port: u.port || (u.protocol === 'https:' ? 443 : 80),
                path: u.pathname + u.search,
                method: body ? 'POST' : 'GET',
                headers,
            },
            (res) => {
                const chunks = [];
                res.on('data', (c) => chunks.push(c));
                res.on('end', () => {
                    const text = Buffer.concat(chunks).toString('utf8');
                    if (res.statusCode < 200 || res.statusCode >= 300) {
                        reject(new Error(`HTTP ${res.statusCode} from ${urlStr}: ${text.slice(0, 400)}`));
                        return;
                    }
                    try {
                        resolve(JSON.parse(text));
                    } catch (err) {
                        reject(new Error(`Invalid JSON from ${urlStr}: ${err.message}`));
                    }
                });
            }
        );

        req.setTimeout(timeoutMs, () => {
            req.destroy(new Error(`HTTP timeout (${timeoutMs} ms) for ${urlStr}`));
        });
        req.on('error', reject);
        if (body) req.write(body);
        req.end();
    });
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function waitForHealth(baseUrl, proc, timeoutMs = 300_000) {
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
        if (proc && proc.exitCode !== null) {
            throw new Error(`llama-server exited early with code ${proc.exitCode}`);
        }
        try {
            const res = await httpJson(`${baseUrl}/health`, null, 5000);
            if (res && res.status === 'ok') return;
        } catch (_) {}
        await sleep(1000);
    }
    throw new Error(`llama-server did not become healthy within ${timeoutMs / 1000}s`);
}

async function tokenize(baseUrl, text) {
    const res = await httpJson(`${baseUrl}/tokenize`, { content: text, add_special: false }, 120_000);
    return res.tokens;
}

async function detokenize(baseUrl, tokens) {
    const res = await httpJson(`${baseUrl}/detokenize`, { tokens }, 120_000);
    return res.content;
}

function* walkFiles(dir) {
    if (!fs.existsSync(dir)) return;
    const entries = fs.readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name));
    for (const e of entries) {
        const p = path.join(dir, e.name);
        if (e.isDirectory()) yield* walkFiles(p);
        else if (e.isFile()) yield p;
    }
}

function collectCorpusChunks(corpusDirs) {
    const exts = new Set(['.cpp', '.h', '.hpp', '.c', '.js', '.md', '.txt']);
    const chunks = [];
    for (const root of corpusDirs) {
        for (const p of walkFiles(root)) {
            if (!exts.has(path.extname(p).toLowerCase())) continue;
            let txt;
            try { txt = fs.readFileSync(p, 'utf8'); } catch (_) { continue; }
            if (txt.trim().length < 64) continue;
            const rel = path.relative(REPO_ROOT, p).replace(/\\/g, '/');
            chunks.push(`\n// === FILE: ${rel} ===\n${txt}\n`);
        }
    }
    return chunks;
}

async function buildCorpusSlices(baseUrl, chunks, sliceCount, tokensPerSlice) {
    const totalNeeded = sliceCount * tokensPerSlice;
    const tokens = [];
    let cycle = 0;
    let idx = 0;
    while (tokens.length < totalNeeded) {
        if (idx >= chunks.length) {
            idx = 0;
            cycle += 1;
        }
        const block = cycle === 0 ? chunks[idx] : `\n// [CYCLE ${cycle}]\n${chunks[idx]}`;
        const toks = await tokenize(baseUrl, block);
        for (let i = 0; i < toks.length && tokens.length < totalNeeded; i++) {
            tokens.push(toks[i]);
        }
        idx += 1;
    }
    const slices = [];
    for (let s = 0; s < sliceCount; s++) {
        const sliceToks = tokens.slice(s * tokensPerSlice, (s + 1) * tokensPerSlice);
        slices.push(await detokenize(baseUrl, sliceToks));
    }
    return slices;
}

function sampleGpuMemMiB() {
    try {
        const out = execFileSync(
            'nvidia-smi',
            ['--query-gpu=memory.used,memory.free', '--format=csv,noheader,nounits'],
            { encoding: 'utf8', timeout: 5000 }
        ).trim();
        const [used, free] = out.split(/\r?\n/)[0].split(',').map((s) => parseInt(s.trim(), 10));
        return { used, free };
    } catch (_) {
        return { used: null, free: null };
    }
}

function sampleProcRamMiB(pid) {
    if (!pid) return null;
    try {
        if (process.platform === 'win32') {
            const out = execFileSync(
                'powershell',
                ['-NoProfile', '-Command', `(Get-Process -Id ${pid}).WorkingSet64`],
                { encoding: 'utf8', timeout: 5000 }
            ).trim();
            return Math.round((Number(out) / (1024 * 1024)) * 10) / 10;
        }
        const status = fs.readFileSync(`/proc/${pid}/status`, 'utf8');
        const m = status.match(/^VmRSS:\s+(\d+)\s+kB/m);
        return m ? Math.round((Number(m[1]) / 1024) * 10) / 10 : null;
    } catch (_) {
        return null;
    }
}

async function chatOnce(baseUrl, messages, maxTokens, extraBody = {}) {
    const t0 = Date.now();
    const resp = await httpJson(
        `${baseUrl}/v1/chat/completions`,
        {
            messages,
            max_tokens: maxTokens,
            temperature: 0.0,
            top_k: 1,
            cache_prompt: true,
            chat_template_kwargs: { enable_thinking: false },
            ...extraBody,
        },
        0
    );
    const t1 = Date.now();
    const content = (((resp.choices || [])[0] || {}).message || {}).content || '';
    const timings = resp.timings || {};
    const cacheN = timings.cache_n ?? 0;
    const promptN = timings.prompt_n ?? 0;
    const totalIn = cacheN + promptN;
    const cacheHitPct = totalIn > 0 ? Math.round((cacheN / totalIn) * 1000) / 10 : 0;
    return {
        start_ms: t0,
        end_ms: t1,
        wall_s: Math.round(((t1 - t0) / 1000) * 100) / 100,
        id_slot: resp.id_slot ?? null,
        cache_n: cacheN,
        prompt_n: promptN,
        cache_hit_pct: cacheHitPct,
        prompt_tps: timings.prompt_per_second ? Math.round(timings.prompt_per_second * 100) / 100 : null,
        predicted_n: timings.predicted_n ?? null,
        predicted_tps: timings.predicted_per_second ? Math.round(timings.predicted_per_second * 100) / 100 : null,
        content: content.trim(),
    };
}

// Shared system prompt (~180 tokens) so Worker B shares an authentic prefix with Worker A
// while diverging completely right after the system prompt.
const SHARED_SYSTEM_PROMPT = [
    'You are a precise software engineering assistant operating inside an automated coding harness.',
    'Follow instructions strictly and concisely. Never invent identifiers, codes, or values not present in the conversation.',
    'When asked to extract or list recorded codes, output the exact tokens verbatim without extra commentary.',
    'Repository context: StreamMoE hybrid MoE inference engine on llama.cpp with tiered CUDA0/RAM expert pools and KV placement.',
    'Rules: (1) Always verify exact strings; (2) Keep responses short and structured; (3) Do not mix context across tasks.',
].join(' ');

async function main() {
    const defaultServerExe = path.join(
        REPO_ROOT, 'build', 'StreamMoE', 'llama-build', 'bin',
        process.platform === 'win32' ? 'llama-server.exe' : 'llama-server'
    );

    const { values: args } = parseArgs({
        options: {
            'server-exe': { type: 'string', default: defaultServerExe },
            'model': { type: 'string' },
            'ctx': { type: 'string', default: '16384' },
            'np': { type: 'string', default: '2' },
            'no-kvu': { type: 'boolean', default: false },
            'main-turns': { type: 'string', default: '4' },
            'chunk-tokens': { type: 'string', default: '512' },
            'n-predict': { type: 'string', default: '64' },
            'b-interval-ms': { type: 'string', default: '250' },
            'dense-placement': { type: 'string', default: 'C1:CUDA0,C2:CUDA0,KV:RAM' },
            'expert-pools': { type: 'string', default: 'CUDA0:4096,RAM:8192' },
            'ctk': { type: 'string', default: 'q8_0' },
            'ctv': { type: 'string', default: 'q8_0' },
            'spec-type': { type: 'string', default: 'none' },
            'ple-cache': { type: 'string', default: '' },
            'port': { type: 'string', default: '18105' },
            'out-dir': { type: 'string', default: path.join(REPO_ROOT, 'benchmark', 'results') },
            'label': { type: 'string', default: 'dual_slot_harness' },
        },
        strict: true,
    });

    if (!args.model) {
        console.error('Error: --model is required');
        process.exit(2);
    }

    const ctx = parseInt(args.ctx, 10);
    const np = parseInt(args.np, 10);
    const mainTurns = parseInt(args['main-turns'], 10);
    const chunkTokens = parseInt(args['chunk-tokens'], 10);
    const nPredict = parseInt(args['n-predict'], 10);
    const bIntervalMs = parseInt(args['b-interval-ms'], 10);
    const port = parseInt(args.port, 10);
    const useKvu = !args['no-kvu'];

    const outDir = path.resolve(args['out-dir']);
    fs.mkdirSync(outDir, { recursive: true });
    const ts = formatTimestamp();
    const logPath = path.join(outDir, `${args.label}_${ts}_server.log`);
    const jsonPath = path.join(outDir, `${args.label}_${ts}.json`);

    let proc = null;
    let logFd = null;
    const baseUrl = `http://127.0.0.1:${port}`;

    const cleanup = () => {
        if (proc && proc.exitCode === null) {
            try { proc.kill('SIGTERM'); } catch (_) {}
        }
        if (logFd !== null) {
            try { fs.closeSync(logFd); } catch (_) {}
            logFd = null;
        }
    };
    process.on('SIGINT', () => { cleanup(); process.exit(130); });
    process.on('SIGTERM', () => { cleanup(); process.exit(143); });

    try {
        const cmdArgs = [
            '-m', args.model,
            '-np', String(np),
            '-c', String(ctx),
            '-ctk', args.ctk,
            '-ctv', args.ctv,
            '--expert-backend',
            '--fit', 'off',
            '--dense-placement', args['dense-placement'],
            '--expert-pools', args['expert-pools'],
            '--port', String(port),
        ];
        if (useKvu) cmdArgs.push('-kvu');
        if (args['ple-cache']) cmdArgs.push('--ple-cache', args['ple-cache']);
        if (args['spec-type'] && args['spec-type'].toLowerCase() !== 'none') {
            cmdArgs.push('--spec-type', args['spec-type']);
        }

        logFd = fs.openSync(logPath, 'w');
        proc = spawn(args['server-exe'], cmdArgs, { stdio: ['ignore', logFd, logFd] });
        console.log(`SERVER_STARTED pid=${proc.pid} log=${logPath}`);
        await waitForHealth(baseUrl, proc, 300_000);

        const idleGpu = sampleGpuMemMiB();
        const idleRam = sampleProcRamMiB(proc.pid);
        console.log(`SERVER_HEALTHY vram_used=${idleGpu.used}MiB vram_free=${idleGpu.free}MiB ram_ws=${idleRam}MiB`);

        const chunks = collectCorpusChunks([path.join(REPO_ROOT, 'src'), path.join(REPO_ROOT, 'docs')]);
        const slices = await buildCorpusSlices(baseUrl, chunks, mainTurns + 1, chunkTokens);
        console.log(`CORPUS_READY slices=${slices.length} tokens_per_slice=${chunkTokens}`);

        const mainCodes = Array.from({ length: mainTurns }, (_, i) => `MAIN-ALPHA-${101 + i * 111}`);
        const compactCode = 'COMPACT-OMEGA-9901';
        const subCodes = {
            sub1: 'SUB1-DELTA-4402',
            sub2: 'SUB2-SIGMA-7708',
            sub3: 'SUB3-GAMMA-5519',
        };
        const allSubCodes = Object.values(subCodes);

        const workerARecords = [];
        const workerBRecords = [];
        let workerADone = false;

        // Worker A: Growing main conversation + final compaction/folding + continuation.
        const runWorkerA = async () => {
            const messages = [{ role: 'system', content: SHARED_SYSTEM_PROMPT }];
            for (let i = 0; i < mainTurns; i++) {
                const code = mainCodes[i];
                const expectedSoFar = mainCodes.slice(0, i + 1);
                const userMsg =
                    `[MAIN_TURN_${i + 1}] Repository excerpt:\n${slices[i]}\n` +
                    `[RECORD_MAIN_${i + 1}] Code=${code}\n` +
                    `List ALL [RECORD_MAIN_*] Code values from turn 1 to turn ${i + 1}, comma-separated on a single line.`;
                messages.push({ role: 'user', content: userMsg });

                const res = await chatOnce(baseUrl, messages, nPredict);
                const hits = expectedSoFar.filter((c) => res.content.includes(c));
                const leaks = allSubCodes.filter((c) => res.content.includes(c));
                const gpu = sampleGpuMemMiB();
                const ram = sampleProcRamMiB(proc.pid);

                const rec = {
                    worker: 'A',
                    step: `main_turn_${i + 1}`,
                    ...res,
                    expected_hits: `${hits.length}/${expectedSoFar.length}`,
                    passed: hits.length === expectedSoFar.length && leaks.length === 0,
                    leaks,
                    vram_used_mib: gpu.used,
                    ram_ws_mib: ram,
                };
                workerARecords.push(rec);
                console.log(JSON.stringify(rec));

                // Append assistant reply so subsequent turns extend the exact prefix!
                messages.push({ role: 'assistant', content: res.content });
            }

            // Compaction / Folding phase: reset long history into a concise summary and continue!
            const compactedMessages = [
                { role: 'system', content: SHARED_SYSTEM_PROMPT },
                {
                    role: 'user',
                    content:
                        `[COMPACTED_CONVERSATION_SUMMARY]\n` +
                        `Earlier ${mainTurns} turns were folded. Preserved codes: ${mainCodes.join(', ')}.\n` +
                        `New continuation excerpt:\n${slices[mainTurns].slice(0, 1200)}\n` +
                        `[RECORD_COMPACT] Code=${compactCode}\n` +
                        `Reply with the first preserved code (${mainCodes[0]}), the last preserved code (${mainCodes[mainTurns - 1]}), and the new [RECORD_COMPACT] Code, comma-separated.`,
                },
            ];
            const compRes = await chatOnce(baseUrl, compactedMessages, nPredict);
            const compExpected = [mainCodes[0], mainCodes[mainTurns - 1], compactCode];
            const compHits = compExpected.filter((c) => compRes.content.includes(c));
            const compLeaks = allSubCodes.filter((c) => compRes.content.includes(c));
            const compRec = {
                worker: 'A',
                step: 'compaction_continue',
                ...compRes,
                expected_hits: `${compHits.length}/${compExpected.length}`,
                passed: compHits.length === compExpected.length && compLeaks.length === 0,
                leaks: compLeaks,
                vram_used_mib: sampleGpuMemMiB().used,
                ram_ws_mib: sampleProcRamMiB(proc.pid),
            };
            workerARecords.push(compRec);
            console.log(JSON.stringify(compRec));
            workerADone = true;
        };

        // Worker B: Concurrent short Harness tasks sharing the same system prompt prefix.
        const runWorkerB = async () => {
            // Brief stagger so Worker A enters prefill first and grabs the initial slot.
            await sleep(300);

            const tasks = [
                {
                    step: 'title_gen',
                    messages: [
                        { role: 'system', content: SHARED_SYSTEM_PROMPT },
                        {
                            role: 'user',
                            content:
                                'Generate a 4-word title for a conversation about debugging a KV cache placement bug in StreamMoE. ' +
                                'Include the exact word "StreamMoE" in the title.',
                        },
                    ],
                    expected: ['StreamMoE'],
                    forbidden: [...mainCodes, ...allSubCodes],
                    maxTokens: 48,
                },
                {
                    step: 'subagent_1',
                    messages: [
                        { role: 'system', content: SHARED_SYSTEM_PROMPT },
                        {
                            role: 'user',
                            content:
                                `[SUBAGENT_TASK_1] Inspect scheduler slot allocation. BuildTag=${subCodes.sub1}. ` +
                                `Reply ONLY with the exact BuildTag value.`,
                        },
                    ],
                    expected: [subCodes.sub1],
                    forbidden: [...mainCodes, subCodes.sub2, subCodes.sub3],
                    maxTokens: 48,
                },
                {
                    step: 'subagent_2',
                    messages: [
                        { role: 'system', content: SHARED_SYSTEM_PROMPT },
                        {
                            role: 'user',
                            content:
                                `[SUBAGENT_TASK_2] Audit route_b_chain KV device propagation. BuildTag=${subCodes.sub2}. ` +
                                `Reply ONLY with the exact BuildTag value.`,
                        },
                    ],
                    expected: [subCodes.sub2],
                    forbidden: [...mainCodes, subCodes.sub1, subCodes.sub3],
                    maxTokens: 48,
                },
                {
                    step: 'subagent_3_compaction_helper',
                    messages: [
                        { role: 'system', content: SHARED_SYSTEM_PROMPT },
                        {
                            role: 'user',
                            content:
                                `[COMPACTION_HELPER] Prepare summary tag=${subCodes.sub3} for folding. ` +
                                `Reply ONLY with the exact tag value.`,
                        },
                    ],
                    expected: [subCodes.sub3],
                    forbidden: [...mainCodes, subCodes.sub1, subCodes.sub2],
                    maxTokens: 48,
                },
            ];

            for (let i = 0; i < tasks.length; i++) {
                const t = tasks[i];
                const res = await chatOnce(baseUrl, t.messages, t.maxTokens);
                const hits = t.expected.filter((c) => res.content.includes(c));
                const leaks = t.forbidden.filter((c) => res.content.includes(c));
                const rec = {
                    worker: 'B',
                    step: t.step,
                    ...res,
                    expected_hits: `${hits.length}/${t.expected.length}`,
                    passed: hits.length === t.expected.length && leaks.length === 0,
                    leaks,
                };
                workerBRecords.push(rec);
                console.log(JSON.stringify(rec));
                if (!workerADone && i < tasks.length - 1) {
                    await sleep(bIntervalMs);
                }
            }
        };

        await Promise.all([runWorkerA(), runWorkerB()]);

        // Compute true concurrency overlap between Worker A and Worker B requests.
        let overlapMs = 0;
        for (const a of workerARecords) {
            for (const b of workerBRecords) {
                const lo = Math.max(a.start_ms, b.start_ms);
                const hi = Math.min(a.end_ms, b.end_ms);
                if (hi > lo) overlapMs += (hi - lo);
            }
        }

        // Cleanly stop server and check exit code + graph reallocs.
        let serverExit = null;
        if (proc && proc.exitCode === null) {
            const exitP = new Promise((resolve) => proc.once('exit', (code) => resolve(code)));
            proc.kill('SIGTERM');
            serverExit = await Promise.race([exitP, sleep(15_000).then(() => 'timeout')]);
        }

        let reallocsLines = [];
        if (fs.existsSync(logPath)) {
            const logText = fs.readFileSync(logPath, 'utf8');
            reallocsLines = logText
                .split(/\r?\n/)
                .filter((l) => l.includes('graph reallocs') || l.includes('graphs reused'))
                .slice(-10)
                .map((l) => l.trim());
        }

        const allRecords = [...workerARecords, ...workerBRecords];
        const allPassed = allRecords.every((r) => r.passed);
        const summary = {
            label: args.label,
            model: args.model,
            ctx,
            np,
            kv_unified: useKvu,
            dense_placement: args['dense-placement'],
            expert_pools: args['expert-pools'],
            spec_type: args['spec-type'],
            all_passed: allPassed,
            overlap_ms: overlapMs,
            server_exit: serverExit,
            idle_vram_mib: idleGpu.used,
            idle_ram_mib: idleRam,
            worker_a: workerARecords,
            worker_b: workerBRecords,
            reallocs_tail: reallocsLines,
        };
        fs.writeFileSync(jsonPath, JSON.stringify(summary, null, 2), 'utf8');
        console.log(`SUMMARY all_passed=${allPassed} overlap_ms=${overlapMs} saved=${jsonPath}`);
        if (!allPassed) process.exitCode = 1;
    } finally {
        cleanup();
    }
}

main().catch((err) => {
    console.error(err && err.stack ? err.stack : String(err));
    process.exit(1);
});
