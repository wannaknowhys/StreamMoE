#!/usr/bin/env node
'use strict';

// Reusable ultra-long-context + 3-Needle NIAH benchmark for StreamMoE llama-server.
// Zero third-party dependencies (Node.js built-ins only).
//
// Example:
//   node benchmark/long_ctx_niah_bench.js ^
//     --model N:/AI_LLM/Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf ^
//     --ctx 262144 --tiers 262144 ^
//     --dense-placement C1:CUDA0,C2:CUDA0,KV:RAM ^
//     --expert-pools CUDA0:10240,RAM:8192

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

// Use node:http directly instead of fetch() to avoid undici's 5-minute headersTimeout
// during multi-tens-of-minutes ultra-long-context cold prefills.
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
                        reject(new Error(`Invalid JSON from ${urlStr}: ${err.message}; body=${text.slice(0, 200)}`));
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

function sleep(ms) {
    return new Promise((r) => setTimeout(r, ms));
}

async function waitForHealth(baseUrl, proc, timeoutMs = 300_000) {
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
        if (proc && proc.exitCode !== null) {
            throw new Error(`llama-server exited early with code ${proc.exitCode}`);
        }
        try {
            const res = await httpJson(`${baseUrl}/health`, null, 5000);
            if (res && res.status === 'ok') return;
        } catch (_) {
            // retry until server is ready
        }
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
    const exts = new Set(['.cpp', '.h', '.hpp', '.c', '.js', '.mjs', '.md', '.txt', '.cmake']);
    const chunks = [];
    for (const root of corpusDirs) {
        for (const p of walkFiles(root)) {
            if (!exts.has(path.extname(p).toLowerCase())) continue;
            let txt;
            try {
                txt = fs.readFileSync(p, 'utf8');
            } catch (_) {
                continue;
            }
            if (txt.trim().length < 64) continue;
            const rel = path.relative(REPO_ROOT, p).replace(/\\/g, '/');
            chunks.push(`\n// === FILE: ${rel} ===\n${txt}\n`);
        }
    }
    if (chunks.length === 0) {
        throw new Error('No corpus files found for haystack generation.');
    }
    return chunks;
}

async function buildHaystackTokens(baseUrl, chunks, targetTokens) {
    const tokens = [];
    let cycle = 0;
    let idx = 0;
    while (tokens.length < targetTokens) {
        if (idx >= chunks.length) {
            idx = 0;
            cycle += 1;
        }
        const block = cycle === 0 ? chunks[idx] : `\n// [CYCLE ${cycle}]\n${chunks[idx]}`;
        const toks = await tokenize(baseUrl, block);
        for (let i = 0; i < toks.length && tokens.length < targetTokens; i++) {
            tokens.push(toks[i]);
        }
        idx += 1;
    }
    return tokens;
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

function simpleHash(str) {
    let h = 2166136261;
    for (let i = 0; i < str.length; i++) {
        h ^= str.charCodeAt(i);
        h = Math.imul(h, 16777619);
    }
    return (h >>> 0) % 9000 + 1000;
}

function makeNeedles(tierTag) {
    const h = simpleHash(tierTag);
    return [
        ['HEAD', `AURORA-${h}`, `PIN-${((h + 137) % 9000) + 1000}`],
        ['MIDDLE', `KRONOS-${((h + 271) % 9000) + 1000}`, `KEY-${((h + 419) % 9000) + 1000}`],
        ['TAIL', `HELIOS-${((h + 593) % 9000) + 1000}`, `SEAL-${((h + 733) % 9000) + 1000}`],
    ];
}

async function buildNiahPrompt(baseUrl, haystackTokens, targetCtx, nPredict, tierTag) {
    const needles = makeNeedles(tierTag);
    const n0 = `\n[AUDIT_RECORD_HEAD_${tierTag}] Codename=${needles[0][1]} Auth=${needles[0][2]}\n`;
    const n1 = `\n[AUDIT_RECORD_MIDDLE_${tierTag}] Codename=${needles[1][1]} Auth=${needles[1][2]}\n`;
    const n2 = `\n[AUDIT_RECORD_TAIL_${tierTag}] Codename=${needles[2][1]} Auth=${needles[2][2]}\n`;
    const question =
        `\n\n### VERIFICATION TASK (${tierTag}) ###\n` +
        `Extract the exact Codename and Auth values from [AUDIT_RECORD_HEAD_${tierTag}], ` +
        `[AUDIT_RECORD_MIDDLE_${tierTag}], and [AUDIT_RECORD_TAIL_${tierTag}] in the text above. ` +
        `Reply ONLY with the 6 values, one per line:\n` +
        `HEAD_CODENAME: ...\nHEAD_AUTH: ...\n` +
        `MIDDLE_CODENAME: ...\nMIDDLE_AUTH: ...\n` +
        `TAIL_CODENAME: ...\nTAIL_AUTH: ...\n`;

    const overhead = (await tokenize(baseUrl, n0 + n1 + n2 + question)).length + nPredict + 128;
    const bodyLen = Math.max(512, targetCtx - overhead);
    const body = haystackTokens.slice(0, bodyLen);

    const pHead = Math.max(32, Math.floor(bodyLen * 0.10));
    const pMid = Math.max(pHead + 32, Math.floor(bodyLen * 0.50));
    const pTail = Math.max(pMid + 32, Math.floor(bodyLen * 0.90));

    const [textHead, textM1, textM2, textTail] = await Promise.all([
        detokenize(baseUrl, body.slice(0, pHead)),
        detokenize(baseUrl, body.slice(pHead, pMid)),
        detokenize(baseUrl, body.slice(pMid, pTail)),
        detokenize(baseUrl, body.slice(pTail)),
    ]);

    const prompt = textHead + n0 + textM1 + n1 + textM2 + n2 + textTail + question;
    const expected = [
        needles[0][1], needles[0][2],
        needles[1][1], needles[1][2],
        needles[2][1], needles[2][2],
    ];
    return { prompt, expected };
}

function parseKvFootprint(logText) {
    const lines = [];
    for (const line of logText.split(/\r?\n/)) {
        if (
            (line.includes('llama_kv_cache') || line.includes('llama_memory_recurrent') || line.includes('stream_moe')) &&
            /(MiB|buffer|KV|RS|placement|CUDA0|CPU)/.test(line)
        ) {
            lines.push(line.trim());
            if (lines.length >= 40) break;
        }
    }
    return { kv_buffers: lines };
}

async function main() {
    const defaultServerExe = path.join(
        REPO_ROOT, 'build', 'StreamMoE', 'llama-build', 'bin',
        process.platform === 'win32' ? 'llama-server.exe' : 'llama-server'
    );

    const { values: args } = parseArgs({
        options: {
            'server-exe': { type: 'string', default: defaultServerExe },
            'model': { type: 'string' },
            'ctx': { type: 'string', default: '262144' },
            'tiers': { type: 'string', default: '262144' },
            'n-predict': { type: 'string', default: '96' },
            'dense-placement': { type: 'string', default: 'C1:CUDA0,C2:CUDA0,KV:RAM' },
            'expert-pools': { type: 'string', default: 'CUDA0:10240,RAM:8192' },
            'ctk': { type: 'string', default: 'q8_0' },
            'ctv': { type: 'string', default: 'q8_0' },
            'spec-type': { type: 'string', default: 'draft-mtp' },
            'port': { type: 'string', default: '18099' },
            'out-dir': { type: 'string', default: path.join(REPO_ROOT, 'benchmark', 'results') },
            'label': { type: 'string', default: 'qwen4_long_ctx_niah' },
            'reuse-url': { type: 'string', default: '' },
        },
        strict: true,
    });

    if (!args.model) {
        console.error('Error: --model is required');
        process.exit(2);
    }

    const ctx = parseInt(args.ctx, 10);
    const nPredict = parseInt(args['n-predict'], 10);
    const port = parseInt(args.port, 10);
    const tiers = args.tiers.split(',').map((s) => parseInt(s.trim(), 10)).filter((n) => Number.isFinite(n) && n > 0);
    const maxTier = Math.max(...tiers);

    const outDir = path.resolve(args['out-dir']);
    fs.mkdirSync(outDir, { recursive: true });
    const ts = formatTimestamp();
    const logPath = path.join(outDir, `${args.label}_${ts}_server.log`);
    const jsonPath = path.join(outDir, `${args.label}_${ts}.json`);

    let proc = null;
    let logFd = null;
    const baseUrl = args['reuse-url'] ? args['reuse-url'].replace(/\/+$/, '') : `http://127.0.0.1:${port}`;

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
        if (!args['reuse-url']) {
            const cmdArgs = [
                '-m', args.model,
                '-np', '1',
                '-c', String(ctx),
                '-ctk', args.ctk,
                '-ctv', args.ctv,
                '--expert-backend',
                '--fit', 'off',
                '--dense-placement', args['dense-placement'],
                '--expert-pools', args['expert-pools'],
                '--ple-cache', 'direct',
                '--port', String(port),
            ];
            if (args['spec-type'] && args['spec-type'].toLowerCase() !== 'none') {
                cmdArgs.push('--spec-type', args['spec-type']);
            }

            logFd = fs.openSync(logPath, 'w');
            proc = spawn(args['server-exe'], cmdArgs, { stdio: ['ignore', logFd, logFd] });
            console.log(`SERVER_STARTED pid=${proc.pid} log=${logPath}`);
            await waitForHealth(baseUrl, proc, 300_000);
        }

        const idleGpu = sampleGpuMemMiB();
        const idleRam = sampleProcRamMiB(proc ? proc.pid : null);
        console.log(`SERVER_HEALTHY vram_used=${idleGpu.used}MiB vram_free=${idleGpu.free}MiB ram_ws=${idleRam}MiB`);

        const chunks = collectCorpusChunks([path.join(REPO_ROOT, 'src'), path.join(REPO_ROOT, 'docs')]);
        const haystackTokens = await buildHaystackTokens(baseUrl, chunks, maxTier);
        console.log(`HAYSTACK_READY tokens=${haystackTokens.length}`);

        const results = [];
        for (let i = 0; i < tiers.length; i++) {
            const t = tiers[i];
            const tierTag = `T${i}_${t}`;
            const { prompt, expected } = await buildNiahPrompt(baseUrl, haystackTokens, t, nPredict, tierTag);
            console.log(`TIER_START tag=${tierTag} target=${t} chars=${prompt.length}`);
            const t0 = Date.now();
            const resp = await httpJson(
                `${baseUrl}/v1/chat/completions`,
                {
                    messages: [{ role: 'user', content: prompt }],
                    max_tokens: nPredict,
                    temperature: 0.0,
                    top_k: 1,
                    cache_prompt: false,
                    chat_template_kwargs: { enable_thinking: false },
                },
                0
            );
            const wallS = Math.round(((Date.now() - t0) / 1000) * 100) / 100;
            const content = (((resp.choices || [])[0] || {}).message || {}).content || '';
            const timings = resp.timings || {};
            const hits = expected.filter((v) => content.includes(v));
            const gpu = sampleGpuMemMiB();
            const ramWs = sampleProcRamMiB(proc ? proc.pid : null);

            const row = {
                target_tokens: t,
                prompt_n: timings.prompt_n ?? null,
                cache_n: timings.cache_n ?? null,
                prompt_ms: timings.prompt_ms ?? null,
                prompt_tps: timings.prompt_per_second ?? null,
                predicted_n: timings.predicted_n ?? null,
                predicted_ms: timings.predicted_ms ?? null,
                predicted_tps: timings.predicted_per_second ?? null,
                wall_s: wallS,
                niah_score: `${hits.length}/${expected.length}`,
                niah_passed: hits.length === expected.length,
                vram_used_mib: gpu.used,
                vram_free_mib: gpu.free,
                ram_ws_mib: ramWs,
                response_preview: content.trim().slice(0, 400),
            };
            results.push(row);
            console.log(JSON.stringify(row));
        }

        const summary = {
            label: args.label,
            ctx,
            dense_placement: args['dense-placement'],
            expert_pools: args['expert-pools'],
            ctk: args.ctk,
            ctv: args.ctv,
            spec_type: args['spec-type'],
            vram_idle_mib: idleGpu.used,
            vram_free_idle_mib: idleGpu.free,
            ram_idle_mib: idleRam,
            results,
        };
        if (fs.existsSync(logPath)) {
            summary.footprint_logs = parseKvFootprint(fs.readFileSync(logPath, 'utf8'));
        }
        fs.writeFileSync(jsonPath, JSON.stringify(summary, null, 2), 'utf8');
        console.log(`SAVED_JSON=${jsonPath}`);
    } finally {
        cleanup();
    }
}

main().catch((err) => {
    console.error(err && err.stack ? err.stack : String(err));
    process.exit(1);
});
