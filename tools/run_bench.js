// run_bench.js - placement throughput benchmark runner.
//
// Reuses the run_specs model/engine/task cartesian structure from run_export.js.
// Placement is expressed in the engine spec `extra` args:
//   --dense-placement C1:<dev>,C2:<dev>          (RAM | CPU | Vulkan0)
//   --expert-pools RAM:<MB>[,Vulkan0:<MB>]
// A stock upstream binary is driven through engine `binPath`.
//
// Task kinds:
//   single  : { prompt | promptFile, nPredict, warmup, repeat, ctx, threads }
//             cold -> warmup (discarded) -> repeat (median); /completion with
//             cache_prompt=false so every repeat re-prefills the whole prompt.
//   jsonl   : { feed:{type:"jsonl", path, maxTurns}, nPredict, ctx, threads }
//             chained multi-turn; /v1/chat/completions with cache_prompt=true.
//             Every turn is one JSONL record + one console line; a final
//             summary record carries the aggregate and the server log tail.
//
// Usage:
//   node tools/run_bench.js --models <spec[,...]> --engines <spec[,...]> --tasks <spec[,...]>
//
// Env:
//   SM_BENCH_PORT       server port (default 8994)
//   SM_BENCH_OUT        result jsonl (default benchmark/results/bench_<ts>.jsonl)
//   ${VAR} in spec files expands from env (machine paths stay out of specs)
const { spawn } = require('child_process');
const http = require('http');
const fs = require('fs');
const path = require('path');

const REPO_ROOT = path.join(__dirname, '..');
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function loadEnvIfPresent() {
    const envCandidates = [path.join(REPO_ROOT, 'temp', 'sm_env.bat'), path.join(REPO_ROOT, 'private', 'env.bat')];
    for (const envBat of envCandidates) {
        if (fs.existsSync(envBat)) {
        const lines = fs.readFileSync(envBat, 'utf8').split('\n');
        for (const line of lines) {
            const m = line.trim().match(/^set\s+([A-Za-z0-9_]+)=(.*)$/i);
            if (m && m[1] && m[2]) {
                if (process.env[m[1].trim()] === undefined) {
                    process.env[m[1].trim()] = m[2].trim();
                }
            }
        }
        }
    }
}
loadEnvIfPresent();

const SPEC_DIR = path.join(REPO_ROOT, 'tools', 'run_specs');

function parseArgv() {
    const a = process.argv.slice(2);
    const p = {
        flavors: null,
        models: null,
        engines: null,
        tasks: null,
    };
    for (let i = 0; i < a.length; i++) {
        if (a[i] === '--flavors' || a[i] === '--flavor') p.flavors = a[++i];
        else if (a[i] === '--models' || a[i] === '--model') p.models = a[++i];
        else if (a[i] === '--engines' || a[i] === '--engine') p.engines = a[++i];
        else if (a[i] === '--tasks' || a[i] === '--task') p.tasks = a[++i];
    else if (a[i] === '--max-turns') p.maxTurns = parseInt(a[++i], 10);
    else if (a[i] === '--temperature') p.temperature = parseFloat(a[++i]);
        else if (a[i] === '--port') p.port = Number(a[++i]);
        else if (a[i] === '--health-timeout') p.healthTimeout = Number(a[++i]) * 1000;
        else if (a[i] === '--out') p.out = a[++i];
    }
    return p;
}
const P = parseArgv();

function resolveSpecPath(nameOrPath, category) {
    if (fs.existsSync(nameOrPath)) return nameOrPath;
    const asJson = nameOrPath.endsWith('.json') ? nameOrPath : `${nameOrPath}.json`;
    const inCategory = path.join(SPEC_DIR, category, asJson);
    if (fs.existsSync(inCategory)) return inCategory;
    const directInSpecs = path.join(SPEC_DIR, asJson);
    if (fs.existsSync(directInSpecs)) return directInSpecs;
    throw new Error(`[run_bench] Cannot resolve ${category} spec: "${nameOrPath}"`);
}

function loadSpecs(arg, category, defaultVal = null) {
    if (!arg) {
        if (defaultVal) return [defaultVal];
        throw new Error(`[run_bench] Missing required spec for: ${category}`);
    }
    return arg.split(',').map((f) => {
        const resolved = resolveSpecPath(f.trim(), category);
        return JSON.parse(fs.readFileSync(resolved, 'utf8').replace(/^\uFEFF/, ''));
    });
}

function absPath(p) {
    return path.isAbsolute(p) ? p : path.join(REPO_ROOT, p);
}

// Resolve ${X}: run field wins, then env. Called AFTER merge so ${pool} (a
// model spec field) resolves against the merged run.
function expandRun(run) {
    const expand = (s) => s.replace(/\$\{([A-Za-z0-9_]+)\}/g, (m, k) => {
        if (run[k] !== undefined) return String(run[k]);
        if (process.env[k] !== undefined) return process.env[k];
        throw new Error('[run_bench] unresolvable ${' + k + '}');
    });
    const out = {};
    for (const [k, v] of Object.entries(run)) {
        if (typeof v === 'string') out[k] = expand(v);
        else if (Array.isArray(v)) out[k] = v.map((x) => (typeof x === 'string' ? expand(x) : x));
        else if (v && typeof v === 'object') out[k] = expandRun(v);
        else out[k] = v;
    }
    return out;
}

function cartesian(flavors, models, engines, tasks) {
    const out = [];
    for (const fl of flavors) {
        for (const m of models) {
            for (const e of engines) {
                for (const t of tasks) {
                    const run = {};
                    const merge = (src) => {
                        for (const [k, v] of Object.entries(src)) {
                            if (k in run) throw new Error('[run_bench] duplicate key across specs: ' + k);
                            run[k] = v;
                        }
                    };
                    merge(fl);
                    merge(m);
                    merge(e);
                    merge(t);
                    out.push(expandRun(run));
                }
            }
        }
    }
    return out;
}

function binPath(run) {
    if (run.binPath) return path.resolve(run.binPath);
    const tag = run.bin || run.flavor || 'StreamMoE';
    return path.join(REPO_ROOT, 'build', tag, 'llama-build', 'bin', 'llama-server.exe');
}

function computeEffectiveContext(run, feed, nPredict = 128) {
    const m = Number(run.modelCtx);
    const t = Number(run.taskCtx || run.ctx);
    const reqTokens = (feed && feed.prefill)
        ? ((feed.tokens || 0) + nPredict)
        : ((run.feed && Number.isFinite(Number(run.feed.tokens))) ? Number(run.feed.tokens) : 0);

    if (Number.isFinite(m) && Number.isFinite(t)) {
        if (reqTokens > m && t > m) {
            console.warn(`[run_bench] WARNING: task requires ${reqTokens} tokens (taskCtx=${t}), exceeding modelCtx=${m}. Preserving taskCtx ${t} to prevent truncation.`);
            return t;
        }
        if (t > m) {
            console.warn(`[run_bench] WARNING: taskCtx (${t}) exceeds modelCtx (${m}). Clamping to min(${m}, ${t}) = ${Math.min(m, t)}.`);
            return Math.min(m, t);
        }
        return Math.min(m, t);
    }
    if (Number.isFinite(t)) return t;
    if (Number.isFinite(m)) {
        if (reqTokens > m) {
            console.warn(`[run_bench] WARNING: task requires ${reqTokens} tokens, exceeding modelCtx=${m}. Preserving required tokens ${reqTokens} to prevent truncation.`);
            return reqTokens;
        }
        return m;
    }
    return reqTokens > 0 ? reqTokens : 8192;
}

// Inline prompt, or the first line's prompt/content of a prompt file.
function loadPrompt(run) {
    let base;
    if (run.prompt) {
        base = run.prompt;
    } else if (run.promptFile) {
        const raw = fs.readFileSync(absPath(run.promptFile), 'utf8').replace(/^\uFEFF/, '');
        const first = raw.trim().split('\n')[0];
        let obj = null;
        try { obj = JSON.parse(first); } catch (_) {}
        base = obj ? (obj.prompt || obj.content || first) : first;
    } else {
        throw new Error('[run_bench] task needs prompt or promptFile');
    }
    const n = Number(run.promptRepeat || 1);
    return n > 1 ? new Array(n).fill(base).join('\n\n') : base;
}

// Deterministic filler sized to ~targetTokens. CHARS_PER_TOKEN is a rough
// English-prose estimate; the exact count is reported per request as prompt_n,
// so every config sees the same prompt regardless of tokenizer.
const CHARS_PER_TOKEN = 5.5;
function makeFillerPrompt(targetTokens) {
    const base = 'The memory-bounded mixture-of-experts engine streams expert weights from disk while keeping dense attention layers fully resident.';
    const perRepeat = Math.max(1, Math.round(base.length / CHARS_PER_TOKEN));
    const n = Math.max(1, Math.ceil(targetTokens / perRepeat));
    return new Array(n).fill(base).join(' ');
}

// Rough token count (CJK-aware) and a character slice that targets it. Only used
// to size/trim a prefill prompt; the exact count is reported as prompt_n.
function estTokens(s) {
    const cjk = (s.match(/[\u4e00-\u9fff]/g) || []).length;
    return cjk / 1.2 + (s.length - cjk) / 4;
}
// Character prefix of ~target*4 (rough English tokens); exact count is prompt_n.
function sliceToTokens(s, target) {
    const budget = target * 4;
    return s.length <= budget ? s : s.slice(0, budget);
}

// A prefill snapshot is a JSON array of chat messages. Flatten it to plain text
// so /completion works for any model (tool-call templates reject non-tool models).
function flattenMessages(msgs) {
    return msgs.map((m) => {
        const s = typeof m.content === 'string' ? m.content : JSON.stringify(m.content || '');
        return '[' + (m.role || '?') + ']\n' + s;
    }).join('\n\n');
}

function loadPrefillPrompt(pathStr) {
    const raw = fs.readFileSync(absPath(pathStr), 'utf8').replace(/^\uFEFF/, '');
    const msgs = JSON.parse(raw);
    if (!Array.isArray(msgs)) throw new Error('[run_bench] prefill path must be a JSON array of chat messages');
    return flattenMessages(msgs);
}

function loadFeed(run) {
    if (!run.feed) return { mode: 'single', prompt: loadPrompt(run), source: run.promptFile ? absPath(run.promptFile) : null };
    const f = run.feed;
    if (f.type === 'jsonl') {
        const raw = fs.readFileSync(absPath(f.path), 'utf8').replace(/^\uFEFF/, '');
        const lines = raw.trim().split('\n').map((l) => JSON.parse(l));
        return { mode: 'jsonl', lines, maxTurns: Number(f.maxTurns || lines.length), source: absPath(f.path) };
    }
    if (f.type === 'prefill') {
        if (f.path) {
            let prompt = loadPrefillPrompt(f.path);
            if (f.tokens) prompt = sliceToTokens(prompt, Number(f.tokens));
            return { mode: 'single', prefill: true, prompt, tokens: Math.round(estTokens(prompt)), source: absPath(f.path) };
        }
        const tokens = Number(f.tokens || 10000);
        return { mode: 'single', prefill: true, tokens, prompt: makeFillerPrompt(tokens), source: null };
    }
    throw new Error('[run_bench] unsupported feed.type: ' + f.type);
}

// Reject on spawn error or early exit so a missing binary / OOM load does not
// burn the whole health timeout.
function waitHealthy(child, port, timeoutMs) {
    return new Promise((resolve, reject) => {
        const t0 = Date.now();
        let done = false;
        const finish = (err) => {
            if (done) return;
            done = true;
            child.removeListener('error', onErr);
            child.removeListener('exit', onExit);
            err ? reject(err) : resolve();
        };
        const onErr = (e) => finish(new Error('spawn error: ' + e.message));
        const onExit = (code) => finish(new Error('server exited during load, code=' + code));
        child.once('error', onErr);
        child.once('exit', onExit);
        const poll = () => {
            if (done) return;
            if (Date.now() - t0 > timeoutMs) return finish(new Error('health timeout after ' + Math.round(timeoutMs / 1000) + 's'));
            const req = http.get(`http://127.0.0.1:${port}/health`, (res) => {
                res.resume();
                if (res.statusCode === 200) finish();
                else setTimeout(poll, 1000);
            });
            req.on('error', () => setTimeout(poll, 1000));
        };
        poll();
    });
}

function postJson(port, urlPath, payload) {
    return new Promise((resolve, reject) => {
        const body = JSON.stringify(payload);
        const req = http.request({ hostname: '127.0.0.1', port, path: urlPath, method: 'POST', headers: { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(body) } }, (res) => {
            let d = '';
            res.on('data', (c) => (d += c));
            res.on('end', () => {
                try { resolve(JSON.parse(d)); } catch (e) { reject(new Error('bad JSON from ' + urlPath + ': ' + d.slice(0, 200))); }
            });
        });
        req.on('error', reject);
        req.end(body);
    });
}

function postShutdown(port) {
    return postJson(port, '/shutdown', {}).catch(() => {});
}

function statsOf(t) {
    return {
        prompt_n: t.prompt_n, prompt_ms: t.prompt_ms, prompt_tps: t.prompt_per_second,
        gen_n: t.predicted_n, gen_ms: t.predicted_ms, decode_tps: t.predicted_per_second,
        cache_n: t.cache_n,
        draft_n: t.draft_n, draft_n_accepted: t.draft_n_accepted,
        draft_verif_steps: t.draft_verif_steps, draft_mean_len: t.draft_mean_len,
        draft_hits: t.draft_hits, draft_acc_per_pos: t.draft_acc_per_pos,
    };
}

// Single-shot /completion. cache_prompt=false: every call re-prefills.
async function postCompletion(port, prompt, nPredict) {
    const j = await postJson(port, '/completion', { prompt, n_predict: nPredict, temperature: (P.temperature ?? 0), cache_prompt: false, stream: false });
    if (j.error) return { error: String(j.error.message || j.error) };
    return Object.assign(statsOf(j.timings || {}), { content: j.content || '' });
}

// Chained /v1/chat/completions. cache_prompt=true: real multi-turn reuse.
async function postChat(port, messages, nPredict) {
    const j = await postJson(port, '/v1/chat/completions', { model: 'm', messages, max_tokens: nPredict, temperature: (P.temperature ?? 0), cache_prompt: true, stream: false });
    if (j.error) return { error: String(j.error.message || j.error) };
    const msg = j.choices && j.choices[0] && j.choices[0].message;
    return Object.assign(statsOf(j.timings || {}), { content: msg ? (msg.content || '') : '', reasoning: msg ? (msg.reasoning_content || '') : '' });
}

const mean = (xs) => { const a = xs.filter((x) => typeof x === 'number' && isFinite(x)); return a.length ? a.reduce((s, x) => s + x, 0) / a.length : null; };
function median(xs) {
    const a = xs.filter((x) => typeof x === 'number' && isFinite(x)).sort((x, y) => x - y);
    if (!a.length) return null;
    const m = Math.floor(a.length / 2);
    return a.length % 2 ? a[m] : (a[m - 1] + a[m]) / 2;
}
const fmt = (x, d) => (x == null ? '-' : Number(x).toFixed(d == null ? 2 : d));

async function runOne(run, port, healthTimeout, txtFile = null) {
    const bin = binPath(run);
    const threads = Number(run.threads || 16);
    const nPredict = Number(run.nPredict || 128);
    const warmup = run.warmup != null ? Number(run.warmup) : 1;
    const repeat = Number(run.repeat || 3);

    const writeTxt = (str) => {
        if (txtFile) {
            try { fs.appendFileSync(txtFile, str + '\n', 'utf8'); } catch (_) {}
        }
    };

    let feed;
    try {
        feed = loadFeed(run);
    } catch (e) {
        if (txtFile) {
            writeTxt('================================================================================');
            writeTxt(`RUN: [${run.flavor || 'StreamMoE'}] ${run.model} | ${run.engine} | ${run.input}`);
            writeTxt(`DATE: ${new Date().toISOString()}`);
            writeTxt('================================================================================\n');
            writeTxt(`--- [ERROR] ---\n${e.message}\n`);
        }
        const rec = { ts: new Date().toISOString(), flavor: run.flavor || 'StreamMoE', model: run.model, engine: run.engine, input: run.input, bin, kind: 'single', status: 'FAIL', error: e.message };
        console.error('  FAILED: ' + e.message);
        return { records: [rec], summary: { flavor: run.flavor || 'StreamMoE', model: run.model, engine: run.engine, input: run.input, status: 'FAIL', error: e.message } };
    }

    const mode = feed.prefill ? 'prefill' : feed.mode;
    const flTag = run.binPath ? `stock:${path.basename(bin)}` : (run.flavor || 'StreamMoE');
    console.log(`\n=== ${path.basename(bin)} [${flTag}] ${run.model}/${run.engine}/${run.input} (${mode})${feed.source ? ' ' + feed.source : ''} ===`);

    writeTxt('================================================================================');
    writeTxt(`RUN: [${flTag}] ${run.model} | ${run.engine} | ${run.input} (${mode})`);
    writeTxt(`DATE: ${new Date().toISOString()}`);
    writeTxt('================================================================================\n');

    if (feed.mode === 'single') {
        if (feed.prefill) {
            writeTxt(`[User]: (prefill input omitted, ~${feed.tokens || 0} tokens)\n`);
        } else {
            writeTxt(`[User]:\n${feed.prompt}\n`);
        }
    }

    const ctx = computeEffectiveContext(run, feed, nPredict);
    const args = ['-m', run.modelPath, '--host', '127.0.0.1', '--port', String(port),
        '-c', String(ctx), '-t', String(threads), '--no-warmup', '--no-webui'];
    const expertFiles = Array.isArray(run.expertModelFiles)
        ? run.expertModelFiles.filter(Boolean).join(',')
        : (run.expertModelFiles || '').trim();
    if (expertFiles) args.push('--expert-files', expertFiles);
    if (run.draft) args.push('--model-draft', run.draft);
    if (run.extra) args.push(...run.extra);

    const base = { ts: new Date().toISOString(), flavor: run.flavor || 'StreamMoE', model: run.model, engine: run.engine, input: run.input, bin, args };
    const records = [];
    let summary;
    const child = spawn(bin, args, { stdio: ['ignore', 'pipe', 'pipe'] });
    let log = '';
    let exited = false;
    child.stdout.on('data', (d) => (log += d));
    child.stderr.on('data', (d) => (log += d));
    child.on('exit', () => { exited = true; });

    try {
        await waitHealthy(child, port, healthTimeout);

        if (feed.mode === 'single') {
            const rec = Object.assign({}, base, { kind: 'single', status: 'OK', error: null, cold: null, warmup: [], steady: [], median: null });
            rec.cold = await postCompletion(port, feed.prompt, nPredict);
            if (rec.cold.error) throw new Error('cold request: ' + rec.cold.error);
            writeTxt(`--- [Cold Run] (prompt: ${rec.cold.prompt_n} tok, pp: ${fmt(rec.cold.prompt_tps, 1)}, tg: ${fmt(rec.cold.decode_tps)}) ---\n[Assistant]:\n${rec.cold.content || ''}\n`);

            for (let i = 0; i < warmup; i++) {
                const r = await postCompletion(port, feed.prompt, nPredict);
                if (r.error) throw new Error('warmup request: ' + r.error);
                rec.warmup.push(r);
                writeTxt(`--- [Warmup ${i + 1}/${warmup}] (prompt: ${r.prompt_n} tok, pp: ${fmt(r.prompt_tps, 1)}, tg: ${fmt(r.decode_tps)}) ---\n[Assistant]:\n${r.content || ''}\n`);
            }
            for (let i = 0; i < repeat; i++) {
                const r = await postCompletion(port, feed.prompt, nPredict);
                if (r.error) throw new Error('steady request: ' + r.error);
                rec.steady.push(r);
                writeTxt(`--- [Repeat ${i + 1}/${repeat}] (prompt: ${r.prompt_n} tok, pp: ${fmt(r.prompt_tps, 1)}, tg: ${fmt(r.decode_tps)}) ---\n[Assistant]:\n${r.content || ''}\n`);
            }
            rec.median = {
                prompt_n: rec.steady[0] ? rec.steady[0].prompt_n : null,
                prompt_tps: median(rec.steady.map((r) => r.prompt_tps)),
                decode_tps: median(rec.steady.map((r) => r.decode_tps)),
            };
            records.push(rec);
            console.log(`  cold tg=${fmt(rec.cold.decode_tps)} | warm tg=${fmt(rec.median.decode_tps)} pp=${fmt(rec.median.prompt_tps, 1)} (n=${repeat})`);
            summary = { flavor: run.flavor || 'StreamMoE', model: run.model, engine: run.engine, input: run.input, status: 'OK', decode_tps: rec.median.decode_tps, prompt_tps: rec.median.prompt_tps, detail: 'n=' + repeat };
        } else {
            const messages = [];
            const turnTps = [];
            const ppTps = [];
            let totalPrompt = 0, totalGen = 0;
            const _maxTurns = (P.maxTurns > 0) ? Math.min(feed.maxTurns, P.maxTurns) : feed.maxTurns;
            for (let i = 0; i < _maxTurns; i++) {
                const { system, prompt } = feed.lines[i];
                if (system && String(system).trim()) messages.push({ role: 'system', content: system });
                messages.push({ role: 'user', content: prompt });
                const r = await postChat(port, messages, nPredict);
                if (r.error) throw new Error('turn ' + (i + 1) + ': ' + r.error);
                messages.push({ role: 'assistant', content: r.content });

                writeTxt(`--- [Turn ${i + 1}/${_maxTurns}] (prompt: ${r.prompt_n} tok, pp: ${fmt(r.prompt_tps, 1)}, tg: ${fmt(r.decode_tps)}) ---`);
                if (system && String(system).trim()) {
                    writeTxt(`[System]:\n${system}\n`);
                }
                writeTxt(`[User]:\n${prompt}\n`);
                if (r.reasoning) {
                    writeTxt(`[Reasoning]:\n${r.reasoning}\n`);
                }
                writeTxt(`[Assistant]:\n${r.content || ''}\n`);

                records.push(Object.assign({}, base, {
                    kind: 'turn', status: 'OK', turn: i + 1,
                    prompt_tokens: r.prompt_n, prompt_tps: r.prompt_tps, decode_tps: r.decode_tps, gen_n: r.gen_n, cache_n: r.cache_n,
                }));
                turnTps.push(r.decode_tps);
                ppTps.push(r.prompt_tps);
                totalPrompt += r.prompt_n || 0;
                totalGen += r.gen_n || 0;
                console.log(`  turn ${i + 1}/${_maxTurns}  prompt=${r.prompt_n}  pp=${fmt(r.prompt_tps, 1)}  tg=${fmt(r.decode_tps)}`);
            }
            const agg = {
                turns: records.filter((r) => r.kind === 'turn').length,
                total_prompt_tokens: totalPrompt, total_gen_tokens: totalGen,
                avg_decode_tps: mean(turnTps), median_decode_tps: median(turnTps),
                avg_prompt_tps: mean(ppTps),
            };
            records.push(Object.assign({}, base, { kind: 'summary', status: 'OK' }, agg));
            summary = Object.assign({ flavor: run.flavor || 'StreamMoE', model: run.model, engine: run.engine, input: run.input, status: 'OK', decode_tps: agg.avg_decode_tps, prompt_tps: agg.avg_prompt_tps }, agg);
            console.log(`  == ${agg.turns} turns: avg tg=${fmt(agg.avg_decode_tps)} (median ${fmt(agg.median_decode_tps)}), avg pp=${fmt(agg.avg_prompt_tps, 1)}, prompt_tok=${totalPrompt}, gen_tok=${totalGen}`);
        }
    } catch (e) {
        writeTxt(`\n--- [ERROR] ---\n${e.message}\n`);
        const rec = Object.assign({}, base, { kind: feed.mode, status: 'FAIL', error: e.message });
        records.push(rec);
        summary = { flavor: run.flavor || 'StreamMoE', model: run.model, engine: run.engine, input: run.input, status: 'FAIL', error: e.message };
        console.error('  FAILED: ' + e.message);
    } finally {
        await postShutdown(port);
        const t0 = Date.now();
        while (!exited && Date.now() - t0 < 15000) await sleep(200);
        if (!exited) { try { child.kill(); } catch (_) {} }
        const profLines = log.split(/\r?\n/).filter(l => /stream_moe:|drafted|draft hits|accept|eval time/i.test(l));
        if (profLines.length) writeTxt("\n--- [stream_moe profiles] ---\n" + profLines.join("\n") + "\n");
        const last = records[records.length - 1];
        if (last) {
            last.server_log_tail = log.slice(-2000);
            if (profLines.length) last.stream_moe_profiles = profLines;
        }
    }
    return { records, summary };
}

(async () => {
    const p = P;
    if (!p.models || !p.engines || !p.tasks) {
        console.error('usage: node tools/run_bench.js [--flavors <spec[,...]>] --models <spec[,...]> --engines <spec[,...]> --tasks <spec[,...]> [--port N] [--health-timeout S] [--out FILE]');
        process.exit(2);
    }
    const port = p.port || Number(process.env.SM_BENCH_PORT || 8994);
    const healthTimeout = p.healthTimeout || 900 * 1000;
    const out = p.out || process.env.SM_BENCH_OUT ||
        path.join(REPO_ROOT, 'benchmark', 'results', 'bench_' + new Date().toISOString().replace(/[:.]/g, '-') + '.jsonl');

    const defaultFlavor = { flavor: 'StreamMoE' };
    const flavors = p.flavors ? loadSpecs(p.flavors, 'flavors') : [defaultFlavor];
    const models = loadSpecs(p.models, 'models');
    const engines = loadSpecs(p.engines, 'engines');
    const tasks = loadSpecs(p.tasks, 'tasks');

    const runs = cartesian(flavors, models, engines, tasks);
    console.log('[run_bench] ' + runs.length + ' runs -> ' + out);
    for (const r of runs) console.log('  [' + (r.flavor || 'StreamMoE') + '] ' + r.model + '/' + r.engine + '/' + r.input);
    if (process.argv.includes('--dry-run')) { console.log('[run_bench] dry-run, not executing'); return; }

    const now = new Date();
    const pad2 = (n) => String(n).padStart(2, '0');
    const tsDir = `${now.getFullYear()}-${pad2(now.getMonth() + 1)}-${pad2(now.getDate())}T${pad2(now.getHours())}-${pad2(now.getMinutes())}-${pad2(now.getSeconds())}`;
    const txtOutDir = (process.env.SM_BENCH_TXT_DIR && process.env.SM_BENCH_TXT_DIR.trim()) || path.join(REPO_ROOT, 'temp', 'bench_outputs', tsDir);
    fs.mkdirSync(txtOutDir, { recursive: true });
    console.log('[run_bench] txt outputs -> ' + txtOutDir);

    fs.mkdirSync(path.dirname(out), { recursive: true });
    const summaries = [];
    for (let idx = 0; idx < runs.length; idx++) {
        const r = runs[idx];
        const seqStr = String(idx + 1).padStart(2, '0');
        const safeInput = String(r.input || 'task').replace(/[/\\?%*:|"<>]/g, '_');
        const txtFile = path.join(txtOutDir, `${seqStr}_${r.flavor || 'StreamMoE'}__${r.model}__${r.engine}__${safeInput}.txt`);
        const { records, summary } = await runOne(r, port, healthTimeout, txtFile);
        for (const rec of records) fs.appendFileSync(out, JSON.stringify(rec) + '\n');
        summaries.push(summary);
    }

    console.log('\n==================== SUMMARY ====================');
    console.log('flavor           model            task         engine                 decode     pp        status');
    for (const s of summaries) {
        console.log(
            String(s.flavor || 'StreamMoE').padEnd(16) + ' ' +
            String(s.model).padEnd(16) + ' ' + String(s.input).padEnd(12) + ' ' + String(s.engine).padEnd(22) + ' ' +
            fmt(s.decode_tps).padStart(8) + ' ' + fmt(s.prompt_tps, 1).padStart(9) + '   ' +
            s.status + (s.error ? ' (' + s.error + ')' : '') +
            (s.detail ? '  [' + s.detail + ']' : '') + (s.turns ? '  [' + s.turns + ' turns]' : '')
        );
    }
    console.log('[run_bench] results: ' + out);
    console.log('[run_bench] txt outputs: ' + txtOutDir);
})();





