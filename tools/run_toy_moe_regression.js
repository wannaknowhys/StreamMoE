#!/usr/bin/env node
// Synthetic multi-architecture MoE end-to-end regression runner using upstream
// `test-llama-archs -o` to generate tiny (~1-20 MB) valid GGUFs per architecture.
// Each architecture runs inside its own isolated subfolder under --out (default:
// temp/toy_moe_regression/<arch>/).
//
// Zero external dependencies; works on Windows and Linux.

'use strict';

const fs = require('fs');
const path = require('path');
const http = require('http');
const { spawn, spawnSync } = require('child_process');

const IS_WIN = process.platform === 'win32';
const EXE = IS_WIN ? '.exe' : '';

function discoverAllMoeArchs(root) {
  const archCppPath = path.join(root, 'third_party', 'llama.cpp', 'src', 'llama-arch.cpp');
  const testCppPath = path.join(root, 'third_party', 'llama.cpp', 'tests', 'test-llama-archs.cpp');
  const archCpp = fs.readFileSync(archCppPath, 'utf8');
  const testCpp = fs.readFileSync(testCppPath, 'utf8');

  const enumToName = {};
  for (const m of archCpp.matchAll(/\{\s*(LLM_ARCH_[A-Z0-9_]+)\s*,\s*"([^"]+)"\s*\}/g)) {
    enumToName[m[1]] = m[2];
  }

  const i1 = testCpp.indexOf('static bool moe_mandatory');
  const i2 = testCpp.indexOf('static bool arch_supported');
  const i3 = testCpp.indexOf('static int save_models', i2);
  if (i1 < 0 || i2 < 0 || i3 < 0) {
    throw new Error('Failed to parse MoE architecture list from test-llama-archs.cpp');
  }

  const moeSec = testCpp.slice(i1, i2);
  // Strip backend-specific #ifdef guards inside arch_supported() so WebGPU/HIP-only skips
  // do not exclude valid CPU/CUDA/Vulkan architectures.
  const supSec = testCpp.slice(i2, i3).replace(/#ifdef[\s\S]*?#endif[^\n]*/g, '');
  const unsup = new Set([...supSec.matchAll(/arch == (LLM_ARCH_[A-Z0-9_]+)/g)].map(m => m[1]));

  const out = [];
  const seen = new Set();
  for (const m of moeSec.matchAll(/case (LLM_ARCH_[A-Z0-9_]+):/g)) {
    const e = m[1];
    if (unsup.has(e)) continue;
    const name = enumToName[e];
    if (name && !seen.has(name)) {
      seen.add(name);
      out.push(name);
    }
  }
  return out;
}

function parseArgs(argv) {
  const opts = {
    tag: 'StreamMoE',
    out: path.join('temp', 'toy_moe_regression'),
    archs: ['deepseek2', 'olmoe', 'gemma4', 'qwen4exp', 'deepseek4', 'deepseek41', 'qwen35moe', 'llama4'],
    allMoe: false,
    devices: [], // extra GPU devices to test, e.g. ['CUDA0', 'Vulkan0']
    poolMb: 32,  // small RAM pool to exercise eviction + async DIO on tiny models
    seed: 42,
    nPredict: 12,
    threads: 8,
    regen: false,
    skipServer: false,
    timeoutMs: 120000,
  };
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    const next = () => {
      if (i + 1 >= argv.length) throw new Error(`Missing value for ${a}`);
      return argv[++i];
    };
    if (a === '--tag') opts.tag = next();
    else if (a === '--out') opts.out = next();
    else if (a === '--archs') opts.archs = next().split(',').map(s => s.trim()).filter(Boolean);
    else if (a === '--all-moe') opts.allMoe = true;
    else if (a === '--devices') opts.devices = next().split(',').map(s => s.trim()).filter(Boolean);
    else if (a === '--pool-mb') opts.poolMb = Number(next());
    else if (a === '--seed') opts.seed = Number(next());
    else if (a === '-n' || a === '--n-predict') opts.nPredict = Number(next());
    else if (a === '-t' || a === '--threads') opts.threads = Number(next());
    else if (a === '--regen') opts.regen = true;
    else if (a === '--skip-server') opts.skipServer = true;
    else if (a === '--timeout-ms') opts.timeoutMs = Number(next());
    else if (a === '-h' || a === '--help') {
      console.log(
        'Usage: node tools/run_toy_moe_regression.js [options]\n' +
        '  --tag <tag>           Build tag under build/<tag> (default: StreamMoE)\n' +
        '  --out <dir>           Output root dir, one subfolder per arch (default: temp/toy_moe_regression)\n' +
        '  --archs <a,b,...>     Comma-separated arch list\n' +
        '  --all-moe             Discover and run all upstream-supported MoE architectures\n' +
        '  --devices <d1,d2>     Extra GPU devices to test on v3 (e.g. CUDA0,Vulkan0)\n' +
        '  --pool-mb <MB>        RAM/device expert pool cap in MB (default: 32)\n' +
        '  --seed <N>            Synthesis seed (default: 42)\n' +
        '  -n <N>                Tokens to generate per case (default: 12)\n' +
        '  --regen               Regenerate synthetic GGUFs even if already present\n' +
        '  --skip-server         Skip llama-server HTTP smoke test\n'
      );
      process.exit(0);
    } else {
      throw new Error(`Unknown option: ${a}`);
    }
  }
  return opts;
}

function runCmd(bin, args, { cwd, env, timeoutMs, logFile }) {
  const t0 = Date.now();
  const res = spawnSync(bin, args, {
    cwd,
    env: env ? { ...process.env, ...env } : process.env,
    input: '',
    encoding: 'utf8',
    timeout: timeoutMs || 120000,
    maxBuffer: 32 * 1024 * 1024,
  });
  const ms = Date.now() - t0;
  const stdout = res.stdout || '';
  const stderr = res.stderr || '';
  if (logFile) {
    fs.mkdirSync(path.dirname(logFile), { recursive: true });
    fs.writeFileSync(
      logFile,
      `CMD: ${bin} ${args.join(' ')}\nEXIT: ${res.status} SIGNAL: ${res.signal || 'none'} TIME: ${ms}ms\n` +
      `=== STDOUT ===\n${stdout}\n=== STDERR ===\n${stderr}\n`,
      'utf8'
    );
  }
  return {
    ok: res.status === 0 && !res.error,
    status: res.status,
    signal: res.signal,
    error: res.error ? String(res.error) : null,
    stdout,
    stderr,
    ms,
  };
}

function extractGeneratedText(stdout) {
  // llama-cli --single-turn --simple-io prints "> <prompt>\n<response>\n\n[ Prompt: ..."
  const norm = stdout.replace(/\r\n/g, '\n');
  const marker = '\n> Hello\n';
  const idx = norm.indexOf(marker);
  if (idx < 0) return norm.trim();
  let rest = norm.slice(idx + marker.length);
  const endIdx = rest.indexOf('\n[ Prompt:');
  if (endIdx >= 0) rest = rest.slice(0, endIdx);
  return rest.trim();
}

function findSingleGguf(dir) {
  const files = fs.readdirSync(dir)
    .filter(f => f.endsWith('.gguf') && !f.startsWith('v2') && !f.startsWith('v3'))
    .sort();
  if (files.length === 0) return null;
  const moe = files.find(f => f.endsWith('-moe.gguf'));
  return path.join(dir, moe || files[0]);
}

function httpRequestJson(port, urlPath, payload) {
  return new Promise((resolve, reject) => {
    const body = payload ? JSON.stringify(payload) : null;
    const req = http.request(
      {
        hostname: '127.0.0.1',
        port,
        path: urlPath,
        method: payload ? 'POST' : 'GET',
        headers: body
          ? { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(body) }
          : {},
        timeout: 30000,
      },
      res => {
        let data = '';
        res.on('data', c => { data += c; });
        res.on('end', () => {
          try {
            resolve({ status: res.statusCode, body: JSON.parse(data), raw: data });
          } catch {
            resolve({ status: res.statusCode, body: null, raw: data });
          }
        });
      }
    );
    req.on('error', reject);
    req.on('timeout', () => { req.destroy(new Error('HTTP timeout')); });
    if (body) req.write(body);
    req.end();
  });
}

async function runServerSmoke(serverBin, modelPath, poolMb, threads, logFile) {
  const port = 18080 + Math.floor(Math.random() * 500);
  const args = [
    '-m', modelPath,
    '--expert-backend', '--fit', 'off', '--moe-warmup', 'off',
    '--expert-pools', `RAM:${poolMb}`,
    '--host', '127.0.0.1', '--port', String(port),
    '-c', '256', '-t', String(threads),
  ];
  let outLog = '';
  let errLog = '';
  const child = spawn(serverBin, args, { stdio: ['ignore', 'pipe', 'pipe'] });
  child.stdout.on('data', d => { outLog += d.toString('utf8'); });
  child.stderr.on('data', d => { errLog += d.toString('utf8'); });

  let result = { ok: false, detail: '' };
  try {
    let healthy = false;
    for (let i = 0; i < 60; i++) {
      if (child.exitCode !== null) {
        throw new Error(`llama-server exited early with code ${child.exitCode}`);
      }
      try {
        const h = await httpRequestJson(port, '/health', null);
        if (h.status === 200) { healthy = true; break; }
      } catch {
        // retry
      }
      await new Promise(r => setTimeout(r, 250));
    }
    if (!healthy) throw new Error('llama-server did not become healthy');

    const comp = await httpRequestJson(port, '/v1/chat/completions', {
      model: 'toy-moe',
      messages: [{ role: 'user', content: 'Hello' }],
      temperature: 0.0,
      max_tokens: 12,
    });
    if (comp.status !== 200 || !comp.body || !comp.body.choices || !comp.body.choices.length) {
      throw new Error(`unexpected response HTTP ${comp.status}: ${comp.raw.slice(0, 200)}`);
    }
    const content = comp.body.choices[0].message ? comp.body.choices[0].message.content : '';
    const rbActive = (outLog + errLog).includes('route B: expert pool active');
    result = {
      ok: rbActive,
      detail: `HTTP 200, routeB=${rbActive}, len=${(content || '').length}`,
    };
  } catch (e) {
    result = { ok: false, detail: String(e.message || e) };
  } finally {
    child.kill();
    await new Promise(r => setTimeout(r, 300));
    if (child.exitCode === null) child.kill('SIGKILL');
    fs.mkdirSync(path.dirname(logFile), { recursive: true });
    fs.writeFileSync(
      logFile,
      `CMD: ${serverBin} ${args.join(' ')}\nRESULT: ${JSON.stringify(result)}\n` +
      `=== STDOUT ===\n${outLog}\n=== STDERR ===\n${errLog}\n`,
      'utf8'
    );
  }
  return result;
}

async function main() {
  const opts = parseArgs(process.argv);
  const root = process.cwd();
  if (opts.allMoe) {
    opts.archs = discoverAllMoeArchs(root);
    console.log(`[all-moe] Discovered ${opts.archs.length} upstream-supported MoE architectures.`);
  }
  const llamaBinDir = path.join(root, 'build', opts.tag, 'llama-build', 'bin');
  const smBinDir = path.join(root, 'build', opts.tag, 'bin');

  const archsBin = path.join(llamaBinDir, `test-llama-archs${EXE}`);
  const cliBin = path.join(llamaBinDir, `llama-cli${EXE}`);
  const serverBin = path.join(llamaBinDir, `llama-server${EXE}`);
  const convBin = path.join(smBinDir, `stream_moe_convert${EXE}`);

  for (const [name, p] of [['test-llama-archs', archsBin], ['llama-cli', cliBin], ['stream_moe_convert', convBin]]) {
    if (!fs.existsSync(p)) {
      console.error(`[-] Missing binary (${name}): ${p}`);
      console.error(`    Build first: ${IS_WIN ? `build.bat llamalibs ${opts.tag} && build.bat toy-archs ${opts.tag} && build.bat convert ${opts.tag}` : `make llamalibs toy-archs convert TAG=${opts.tag}`}`);
      process.exit(2);
    }
  }

  const outRoot = path.resolve(root, opts.out);
  fs.mkdirSync(outRoot, { recursive: true });

  const summary = {
    timestamp: new Date().toISOString(),
    platform: process.platform,
    tag: opts.tag,
    outRoot,
    poolMb: opts.poolMb,
    seed: opts.seed,
    archs: {},
    serverSmoke: null,
  };

  let anyFail = false;
  let serverCandidate = null;

  for (const arch of opts.archs) {
    const archDir = path.join(outRoot, arch);
    const logDir = path.join(archDir, 'logs');
    fs.mkdirSync(logDir, { recursive: true });

    console.log(`\n=== [${arch}] dir=${archDir} ===`);
    const rec = { arch, dir: archDir, steps: {} };
    summary.archs[arch] = rec;

    // 1. Synthesize toy GGUF via test-llama-archs
    let rawGguf = opts.regen ? null : findSingleGguf(archDir);
    if (!rawGguf) {
      if (opts.regen) {
        for (const f of fs.readdirSync(archDir)) {
          if (f.endsWith('.gguf') || f.endsWith('.est')) fs.rmSync(path.join(archDir, f), { force: true });
        }
      }
      const archRegex = '^' + arch.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '$';
      const gen = runCmd(archsBin, ['-a', archRegex, '-s', String(opts.seed), '-o', archDir], {
        timeoutMs: opts.timeoutMs,
        logFile: path.join(logDir, '01_synth.log'),
      });
      rawGguf = findSingleGguf(archDir);
      const synthOut = (gen.stdout || '') + '\n' + (gen.stderr || '');
      if (gen.ok && !rawGguf && synthOut.includes('is unsupported, skipping')) {
        rec.steps.synth = { ok: true, skipped: 'upstream test-llama-archs unsupported', ms: gen.ms };
        console.log(`  [SKIP] synth (${gen.ms}ms, upstream test-llama-archs unsupported)`);
        continue;
      }
      rec.steps.synth = {
        ok: gen.ok && !!rawGguf,
        ms: gen.ms,
        file: rawGguf ? path.basename(rawGguf) : null,
        sizeMB: rawGguf ? Number((fs.statSync(rawGguf).size / (1024 * 1024)).toFixed(2)) : 0,
      };
      if (!rec.steps.synth.ok) {
        console.log(`  [FAIL] synth (${gen.ms}ms) - see ${path.join(logDir, '01_synth.log')}`);
        anyFail = true;
        continue;
      }
    } else {
      rec.steps.synth = {
        ok: true,
        cached: true,
        file: path.basename(rawGguf),
        sizeMB: Number((fs.statSync(rawGguf).size / (1024 * 1024)).toFixed(2)),
      };
    }
    console.log(`  [OK] synth: ${rec.steps.synth.file} (${rec.steps.synth.sizeMB} MB)`);

    // 2. Convert to v2, v3, v3chunk (2 shards)
    const v2Gguf = path.join(archDir, 'v2.gguf');
    const v3Gguf = path.join(archDir, 'v3.gguf');
    const v3cBase = path.join(archDir, 'v3c');
    const v3c1 = path.join(archDir, 'v3c-00001.gguf');
    const v3c2 = path.join(archDir, 'v3c-00002.gguf');
    for (const f of [v2Gguf, v3Gguf, v3c1, v3c2, `${rawGguf}.stream_moe.est`, `${v2Gguf}.stream_moe.est`, `${v3Gguf}.stream_moe.est`, `${v3c1}.stream_moe.est`]) {
      if (fs.existsSync(f)) fs.rmSync(f, { force: true });
    }

    const cV2 = runCmd(convBin, ['-m', rawGguf, '-o', v2Gguf, '--format', 'v2'], {
      timeoutMs: opts.timeoutMs, logFile: path.join(logDir, '02_conv_v2.log'),
    });
    const cV3 = runCmd(convBin, ['-m', rawGguf, '-o', v3Gguf, '--format', 'v3'], {
      timeoutMs: opts.timeoutMs, logFile: path.join(logDir, '03_conv_v3.log'),
    });
    const cV3c = runCmd(convBin, ['-m', rawGguf, '-o', v3cBase, '--format', 'v3chunk', '--chunks', '2'], {
      timeoutMs: opts.timeoutMs, logFile: path.join(logDir, '04_conv_v3chunk.log'),
    });
    rec.steps.convert = {
      v2: { ok: cV2.ok && fs.existsSync(v2Gguf), ms: cV2.ms },
      v3: { ok: cV3.ok && fs.existsSync(v3Gguf), ms: cV3.ms },
      v3chunk: { ok: cV3c.ok && fs.existsSync(v3c1) && fs.existsSync(v3c2), ms: cV3c.ms },
    };
    const convOk = rec.steps.convert.v2.ok && rec.steps.convert.v3.ok && rec.steps.convert.v3chunk.ok;
    console.log(`  [${convOk ? 'OK' : 'FAIL'}] convert: v2=${rec.steps.convert.v2.ok} v3=${rec.steps.convert.v3.ok} v3chunk=${rec.steps.convert.v3chunk.ok}`);
    if (!convOk) anyFail = true;

    // 3. Baseline llama-cli (CPU, no Route B)
    const commonCli = [
      '--single-turn', '--simple-io', '--temp', '0',
      '-c', '256', '-t', String(opts.threads), '-n', String(opts.nPredict),
      '-p', 'Hello',
    ];
    const baseRun = runCmd(cliBin, ['-m', rawGguf, '-ngl', '0', ...commonCli], {
      timeoutMs: opts.timeoutMs, logFile: path.join(logDir, '05_base_cpu.log'),
    });
    const baseText = extractGeneratedText(baseRun.stdout);
    rec.steps.baseline = { ok: baseRun.ok, ms: baseRun.ms, outLen: baseText.length };
    console.log(`  [${baseRun.ok ? 'OK' : 'FAIL'}] baseline CPU (${baseRun.ms}ms, len=${baseText.length})`);
    if (!baseRun.ok) anyFail = true;

    // 4. Route B CPU across raw / v2 / v3 / v3chunk
    const rbCases = [
      ['rb_raw', rawGguf, []],
      ['rb_v2', v2Gguf, []],
      ['rb_v3', v3Gguf, []],
      ['rb_v3chunk', v3c1, ['--expert-files', v3c2]],
    ];
    let rbRefText = null;
    for (const [label, modelFile, extra] of rbCases) {
      if (!fs.existsSync(modelFile)) {
        rec.steps[label] = { ok: false, skipped: true };
        anyFail = true;
        continue;
      }
      const r = runCmd(
        cliBin,
        ['-m', modelFile, '--expert-backend', '--fit', 'off', '--moe-warmup', 'off',
         '--expert-pools', `RAM:${opts.poolMb}`, ...extra, ...commonCli],
        { timeoutMs: opts.timeoutMs, logFile: path.join(logDir, `06_${label}.log`) }
      );
      const text = extractGeneratedText(r.stdout);
      const combined = r.stdout + '\n' + r.stderr;
      if (label === 'rb_raw' && combined.includes('Expert groups: 0 (0 MoE layers')) {
        rec.steps[label] = { ok: true, skipped: 'fixture has 0 MoE layers (dense-only)', ms: r.ms };
        console.log(`  [SKIP] ${arch} (${r.ms}ms, fixture has 0 MoE layers / dense-only)`);
        rbRefText = '__DENSE_ONLY__';
        break;
      }
      const rbActive = combined.includes('route B: expert pool active');
      const hasDirect = combined.includes('O_DIRECT') || IS_WIN;
      if (rbRefText === null && r.ok) rbRefText = text;
      const matchRb = rbRefText !== null ? text === rbRefText : false;
      const matchBase = baseRun.ok ? text === baseText : false;
      const ok = r.ok && rbActive && matchRb;
      rec.steps[label] = {
        ok, ms: r.ms, rbActive, hasDirect, matchRb, matchBase, outLen: text.length,
      };
      console.log(`  [${ok ? 'OK' : 'FAIL'}] ${label} (${r.ms}ms, rb=${rbActive}, matchRb=${matchRb}, matchBase=${matchBase})`);
      if (!ok) anyFail = true;
    }

    if (!serverCandidate && rec.steps.rb_v3 && rec.steps.rb_v3.ok) {
      serverCandidate = { arch, v3Gguf, logDir };
    }

    // 5. Optional GPU device tests on v3
    if (rbRefText === '__DENSE_ONLY__') continue;
    for (const dev of opts.devices) {
      if (!fs.existsSync(v3Gguf)) continue;
      const label = `rb_v3_${dev}`;
      const r = runCmd(
        cliBin,
        ['-m', v3Gguf, '--expert-backend', '--fit', 'off', '--moe-warmup', 'off',
         '--dense-placement', `C1:${dev},C2:${dev}`,
         '--expert-pools', `${dev}:${opts.poolMb},RAM:${opts.poolMb}`,
         ...commonCli],
        { timeoutMs: opts.timeoutMs, logFile: path.join(logDir, `07_${label}.log`) }
      );
      const text = extractGeneratedText(r.stdout);
      const combined = r.stdout + '\n' + r.stderr;
      if (label === 'rb_raw' && combined.includes('Expert groups: 0 (0 MoE layers')) {
        rec.steps[label] = { ok: true, skipped: 'fixture has 0 MoE layers (dense-only)', ms: r.ms };
        console.log(`  [SKIP] ${arch} (${r.ms}ms, fixture has 0 MoE layers / dense-only)`);
        rbRefText = '__DENSE_ONLY__';
        break;
      }
      const rbActive = combined.includes('route B: expert pool active');
      const unsupMatch = combined.match(/does not support '([^']+)' \(([^)]+)\); no CPU fallback/);
      if (!r.ok && unsupMatch) {
        rec.steps[label] = {
          ok: true,
          unsupported: `${unsupMatch[2]} (${unsupMatch[1]})`,
          ms: r.ms,
          rbActive,
        };
        console.log(`  [SKIP] ${label} (${r.ms}ms, clean no-fallback refusal: ${unsupMatch[2]})`);
        continue;
      }
      const ok = r.ok && rbActive;
      rec.steps[label] = {
        ok, ms: r.ms, rbActive, matchRb: rbRefText !== null && text === rbRefText,
        matchBase: baseRun.ok && text === baseText, outLen: text.length,
      };
      console.log(`  [${ok ? 'OK' : 'FAIL'}] ${label} (${r.ms}ms, rb=${rbActive}, matchRb=${rec.steps[label].matchRb}, matchBase=${rec.steps[label].matchBase})`);
      if (!ok) anyFail = true;
    }
  }

  // 6. llama-server smoke test on first passing v3 toy model
  if (!opts.skipServer && serverCandidate && fs.existsSync(serverBin)) {
    console.log(`\n=== [llama-server smoke] arch=${serverCandidate.arch} ===`);
    const srv = await runServerSmoke(
      serverBin,
      serverCandidate.v3Gguf,
      opts.poolMb,
      opts.threads,
      path.join(serverCandidate.logDir, '08_server_smoke.log')
    );
    summary.serverSmoke = { arch: serverCandidate.arch, ...srv };
    console.log(`  [${srv.ok ? 'OK' : 'FAIL'}] server: ${srv.detail}`);
    if (!srv.ok) anyFail = true;
  }

  const passedArchs = [];
  const failedArchs = [];
  for (const [arch, rec] of Object.entries(summary.archs)) {
    const failedSteps = [];
    for (const [k, v] of Object.entries(rec.steps || {})) {
      if (k === 'convert') {
        for (const [ck, cv] of Object.entries(v)) {
          if (!cv.ok) failedSteps.push(`convert.${ck}`);
        }
      } else if (!v.ok) {
        failedSteps.push(k);
      }
    }
    if (failedSteps.length === 0) passedArchs.push(arch);
    else failedArchs.push({ arch, failedSteps });
  }
  summary.totals = {
    total: opts.archs.length,
    passed: passedArchs.length,
    failed: failedArchs.length,
    passedArchs,
    failedArchs,
  };

  const summaryPath = path.join(outRoot, 'summary.json');
  fs.writeFileSync(summaryPath, JSON.stringify(summary, null, 2) + '\n', 'utf8');
  console.log(`\n=== TOTALS: ${passedArchs.length}/${opts.archs.length} architectures passed ===`);
  if (failedArchs.length > 0) {
    console.log('Failed architectures:');
    for (const f of failedArchs) {
      console.log(`  - ${f.arch}: ${f.failedSteps.join(', ')}`);
    }
  }
  console.log(`Summary written to: ${summaryPath}`);
  console.log(anyFail ? 'OVERALL: FAILED' : 'OVERALL: PASSED');
  process.exit(anyFail ? 1 : 0);
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
