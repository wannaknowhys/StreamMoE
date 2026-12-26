#!/usr/bin/env node
'use strict';

// Tight-pool & diverse --dense-placement stress matrix over synthesized toy MoE models.
// Exercises:
//   - Minimum feasible (1-layer floor) expert pools forcing heavy eviction across layers
//   - 2-tier (CUDA0+RAM, Vulkan0+RAM) and 3-tier (CUDA0+Vulkan0+RAM) mixed pools
//   - Zero-RAM device-only LLC pools (CUDA0-only, Vulkan0-only)
//   - Diverse --dense-placement splits: C1/C2 cross-device, KV:RAM, EMBD/HEAD split,
//     per-layer L0/L1 cross-device splits (CPU<->CUDA0, Vulkan0<->CUDA0), v3chunk,
//     PLE cache modes (direct / tiny RAM), and warmup modes (off / sync).
//
// Usage:
//   node tools/run_placement_pool_stress.js [--tag StreamMoE] [--out temp/toy_moe_regression]
//                                           [--archs deepseek41,gemma4,beam,deepseek2,llama4,metis16,k2-horizon,gpt-oss]
//                                           [--n-predict 12]

const fs = require('fs');
const path = require('path');
const { spawnSync } = require('child_process');

const ROOT = path.resolve(__dirname, '..');
const IS_WIN = process.platform === 'win32';
const EXE = IS_WIN ? '.exe' : '';

function parseArgs(argv) {
    const out = {
        tag: 'StreamMoE',
        outDir: path.join(ROOT, 'temp', 'toy_moe_regression'),
        archs: ['deepseek41', 'gemma4', 'beam', 'deepseek2', 'llama4', 'metis16', 'k2-horizon', 'gpt-oss'],
        nPredict: 12,
        nCtx: 128,
        prompt: 'Hello world from StreamMoE stress test',
    };
    for (let i = 2; i < argv.length; ++i) {
        const a = argv[i];
        if (a === '--tag' && argv[i + 1]) out.tag = argv[++i];
        else if (a === '--out' && argv[i + 1]) out.outDir = path.resolve(argv[++i]);
        else if (a === '--archs' && argv[i + 1]) out.archs = argv[++i].split(',').map((s) => s.trim()).filter(Boolean);
        else if (a === '--n-predict' && argv[i + 1]) out.nPredict = Number(argv[++i]);
        else if (a === '--ctx' && argv[i + 1]) out.nCtx = Number(argv[++i]);
    }
    return out;
}

function runCmd(cmd, args, opts = {}) {
    const t0 = Date.now();
    const res = spawnSync(cmd, args, {
        cwd: opts.cwd || ROOT,
        encoding: 'utf8',
        maxBuffer: 32 * 1024 * 1024,
        timeout: opts.timeoutMs || 180000,
        env: { ...process.env, ...(opts.env || {}) },
    });
    return {
        status: res.status,
        signal: res.signal,
        stdout: res.stdout || '',
        stderr: res.stderr || '',
        ms: Date.now() - t0,
        error: res.error ? String(res.error) : null,
    };
}

function extractGenerated(stdout) {
    const clean = stdout.replace(/\r/g, '');
    const m = clean.match(/\n> [^\n]*\n([\s\S]*?)(?:\n\[ Prompt:|\nExiting\.\.\.|$)/);
    if (m) return m[1].trim();
    return clean.trim();
}

function parseTopoInfo(combinedOutput) {
    const info = {
        nLayer: 0,
        nExpert: 0,
        groups: [],
        hasPle: /per_layer_token_embd|PLE/i.test(combinedOutput),
    };
    const pm = combinedOutput.match(/Parsed Model:.*n_layer=(\d+)\s+n_expert=(\d+)/);
    if (pm) {
        info.nLayer = Number(pm[1]);
        info.nExpert = Number(pm[2]);
    }
    const re = /group\s+(\d+):\s+layers=(\d+)\s+expert_size=(\d+)KB\s+total=(\d+)MB\s+columns=(\d+)/g;
    let gm;
    while ((gm = re.exec(combinedOutput)) !== null) {
        info.groups.push({
            idx: Number(gm[1]),
            layers: Number(gm[2]),
            expertKB: Number(gm[3]),
            totalMB: Number(gm[4]),
            columns: Number(gm[5]),
        });
    }
    return info;
}

function parseSchedSummary(combinedOutput) {
    const m = combinedOutput.match(/\[stream_moe\] scheduler summary:\s*(.+)/);
    return m ? m[1].trim() : '';
}

function isUnsupportedDeviceOp(combinedOutput) {
    const m = combinedOutput.match(/RouteB: device (\S+) does not support '[^']*' \(([^)]+)\)/);
    return m ? `${m[1]} unsupported op ${m[2]}` : null;
}

function main() {
    const cfg = parseArgs(process.argv);
    const cli = path.join(ROOT, 'build', cfg.tag, 'llama-build', 'bin', 'llama-cli' + EXE);
    if (!fs.existsSync(cli)) {
        console.error(`[FAIL] llama-cli not found: ${cli}`);
        process.exit(1);
    }

    const commonGen = [
        '-p', cfg.prompt,
        '-n', String(cfg.nPredict),
        '--temp', '0',
        '--seed', '42',
        '--no-display-prompt',
        '--single-turn',
        '-c', String(cfg.nCtx),
        '--no-warmup',
    ];

    const summary = { tag: cfg.tag, passed: 0, failed: 0, skipped: 0, cases: [] };

    for (const arch of cfg.archs) {
        const archDir = path.join(cfg.outDir, arch);
        const rawGguf = path.join(archDir, `${arch}-moe.gguf`);
        const v3Gguf = path.join(archDir, 'v3.gguf');
        const v3cFirst = path.join(archDir, 'v3c-00001.gguf');
        const modelFile = fs.existsSync(v3Gguf) ? v3Gguf : rawGguf;
        if (!fs.existsSync(modelFile)) {
            console.log(`\n=== [${arch}] SKIP (gguf missing: ${modelFile}) ===`);
            continue;
        }

        // 1. Baseline CPU reference
        const baseRes = runCmd(cli, ['-m', rawGguf, ...commonGen, '-ngl', '0']);
        if (baseRes.status !== 0) {
            console.error(`\n=== [${arch}] FAIL baseline exit=${baseRes.status} ===`);
            summary.failed++;
            continue;
        }
        const baseText = extractGenerated(baseRes.stdout);

        // 2. Probe topology & group sizes with Route B RAM:128
        const probeRes = runCmd(cli, [
            '-m', modelFile, '-p', 'Hi', '-n', '1', '--temp', '0', '--seed', '42',
            '--no-display-prompt', '--single-turn', '-c', '64', '--no-warmup',
            '--expert-backend', '--expert-pools', 'RAM:128', '--moe-warmup', 'off',
        ]);
        const probeOut = probeRes.stdout + '\n' + probeRes.stderr;
        const topo = parseTopoInfo(probeOut);

        // Exact 1-layer minimum floor across all groups (in MiB, rounded up)
        let floorBytes = 0;
        let totalExpBytes = 0;
        let maxExpKB = 0;
        for (const g of topo.groups) {
            // Note: k2-horizon has n_expert=2 on both groups, general bound <= topo.nExpert
            const oneLayer = g.expertKB * 1024 * Math.max(1, topo.nExpert);
            floorBytes += oneLayer;
            totalExpBytes += oneLayer * Math.max(1, g.layers);
            if (g.expertKB > maxExpKB) maxExpKB = g.expertKB;
        }
        const floorMB = Math.max(1, Math.ceil(floorBytes / (1024 * 1024)));
        const totalMB = Math.max(floorMB, Math.ceil(totalExpBytes / (1024 * 1024)));
        // At least 1 real GPU slot (ceil(maxExpKB/1024)) so experts split across VRAM + RAM and force mixed CPU+GPU rounds
        const minOneSlotMB = Math.max(1, Math.ceil(maxExpKB / 1024));
        const splitVramMB = Math.max(minOneSlotMB, Math.min(Math.floor(floorMB / 2), Math.max(1, Math.floor(totalMB / 3))));
        // Tight RAM for split mode: enough to meet floor alongside splitVramMB
        const splitRamMB = Math.max(1, floorMB);
        // Very tight device-only floor (zero RAM pool, pure VRAM LLC)
        const devOnlyMB = Math.max(1, floorMB);

        console.log(`\n=== [${arch}] file=${path.basename(modelFile)} layers=${topo.nLayer} n_exp=${topo.nExpert} groups=${topo.groups.length} maxExp=${maxExpKB}KB floor=${floorMB}MB totalExp~=${totalMB}MB splitVram=${splitVramMB}MB ===`);

        // Skip EMBD!=HEAD split on tied-embedding models (gemma4) as documented in CLI_PARAMETERS.md
        const tiedEmbd = (arch === 'gemma4');
        const hasPle = (arch === 'gemma4' || arch === 'deepseek41');

        const matrix = [
            {
                name: `tight_RAM_floor(${floorMB}MB)`,
                model: modelFile,
                args: ['--expert-pools', `RAM:${floorMB}`, '--moe-warmup', 'off'],
            },
            {
                name: `tight_CUDA_only(${devOnlyMB}MB)`,
                model: modelFile,
                args: ['--expert-pools', `CUDA0:${devOnlyMB}`, '--dense-placement', 'C1:CUDA0,C2:CUDA0', '--moe-warmup', 'off'],
            },
            {
                name: `tight_VK_only(${devOnlyMB}MB)`,
                model: modelFile,
                args: ['--expert-pools', `Vulkan0:${devOnlyMB}`, '--dense-placement', 'C1:Vulkan0,C2:Vulkan0', '--moe-warmup', 'off'],
            },
            {
                name: `split_CUDA(${splitVramMB})+RAM(${splitRamMB})_C1RAM_C2RAM`,
                model: modelFile,
                args: ['--expert-pools', `CUDA0:${splitVramMB},RAM:${splitRamMB}`, '--moe-warmup', 'off'],
            },
            {
                name: `split_VK(${splitVramMB})+RAM(${splitRamMB})_C1RAM_C2RAM`,
                model: modelFile,
                args: ['--expert-pools', `Vulkan0:${splitVramMB},RAM:${splitRamMB}`, '--moe-warmup', 'off'],
            },
            {
                name: `3tier_CUDA(${splitVramMB})+VK(${splitVramMB})+RAM(${splitRamMB})`,
                model: modelFile,
                args: ['--expert-pools', `CUDA0:${splitVramMB},Vulkan0:${splitVramMB},RAM:${splitRamMB}`, '--dense-placement', 'C1:CUDA0,C2:RAM', '--moe-warmup', 'off'],
            },
            {
                name: `place_C1CUDA_C2RAM_KVRAM`,
                model: modelFile,
                args: ['--expert-pools', `CUDA0:${splitVramMB},RAM:${splitRamMB}`, '--dense-placement', 'C1:CUDA0,C2:RAM,KV:RAM', '--moe-warmup', 'off'],
            },
            {
                name: `place_C1RAM_C2CUDA`,
                model: modelFile,
                args: ['--expert-pools', `CUDA0:${splitVramMB},RAM:${splitRamMB}`, '--dense-placement', 'C1:RAM,C2:CUDA0', '--moe-warmup', 'off'],
            },
            {
                name: `place_C1CUDA_C2VK`,
                model: modelFile,
                args: ['--expert-pools', `Vulkan0:${splitVramMB},RAM:${splitRamMB}`, '--dense-placement', 'C1:CUDA0,C2:Vulkan0', '--moe-warmup', 'off'],
            },
            {
                name: `place_C1VK_C2RAM_KVRAM`,
                model: modelFile,
                args: ['--expert-pools', `Vulkan0:${splitVramMB},RAM:${splitRamMB}`, '--dense-placement', 'C1:Vulkan0,C2:RAM,KV:RAM', '--moe-warmup', 'off'],
            },
            {
                name: `place_layerSplit_L0CUDA_L1RAM`,
                model: modelFile,
                args: ['--expert-pools', `CUDA0:${splitVramMB},RAM:${splitRamMB}`, '--dense-placement', 'C1:RAM,L0:CUDA0,L1:RAM,C2:CUDA0', '--moe-warmup', 'off'],
            },
            {
                name: `place_layerSplit_L0VK_L1CUDA_3tier`,
                model: modelFile,
                args: ['--expert-pools', `CUDA0:${splitVramMB},Vulkan0:${splitVramMB},RAM:${splitRamMB}`, '--dense-placement', 'C1:CUDA0,L0:Vulkan0,L1:CUDA0,C2:RAM', '--moe-warmup', 'off'],
            },
            {
                name: `warmup_sync_CUDA(${splitVramMB})+RAM(${splitRamMB})`,
                model: modelFile,
                args: ['--expert-pools', `CUDA0:${splitVramMB},RAM:${splitRamMB}`, '--dense-placement', 'C1:CUDA0,C2:CUDA0', '--moe-warmup', 'sync'],
            },
        ];

        if (!tiedEmbd) {
            matrix.push({
                name: `place_EMBD_RAM_HEAD_CUDA_KVRAM`,
                model: modelFile,
                args: ['--expert-pools', `CUDA0:${splitVramMB},RAM:${splitRamMB}`, '--dense-placement', 'C1:CUDA0,EMBD:RAM,HEAD:CUDA0,KV:RAM', '--moe-warmup', 'off'],
            });
        }
        if (fs.existsSync(v3cFirst)) {
            matrix.push({
                name: `v3chunk_tight_CUDA(${splitVramMB})+RAM(${splitRamMB})_KVRAM`,
                model: v3cFirst,
                args: ['--expert-pools', `CUDA0:${splitVramMB},RAM:${splitRamMB}`, '--dense-placement', 'C1:CUDA0,C2:RAM,KV:RAM', '--moe-warmup', 'off'],
            });
        }
        if (minOneSlotMB > 1) {
            matrix.push({
                name: `subslot_CUDA(1)+RAM(${splitRamMB})_fallback`,
                model: modelFile,
                args: ['--expert-pools', `CUDA0:1,RAM:${splitRamMB}`, '--moe-warmup', 'off'],
            });
        }
        if (hasPle) {
            matrix.push({
                name: `ple_direct_tight_RAM(${floorMB})`,
                model: modelFile,
                args: ['--expert-pools', `RAM:${floorMB}`, '--ple-cache', 'direct', '--moe-warmup', 'off'],
            });
            matrix.push({
                name: `ple_RAM2_CUDA(${splitVramMB})+RAM(${splitRamMB})`,
                model: modelFile,
                args: ['--expert-pools', `CUDA0:${splitVramMB},RAM:${splitRamMB}`, '--dense-placement', 'C1:CUDA0,C2:CUDA0', '--ple-cache', 'RAM:2', '--moe-warmup', 'off'],
            });
        }

        for (const tc of matrix) {
            const res = runCmd(cli, ['-m', tc.model, ...commonGen, '--expert-backend', ...tc.args]);
            const combined = res.stdout + '\n' + res.stderr;
            const unsup = isUnsupportedDeviceOp(combined);
            if (res.status !== 0 && unsup) {
                console.log(`  [SKIP] ${tc.name.padEnd(44)} (${res.ms}ms, clean no-fallback: ${unsup})`);
                summary.skipped++;
                summary.cases.push({ arch, name: tc.name, status: 'SKIP', reason: unsup, ms: res.ms });
                continue;
            }
            const rbActive = combined.includes('route B: expert pool active');
            const outText = extractGenerated(res.stdout);
            const matchBase = (outText === baseText);
            const schedSum = parseSchedSummary(combined);
            const ok = (res.status === 0 && rbActive && outText.length > 0 && matchBase);
            if (ok) {
                console.log(`  [OK]   ${tc.name.padEnd(44)} (${res.ms}ms, matchBase=true) ${schedSum}`);
                summary.passed++;
                summary.cases.push({ arch, name: tc.name, status: 'PASS', ms: res.ms, sched: schedSum });
            } else {
                const errLine = combined.split('\n').filter((l) => /ERROR|ABORT|FAIL|ASSERT|too small/i.test(l)).slice(-4).join(' | ');
                console.error(`  [FAIL] ${tc.name.padEnd(44)} (exit=${res.status}, rb=${rbActive}, matchBase=${matchBase}) ${errLine}`);
                if (!matchBase && res.status === 0) {
                    console.error(`         base=${JSON.stringify(baseText)} got=${JSON.stringify(outText)}`);
                }
                summary.failed++;
                summary.cases.push({ arch, name: tc.name, status: 'FAIL', exit: res.status, rbActive, matchBase, errLine });
            }
        }
    }

    const outJson = path.join(cfg.outDir, 'placement_pool_stress_summary.json');
    fs.writeFileSync(outJson, JSON.stringify(summary, null, 2));
    console.log(`\n=== STRESS SUMMARY: passed=${summary.passed} failed=${summary.failed} skipped=${summary.skipped} ===`);
    console.log(`Written to: ${outJson}`);
    process.exit(summary.failed > 0 ? 1 : 0);
}

main();
