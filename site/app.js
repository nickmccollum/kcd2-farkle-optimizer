// site/ and data/ are siblings; ../data works for local dev and GitHub Pages
const DATA_BASE = '../data';
const MAX_DISPLAY = 100;
const LEADERBOARD_SHOW = 50;
const COLLECT_LIMIT_OTHER = 50000;
const STORAGE_KEY = 'kcd2-farkle-inventory';

let catalog = null;
let leaderboard = null;
let diceLocations = {};
let binary = null;
let inventory = new Map();
let equivalenceMap = {};
let repToGroup = {};
let binaryStatus = 'pending';
let filterTimeout = null;
let excludeJoker = true;
let jokerBinaryIdx = -1;
let noJokerMax = 0;
let currentSort = 'score';

document.addEventListener('DOMContentLoaded', init);

async function init() {
    try {
        const [cat, lb, loc] = await Promise.all([
            fetch(`${DATA_BASE}/dice_catalog.json`).then(r => r.json()),
            fetch(`${DATA_BASE}/results_top1000.json`).then(r => r.json()),
            fetch(`${DATA_BASE}/dice_locations.json`).then(r => r.json()).catch(() => ({}))
        ]);
        catalog = cat;
        leaderboard = Array.isArray(lb) ? lb : (lb.results || []);
        diceLocations = loc || {};
        buildEquivalenceMap();
        renderDiceGrid();
        renderLeaderboard();
        setupTabs();
        setupClearButton();
        setupJokerFilter();
        setupSortControls();
        document.getElementById('loading-overlay').classList.add('hidden');
        document.getElementById('main-content').classList.remove('hidden');
        const saved = loadState();
        if (saved) {
            inventory.clear();
            for (const [name, count] of Object.entries(saved.inventory)) {
                inventory.set(name, Math.min(6, Math.max(0, count)));
                updateCardUI(name);
            }
            excludeJoker = saved.excludeJoker !== false;
            const jokerCheckbox = document.getElementById('exclude-joker');
            if (jokerCheckbox) jokerCheckbox.checked = excludeJoker;
            onInventoryChanged();
            renderLeaderboard();
        } else {
            applyPreset('starter');
        }
        updateMyResultsStatus();
        loadBinary();
    } catch (e) {
        document.getElementById('loading-overlay').innerHTML =
            `<p style="color:#9a4a4a">Failed to load data. Make sure you're serving from the repo root.<br><code>python3 -m http.server 8080</code></p>`;
        console.error(e);
    }
}

function saveState() {
    try {
        const dieNames = new Set(catalog.dice.map(d => d.name));
        const obj = {};
        for (const [name, count] of inventory) {
            if (dieNames.has(name) && count > 0) obj[name] = count;
        }
        localStorage.setItem(STORAGE_KEY, JSON.stringify({
            inventory: obj,
            excludeJoker
        }));
    } catch (e) {
        console.warn('Could not save inventory to localStorage', e);
    }
}

function loadState() {
    try {
        const raw = localStorage.getItem(STORAGE_KEY);
        if (!raw) return null;
        const data = JSON.parse(raw);
        if (!data || typeof data.inventory !== 'object') return null;
        const dieNames = new Set(catalog.dice.map(d => d.name));
        const inventory = {};
        let total = 0;
        for (const [name, count] of Object.entries(data.inventory)) {
            if (!dieNames.has(name)) continue;
            const n = Math.min(6, Math.max(0, Number(count) || 0));
            if (n > 0) {
                inventory[name] = n;
                total += n;
            }
        }
        if (total > 200) return null;
        return {
            inventory,
            excludeJoker: data.excludeJoker !== false
        };
    } catch (e) {
        return null;
    }
}

function buildEquivalenceMap() {
    for (const die of catalog.dice) {
        equivalenceMap[die.name] = die.name;
    }
    for (const group of catalog.equivalences) {
        const rep = group[0];
        repToGroup[rep] = group;
        for (const name of group) {
            equivalenceMap[name] = rep;
        }
    }
}

// --- Binary Data Loading ---

async function loadBinary() {
    binaryStatus = 'loading';
    updateMyResultsStatus();
    try {
        const response = await fetch(`${DATA_BASE}/results_all.bin.gz`);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);

        const ds = new DecompressionStream('gzip');
        const reader = response.body.pipeThrough(ds).getReader();
        const chunks = [];
        while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            chunks.push(value);
        }
        const totalLen = chunks.reduce((a, c) => a + c.length, 0);
        const buf = new Uint8Array(totalLen);
        let off = 0;
        for (const c of chunks) { buf.set(c, off); off += c.length; }
        parseBinary(buf.buffer);
        binaryStatus = 'ready';
    } catch (e) {
        console.error('Binary load failed:', e);
        binaryStatus = 'error';
    }
    updateMyResultsStatus();
    if (binaryStatus === 'ready') {
        scheduleFilter();
        if (excludeJoker) renderLeaderboard();
    }
}

function parseBinary(arrayBuffer) {
    const view = new DataView(arrayBuffer);
    const bytes = new Uint8Array(arrayBuffer);
    let off = 0;

    const firstWord = view.getUint32(off, true);
    let version, entryCount, nameCount;

    if (firstWord <= 100) {
        version = firstWord;
        off += 4;
        entryCount = view.getUint32(off, true); off += 4;
        nameCount = view.getUint32(off, true); off += 4;
    } else {
        version = 1;
        entryCount = firstWord; off += 4;
        nameCount = view.getUint32(off, true); off += 4;
    }

    const entrySize = version >= 2 ? 14 : 10;
    const hasFarkle = version >= 2;

    const names = [];
    for (let i = 0; i < nameCount; i++) {
        let name = '';
        while (bytes[off] !== 0) name += String.fromCharCode(bytes[off++]);
        off++;
        names.push(name);
    }

    const nameToIdx = {};
    names.forEach((n, i) => nameToIdx[n] = i);

    binary = { buffer: arrayBuffer, bytes, view, names, nameToIdx, headerSize: off, entryCount, entrySize, hasFarkle };

    const jokerDie = catalog.dice.find(d => d.special === 'joker');
    if (jokerDie) jokerBinaryIdx = nameToIdx[jokerDie.name] ?? -1;

    if (jokerBinaryIdx >= 0) {
        for (let i = 0; i < entryCount; i++) {
            const base = off + i * entrySize;
            let has = false;
            for (let j = 0; j < 6; j++) {
                if (bytes[base + j] === jokerBinaryIdx) { has = true; break; }
            }
            if (!has) {
                noJokerMax = view.getFloat32(base + 6, true);
                break;
            }
        }
    }
}

// --- Dice Grid Rendering ---

function scoringPower(die) {
    return die.probabilities[0] * 100 + die.probabilities[4] * 50;
}

function renderDiceGrid() {
    const grid = document.getElementById('dice-grid');
    const sorted = [...catalog.dice].sort((a, b) =>
        (a.name || '').toLowerCase().localeCompare((b.name || '').toLowerCase()));

    const equivGroups = {};
    for (const group of catalog.equivalences) {
        for (const name of group) {
            equivGroups[name] = group;
        }
    }

    grid.innerHTML = '';
    for (const [idx, die] of sorted.entries()) {
        const card = document.createElement('div');
        card.className = 'dice-card';
        card.dataset.die = die.name;

        const maxProb = Math.max(...die.probabilities);

        let badges = '';
        if (die.special === 'joker') {
            badges += '<span class="dice-badge badge-joker">Joker</span>';
        }
        if (equivGroups[die.name]) {
            const others = equivGroups[die.name].filter(n => n !== die.name);
            if (others.length > 0) {
                badges += `<span class="dice-badge badge-equiv" title="Same as: ${others.map(escHtml).join(', ')}">${others.length}= </span>`;
            }
        }

        const bars = die.probabilities.map((p, i) => {
            const h = maxProb > 0 ? (p / maxProb) * 28 : 0;
            return `<div class="face-bar" style="height:${Math.max(2, h)}px" title="Face ${i + 1}: ${(p * 100).toFixed(1)}%"></div>`;
        }).join('');
        const labels = [1, 2, 3, 4, 5, 6].map(n => {
            const cls = (n === 1 || n === 5) ? 'face-label scoring-label' : 'face-label';
            return `<div class="${cls}">${n}</div>`;
        }).join('');

        const eName = escHtml(die.name);
        const ariaName = die.name.replace(/"/g, '&quot;');
        card.innerHTML = `
            <div class="dice-card-top">
                <span class="dice-name" title="${eName}">${eName}</span>
                ${badges}
            </div>
            <div class="dice-card-mid">
                <div>
                    <div class="face-bars">${bars}</div>
                    <div class="face-labels">${labels}</div>
                </div>
                <div class="count-controls">
                    <button type="button" class="count-btn minus" data-die="${eName}" aria-label="Remove one ${ariaName}">−</button>
                    <span class="count-value" data-die="${eName}">0</span>
                    <button type="button" class="count-btn plus" data-die="${eName}" aria-label="Add one ${ariaName}">+</button>
                </div>
            </div>`;

        card.style.animationDelay = `${idx * 40}ms`;
        grid.appendChild(card);
    }

    grid.addEventListener('click', (e) => {
        const btn = e.target.closest('.count-btn');
        if (!btn) return;
        const name = btn.dataset.die;
        if (btn.classList.contains('plus')) incrementDie(name);
        else decrementDie(name);
    });

    renderEquivNote();
}

function renderEquivNote() {
    const note = document.getElementById('equiv-note');
    if (catalog.equivalences.length === 0) { note.textContent = ''; return; }
    const parts = catalog.equivalences.map(g =>
        g.join(' = ')
    );
    note.innerHTML = '<strong>Equivalent dice</strong> (identical probabilities): ' + parts.join(' &nbsp;|&nbsp; ');
}

function incrementDie(name) {
    const cur = inventory.get(name) || 0;
    if (cur >= 6) return;
    inventory.set(name, cur + 1);
    updateCardUI(name);
    onInventoryChanged();
}

function decrementDie(name) {
    const cur = inventory.get(name) || 0;
    if (cur <= 0) return;
    if (cur === 1) inventory.delete(name);
    else inventory.set(name, cur - 1);
    updateCardUI(name);
    onInventoryChanged();
}

function updateCardUI(name) {
    const count = inventory.get(name) || 0;
    const card = document.querySelector(`.dice-card[data-die="${CSS.escape(name)}"]`);
    if (!card) return;
    card.classList.toggle('active', count > 0);
    card.querySelector('.count-value').textContent = count;
}

function onInventoryChanged() {
    const total = [...inventory.values()].reduce((a, b) => a + b, 0);
    document.getElementById('total-count').textContent = total;
    document.getElementById('clear-btn').disabled = total === 0;

    if (total >= 6 && binaryStatus === 'ready') {
        const myTab = document.querySelector('[data-tab="my-loadouts"]');
        if (!myTab.classList.contains('active')) {
            myTab.click();
        }
    }

    scheduleFilter();
    saveState();
}

function setupClearButton() {
    document.getElementById('clear-btn').addEventListener('click', () => {
        clearAll();
    });

    document.querySelectorAll('.preset-btn').forEach(btn => {
        btn.addEventListener('click', () => applyPreset(btn.dataset.preset));
    });
}

function clearAll() {
    const names = [...inventory.keys()];
    inventory.clear();
    names.forEach(n => updateCardUI(n));
    onInventoryChanged();
}

// Common dice and relative likelihood (excludes Devil's Head).
// Ordinary/Weighted/Lucky are most common; others appear less often.
const RANDOMIZE_POOL = [
    'Ordinary Die', 'Ordinary Die', 'Ordinary Die', 'Ordinary Die',
    'Weighted Die', 'Weighted Die', 'Lucky Die', 'Lucky Die',
    'Favourable Die', 'Pie Die', 'Ci Die',
    'Mathematician\'s Die', 'Monk\'s Die', 'Heavenly Kingdom Die',
    'Aranka\'s Die', 'King\'s Die', 'Cautious Cheater\'s Die',
    'Even Die', 'Three Die', 'Saint Antiochus\' Die', 'Painted Die',
    'Grimy Die', 'Greasy Die', 'Lousy Gambler\'s Die',
];

function applyPreset(preset) {
    clearAll();
    if (preset === 'randomize') {
        const total = 15 + Math.floor(Math.random() * 6);
        const counts = {};
        for (let i = 0; i < total; i++) {
            const die = RANDOMIZE_POOL[Math.floor(Math.random() * RANDOMIZE_POOL.length)];
            counts[die] = (counts[die] || 0) + 1;
        }
        for (const [name, count] of Object.entries(counts)) {
            inventory.set(name, count);
            updateCardUI(name);
        }
    } else {
        const presets = {
            starter:  [['Ordinary Die', 6]],
            mixed:    [['Weighted Die', 3], ['Lucky Die', 3], ['Ordinary Die', 6]],
        };
        const entries = presets[preset];
        if (!entries) return;
        for (const [name, count] of entries) {
            inventory.set(name, count);
            updateCardUI(name);
        }
    }
    onInventoryChanged();
}

function setupJokerFilter() {
    document.getElementById('exclude-joker').addEventListener('change', (e) => {
        excludeJoker = e.target.checked;
        renderLeaderboard();
        scheduleFilter();
        saveState();
    });
}

function setupSortControls() {
    document.querySelectorAll('.sort-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.sort-btn').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            currentSort = btn.dataset.sort;
            scheduleFilter();
        });
    });
}

// --- Tabs ---

function setupTabs() {
    document.querySelectorAll('.tab').forEach(tab => {
        tab.addEventListener('click', () => {
            document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
            tab.classList.add('active');
            document.getElementById(`tab-${tab.dataset.tab}`).classList.add('active');
        });
    });
}

// --- Leaderboard ---

function renderLeaderboard() {
    const container = document.getElementById('leaderboard-container');

    if (excludeJoker && binary) {
        const results = leaderboardFromBinaryNoJoker();
        const maxScore = results[0]?.expected_score || 1;
        container.innerHTML = buildResultsTable(results, maxScore, true);
        return;
    }

    const results = leaderboard.slice(0, LEADERBOARD_SHOW);
    const maxScore = results[0]?.expected_score || 1;
    container.innerHTML = buildResultsTable(results, maxScore, true);
}

function leaderboardFromBinaryNoJoker() {
    const { bytes, view, headerSize, entryCount, entrySize, hasFarkle } = binary;
    const results = [];

    for (let i = 0; i < entryCount && results.length < LEADERBOARD_SHOW; i++) {
        const base = headerSize + i * entrySize;
        let hasJoker = false;
        for (let j = 0; j < 6; j++) {
            if (bytes[base + j] === jokerBinaryIdx) { hasJoker = true; break; }
        }
        if (hasJoker) continue;

        const score = view.getFloat32(base + 6, true);
        const farkle = hasFarkle ? view.getFloat32(base + 10, true) : null;
        const indices = [bytes[base], bytes[base+1], bytes[base+2], bytes[base+3], bytes[base+4], bytes[base+5]];

        const counts = {};
        for (const idx of indices) {
            const name = binary.names[idx];
            counts[name] = (counts[name] || 0) + 1;
        }
        const loadout = Object.entries(counts)
            .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
            .map(([name, count]) => ({ name, count }));

        results.push({
            rank: results.length + 1,
            expected_score: score,
            farkle_rate: farkle,
            loadout
        });
    }

    return results;
}

// --- Filtering ---

function scheduleFilter() {
    if (filterTimeout) clearTimeout(filterTimeout);
    filterTimeout = setTimeout(runFilter, 80);
}

function runFilter() {
    updateMyResultsStatus();
    const container = document.getElementById('my-results-container');
    const gaugeContainer = document.getElementById('score-gauge-container');
    const upgradesContainer = document.getElementById('upgrades-container');
    const total = [...inventory.values()].reduce((a, b) => a + b, 0);

    if (total < 6) {
        container.innerHTML = '';
        gaugeContainer.innerHTML = '';
        upgradesContainer.innerHTML = '';
        return;
    }
    if (binaryStatus !== 'ready') {
        container.innerHTML = '';
        gaugeContainer.innerHTML = '';
        upgradesContainer.innerHTML = '';
        return;
    }

    const repCounts = buildRepCounts();

    const t0 = performance.now();
    const { results, totalValid } = filterInventory(repCounts);
    const elapsed = (performance.now() - t0).toFixed(0);

    if (results.length === 0) {
        container.innerHTML = '<p class="results-status">No valid 6-die loadouts found from your selection.</p>';
        gaugeContainer.innerHTML = '';
        upgradesContainer.innerHTML = '';
        return;
    }

    const bestByScore = results.reduce((best, r) => r.score > best.score ? r : best, results[0]);

    const percentile = computePercentile(bestByScore.score);
    gaugeContainer.innerHTML = renderScoreGauge(bestByScore.score, percentile);

    const rows = results.map((r, i) => ({
        rank: i + 1,
        expected_score: r.score,
        farkle_rate: r.farkle,
        loadout: buildLoadoutFromIndices(r.indices)
    }));

    const sortLabel = currentSort === 'farkle' ? ', sorted by farkle rate'
                    : currentSort === 'risk' ? ', sorted by risk-adjusted score'
                    : '';

    const header = `<p class="results-status">
        Found <span class="count">${totalValid.toLocaleString()}</span> valid loadout${totalValid !== 1 ? 's' : ''}
        from your dice &mdash; showing top ${Math.min(results.length, MAX_DISPLAY)}${sortLabel}.
        <span style="opacity:0.5">(${elapsed}ms)</span>
    </p>`;

    container.innerHTML = header + buildResultsTable(rows, rows[0].expected_score, false);

    const upgrades = findBestUpgrades(repCounts);
    upgradesContainer.innerHTML = renderUpgrades(upgrades, bestByScore.score);
}

function buildRepCounts() {
    const repCounts = new Uint8Array(binary.names.length);
    for (const [name, count] of inventory) {
        const rep = equivalenceMap[name];
        const idx = binary.nameToIdx[rep];
        if (idx !== undefined) repCounts[idx] += count;
    }
    return repCounts;
}

function filterInventory(repCounts) {
    const nNames = binary.names.length;
    const { bytes, view, headerSize, entryCount, entrySize, hasFarkle } = binary;
    const used = new Uint8Array(nNames);
    const touched = new Uint8Array(6);
    const skipJoker = excludeJoker && jokerBinaryIdx >= 0;

    const collectLimit = currentSort === 'score' ? MAX_DISPLAY : COLLECT_LIMIT_OTHER;
    const results = [];
    let totalValid = 0;

    for (let i = 0; i < entryCount; i++) {
        const base = headerSize + i * entrySize;
        let nTouched = 0;
        let hasJoker = false;

        for (let j = 0; j < 6; j++) {
            const idx = bytes[base + j];
            if (skipJoker && idx === jokerBinaryIdx) { hasJoker = true; break; }
            if (used[idx] === 0) touched[nTouched++] = idx;
            used[idx]++;
        }

        if (hasJoker) {
            for (let k = 0; k < nTouched; k++) used[touched[k]] = 0;
            continue;
        }

        let valid = true;
        for (let k = 0; k < nTouched; k++) {
            if (used[touched[k]] > repCounts[touched[k]]) { valid = false; break; }
        }

        for (let k = 0; k < nTouched; k++) used[touched[k]] = 0;

        if (valid) {
            totalValid++;
            if (results.length < collectLimit) {
                results.push({
                    score: view.getFloat32(base + 6, true),
                    farkle: hasFarkle ? view.getFloat32(base + 10, true) : null,
                    indices: [bytes[base], bytes[base + 1], bytes[base + 2], bytes[base + 3], bytes[base + 4], bytes[base + 5]]
                });
            }
        }
    }

    if (currentSort === 'farkle') {
        results.sort((a, b) => (a.farkle ?? 0) - (b.farkle ?? 0));
    } else if (currentSort === 'risk') {
        results.sort((a, b) => {
            const ra = a.score * (1 - (a.farkle ?? 0));
            const rb = b.score * (1 - (b.farkle ?? 0));
            return rb - ra;
        });
    }

    return { results: results.slice(0, MAX_DISPLAY), totalValid };
}

function buildLoadoutFromIndices(indices) {
    const repNeeded = {};
    for (const idx of indices) {
        const name = binary.names[idx];
        repNeeded[name] = (repNeeded[name] || 0) + 1;
    }

    const display = {};
    for (const [repName, needed] of Object.entries(repNeeded)) {
        let remaining = needed;
        for (const [userName, userCount] of inventory) {
            if (equivalenceMap[userName] === repName && remaining > 0) {
                const use = Math.min(userCount, remaining);
                display[userName] = (display[userName] || 0) + use;
                remaining -= use;
            }
        }
        if (remaining > 0) {
            display[repName] = (display[repName] || 0) + remaining;
        }
    }

    return Object.entries(display)
        .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
        .map(([name, count]) => ({ name, count }));
}

// --- Results Table Builder ---

function diePillHtml(name, count, isLeaderboard) {
    const eName = escHtml(name);
    const group = repToGroup[name];
    if (isLeaderboard && group && group.length > 1) {
        const others = group.filter(n => n !== name).map(escHtml).join(', ');
        return `<span class="die-pill" title="Also: ${others}"><span class="die-pill-count">${count}&times;</span> ${eName} <span class="equiv-marker">*</span></span>`;
    }
    return `<span class="die-pill"><span class="die-pill-count">${count}&times;</span> ${eName}</span>`;
}

function farkleClass(rate) {
    if (rate == null) return '';
    if (rate < 0.15) return 'farkle-safe';
    if (rate < 0.25) return 'farkle-moderate';
    return 'farkle-risky';
}

function farkleHtml(rate) {
    if (rate == null) return '<span class="farkle-na">—</span>';
    return `<span class="farkle-badge ${farkleClass(rate)}">${(rate * 100).toFixed(1)}%</span>`;
}

function buildResultsTable(rows, maxScore, isLeaderboard) {
    const showFarkle = binary?.hasFarkle;
    let html = `<table class="results-table">
        <thead><tr>
            <th class="col-rank">#</th>
            <th class="col-score">Expected Score</th>
            ${showFarkle ? '<th class="col-farkle">Farkle%</th>' : ''}
            <th>Loadout</th>
        </tr></thead><tbody>`;

    for (const row of rows) {
        const pct = maxScore > 0 ? (row.expected_score / maxScore) * 100 : 0;
        const scoreColor = scoreToColor(row.expected_score);
        const pills = (row.loadout || []).map(d =>
            diePillHtml(d.name, d.count, isLeaderboard)
        ).join('');

        html += `<tr>
            <td class="col-rank">${row.rank}</td>
            <td class="col-score">
                <div class="score-cell">
                    <span class="score-value" style="color:${scoreColor}">${row.expected_score.toFixed(1)}</span>
                    <div class="score-bar-bg"><div class="score-bar-fill" style="width:${pct}%;background:${scoreColor}"></div></div>
                </div>
            </td>
            ${showFarkle ? `<td class="col-farkle">${farkleHtml(row.farkle_rate)}</td>` : ''}
            <td><div class="loadout-pills">${pills}</div></td>
        </tr>`;
    }

    html += '</tbody></table>';
    if (isLeaderboard) {
        html += '<p class="equiv-legend"><span class="equiv-marker">*</span> Any equivalent die works (hover for list)</p>';
    }
    return html;
}

function scoreToColor(score) {
    if (score >= 2000) return '#5a9a5a';
    if (score >= 800)  return '#8aaa5a';
    if (score >= 500)  return '#c9a959';
    if (score >= 350)  return '#c98050';
    return '#9a5a5a';
}

// --- Score Gauge ---

function gaugeMax() {
    return (excludeJoker && noJokerMax > 0) ? noJokerMax : 8000;
}

function scoreToGaugePct(score) {
    const min = 250, max = gaugeMax();
    return Math.sqrt((Math.max(min, Math.min(max, score)) - min) / (max - min)) * 100;
}

function computePercentile(score) {
    const { bytes, view, headerSize, entryCount, entrySize } = binary;
    const skipJoker = excludeJoker && jokerBinaryIdx >= 0;

    if (!skipJoker) {
        let lo = 0, hi = entryCount;
        while (lo < hi) {
            const mid = (lo + hi) >>> 1;
            const s = view.getFloat32(headerSize + mid * entrySize + 6, true);
            if (s >= score) lo = mid + 1;
            else hi = mid;
        }
        return ((entryCount - lo) / entryCount * 100);
    }

    let total = 0, below = 0;
    for (let i = 0; i < entryCount; i++) {
        const base = headerSize + i * entrySize;
        let hasJoker = false;
        for (let j = 0; j < 6; j++) {
            if (bytes[base + j] === jokerBinaryIdx) { hasJoker = true; break; }
        }
        if (hasJoker) continue;
        total++;
        if (view.getFloat32(base + 6, true) < score) below++;
    }
    return total > 0 ? (below / total * 100) : 0;
}

function renderScoreGauge(bestScore, percentile) {
    const pct = scoreToGaugePct(bestScore);
    const max = gaugeMax();
    const maxLabel = excludeJoker ? 'Best' : 'Max';

    const landmarks = [
        { score: 470, label: 'Starter' },
        { score: 700, label: 'Good' },
        { score: 1000, label: 'Great' },
    ];
    if (max > 2000) landmarks.push({ score: 1800, label: 'Excellent' });
    landmarks.push({ score: Math.round(max), label: maxLabel });

    const lmHtml = landmarks.map(lm => {
        const lp = scoreToGaugePct(lm.score);
        return `<span class="gauge-landmark" style="left:${lp}%">
            <span class="lm-label">${lm.label}</span>
            <span class="lm-value">${lm.score.toLocaleString()}</span>
        </span>`;
    }).join('');

    const scope = excludeJoker ? 'non-joker loadouts' : 'all 2.3M loadouts';

    return `<div class="score-gauge">
        <div class="gauge-label">
            Your best: <strong>${bestScore.toFixed(1)}</strong>
            &mdash; better than <strong>${percentile.toFixed(1)}%</strong> of ${scope}
        </div>
        <div class="gauge-track">
            <div class="gauge-fill" style="width:${pct}%"></div>
            <div class="gauge-marker" style="left:${pct}%"></div>
        </div>
        <div class="gauge-landmarks">${lmHtml}</div>
    </div>`;
}

// --- Upgrade Advisor ---

function findBestUpgrades(repCounts) {
    const nNames = binary.names.length;
    const { bytes, view, headerSize, entryCount, entrySize, hasFarkle } = binary;
    const used = new Uint8Array(nNames);
    const touched = new Uint8Array(6);
    const skipJoker = excludeJoker && jokerBinaryIdx >= 0;

    const bestForType = new Array(nNames).fill(null);
    let typesFound = 0;
    let possibleTypes = 0;
    for (let t = 0; t < nNames; t++) {
        if (repCounts[t] < 6 && !(skipJoker && t === jokerBinaryIdx)) possibleTypes++;
    }

    for (let i = 0; i < entryCount && typesFound < possibleTypes; i++) {
        const base = headerSize + i * entrySize;
        let nTouched = 0;
        let hasJoker = false;

        for (let j = 0; j < 6; j++) {
            const idx = bytes[base + j];
            if (skipJoker && idx === jokerBinaryIdx) { hasJoker = true; break; }
            if (used[idx] === 0) touched[nTouched++] = idx;
            used[idx]++;
        }

        if (hasJoker) {
            for (let k = 0; k < nTouched; k++) used[touched[k]] = 0;
            continue;
        }

        let deficitType = -1;
        let valid = true;
        for (let k = 0; k < nTouched; k++) {
            const t = touched[k];
            const deficit = used[t] - repCounts[t];
            if (deficit > 1) { valid = false; break; }
            if (deficit === 1) {
                if (deficitType >= 0) { valid = false; break; }
                deficitType = t;
            }
        }

        for (let k = 0; k < nTouched; k++) used[touched[k]] = 0;

        if (valid && deficitType >= 0 && bestForType[deficitType] === null) {
            bestForType[deficitType] = {
                dieIdx: deficitType,
                score: view.getFloat32(base + 6, true),
                farkle: hasFarkle ? view.getFloat32(base + 10, true) : null,
                indices: [bytes[base], bytes[base+1], bytes[base+2], bytes[base+3], bytes[base+4], bytes[base+5]]
            };
            typesFound++;
        }
    }

    return bestForType.filter(x => x !== null);
}

function renderUpgrades(upgrades, currentBest) {
    const improved = upgrades
        .filter(u => u.score > currentBest)
        .sort((a, b) => b.score - a.score)
        .slice(0, 8);

    if (improved.length === 0) {
        return `<div class="upgrades">
            <div class="upgrades-title">Best Single Die Upgrades</div>
            <p class="upgrades-none">No single die purchase would improve your best loadout. You have the optimal dice!</p>
        </div>`;
    }

    const rows = improved.map((u, i) => {
        const dieName = binary.names[u.dieIdx];
        const delta = u.score - currentBest;
        const group = repToGroup[dieName];
        const equivNote = (group && group.length > 1)
            ? `<span class="upgrade-equiv-note">or ${group.filter(n => n !== dieName).join(', ')}</span>`
            : '';

        const pills = buildLoadoutFromIndicesForUpgrade(u.indices, u.dieIdx)
            .map(d => `<span class="die-pill"><span class="die-pill-count">${d.count}&times;</span> ${escHtml(d.name)}</span>`)
            .join('');

        const farkleInfo = u.farkle != null
            ? `<span class="upgrade-farkle ${farkleClass(u.farkle)}">${(u.farkle * 100).toFixed(1)}% farkle</span>`
            : '';

        const locationText = diceLocations[dieName]
            || (group ? group.map(n => diceLocations[n]).find(Boolean) : null)
            || 'Location not documented. Check the KCD2 wiki for details.';

        const whereToFind = `<details class="upgrade-where">
            <summary>Where to find (Potential Spoilers)</summary>
            <p class="upgrade-location">${escHtml(locationText)}</p><br>
        </details>`;

        const metrics = [
            `<span class="upgrade-delta">+${delta.toFixed(1)}</span>`,
            `<span class="upgrade-arrow">${currentBest.toFixed(0)} &rarr; ${u.score.toFixed(0)}</span>`,
            farkleInfo || ''
        ].filter(Boolean).join('');

        return `<div class="upgrade-card">
            <div class="upgrade-top">
                <span class="upgrade-rank">${i + 1}</span>
                <div class="upgrade-buy">${escHtml(dieName)}${equivNote}</div>
                <div class="upgrade-loadout">${pills}</div>
                <div class="upgrade-metrics">${metrics}</div>
            </div>
            ${whereToFind}
        </div>`;
    }).join('');

    return `<div class="upgrades">
        <div class="upgrades-title">Best Single Die Upgrades</div>
        <div class="upgrades-subtitle">Which single die purchase would improve your best loadout the most?</div>
        <div class="upgrade-list">${rows}</div>
    </div>`;
}

function buildLoadoutFromIndicesForUpgrade(indices, newDieIdx) {
    const repNeeded = {};
    for (const idx of indices) {
        const name = binary.names[idx];
        repNeeded[name] = (repNeeded[name] || 0) + 1;
    }

    const display = {};
    for (const [repName, needed] of Object.entries(repNeeded)) {
        let remaining = needed;
        for (const [userName, userCount] of inventory) {
            if (equivalenceMap[userName] === repName && remaining > 0) {
                const use = Math.min(userCount, remaining);
                display[userName] = (display[userName] || 0) + use;
                remaining -= use;
            }
        }
        if (remaining > 0) {
            display[repName] = (display[repName] || 0) + remaining;
        }
    }

    return Object.entries(display)
        .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
        .map(([name, count]) => ({ name, count }));
}

// --- Status Messages ---

function updateMyResultsStatus() {
    const el = document.getElementById('my-results-status');
    const total = [...inventory.values()].reduce((a, b) => a + b, 0);

    if (total < 6) {
        const need = 6 - total;
        el.innerHTML = `Select <span class="count">${need}</span> more ${need === 1 ? 'die' : 'dice'} to see your best loadouts.`;
        return;
    }

    if (binaryStatus === 'loading') {
        el.innerHTML = '<span class="loading-msg"><span class="spinner" style="width:14px;height:14px;display:inline-block;vertical-align:middle;border-width:2px;margin-right:6px"></span>Loading simulation data&hellip;</span>';
        return;
    }
    if (binaryStatus === 'error') {
        el.innerHTML = '<span class="error-msg">Failed to load simulation data. Check that <code>data/results_all.bin.gz</code> exists.</span>';
        return;
    }
    el.innerHTML = '';
}

function escHtml(s) {
    return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}
