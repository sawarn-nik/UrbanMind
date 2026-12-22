// ======================================================
// UrbanMind — frontend
// Risk-aware multimodal routing for Kolkata (Bayesian risk model, CVaR,
// counterfactual explanations). Talks to app/api.py.
// ======================================================

// ── Icons (inline SVG, stroke = currentColor) ───────────────────────────────
const _P = {
  drive:  '<path d="M5 17h14M6 17v2M18 17v2M4 13l2-6h12l2 6v4H4z"/><circle cx="8" cy="14" r="1"/><circle cx="16" cy="14" r="1"/>',
  walk:   '<circle cx="13" cy="4" r="2"/><path d="M9 21l2-6 3 3v3M10 9l3-1 3 4 3 1M11 15l-1-6-3 2-1 3"/>',
  bike:   '<circle cx="6" cy="16" r="3.5"/><circle cx="18" cy="16" r="3.5"/><path d="M6 16l4-7h5l3 7M10 9l2 7M13 5h3"/>',
  metro:  '<rect x="6" y="3" width="12" height="14" rx="3"/><path d="M6 11h12M9 17l-2 4M15 17l2 4"/><circle cx="9" cy="14" r=".8"/><circle cx="15" cy="14" r=".8"/>',
  bus:    '<rect x="4" y="4" width="16" height="13" rx="2"/><path d="M4 11h16M7 17v3M17 17v3"/><circle cx="8" cy="14" r=".8"/><circle cx="16" cy="14" r=".8"/>',
  swap:   '<path d="M7 4v16M7 4L4 7M7 4l3 3M17 20V4M17 20l-3-3M17 20l3-3"/>',
  route:  '<circle cx="6" cy="19" r="2"/><circle cx="18" cy="5" r="2"/><path d="M8 19h7a3.5 3.5 0 000-7H9a3.5 3.5 0 010-7h7"/>',
  pin:    '<path d="M12 21s-6-5.3-6-11a6 6 0 0112 0c0 5.7-6 11-6 11z"/><circle cx="12" cy="10" r="2"/>',
  alert:  '<path d="M12 3l10 18H2z"/><path d="M12 10v4M12 17.5v.5"/>',
  check:  '<path d="M5 12l5 5L20 7"/>',
  info:   '<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.5v.5"/>',
  clock:  '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  spark:  '<path d="M12 3v4M12 17v4M3 12h4M17 12h4M6 6l2.5 2.5M15.5 15.5L18 18M6 18l2.5-2.5M15.5 8.5L18 6"/>',
  accident:     '<path d="M12 3l10 18H2z"/><path d="M12 10v4M12 17.5v.5"/>',
  congestion:   '<path d="M5 17h14M4 13l2-6h12l2 6v4H4z"/>',
  road_closure: '<circle cx="12" cy="12" r="9"/><path d="M7 12h10"/>',
  construction: '<path d="M3 20h18M6 20l4-14h4l4 14M8 13h8"/>',
  protest:      '<path d="M7 21V4M7 4h10l-2 4 2 4H7"/>',
  weather:      '<path d="M7 15a4 4 0 010-8 5 5 0 019.6 1.5A3.5 3.5 0 0117 15z"/><path d="M8 18l-1 2M12 18l-1 2M16 18l-1 2"/>',
  waterlogging: '<path d="M12 3s6 7 6 11a6 6 0 01-12 0c0-4 6-11 6-11z"/>',
  vip_movement: '<path d="M12 3l2.6 5.6 6 .7-4.5 4.1 1.2 6L12 16.5 6.7 19.4l1.2-6L3.4 9.3l6-.7z"/>',
  metro_disruption: '<rect x="6" y="3" width="12" height="14" rx="3"/><path d="M6 11h12M9 17l-2 4M15 17l2 4"/>',
  train_delay:  '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  transport_strike: '<path d="M7 21V4M7 4h10l-2 4 2 4H7"/>',
  diversion:    '<path d="M6 20V10a4 4 0 014-4h8M14 2l4 4-4 4"/>',
};
function icon(name, cls = '') {
  const p = _P[name] || _P.alert;
  return `<span class="ico ${cls}"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${p}</svg></span>`;
}
function _fillIcons(root = document) {
  root.querySelectorAll('[data-icon]').forEach(el => { el.outerHTML = icon(el.dataset.icon, el.className.replace('ico','').trim()); });
}
function esc(t) { return String(t ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }
const SOURCE_LABEL = { tomtom_traffic: 'TomTom live traffic', newsapi: 'NewsAPI', rss_kolkata_desk: 'Kolkata city news', rss_news: 'Google News', weather: 'Weather' };
function sourceLabel(s) { return SOURCE_LABEL[s] || (s || '').replace(/_/g, ' '); }
const EMPTY_HTML = `
  <div class="empty-state">
    <div class="empty-ico">${icon('route', 'ico-lg')}</div>
    <p class="empty-title">Plan a trip</p>
    <p>Choose a start and destination, then press <strong>Find routes</strong>.
       Routes are ranked by expected delay from current incident reports.</p>
  </div>`;

// ── Map init ────────────────────────────────────────────────────────────────
const map = L.map('map', { center: [22.5726, 88.3639], zoom: 13, zoomControl: false });
L.control.zoom({ position: 'bottomleft' }).addTo(map);
const BASE_MAPS = {
  'Muted': L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
    attribution: '© OpenStreetMap', maxZoom: 19, className: 'basemap-muted' }),
  'Standard': L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
    attribution: '© OpenStreetMap', maxZoom: 19 }),
};
BASE_MAPS.Muted.addTo(map);
L.control.layers(BASE_MAPS, null, { position: 'bottomleft' }).addTo(map);

// Panes so transit always sits above the base map and below routes/markers
map.createPane('transit');  map.getPane('transit').style.zIndex = 380;
map.createPane('stations'); map.getPane('stations').style.zIndex = 390;

function busStopIcon(size = 12) {
  return L.divIcon({ className: '', iconSize: [size, size], iconAnchor: [size / 2, size / 2],
    html: `<div class="bus-stop" style="width:${size}px;height:${size}px"></div>` });
}

// ── Constants ────────────────────────────────────────────────────────────────
const ROUTE_PALETTE = ['#1a73e8', '#ea4335', '#fbbc04', '#34a853', '#9c27b0'];
const RISK_COLOR = {
  CLEAR: '#34a853', LOW: '#34a853',
  MODERATE: '#e37400', HIGH: '#c5221f', CRITICAL: '#7c4dff'
};
const MODE_COLOR = {
  drive: '#1a73e8', walk: '#34a853', bike: '#e37400', metro: '#7c4dff', bus: '#FF5722'
};
const MODE_LABEL = {
  drive: 'Drive', walk: 'Walk', bike: 'Bike', metro: 'Metro', bus: 'Bus'
};

// Disruption zone colors by severity
const ZONE_COLOR = {
  high:   { fill: '#c5221f', stroke: '#8b0000' },
  medium: { fill: '#e37400', stroke: '#b35900' },
  low:    { fill: '#fbbc04', stroke: '#c49800' },
};
const ZONE_RADIUS = { high: 420, medium: 320, low: 220 };  // metres

// ── State ────────────────────────────────────────────────────────────────────
let routeLayers     = [];
let pinLayers       = [];
let markerLayers    = [];
let zoneLayers      = [];   // disruption area zones
let overlayLayers   = [];   // metro line/station overlay
let busOverlayLayers = [];  // bus stop markers + route polylines
let currentRoutes   = [];
let activeIdx       = 0;
let currentMode     = 'drive';
let currentComboMode = '';
let selectedModes   = new Set(['drive']);  // multi-select state
let disruptionsLoaded   = false;
let lastDisruptionData  = null;
let _busNetwork         = null;  // cached {routes, stops} from /api/bus-network

// ── Mode selector (multi-select chips) ───────────────────────────────────────

// Backend constraints (routing/multimodal.py):
//  1 mode  — any single mode
//  2 modes — metro + walk/bike/drive  |  walk + bus  |  bike + bus
//  3 modes — only {walk, metro, drive}
//  4+ modes — not supported
function _validateModes(modes) {
  const s = new Set(modes);
  if (s.size === 1) return null;
  if (s.size === 2) {
    if (s.has('metro')) return null;                          // metro + anything
    if (s.has('walk') && s.has('bus')) return null;          // walk + bus ok
    if (s.has('bike') && s.has('bus')) return null;          // bike + bus ok
    if (s.has('bus')) return 'Bus can only be combined with Walk or Bike';
    return 'Two-mode combos must include Metro, or use Walk/Bike + Bus';
  }
  if (s.size === 3) {
    if (s.has('metro') && s.has('walk') && s.has('drive')) return null;
    return 'Three-mode combo only supports Walk + Metro + Drive';
  }
  return 'Maximum 3 modes can be combined';
}

// Briefly shake the rejected chip and show a toast
function _flashChipError(mode, msg) {
  const btn = document.querySelector(`.mode-chip[data-mode="${mode}"]`);
  if (btn) {
    btn.classList.add('chip-error');
    setTimeout(() => btn.classList.remove('chip-error'), 700);
  }
  toast(msg);
}

function toggleMode(mode) {
  const wasBus = selectedModes.has('bus');

  // ── Pure toggle: clicking an active chip always deselects it ─────────────
  if (selectedModes.has(mode)) {
    selectedModes.delete(mode);

    // Sync visuals and state
    document.querySelectorAll('.mode-chip').forEach(btn => {
      btn.classList.toggle('active', selectedModes.has(btn.dataset.mode));
    });
    _resolveModeState();

    // Bus overlay cleanup if bus was removed
    if (!selectedModes.has('bus') && wasBus) {
      clearBusOverlay();
      document.getElementById('bus-legend').style.display = 'none';
      document.getElementById('map-legend').style.display = '';
      document.getElementById('panel').innerHTML = EMPTY_HTML;
    }

    _syncPlaceholders(_resolveDisplayMode());
    _updateModeHint();
    syncTransitOverlays();
    return;
  }

  // ── Adding a new mode ─────────────────────────────────────────────────────

  // Bus can only be combined with walk or bike.
  if (mode === 'bus') {
    if (selectedModes.size === 1 && (selectedModes.has('walk') || selectedModes.has('bike'))) {
      selectedModes.add('bus');   // walk+bus or bike+bus — valid
    } else {
      selectedModes.clear();
      selectedModes.add('bus');   // replace everything with pure bus
    }
  } else {
    // Work on a copy so a rejected combination leaves the state untouched.
    const next = new Set(selectedModes);
    // Adding walk or bike while bus is active: keep bus (valid combo)
    // Adding anything else while bus is active: drop bus first
    if (next.has('bus') && mode !== 'walk' && mode !== 'bike') next.delete('bus');
    // If bus+walk/bike already selected and user adds a third: drop bus
    if (next.has('bus') && next.size >= 2) next.delete('bus');
    // Switching away from bus (e.g. walk+bus -> drive) starts a fresh selection
    if (selectedModes.has('bus') && !next.has('bus') && mode !== 'walk' && mode !== 'bike') next.clear();

    const err = _validateModes([...next, mode]);
    if (err) {
      _flashChipError(mode, err);
      return;
    }
    next.add(mode);
    selectedModes.clear();
    next.forEach(m => selectedModes.add(m));
  }

  // Sync chip visuals
  document.querySelectorAll('.mode-chip').forEach(btn => {
    btn.classList.toggle('active', selectedModes.has(btn.dataset.mode));
  });

  _resolveModeState();

  // Bus overlay side-effects
  const nowBus       = selectedModes.has('bus');
  const nowFeederBus = nowBus && (selectedModes.has('walk') || selectedModes.has('bike'));
  if (nowBus && !wasBus) {
    if (!nowFeederBus) {
      loadBusOverlay();
      document.getElementById('bus-legend').style.display  = '';
      document.getElementById('map-legend').style.display  = 'none';
    }
  } else if (!nowBus && wasBus) {
    clearBusOverlay();
    document.getElementById('bus-legend').style.display  = 'none';
    document.getElementById('map-legend').style.display  = '';
    document.getElementById('panel').innerHTML = EMPTY_HTML;
  }
  syncTransitOverlays();

  _syncPlaceholders(_resolveDisplayMode());
  _updateModeHint();
}

// Derive currentMode and currentComboMode from selectedModes set
function _resolveModeState() {
  const modes = [...selectedModes];

  if (modes.length === 0) {
    currentMode      = '';
    currentComboMode = '';
  } else if (modes.length === 1) {
    currentMode      = modes[0];
    currentComboMode = '';
  } else {
    if (modes.includes('metro')) {
      currentMode = 'metro';
      const others = modes.filter(m => m !== 'metro').sort();
      currentComboMode = ['metro', ...others].join('+');
    } else {
      const priority = ['drive', 'bike', 'walk'];
      currentMode = priority.find(m => modes.includes(m)) || modes[0];
      currentComboMode = modes.sort().join('+');
    }
  }
}

// Returns the display mode string for placeholders / labels
function _resolveDisplayMode() {
  if (currentComboMode) return currentComboMode;
  return currentMode;
}

// Update the hint line below the chips
function _updateModeHint() {
  const hint = document.getElementById('mode-hint');
  if (!hint) return;
  const modes = [...selectedModes];
  const labels = { drive: 'Drive', walk: 'Walk', bike: 'Bike', metro: 'Metro', bus: 'Bus' };
  if (modes.length === 0) {
    hint.textContent = 'Select a transport mode';
    hint.classList.remove('multimodal');
    hint.style.color = '#c5221f';   // red hint — nothing selected
  } else if (modes.length === 1) {
    hint.textContent = `Mode: ${labels[modes[0]] || modes[0]}`;
    hint.classList.remove('multimodal');
    hint.style.color = '';
  } else {
    hint.textContent = `Multimodal: ${modes.map(m => labels[m] || m).join(' + ')}`;
    hint.classList.add('multimodal');
    hint.style.color = '';
  }
}

// ── Load locations ───────────────────────────────────────────────────────────
let _allLocations  = [];   // {id, name, desc}
let _metroStations = [];   // {id, name, desc, line, color}
let _busStops      = [];   // {id, name, desc, lat, lon}

// Current confirmed values (what was actually selected, not just typed)
let _srcValue = '';
let _dstValue = '';

async function loadLocations() {
  try {
    const data = await (await fetch('/api/locations')).json();
    _allLocations  = data.locations      || [];
    _metroStations = data.metro_stations || [];
    _busStops      = data.bus_stops      || [];
    _syncPlaceholders(currentMode);
  } catch(e) {
    toast('Could not load locations — is the server running?');
    toast('Unable to load locations');
  }
}

function _syncPlaceholders(mode) {
  const modes = [...selectedModes];
  let hint;
  if (modes.includes('bus')) {
    hint = 'bus stop or locality';
  } else if (modes.includes('metro') && modes.length > 1) {
    hint = 'locality or metro station';
  } else if (modes.length === 1 && modes[0] === 'metro') {
    hint = 'metro station';
  } else {
    hint = 'location';
  }
  document.getElementById('src-input').placeholder = `Source ${hint}`;
  document.getElementById('dst-input').placeholder = `Destination ${hint}`;
}

// Build the flat option list for a given mode
function _buildOptions(mode) {
  const opts = [];
  const modes  = [...selectedModes];
  const isBus   = modes.includes('bus');
  const isMetro = modes.includes('metro');
  const isCombo = isMetro && modes.length > 1;
  const pureMetro = isMetro && modes.length === 1;

  if (!pureMetro) {
    // Localities group
    const localityLabel = isBus
      ? 'Kolkata localities & bus stops'
      : isCombo
        ? 'Kolkata localities & metro stations'
        : 'Kolkata localities';
    opts.push({ _group: localityLabel });
    _allLocations.forEach(l => opts.push({ name: l.name, desc: l.desc, type: 'locality' }));
  }

  // Bus stops — only shown in bus mode
  if (isBus && _busStops.length) {
    opts.push({ _group: 'Bus stops' });
    _busStops.forEach(s => opts.push({
      name:  s.name,
      desc:  s.desc || 'Bus stop',
      type:  'bus',
      color: '#FF5722',
    }));
  }

  // Metro stations grouped by line — shown for metro / combo modes
  if (!isBus) {
    const LINE_META = {
      blue:   { label: 'Blue line (North-South)',              color: '#2196F3' },
      green:  { label: 'Green line (East-West)',               color: '#4CAF50' },
      purple: { label: 'Purple line (Joka-Majerhat)',          color: '#9C27B0' },
      orange: { label: 'Orange line (Kavi Subhash-Beleghata)', color: '#FF9800' },
      yellow: { label: 'Yellow line (Noapara-Jai Hind)',       color: '#FFC107' },
    };
    const lineOrder = ['blue', 'green', 'purple', 'orange', 'yellow'];

    lineOrder.forEach(line => {
      const stns = _metroStations.filter(s => s.line === line);
      if (!stns.length) return;
      opts.push({ _group: LINE_META[line]?.label || line });
      stns.forEach(s => opts.push({
        name:  s.name,
        desc:  s.desc,
        type:  'metro',
        line:  s.line,
        color: s.color || LINE_META[line]?.color || '#888',
      }));
    });
  }

  return opts;
}

// Render the dropdown list, optionally filtered by query
function _renderDropdown(which, query) {
  const dd   = document.getElementById(`${which}-dropdown`);
  // For combo modes use the full combo mode so
  // _buildOptions knows to include both localities AND metro stations.
  const mode = currentComboMode || currentMode;
  const opts = _buildOptions(mode);
  const q    = (query || '').toLowerCase().trim();

  dd.innerHTML = '';

  // Show loading state if data hasn't arrived yet
  if (_allLocations.length === 0 && _metroStations.length === 0) {
    const loading = document.createElement('div');
    loading.className = 'loc-opt';
    loading.style.color = '#9aa0a6';
    loading.innerHTML = '<span>Loading locations…</span>';
    dd.appendChild(loading);
    return;
  }

  let anyResult = false;
  let pendingGroup = null;

  opts.forEach(opt => {
    if (opt._group) {
      pendingGroup = opt._group;
      return;
    }
    if (q && !opt.name.toLowerCase().includes(q)) return;

    // Flush the group header if this is the first item in the group
    if (pendingGroup) {
      const hdr = document.createElement('div');
      hdr.className = 'loc-grp-label';
      hdr.textContent = pendingGroup;
      dd.appendChild(hdr);
      pendingGroup = null;
    }

    anyResult = true;
    const row = document.createElement('div');
    row.className = 'loc-opt';
    row.dataset.value = opt.name;

    if (opt.type === 'metro') {
      row.innerHTML = `
        <span class="loc-opt-dot" style="background:${opt.color}"></span>
        <span>${opt.name}</span>`;
    } else if (opt.type === 'bus') {
      row.innerHTML = `
        <span class="loc-opt-dot" style="background:#FF5722"></span>
        <span>${opt.name}</span>`;
    } else {
      row.innerHTML = `
        <span class="loc-opt-pin">${icon('pin')}</span>
        <span>${opt.name}</span>`;
    }

    row.addEventListener('mousedown', (e) => {
      e.preventDefault();   // prevent blur firing before click
      selectOption(which, opt.name);
    });

    dd.appendChild(row);
  });

  if (!anyResult) {
    const empty = document.createElement('div');
    empty.className = 'loc-opt';
    empty.style.color = '#9aa0a6';
    empty.textContent = q ? `No matches for "${q}"` : 'No locations available';
    dd.appendChild(empty);
  }
}

function openDropdown(which) {
  const input = document.getElementById(`${which}-input`);
  const dd    = document.getElementById(`${which}-dropdown`);

  // Position the fixed dropdown under the input
  const rect = input.getBoundingClientRect();
  dd.style.top   = (rect.bottom + 6) + 'px';
  dd.style.left  = rect.left + 'px';
  dd.style.width = Math.max(rect.width + 28, 340) + 'px';  // a bit wider than input

  _renderDropdown(which, input.value);
  dd.classList.add('open');
}

function closeDropdown(which, delay = 0) {
  setTimeout(() => {
    const dd = document.getElementById(`${which}-dropdown`);
    dd.classList.remove('open');
    // If input text doesn't match a confirmed value, revert it
    const input = document.getElementById(`${which}-input`);
    const val   = which === 'src' ? _srcValue : _dstValue;
    if (input.value.trim() !== val) input.value = val;
  }, delay);
}

function filterDropdown(which) {
  const input = document.getElementById(`${which}-input`);
  const dd    = document.getElementById(`${which}-dropdown`);

  // Reposition in case the topbar shifted
  const rect = input.getBoundingClientRect();
  dd.style.top   = (rect.bottom + 6) + 'px';
  dd.style.left  = rect.left + 'px';
  dd.style.width = Math.max(rect.width + 28, 340) + 'px';

  _renderDropdown(which, input.value);
  dd.classList.add('open');
  // Clear the confirmed value while typing
  if (which === 'src') _srcValue = '';
  else _dstValue = '';
}

function selectOption(which, name) {
  document.getElementById(`${which}-input`).value = name;
  document.getElementById(`${which}-dropdown`).classList.remove('open');
  if (which === 'src') _srcValue = name;
  else _dstValue = name;
}

function swapLocations() {
  const tmp = _srcValue;
  _srcValue = _dstValue;
  _dstValue = tmp;
  document.getElementById('src-input').value = _srcValue;
  document.getElementById('dst-input').value = _dstValue;
}

// ── Metro overlay ────────────────────────────────────────────────────────────
let _metroData = null;
async function loadMetroOverlay() {
  try {
    if (!_metroData) _metroData = await (await fetch('/api/metro-overlay')).json();
    syncTransitOverlays();
  } catch (e) {
    /* metro overlay is optional */
  }
}

// One place decides which transit layer is on the map:
// bus selected -> bus network only; otherwise -> metro lines.
function syncTransitOverlays() {
  const busMode = selectedModes.has('bus');
  const wantMetro = !busMode;
  if (wantMetro && !overlayLayers.length && _metroData) drawMetroOverlay(_metroData);
  if (!wantMetro && overlayLayers.length) clearOverlay();
  document.getElementById('map-legend').style.display = wantMetro ? '' : 'none';
  document.getElementById('bus-legend').style.display = (busMode && busOverlayLayers.length) ? '' : 'none';
}

function drawMetroOverlay(geojson) {
  clearOverlay();
  geojson.features.forEach(f => {
    if (f.geometry.type === 'LineString') {
      const color = f.properties.color || '#9c27b0';
      const casing = L.geoJSON(f, { pane: 'transit', interactive: false,
        style: { color: '#ffffff', weight: 9, opacity: 0.95, lineCap: 'round', lineJoin: 'round' }
      }).addTo(map);
      const layer = L.geoJSON(f, { pane: 'transit',
        style: { color, weight: 5, opacity: 1, lineCap: 'round', lineJoin: 'round' }
      }).addTo(map);
      layer.bindTooltip(f.properties.name, { sticky: true });
      overlayLayers.push(casing, layer);
    } else if (f.geometry.type === 'Point') {
      const [lon, lat] = f.geometry.coordinates;
      const color = f.properties.color || '#9c27b0';
      const mk = L.circleMarker([lat, lon], { pane: 'stations',
        radius: 5, color, weight: 3,
        fillColor: '#ffffff', fillOpacity: 1,
      }).addTo(map);
      mk.bindTooltip(f.properties.name, { direction: 'top', offset: [0, -6] });

      // Click station → fetch next trains
      const stnName = f.properties.name;
      const lineName = f.properties.line;
      mk.bindPopup(`<div style="min-width:200px">
        <div style="display:flex;align-items:center;gap:6px;margin-bottom:6px">
          <div style="background:${color};width:10px;height:10px;border-radius:50%"></div>
          <b style="font-size:13px">${stnName}</b>
        </div>
        <div style="font-size:11px;color:${color};font-weight:600;margin-bottom:8px">
          ${lineName.charAt(0).toUpperCase() + lineName.slice(1)} Line
        </div>
        <div id="nt_${stnName.replace(/\s+/g,'_')}" style="font-size:12px;color:#555">
          <div style="display:flex;align-items:center;gap:6px;color:#9aa0a6">
            <div class="spinner" style="width:12px;height:12px;border-width:2px"></div>
            Loading next trains…
          </div>
        </div></div>`);

      mk.on('popupopen', async () => {
        const divId = `nt_${stnName.replace(/\s+/g,'_')}`;
        try {
          const res  = await fetch(`/api/next-metro/${encodeURIComponent(stnName)}?n=4`);
          const div  = document.getElementById(divId);
          if (!div) return;

          if (!res.ok) {
            // 404 = no trains at this station right now
            const err = await res.json().catch(() => ({}));
            div.innerHTML = `<div style="color:#e37400;font-size:11px">${err.detail || 'No service now'}</div>`;
            return;
          }

          const data = await res.json();
          if (!data.trains || data.trains.length === 0) {
            div.innerHTML = '<div style="color:#e37400;font-size:11px">No trains running now</div>';
            return;
          }

          // Group by line+direction for cleaner display
          const rows = data.trains.slice(0, 4).map(t => {
            const away = t.minutes_away === 0
              ? '<span style="color:#34a853;font-weight:700">Now</span>'
              : `<span style="font-weight:700">${t.minutes_away} min</span>`;
            const dir  = t.direction === 'a_to_b' ? '→' : '←';
            return `
            <div style="display:flex;align-items:center;gap:6px;margin:4px 0;font-size:12px">
              <span style="background:${t.color};color:#fff;border-radius:4px;padding:1px 5px;
                font-size:10px;font-weight:700;min-width:16px;text-align:center">
                ${t.line.charAt(0).toUpperCase()}
              </span>
              <span style="flex:1;color:#202124">${dir} ${t.terminus}</span>
              <span style="color:#5f6368">${t.departure_time}</span>
              ${away}
            </div>`;
          }).join('');

          div.innerHTML = `
            <div style="color:#80868b;font-size:10px;margin-bottom:4px">
              Next trains · ${data.queried_at}
            </div>
            ${rows}`;
        } catch (e) {
          const div = document.getElementById(divId);
          if (div) div.innerHTML = '<i style="color:#9aa0a6">Could not load</i>';
        }
      });

      overlayLayers.push(mk);
    }
  });
}

function clearOverlay() {
  overlayLayers.forEach(l => map.removeLayer(l));
  overlayLayers = [];
}

// ── Bus overlay ──────────────────────────────────────────────────────────────
function clearBusOverlay() {
  busOverlayLayers.forEach(l => map.removeLayer(l));
  busOverlayLayers = [];
}

async function loadBusOverlay() {
  // Show the panel directory immediately (skeleton while loading)
  renderBusNetworkPanel(null);

  // Use cached data if available
  if (_busNetwork) {
    drawBusOverlay(_busNetwork);
    renderBusNetworkPanel(_busNetwork);
    syncTransitOverlays();
    return;
  }

  try {
    const data = await (await fetch('/api/bus-network')).json();
    _busNetwork = data;
    if (!selectedModes.has('bus')) return;   // user switched away while loading
    drawBusOverlay(data);
    renderBusNetworkPanel(data);
    syncTransitOverlays();
  } catch (e) {
    /* bus overlay is optional */
    renderBusNetworkPanel({ routes: [], stops: [], error: true });
  }
}

// Route-type colour palette for bus lines on the map
const BUS_TYPE_COLOR = {
  // Chosen to avoid the metro line colours (blue, green, purple, orange, yellow)
  'AC':         '#0f766e',   // teal
  'Government': '#334155',   // slate
  'Non-AC':     '#b45309',   // brown
  'Mini':       '#db2777',   // pink
};

function drawBusOverlay(data) {
  clearBusOverlay();

  const routes = data.routes || [];
  const stops  = data.stops  || [];

  // ── Draw route polylines (thin, semi-transparent, colour by type) ──────────
  routes.forEach(route => {
    if (!route.coords || route.coords.length < 2) return;
    const color = BUS_TYPE_COLOR[route.route_type] || '#FF5722';
    // coords are [lon, lat] — L.geoJSON expects [lat, lon], convert
    const latlngs = route.coords.map(([lon, lat]) => [lat, lon]);
    busOverlayLayers.push(L.polyline(latlngs, { pane: 'transit', interactive: false,
      color: '#ffffff', weight: 7, opacity: 0.9, lineCap: 'round' }).addTo(map));
    const line = L.polyline(latlngs, { pane: 'transit',
      color,
      weight:    4,
      opacity:   0.9,
      dashArray: '8 6',
      lineCap:   'round',
    }).addTo(map);
    line.bindTooltip(
      `<b>${route.route_name}</b><br>${route.num_stops} stops`,
      { sticky: true }
    );
    busOverlayLayers.push(line);
  });

  // ── Draw stop circle-markers (small orange dots with popup) ───────────────
  stops.forEach(stop => {
    const mk = L.marker([stop.lat, stop.lon], { pane: 'stations', icon: busStopIcon(12) }).addTo(map);
    mk.bindTooltip(stop.name, { direction: 'top', offset: [0, -6] });

    // Find which routes serve this stop for the popup
    const servingRoutes = routes
      .filter(r => r.stops.some(s => s.stop_id === stop.stop_id))
      .map(r => `<div style="font-size:11px;color:#555;margin-top:2px">
          <span style="background:${BUS_TYPE_COLOR[r.route_type] || '#FF5722'}22;
            color:${BUS_TYPE_COLOR[r.route_type] || '#FF5722'};
            border-radius:4px;padding:1px 5px;font-size:10px;font-weight:600">
            ${r.route_type}
          </span>
          ${r.route_name}
        </div>`)
      .join('');

    mk.bindPopup(`
      <div style="min-width:180px">
        <div style="display:flex;align-items:center;gap:6px;margin-bottom:6px">
          <div style="background:#FF5722;width:10px;height:10px;border-radius:50%"></div>
          <b style="font-size:13px">${stop.name}</b>
        </div>
        <div style="font-size:10px;color:#9aa0a6;margin-bottom:4px">Bus Stop</div>
        ${servingRoutes || '<div style="font-size:11px;color:#9aa0a6">No route data</div>'}
      </div>`);

    busOverlayLayers.push(mk);
  });
}

// ── Bus network panel (shown when bus mode is active but no route searched yet)
function renderBusNetworkPanel(data) {
  const panel = document.getElementById('panel');

  if (!data) {
    // Loading skeleton
    panel.innerHTML = `
      <div class="sec-lbl">Bus network</div>
      <div class="loading-row">
        <div class="spinner"></div>
        <span>Loading bus routes &amp; stops…</span>
      </div>`;
    return;
  }

  if (data.error || !data.routes) {
    panel.innerHTML = `
      <div class="sec-lbl">Bus network</div>
      <div class="empty-state"><div class="empty-ico">${icon('alert','ico-lg')}</div>
        <p>Could not load bus network data.</p></div>`;
    return;
  }

  const routes = data.routes || [];
  const stops  = data.stops  || [];

  // Type colour helper
  const typeColor  = t => BUS_TYPE_COLOR[t] || '#FF5722';
  const typeBadge  = t => `
    <span style="background:${typeColor(t)}22;color:${typeColor(t)};
      border:1px solid ${typeColor(t)}44;
      border-radius:5px;padding:1px 6px;font-size:10px;font-weight:600">
      ${t || '—'}
    </span>`;

  let html = `
  <div class="sec-lbl">Kolkata bus network</div>
  <div style="font-size:11px;color:#9aa0a6;padding:0 12px 10px">
    ${routes.length} routes · ${stops.length} stops — tap a route to see stops
  </div>`;

  routes.forEach((route, ri) => {
    const color     = typeColor(route.route_type);
    const stopNames = route.stops.map(s => s.name).join(' → ');
    const firstStop = route.stops[0]?.name  || '?';
    const lastStop  = route.stops[route.stops.length - 1]?.name || '?';
    const detailId  = `bus-route-${ri}`;

    html += `
    <div class="route-card" style="cursor:pointer" onclick="toggleBusRouteDetail('${detailId}', ${ri})">
      <div class="rc-top">
        <div class="rc-num" style="background:${color};color:#fff;font-size:10px;min-width:28px">${icon('bus')}</div>
        <div class="rc-title">
          <div class="rc-label" style="font-size:12px">${route.route_name}</div>
          <div class="rc-subtitle">${firstStop} → ${lastStop}</div>
        </div>
        ${typeBadge(route.route_type)}
      </div>
      <div class="rc-stats">
        <div class="stat-chip">${route.num_stops}<span class="lbl"> stops</span></div>
      </div>

      <!-- Expandable stop list -->
      <div id="${detailId}" style="display:none;margin-top:6px">
        <div class="expand-sec">All Stops</div>
        <div class="road-node-list">`;

    route.stops.forEach((stop, si) => {
      const isFirst = si === 0;
      const isLast  = si === route.stops.length - 1;
      const dot     = isFirst ? 'node-dot-start' : isLast ? 'node-dot-end' : 'node-dot-mid';
      html += `
          <div class="road-node-row">
            <div class="node-track">
              <div class="node-dot ${dot}" style="${isFirst||isLast ? `background:${color}` : ''}"></div>
              ${!isLast ? `<div class="node-line" style="background:${color}44"></div>` : ''}
            </div>
            <div class="node-label">
              ${isFirst ? '<b>' : ''}${stop.name}${isFirst ? '</b>' : ''}
              ${isFirst ? `<span style="font-size:10px;color:${color};font-weight:600;margin-left:4px">Start</span>` : ''}
              ${isLast  ? `<span style="font-size:10px;color:${color};font-weight:600;margin-left:4px">End</span>`   : ''}
            </div>
          </div>`;
    });

    html += `
        </div>
      </div>
    </div>`;
  });

  panel.innerHTML = html;
}

// Draw only stop markers (no route polylines) — used after a route search
// so stops remain visible alongside the computed route line.
function drawBusStopsOnly(stops) {
  clearBusOverlay();
  if (!stops || !_busNetwork) return;
  const routes = _busNetwork.routes || [];
  stops.forEach(stop => {
    const mk = L.marker([stop.lat, stop.lon], { pane: 'stations', icon: busStopIcon(10) }).addTo(map);
    const servingRoutes = routes
      .filter(r => r.stops.some(s => s.stop_id === stop.stop_id))
      .map(r => `<div style="font-size:11px;color:#555;margin-top:2px">
        <span style="background:${(BUS_TYPE_COLOR[r.route_type]||'#FF5722')}22;
          color:${BUS_TYPE_COLOR[r.route_type]||'#FF5722'};
          border-radius:4px;padding:1px 5px;font-size:10px;font-weight:600">${r.route_type}</span>
        ${r.route_name}</div>`)
      .join('');
    mk.bindPopup(`<div style="min-width:160px">
      <b style="font-size:12px">${stop.name}</b>
      <div style="font-size:10px;color:#9aa0a6;margin:2px 0 4px">Bus Stop</div>
      ${servingRoutes || '<div style="font-size:11px;color:#9aa0a6">No route data</div>'}
    </div>`);
    busOverlayLayers.push(mk);
  });
}

function toggleBusRouteDetail(id, routeIdx) {  const el = document.getElementById(id);
  if (!el) return;
  const isOpen = el.style.display !== 'none';
  el.style.display = isOpen ? 'none' : 'block';

  // Pan map to highlight this route's polyline
  if (!isOpen && _busNetwork && busOverlayLayers.length) {
    const route = _busNetwork.routes[routeIdx];
    if (route && route.coords && route.coords.length > 1) {
      const latlngs = route.coords.map(([lon, lat]) => [lat, lon]);
      const bounds  = L.latLngBounds(latlngs);
      map.fitBounds(bounds, { paddingTopLeft: [380, 60], paddingBottomRight: [360, 60] });
    }
  }
}

// ── Main entry ───────────────────────────────────────────────────────────────
async function go() {
  const src = _srcValue.trim();
  const dst = _dstValue.trim();
  if (!src || !dst) { toast('Select source and destination'); return; }
  if (src === dst)  { toast('Source and destination cannot be the same'); return; }
  if (selectedModes.size === 0) { toast('Select at least one transport mode'); return; }

  setBtn(true, 'Finding routes…');
  showTab('routes');
  setStatus(`Computing ${currentMode} routes…`);
  clearMap();
  disruptionsLoaded  = false;
  lastDisruptionData = null;

  renderLoading(src, dst, currentMode);

  // ── Step 1: routes ───────────────────────────────────────────────────────
  let routeData;
  try {
    const payload = { source: src, destination: dst };
    if (currentComboMode) {
      // Multi-select: send the resolved modes array
      payload.modes = currentComboMode.split('+');
    } else {
      payload.mode = currentMode;
    }
    const res = await fetch('/api/route', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) { const e = await res.json(); throw new Error(e.detail || 'Routing failed'); }
    routeData = await res.json();
  } catch (e) {
    toast(e.message); setBtn(false, 'Find routes'); renderError(e.message); return;
  }

  currentRoutes = routeData.routes;
  activeIdx     = Math.max(0, currentRoutes.findIndex(r => r.is_best));

  drawRoutes(routeData);
  renderPanel(currentRoutes, [], false, null, src, dst);
  setBtn(false, 'Find routes');

  const isMetroCombo = selectedModes.has('metro') && selectedModes.size > 1;

  // Metro-only: no disruption analysis needed — show journey detail immediately
  if (currentMode === 'metro' && !isMetroCombo) {
    const modeStr = _getModeLabel();
    setStatus(`${src} → ${dst} · ${modeStr} route`);
    return;
  }

  // Bus (pure, walk+bus, bike+bus): no disruption analysis — routes are stop-based
  if (currentMode === 'bus' || currentComboMode === 'bus+walk' || currentComboMode === 'bike+bus' || currentComboMode === 'bus+bike') {
    setStatus(`${src} → ${dst} · ${_getModeLabel()} route`);
    renderPanel(currentRoutes, [], true, null, src, dst);
    // Restore stop markers so user can see nearby stops alongside their route
    if (_busNetwork) drawBusStopsOnly(_busNetwork.stops);
    return;
  }

  // ── Step 2: disruptions (drive/walk/bike or metro+walk/bike) ───────────
  setStatus('Fetching disruptions…');
  try {
    const res = await fetch('/api/disruptions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        source: src, destination: dst,
        mode: currentComboMode || currentMode,
        road_names: routeData.all_road_names || [],
        routes:     routeData.routes,
      }),
    });
    if (!res.ok) { const e = await res.json(); throw new Error(e.detail || 'Disruption fetch failed'); }
    const data = await res.json();

    currentRoutes      = data.routes || currentRoutes;
    lastDisruptionData = data;
    disruptionsLoaded  = true;
    _applyPreference();
    activeIdx          = Math.max(0, currentRoutes.findIndex(r => r.is_best));
    if (data.data) _setFreshness(data.data);

    updateRouteColors(currentRoutes);
    drawMarkers(data.markers || []);
    renderPanel(currentRoutes, data.markers || [], true, data.city_weather, src, dst);
    setStatus(`${src} → ${dst} · ${data.recent_events || 0} incident${data.recent_events === 1 ? '' : 's'} considered`);
  } catch (e) {
    toast('Disruption analysis failed: ' + e.message);
    setStatus(`${src} → ${dst} · Routes shown`);
  }
}

// ── Map drawing ──────────────────────────────────────────────────────────────
function drawRoutes(data) {
  // Clear only route/pin layers — keep overlay
  routeLayers.forEach(l => map.removeLayer(l));
  pinLayers.forEach(l => map.removeLayer(l));
  markerLayers.forEach(l => map.removeLayer(l));
  routeLayers = []; pinLayers = []; markerLayers = [];

  const mode = data.mode || currentMode;

  data.routes.forEach((route, i) => {
    const isActive = i === activeIdx;
    const baseColor = route.risk_color || MODE_COLOR[mode] || ROUTE_PALETTE[i % 5];
    const w    = isActive ? 7 : 4;
    const op   = isActive ? 1 : 0.45;

    // Multi-segment GeoJSON (metro+feeder): each feature has its own colour
    const hasSegmentColors = route.geojson &&
      route.geojson.features &&
      route.geojson.features.some(f => f.properties && f.properties.color);

    let layer;
    if (hasSegmentColors) {
      // Render each feature with its own segment colour
      const featureGroup = L.featureGroup();
      route.geojson.features.forEach(f => {
        const segColor = f.properties.color || baseColor;
        const segDash  = f.properties.segment === 'metro' ? null : (isActive ? '6 4' : '8 5');
        const segW     = f.properties.segment === 'metro' ? w + 1 : w - 1;
        const segOp    = isActive ? 1 : 0.45;
        const segLayer = L.geoJSON(f, {
          style: { color: segColor, weight: segW, opacity: segOp,
                   dashArray: segDash, lineJoin: 'round', lineCap: 'round' }
        });
        featureGroup.addLayer(segLayer);
      });
      featureGroup.addTo(map);
      featureGroup.on('click', () => selectRoute(i));
      featureGroup.bindTooltip(
        `<b>${route.label}</b><br>${route.distance_km} km · ${route.travel_time_min} min`,
        { sticky: true }
      );
      layer = featureGroup;
    } else {
      // Standard single-colour route
      const dash = (mode === 'metro') ? '6 4' : (isActive ? null : '8 5');
      layer = L.geoJSON(route.geojson, {
        style: { color: baseColor, weight: w, opacity: op,
                 dashArray: dash, lineJoin: 'round', lineCap: 'round' }
      }).addTo(map);
      layer.on('click', () => selectRoute(i));
      layer.bindTooltip(
        `<b>${route.label}</b><br>${route.distance_km} km · ${route.travel_time_min} min`,
        { sticky: true }
      );
    }

    routeLayers.push(layer);
  });

  const sc = data.src_coords, dc = data.dst_coords;
  if (sc) pinLayers.push(L.marker([sc[0], sc[1]], { icon: pin('#0f3d56') }).addTo(map).bindPopup(`<b>Start</b><br>${data.source}`));
  if (dc) pinLayers.push(L.marker([dc[0], dc[1]], { icon: pin('#f59e0b') }).addTo(map).bindPopup(`<b>End</b><br>${data.destination}`));

  if (routeLayers[activeIdx]) {
    // paddingTopLeft: leave room for search card (left) + some top margin
    // paddingBottomRight: leave room for route panel (right) + status bar
    map.fitBounds(routeLayers[activeIdx].getBounds(), {
      paddingTopLeft:     [380, 60],
      paddingBottomRight: [360, 60],
    });
    routeLayers[activeIdx].bringToFront();
  }
}

function updateRouteColors(routes) {
  const mode = currentComboMode || currentMode;
  routes.forEach((r, i) => {
    if (!routeLayers[i]) return;
    const isActive = i === activeIdx;
    const baseColor = r.risk_color || MODE_COLOR[currentMode] || ROUTE_PALETTE[i % 5];

    // FeatureGroup (multi-segment) — restyle each child layer
    if (routeLayers[i].eachLayer) {
      routeLayers[i].eachLayer(child => {
        if (child.setStyle) {
          const segColor = child.feature?.properties?.color || baseColor;
          child.setStyle({
            color:     segColor,
            weight:    isActive ? 7 : 4,
            opacity:   isActive ? 1 : 0.4,
            dashArray: isActive ? null : '8 5',
          });
        } else if (child.eachLayer) {
          // nested feature group
          child.eachLayer(grandchild => {
            if (grandchild.setStyle) {
              const sc = grandchild.feature?.properties?.color || baseColor;
              grandchild.setStyle({
                color:     sc,
                weight:    isActive ? 7 : 4,
                opacity:   isActive ? 1 : 0.4,
                dashArray: isActive ? null : '8 5',
              });
            }
          });
        }
      });
    } else if (routeLayers[i].setStyle) {
      routeLayers[i].setStyle({
        color:     baseColor,
        weight:    isActive ? 7 : 4,
        opacity:   isActive ? 1 : 0.4,
        dashArray: isActive ? null : '8 5',
      });
    }
    if (isActive && routeLayers[i].bringToFront) routeLayers[i].bringToFront();
  });
}

function drawMarkers(markers) {
  markerLayers.forEach(l => map.removeLayer(l));
  zoneLayers.forEach(l => map.removeLayer(l));
  markerLayers = [];
  zoneLayers   = [];

  // ── Group markers by severity for zone drawing ────────────────────────────
  const withCoords = markers.filter(m => m.lat && m.lon);

  // Draw area zones first (underneath markers)
  withCoords.forEach(m => {
    const sev   = m.severity || 'low';
    const zc    = ZONE_COLOR[sev] || ZONE_COLOR.low;
    const zr    = ZONE_RADIUS[sev] || 220;

    // Outer glow circle (large, very transparent)
    const glow = L.circle([m.lat, m.lon], {
      radius:      zr * 2.2,
      color:       zc.fill,
      weight:      0,
      fillColor:   zc.fill,
      fillOpacity: 0.06,
      interactive: false,
    }).addTo(map);
    zoneLayers.push(glow);

    // Main zone circle
    const zone = L.circle([m.lat, m.lon], {
      radius:      zr,
      color:       zc.stroke,
      weight:      1.2,
      opacity:     0.5,
      fillColor:   zc.fill,
      fillOpacity: 0.18,
      dashArray:   sev === 'high' ? null : '4 3',
    }).addTo(map);

    zone.bindTooltip(
      `<b style="color:${zc.fill}">${sev.toUpperCase()} — ${m.event_type.replace(/_/g,' ')}</b><br>` +
      `${esc(m.location)}`,
      { sticky: true, opacity: 0.95 }
    );
    zoneLayers.push(zone);
  });

  // Draw point markers on top of zones
  withCoords.forEach(m => {
    const sev  = m.severity || 'low';
    const zc   = ZONE_COLOR[sev] || ZONE_COLOR.low;
    const emoji = icon(m.event_type);

    // Pulse ring for high severity
    if (sev === 'high') {
      const pulse = L.circleMarker([m.lat, m.lon], {
        radius: 14, color: zc.fill, weight: 2,
        fillColor: 'transparent', fillOpacity: 0, opacity: 0.4,
        className: 'pulse-ring',
      }).addTo(map);
      zoneLayers.push(pulse);
    }

    // Emoji icon marker
    const mk = L.marker([m.lat, m.lon], {
      icon: L.divIcon({
        html: `<div class="um-marker" style="background:${zc.fill}">${emoji}</div>`,
        className: '',
        iconSize:   [26, 26],
        iconAnchor: [13, 13],
      }),
    }).addTo(map);

    const srcLabel = sourceLabel(m.source);
    const dur = m.duration ? ` · ${m.duration}` : '';
    const urlLink = m.tomtom_url
      ? `<br><a href="${m.tomtom_url}" target="_blank" style="font-size:10px;color:#1a73e8">View on TomTom ↗</a>`
      : '';

    mk.bindPopup(`
      <div style="min-width:180px">
        <div style="font-weight:700;color:${zc.fill};margin-bottom:4px">
          ${m.event_type.replace(/_/g,' ').toUpperCase()}
          ${m.is_future ? ' <span style="background:#e8f0fe;color:#1a73e8;padding:1px 5px;border-radius:8px;font-size:10px">Upcoming</span>' : ''}
        </div>
        <div style="font-size:12px;margin-bottom:3px"><b>${esc(m.location)}</b></div>
        <div style="font-size:12px;color:#3c4043;margin-bottom:5px">${m.reason}</div>
        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
          <span style="background:${zc.fill}22;color:${zc.fill};padding:2px 7px;border-radius:10px;font-size:10px;font-weight:600">
            ${sev.toUpperCase()}
          </span>
          <span style="font-size:10px;color:#5f6368">${m.age_label}${dur}</span>
        </div>
        <div style="font-size:10px;color:#5f6368;margin-top:4px">${srcLabel}${urlLink}</div>
      </div>
    `, { maxWidth: 260 });

    markerLayers.push(mk);
  });

  // ── Draw disruption zone legend ───────────────────────────────────────────
  _updateZoneLegend(withCoords);
}

// ── Mode label helper — builds a human-readable label from selectedModes ──────
function _getModeLabel() {
  const modes = [...selectedModes];
  const NAME = { drive: 'Drive', walk: 'Walk', bike: 'Bike', metro: 'Metro', bus: 'Bus' };
  if (modes.length === 1) return NAME[modes[0]] || modes[0];
  return modes.map(m => NAME[m] || m).join(' + ');
}

// ── Panel rendering ───────────────────────────────────────────────────────────
function renderLoading(src, dst, mode) {
  const modeLabel = _getModeLabel();
  document.getElementById('panel').innerHTML = `
    <div class="sec-lbl">${modeLabel} Routes</div>
    <div class="loading-row">
      <div class="spinner"></div>
      <span>Finding ${modeLabel.toLowerCase()} routes from <strong>${src}</strong> to <strong>${dst}</strong>…</span>
    </div>`;
}

function renderError(msg) {
  document.getElementById('panel').innerHTML = `
    <div class="empty-state"><div class="empty-ico">${icon('alert','ico-lg')}</div><p class="empty-title">Something went wrong</p><p>${esc(msg)}</p></div>`;
}

function renderPanel(routes, markers, ready, weather, src, dst) {
  const mode   = currentComboMode || currentMode;
  const mLabel = _getModeLabel();

  let html = '';
  const isPureBus   = mode === 'bus' || mode === 'bus+walk' || mode === 'walk+bus'
                    || mode === 'bike+bus' || mode === 'bus+bike';
  const isPureMetro = mode === 'metro';
  const note = (ready || isPureMetro || isPureBus)
    ? ''
    : ' <span style="font-size:10px;font-weight:400;text-transform:none;letter-spacing:0;color:#9aa0a6">— analysing…</span>';

  if (ready && lastDisruptionData && lastDisruptionData.explanation) {
    html += buildWhyBox(lastDisruptionData.explanation, routes);
  }
  html += `<div class="sec-lbl">${mLabel} routes (${routes.length})${note}</div>`;

  routes.forEach((r, i) => {
    html += buildRouteCard(r, i, ready, markers, mode);
  });

  // Weather banner — only relevant for drive/bike (not metro/walk/bus)
  if (ready && weather && (mode === 'drive' || mode === 'bike')) {
    html += buildWeatherBanner(weather);
  }

  // Disruption loading row — skip for pure metro and bus (no disruption analysis)
  if (!ready && mode !== 'metro' && mode !== 'bus') {
    html += `
    <div class="divider"></div>
    <div class="loading-row">
      <div class="spinner"></div>
      <span>Scoring routes against current incident reports…</span>
    </div>`;
  }

  document.getElementById('panel').innerHTML = html;
}

// ── Route card ───────────────────────────────────────────────────────────────
function buildRouteCard(r, i, ready, markers, mode) {
  const isActive  = i === activeIdx;
  const isBest    = !!r.is_best;
  const riskLevel = r.risk_level || '';
  const riskColor = RISK_COLOR[riskLevel] || '#80868b';
  const evtCount  = r.event_count || 0;
  const modeColor = MODE_COLOR[currentMode] || '#1a73e8';

  // Event count strip
  // Pure metro: no disruption analysis — just label it
  // Metro combos (metro+walk/bike/drive): DO run disruption analysis, show results
  // Walk: show as walking route (low relevance for disruptions)
  // Bus: no disruption analysis — label it
  let evtClass = '', evtIcon = '', evtText = '';
  const isPureMetro  = mode === 'metro';
  const isPureBus    = mode === 'bus' || mode === 'bus+walk' || mode === 'walk+bus'
                     || mode === 'bike+bus' || mode === 'bus+bike';
  const isMetroCombo = selectedModes.has('metro') && selectedModes.size > 1;
  const isFeederBus  = mode === 'walk+bus' || mode === 'bus+walk'
                     || mode === 'bike+bus' || mode === 'bus+bike';
  const feederLabel  = isFeederBus
    ? (mode.includes('bike') ? 'Bike' : 'Walk')
    : null;
  if (isPureMetro) {
    evtClass = 'ok'; evtIcon = icon('check');
    evtText  = 'Metro route';
  } else if (isFeederBus) {
    evtClass = 'ok'; evtIcon = icon('check');
    evtText  = `${feederLabel} + Bus route`;
  } else if (isPureBus) {
    evtClass = 'ok'; evtIcon = icon('check');
    evtText  = 'Bus route';
  } else if (mode === 'walk') {
    evtClass = 'ok'; evtIcon = icon('check'); evtText = 'Walking route';
  } else if (!ready) {
    evtIcon = icon('clock'); evtText = 'Analysing…';
  } else if (evtCount === 0) {
    evtClass = 'ok'; evtIcon = icon('check'); evtText = 'No disruptions';
  } else if (riskLevel === 'HIGH' || riskLevel === 'CRITICAL') {
    const specific = r.route_specific_events || 0;
    const area     = r.area_wide_events || 0;
    evtClass = 'critical'; evtIcon = icon('alert');
    evtText  = specific > 0
      ? `${specific} on route · ${area} area-wide`
      : `${evtCount} disruption${evtCount > 1 ? 's' : ''}`;
  } else {
    const specific = r.route_specific_events || 0;
    const area     = r.area_wide_events || 0;
    evtClass = 'warn'; evtIcon = icon('alert');
    evtText  = specific > 0
      ? `${specific} on route · ${area} area-wide`
      : `${evtCount} disruption${evtCount > 1 ? 's' : ''}`;
  }

  // Subtitle
  let subtitle = '';
  if ((isPureMetro || isMetroCombo) && r.segments) {
    const metro = r.segments.find(s => s.type === 'metro');
    let comboSubtitle;
    if (isMetroCombo) {
      const others = [...selectedModes].filter(m => m !== 'metro');
      comboSubtitle = 'Metro + ' + others.map(m => m.charAt(0).toUpperCase() + m.slice(1)).join(' + ');
    } else {
      comboSubtitle = 'Metro';
    }
    subtitle = metro ? `${metro.from} → ${metro.to}` : comboSubtitle;
  } else if (isFeederBus) {
    subtitle = r.src_stop && r.dst_stop
      ? `${feederLabel} to ${r.src_stop} · Bus to ${r.dst_stop}`
      : `${feederLabel} to bus stop · ride bus`;
  } else if (isPureBus) {
    subtitle = r.src_stop && r.dst_stop
      ? `${r.src_stop} → ${r.dst_stop}`
      : 'via bus stops';
  } else {
    subtitle = 'via ' + ((r.road_names || []).slice(0, 2).join(', ') || 'city roads');
  }

  const roadsText = (r.road_names || []).slice(0, 4).join(' · ') || '—';

  // Strip any legacy "Best · " prefix baked into the label — the isBest badge handles it
  const displayLabel = (r.label || '').replace(/^Best\s*[·•]\s*/i, '');

  let html = `
  <div class="route-card ${isActive ? 'active' : ''} ${isBest ? 'is-best' : ''}"
       id="rc-${i}" onclick="selectRoute(${i})">

    <div class="rc-top">
      <div class="rc-num" style="${isActive ? `background:${modeColor}` : ''}">${i + 1}</div>
      <div class="rc-title">
        <div class="rc-label">${displayLabel}</div>
        <div class="rc-subtitle">${subtitle}</div>
      </div>
      ${isBest ? `<div class="best-badge">${_pref === 'fastest' ? 'Fastest' : 'Recommended'}</div>` : ''}
      ${(ready && riskLevel && !isPureMetro && !isPureBus)
        ? `<div class="risk-pill" style="background:${riskColor}18;color:${riskColor}">${riskLevel}</div>`
        : ''}
    </div>

    ${(ready && r.bayes) ? buildTimes(r, routes_maxBad()) : ''}
    <div class="rc-stats">
      ${(ready && r.bayes) ? '' : `<div class="stat-chip">${r.travel_time_min}<span class="lbl"> min</span></div>`}
      <div class="stat-chip">${r.distance_km}<span class="lbl"> km</span></div>
      ${(ready && riskLevel && !isPureMetro && !isPureBus)
        ? `<div class="stat-chip" style="color:${riskColor}" title="Heuristic risk score">${r.risk_score || 0}<span class="lbl" style="color:${riskColor}99"> risk</span></div>`
        : ''}
      ${(isPureBus || isFeederBus) && r.num_stops != null
        ? `<div class="stat-chip">${r.num_stops}<span class="lbl"> stops</span></div>`
        : ''}
    </div>

    ${(!isPureMetro && !isPureBus) ? `<div class="rc-roads">${roadsText}</div>` : ''}
    <div class="rc-events ${evtClass}">${evtIcon} ${evtText}</div>`;

  // Expanded detail for the active card
  if (isActive) {
    if (isPureMetro || isMetroCombo) {
      html += buildMetroJourney(r);
    } else if (isFeederBus) {
      html += buildWalkBusJourney(r);
    } else if (isPureBus) {
      html += buildBusJourney(r);
    } else {
      html += buildExpandedDetail(r, ready);
    }
  }

  html += '</div>';
  return html;
}

// ── Bus journey breakdown ─────────────────────────────────────────────────────
function buildBusJourney(r) {
  const segments  = r.segments  || [];
  const busStops  = r.bus_stops || [];
  const matchingRoutes = r.matching_routes || [];

  let html = '<div class="metro-journey">';
  html += '<div class="expand-sec">Journey Breakdown</div>';

  // Matching bus route numbers badge row
  if (matchingRoutes.length) {
    const badges = matchingRoutes.slice(0, 3).map(rt =>
      `<span style="
        background:#FF572222;color:#FF5722;
        border:1px solid #FF572244;
        border-radius:6px;padding:2px 8px;
        font-size:11px;font-weight:600;
        margin-right:4px">
        ${rt.route_name}
      </span>`
    ).join('');
    html += `<div style="margin:4px 0 8px;display:flex;flex-wrap:wrap;gap:2px">${badges}</div>`;
  }

  // Stop-by-stop list
  if (segments.length) {
    const total = segments.length;
    segments.forEach((seg, i) => {
      const isFirst = seg.is_first || i === 0;
      const isLast  = seg.is_last  || i === total - 1;
      const dot     = isFirst ? 'node-dot-start' : isLast ? 'node-dot-end' : 'node-dot-mid';
      html += `
      <div class="road-node-row">
        <div class="node-track">
          <div class="node-dot ${dot}" style="${isFirst || isLast ? 'background:#FF5722' : ''}"></div>
          ${!isLast ? '<div class="node-line" style="background:#FF572244"></div>' : ''}
        </div>
        <div class="node-label">
          ${isFirst ? '<b>' : ''}${seg.name}${isFirst ? '</b>' : ''}
          ${isFirst  ? ' <span style="font-size:10px;color:#FF5722;font-weight:600">Board</span>'  : ''}
          ${isLast   ? ' <span style="font-size:10px;color:#FF5722;font-weight:600">Alight</span>' : ''}
        </div>
      </div>`;
    });
  } else if (busStops.length) {
    // Fallback: plain stop-name list
    busStops.forEach((name, i) => {
      const isFirst = i === 0, isLast = i === busStops.length - 1;
      const dot = isFirst ? 'node-dot-start' : isLast ? 'node-dot-end' : 'node-dot-mid';
      html += `
      <div class="road-node-row">
        <div class="node-track">
          <div class="node-dot ${dot}" style="${isFirst || isLast ? 'background:#FF5722' : ''}"></div>
          ${!isLast ? '<div class="node-line"></div>' : ''}
        </div>
        <div class="node-label">${name}</div>
      </div>`;
    });
  }

  // bus_note (e.g. "no direct route" fallback message)
  if (r.bus_note) {
    html += `<div class="metro-note-banner">${r.bus_note}</div>`;
  }

  html += '</div>';
  return html;
}

// ── Walk + Bus journey breakdown ──────────────────────────────────────────────
function buildWalkBusJourney(r) {
  const segments = r.segments || [];
  let html = '<div class="metro-journey">';
  html += '<div class="expand-sec">Journey Breakdown</div>';

  const SEG_ICON  = { walk: icon('walk'), bike: icon('bike'), bus: icon('bus') };
  const SEG_COLOR = { walk: '#607D8B', bike: '#e37400', bus: '#FF5722' };
  const SEG_LABEL = { walk: 'Walk', bike: 'Bike', bus: 'Ride Bus' };

  segments.forEach((seg, i) => {
    const isLast  = i === segments.length - 1;
    const icon    = SEG_ICON[seg.type]  || '▶';
    const color   = SEG_COLOR[seg.type] || '#9aa0a6';
    const label   = SEG_LABEL[seg.type] || seg.type;
    let detail = `${seg.from} → ${seg.to}`;
    if (seg.type === 'bus') {
      const stops = seg.num_stops != null ? `${seg.num_stops} stop${seg.num_stops !== 1 ? 's' : ''}` : '';
      if (stops) detail += ` · ${stops}`;
      if (seg.matching_routes && seg.matching_routes.length) {
        const badge = seg.matching_routes.slice(0, 2).map(rt =>
          `<span style="background:${color}22;color:${color};border:1px solid ${color}44;
            border-radius:5px;padding:1px 6px;font-size:10px;font-weight:600;margin-right:3px">
            ${rt.route_name}</span>`
        ).join('');
        detail += `<br><div style="margin-top:3px">${badge}</div>`;
      }
    }
    html += `
    <div class="journey-seg">
      <div class="seg-track">
        <div class="seg-icon ${seg.type}" style="background:${color}22">${icon}</div>
        ${!isLast ? `<div class="seg-connector" style="background:${color}"></div>` : ''}
      </div>
      <div class="seg-body">
        <div class="seg-title" style="color:${color}">${label}</div>
        <div class="seg-detail">${detail}</div>
        <div class="seg-time-chip">${seg.time_min} min · ${seg.distance_km} km</div>
      </div>
    </div>`;
  });

  if (r.bus_note) {
    html += `<div class="metro-note-banner">${r.bus_note}</div>`;
  }

  html += '</div>';
  return html;
}

// ── Metro journey breakdown ───────────────────────────────────────────────────
function buildMetroJourney(r) {  const segments = r.segments || [];
  if (segments.length === 0) {
    // Fallback: just show station list
    return buildExpandedDetail(r, true);
  }

  let html = '<div class="metro-journey">';
  html += '<div class="expand-sec">Journey Breakdown</div>';

  const isLast = (i) => i === segments.length - 1;

  segments.forEach((seg, i) => {
    const isMetro = seg.type === 'metro';
    const segIco = icon(isMetro ? 'metro' : (seg.type === 'bike' ? 'bike' : seg.type === 'drive' ? 'drive' : 'walk'));
    const lineClass = isMetro
      ? `<span class="metro-line-pill ${seg.line || 'blue'}">${(seg.line || 'blue').toUpperCase()} LINE</span>`
      : '';

    let detail = '';
    if (isMetro && seg.stations) {
      const stops = seg.stations;
      // "stops" = intermediate stations between board and alight (exclusive of endpoints)
      // This matches how transit apps count stops (not edges/hops).
      const midStops = stops.slice(1, -1);
      const count = seg.num_stops != null ? seg.num_stops : midStops.length;
      detail = `${stops[0]} → ${stops[stops.length - 1]} · ${count} stop${count !== 1 ? 's' : ''}`;
      if (midStops.length > 0) {
        detail += `<br><small style="color:#9aa0a6">${midStops.join(', ')}</small>`;
      }
      // Next train chip
      if (seg.next_train) {
        const nt = seg.next_train;
        const away = nt.minutes_away === 0
          ? '<span style="color:#34a853">Departing now</span>'
          : `<span style="color:#1a73e8">Boards in ${nt.minutes_away} min</span>`;
        detail += `<br><div style="margin-top:4px;font-size:11px">
          Next train <b>${nt.departure_time}</b> · ${away}
        </div>`;
      }
    } else {
      detail = `${seg.from} → ${seg.to} · ${seg.distance_km} km`;
      if (seg.cab_note) {
        detail += `<br><small style="color:#1a73e8">${seg.cab_note}</small>`;
      }
    }

    const segTypeLabel = isMetro ? 'Metro'
      : seg.type === 'bike'  ? 'Bike'
      : seg.type === 'drive' ? 'Cab / Drive'
      : 'Walk';

    html += `
    <div class="journey-seg">
      <div class="seg-track">
        <div class="seg-icon ${seg.type}">${segIco}</div>
        ${!isLast(i) ? `<div class="seg-connector ${seg.type}"></div>` : ''}
      </div>
      <div class="seg-body">
        <div class="seg-title">${segTypeLabel} ${lineClass}</div>
        <div class="seg-detail">${detail}</div>
        <div class="seg-time-chip">${seg.time_min} min · ${seg.distance_km} km</div>
      </div>
    </div>`;
  });

  // Interchange note — uses the dynamic note from the backend (e.g. "Change at Esplanade")
  if (r.interchange && r.interchange_note) {
    html += `
    <div class="metro-note-banner">
      ${icon('swap')} ${r.interchange_note}
    </div>`;
  }

  // Disruption flags from context-aware routing
  if (r.disruption_flags && r.disruption_flags.length > 0) {
    r.disruption_flags.forEach(flag => {
      html += `<div class="metro-note-banner" style="background:#fce8e6;border-color:#ea4335;color:#c5221f">
        ${icon('alert')} ${flag}
      </div>`;
    });
  }

  // Metro note
  if (r.metro_note) {
    html += `<div class="metro-note-banner">${r.metro_note}</div>`;
  }

  html += '</div>';
  return html;
}

// ── Expanded road + disruption detail ────────────────────────────────────────
function buildExpandedDetail(r, ready) {
  let html = '<div class="card-expand">';

  const allRoads = r.road_names || [];
  if (allRoads.length > 0) {
    html += `<div class="expand-sec">Road Segments (${allRoads.length})</div>`;
    html += '<div class="road-node-list">';
    allRoads.forEach((road, idx) => {
      const first = idx === 0, last = idx === allRoads.length - 1;
      const dot   = first ? 'node-dot-start' : last ? 'node-dot-end' : 'node-dot-mid';
      html += `
      <div class="road-node-row">
        <div class="node-track">
          <div class="node-dot ${dot}"></div>
          ${!last ? '<div class="node-line"></div>' : ''}
        </div>
        <div class="node-label">${road}</div>
      </div>`;
    });
    html += '</div>';
  }

  if (ready) {
    const allActive = (r.matched_events || []).filter(e => !e.is_future_event);
    const future    = (r.matched_events || []).filter(e =>  e.is_future_event);

    // Split into route-specific and area-wide
    const specific  = allActive.filter(e => e.route_specific);
    const areaWide  = allActive.filter(e => !e.route_specific);

    if (allActive.length === 0) {
      html += '<div class="expand-sec">Disruptions on this Route (0)</div>';
      html += `<div class="expand-clear">${icon('check')} No active disruptions</div>`;
    } else {
      // Route-specific disruptions
      if (specific.length > 0) {
        html += `
        <div class="expand-sec">
          On This Route
          <span class="sec-badge specific">${specific.length}</span>
        </div>`;
        specific.forEach(ev => { html += buildEventCard(ev); });
      }

      // Area-wide disruptions (collapsible)
      if (areaWide.length > 0) {
        const areaId = `area-${r.id || Math.random()}`;
        html += `
        <div class="expand-sec area-sec" onclick="toggleAreaEvents('${areaId}')">
          Area-wide (affect all routes)
          <span class="sec-badge area">${areaWide.length}</span>
          <span class="area-toggle" id="tog-${areaId}">▼</span>
        </div>
        <div id="${areaId}" class="area-events-list">`;
        areaWide.forEach(ev => { html += buildEventCard(ev, false, true); });
        html += '</div>';
      }
    }

    if (future.length > 0) {
      html += `<div class="expand-sec">Upcoming (${future.length})</div>`;
      future.forEach(ev => { html += buildEventCard(ev, true); });
    }
  } else {
    html += `
    <div class="loading-row" style="padding:8px 0 4px">
      <div class="spinner"></div>
      <span style="font-size:12px">Analysing disruptions…</span>
    </div>`;
  }

  html += '</div>';
  return html;
}

function toggleAreaEvents(id) {
  const el  = document.getElementById(id);
  const tog = document.getElementById('tog-' + id);
  if (!el) return;
  const hidden = el.style.display === 'none' || el.style.display === '';
  el.style.display   = hidden ? 'block' : 'none';
  if (tog) tog.textContent = hidden ? '▲' : '▼';
}

function buildEventCard(ev, isFuture = false, isAreaWide = false) {
  const isLive = ev.source === 'tomtom_traffic';
  const dur    = ev.impact_duration_label ? ` · ${ev.impact_duration_label}` : '';
  const src    = sourceLabel(ev.source);
  const ftag   = isFuture  ? '<span class="future-tag">Upcoming</span>' : '';
  const atag   = isAreaWide ? '<span class="area-tag">Area-wide</span>'  : '';
  const corrTag = '';
  return `
  <div class="ev-item ${ev.severity} ${isAreaWide ? 'area-wide-ev' : ''}">
    <div class="ev-head">
      <span class="ev-type" style="color:${ev.color || '#5f6368'}">${ev.event_type.replace(/_/g, ' ')}${ftag}${atag}${corrTag}</span>
      <span class="ev-age">${ev.age_label || ''}</span>
    </div>
    <div class="ev-loc">${icon('pin')} ${esc(ev.location)}</div>
    <div class="ev-reason">${ev.reason}</div>
    <div class="ev-meta">
      <span class="${isLive ? 'live' : ''}">${src}</span>
      ${dur ? `<span>${dur}</span>` : ''}
    </div>
  </div>`;
}

// ── Weather banner ────────────────────────────────────────────────────────────
function buildWeatherBanner(weather) {
  if (!weather || !weather.success) return '';
  const sev    = (weather.severity || 'unknown').toLowerCase();
  const wsi    = weather.avg_wsi != null ? weather.avg_wsi.toFixed(2) : 'N/A';
  const score  = weather.score || 0;
  const raw    = weather.raw || {};
  const temp   = raw.temp   != null ? `${raw.temp}°C` : '';
  const cond   = raw.condition || '';
  const humid  = raw.humidity  != null ? `${raw.humidity}% humidity` : '';
  const wind   = raw.wind_speed != null ? `${raw.wind_speed} m/s wind` : '';
  const rain   = raw.rain_1h > 0 ? `${raw.rain_1h} mm/h rain` : '';
  const wIcon  = icon('weather');
  const detail = [temp, cond, rain, wind, humid].filter(Boolean).join(' · ');
  return `
  <div class="divider"></div>
  <div class="weather-banner">
    <div class="weather-icon">${wIcon}</div>
    <div class="weather-body">
      <div class="weather-title">City-wide Weather · Kolkata</div>
      <div class="weather-detail">${detail || 'Conditions normal'}</div>
      <div style="display:flex;align-items:center;gap:8px;margin-top:5px;flex-wrap:wrap">
        <div class="weather-sev ${sev}">${sev.toUpperCase()}</div>
        <div style="font-size:11px;color:#5f6368">WSI ${wsi} · +${score} pts on all routes</div>
      </div>
      <div class="weather-note">City-wide — applied equally to every route</div>
    </div>
  </div>`;
}

// ── Route selection ──────────────────────────────────────────────────────────
function selectRoute(i) {
  activeIdx = i;
  updateRouteColors(currentRoutes);
  if (routeLayers[i]) {
    map.fitBounds(routeLayers[i].getBounds(), {
      paddingTopLeft:     [380, 60],
      paddingBottomRight: [360, 60],
    });
    routeLayers[i].bringToFront();
  }
  renderPanel(
    currentRoutes,
    lastDisruptionData?.markers || [],
    disruptionsLoaded,
    lastDisruptionData?.city_weather || null,
    _srcValue,
    _dstValue,
  );
}

// ── Helpers ──────────────────────────────────────────────────────────────────
function clearMap() {
  routeLayers.forEach(l => map.removeLayer(l));
  pinLayers.forEach(l => map.removeLayer(l));
  markerLayers.forEach(l => map.removeLayer(l));
  zoneLayers.forEach(l => map.removeLayer(l));
  routeLayers = []; pinLayers = []; markerLayers = []; zoneLayers = [];
  // Also clear bus stop overlay when a route search starts
  clearBusOverlay();
  // Remove zone legend
  const leg = document.getElementById('zone-legend');
  if (leg) leg.remove();
}

function pin(color) {
  return L.divIcon({
    html: `<div class="um-pin" style="background:${color}"></div>`,
    className: '', iconSize: [18, 18], iconAnchor: [9, 9],
  });
}

function setBtn(disabled, text) {
  const b = document.getElementById('btn-go');
  b.disabled = disabled; b.innerText = text;
}

function setStatus(text) {
  document.getElementById('status-l').innerText = text;
}

function toast(msg) {
  const t = document.getElementById('toast');
  t.innerText = msg; t.style.display = 'block';
  setTimeout(() => t.style.display = 'none', 3500);
}

// ── Disruption zone legend ────────────────────────────────────────────────────
function _updateZoneLegend(markers) {
  // Remove old legend
  const old = document.getElementById('zone-legend');
  if (old) old.remove();

  if (!markers || markers.length === 0) return;

  const counts = { high: 0, medium: 0, low: 0 };
  markers.forEach(m => {
    const s = m.severity || 'low';
    if (counts[s] !== undefined) counts[s]++;
  });

  const rows = Object.entries(counts)
    .filter(([, c]) => c > 0)
    .map(([sev, cnt]) => {
      const zc = ZONE_COLOR[sev] || ZONE_COLOR.low;
      return `
      <div class="zleg-row">
        <div class="zleg-swatch" style="background:${zc.fill};border:1.5px solid ${zc.stroke}"></div>
        <span>${sev.charAt(0).toUpperCase()+sev.slice(1)}</span>
        <span class="zleg-count">${cnt}</span>
      </div>`;
    }).join('');

  const leg = document.createElement('div');
  leg.id        = 'zone-legend';
  leg.className = 'zone-legend';
  leg.innerHTML = `
    <div class="zleg-title">Disruption Zones</div>
    ${rows}
    <div class="zleg-note">Radius = severity</div>
  `;
  document.body.appendChild(leg);
}

// ── Route preference (client-side re-rank on the Bayesian outputs) ──────────
let _pref = 'reliable';
function _score(r) {
  const b = r.bayes;
  if (!b) return null;
  return _pref === 'fastest' ? b.expected_time_min : (b.cvar_time_min ?? b.p95_time_min ?? b.expected_time_min);
}
function _applyPreference() {
  if (!currentRoutes.length || !currentRoutes.some(r => r.bayes)) return;
  if (!currentRoutes.some(r => '_serverBest' in r)) currentRoutes.forEach(r => { r._serverBest = !!r.is_best; });
  let best = -1, bestV = Infinity;
  currentRoutes.forEach((r, i) => { const v = _score(r); if (v != null && v < bestV) { bestV = v; best = i; } });
  if (best < 0) return;
  currentRoutes.forEach((r, i) => { r.is_best = i === best; });
}
function setPreference(p) {
  _pref = p;
  document.querySelectorAll('.pref-opt').forEach(b => b.classList.toggle('active', b.dataset.pref === p));
  if (!disruptionsLoaded) return;
  _applyPreference();
  activeIdx = Math.max(0, currentRoutes.findIndex(r => r.is_best));
  selectRoute(activeIdx);
}
function routes_maxBad() {
  return Math.max(1, ...currentRoutes.map(r => r.bayes ? (r.bayes.cvar_time_min || r.bayes.p95_time_min || 0) : 0));
}
function _fmt(m) { return m == null ? '—' : (m >= 100 ? Math.round(m) : m.toFixed(m < 10 ? 1 : 0)); }
function buildTimes(r, maxBad) {
  const b = r.bayes;
  const bad = b.cvar_time_min ?? b.p95_time_min;
  const free = b.free_flow_min ?? r.travel_time_min;
  const delay = Math.max(0, b.expected_time_min - free);
  const spread = bad - b.expected_time_min;
  return `
    <div class="rc-times">
      <div class="rc-time" title="Mean travel time given current incident reports">
        <div class="v">${_fmt(b.expected_time_min)}<small> min</small></div><div class="k">Expected</div></div>
      <div class="rc-time ${spread > 3 ? 'bad' : ''}" title="Average of the worst 10% of outcomes (CVaR)">
        <div class="v">${_fmt(bad)}<small> min</small></div><div class="k">Bad case</div></div>
      <div class="rc-time" title="Expected delay over free-flow time">
        <div class="v">+${_fmt(delay)}<small> min</small></div><div class="k">Delay</div></div>
    </div>
    <div class="rel-bar" title="Bad-case time relative to the slowest option"><span style="width:${Math.min(100, 100 * bad / maxBad)}%"></span></div>`;
}

// ── "Why this route?" — rendered from the model's own counterfactual ─────────
function buildWhyBox(exp, routes) {
  const ev = (exp.evidence || []).slice(0, 3);
  const lbl = i => esc((routes[i] && routes[i].label) || `Route ${i + 1}`).replace(/^Best\s*[·•]\s*/i, '');
  const rows = ev.map(e => `
      <div class="why-ev-row">
        <span class="sev-tag ${esc(e.severity)}">${esc(e.severity)}</span>
        <span><b>${esc((e.event_type || '').replace(/_/g, ' '))}</b> on ${esc((e.road || '').replace(/\b\w/g, c => c.toUpperCase()))}
        · ${e.reports} report${e.reports === 1 ? '' : 's'}${e.decisive ? ` · <b>decisive</b> (else ${lbl(e.best_without)})` : ''}</span>
      </div>`).join('');
  const serverBest = routes.findIndex(r => r._serverBest);
  const nowBest = routes.findIndex(r => r.is_best);
  const prefNote = (_pref === 'fastest' && serverBest >= 0 && nowBest !== serverBest)
    ? `<div class="why-note">Showing the fastest on average. The reliability-first choice is ${lbl(serverBest)}.</div>` : '';
  return `
    <div class="why">
      <div class="why-title">${icon('info')} Why this route</div>
      <div class="why-text">${esc(exp.text || '')}</div>
      ${rows ? `<div class="why-ev">${rows}</div>` : ''}
      ${prefNote}
    </div>`;
}

// ── Tabs ─────────────────────────────────────────────────────────────────────
function showTab(name) {
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('active', t.dataset.tab === name));
  document.getElementById('panel').hidden = name !== 'routes';
  document.getElementById('panel-incidents').hidden = name !== 'incidents';
  document.getElementById('panel-about').hidden = name !== 'about';
  if (name === 'incidents') loadIncidents();
  if (name === 'about') renderAbout();
}

// ── Live incidents (stored by the hourly collector) ─────────────────────────
let _incidents = null, _incFilter = 'all', _incLayers = [];
async function loadIncidents(force = false) {
  const el = document.getElementById('panel-incidents');
  if (_incidents && !force) { renderIncidents(); return; }
  el.innerHTML = '<div class="loading-row"><div class="spinner"></div><span>Loading incidents…</span></div>';
  try {
    const res = await fetch('/api/events');
    if (!res.ok) throw new Error('HTTP ' + res.status);
    _incidents = await res.json();
    _setFreshness(_incidents);
    renderIncidents();
  } catch (e) {
    el.innerHTML = `<div class="empty-state"><div class="empty-ico">${icon('alert','ico-lg')}</div><p class="empty-title">Incidents unavailable</p><p>${esc(e.message)}</p></div>`;
  }
}
function setIncFilter(f) { _incFilter = f; renderIncidents(); }
function renderIncidents() {
  const el = document.getElementById('panel-incidents');
  const all = (_incidents && _incidents.events) || [];
  const c = { high: 0, medium: 0, low: 0 };
  all.forEach(e => { if (c[e.severity] != null) c[e.severity]++; });
  const list = _incFilter === 'all' ? all : all.filter(e => e.severity === _incFilter);
  const win = _incidents && _incidents.window_hours;
  let html = `
    <div class="inc-head"><div class="sec-lbl" style="margin:0">${esc(windowText(_incidents || {}, win))} · ${all.length} incidents</div>
      <span class="src-tag">${esc(_ageText(_incidents && _incidents.latest_fetched_at))}</span></div>
    <div class="inc-summary">
      <div class="inc-stat high"><div class="v">${c.high}</div><div class="k">High</div></div>
      <div class="inc-stat medium"><div class="v">${c.medium}</div><div class="k">Medium</div></div>
      <div class="inc-stat low"><div class="v">${c.low}</div><div class="k">Low</div></div>
    </div>
    <div class="inc-filter">${['all','high','medium','low'].map(f =>
      `<button class="${_incFilter === f ? 'active' : ''}" onclick="setIncFilter('${f}')">${f[0].toUpperCase() + f.slice(1)}</button>`).join('')}</div>`;
  if (!list.length) {
    html += `<div class="empty-state"><div class="empty-ico">${icon('check','ico-lg')}</div><p>No incidents in this window.</p></div>`;
  }
  list.slice(0, 150).forEach((e, i) => {
    html += `
    <div class="ev-item inc-item ${esc(e.severity)}" onclick="focusIncident(${all.indexOf(e)})">
      <div class="ev-head">
        <span class="ev-type">${esc((e.event_type || '').replace(/_/g, ' '))}</span>
        <span class="sev-tag ${esc(e.severity)}">${esc(e.severity)}</span>
      </div>
      <div class="ev-loc">${icon('pin')} ${esc(e.location || e.road_name || 'Kolkata')}</div>
      ${e.reason ? `<div class="ev-reason">${esc(e.reason)}</div>` : ''}
      <div class="ev-meta"><span class="src-tag">${esc(sourceLabel(e.source))}</span><span class="src-tag">${esc(e.age_label || '')}</span></div>
    </div>`;
  });
  el.innerHTML = html;
  const n = c.high + c.medium;
  document.getElementById('inc-count').textContent = n ? String(n) : '';
}
function focusIncident(i) {
  const e = _incidents.events[i];
  if (!e || e.lat == null) { toast('No map position for this report'); return; }
  _incLayers.forEach(l => map.removeLayer(l)); _incLayers = [];
  const zc = ZONE_COLOR[e.severity] || ZONE_COLOR.low;
  const mk = L.marker([e.lat, e.lon], { icon: L.divIcon({
    html: `<div class="um-marker" style="background:${zc.fill}">${icon(e.event_type)}</div>`,
    className: '', iconSize: [26, 26], iconAnchor: [13, 13] }) }).addTo(map)
    .bindPopup(`<b>${esc((e.event_type || '').replace(/_/g, ' '))}</b><br>${esc(e.location || '')}<br><small>${esc(e.reason || '')}</small>`).openPopup();
  _incLayers.push(mk);
  map.setView([e.lat, e.lon], 15);
}

// ── Freshness indicator ─────────────────────────────────────────────────────
function _ageText(iso) {
  if (!iso) return '';
  const t = Date.parse(iso.endsWith('Z') || /[+-]\d\d:?\d\d$/.test(iso) ? iso : iso + 'Z');
  if (isNaN(t)) return '';
  const m = Math.round((Date.now() - t) / 60000);
  if (m < 1) return 'updated just now';
  if (m < 60) return `updated ${m} min ago`;
  if (m < 48 * 60) return `updated ${Math.round(m / 60)} h ago`;
  return `updated ${Math.round(m / 1440)} days ago`;
}
let _status = null;
function _parseIso(iso) { return Date.parse(/Z|[+-]\d\d:?\d\d$/.test(iso) ? iso : iso + 'Z'); }
function _fmtIST(iso) {
  return new Date(_parseIso(iso)).toLocaleString('en-IN', { timeZone: 'Asia/Kolkata',
    day: 'numeric', month: 'short', hour: 'numeric', minute: '2-digit' });
}
// "in the last 3 h" only when the newest report is recent; otherwise name the real window.
function windowText(info, fallbackHours) {
  const h = info.window_hours || fallbackHours || 3;
  const iso = info.latest_fetched_at;
  if (!iso) return `last ${h} h`;
  const ageH = (Date.now() - _parseIso(iso)) / 3600000;
  return ageH <= h ? `last ${h} h` : `${h} h up to ${_fmtIST(iso)} IST`;
}
function _setFreshness(info) {
  const dot = document.getElementById('fresh-dot');
  const iso = info && info.latest_fetched_at;
  if (!iso) { dot.className = 'fresh-dot'; return; }
  const mins = (Date.now() - Date.parse(/Z|[+-]\d\d:?\d\d$/.test(iso) ? iso : iso + 'Z')) / 60000;
  dot.className = 'fresh-dot ' + (mins < 120 ? 'ok' : 'stale');
  dot.title = 'Incident data ' + _ageText(iso);
}
async function loadStatus() {
  try {
    const res = await fetch('/api/status');
    _status = await res.json();
    const d = _status.data || {};
    _setFreshness(d);
    const stale = d.latest_fetched_at && (Date.now() - _parseIso(d.latest_fetched_at)) / 3600000 > 2;
    const n = d.n_events != null ? `${d.n_events} incidents · ${windowText(d, _status.event_window_hours)}` : 'live data';
    setStatus(stale ? `${n} · data is ${_ageText(d.latest_fetched_at).replace('updated ', '').replace(' ago', ' old')}`
                    : `${n} · ${_ageText(d.latest_fetched_at) || 'live'}`);
  } catch (e) {
    setStatus('Ready');
  }
  // Prefetch incidents for the tab badge
  loadIncidents(true).then(() => {
    if (document.getElementById('panel-incidents').hidden) return;
  });
}

// ── About ────────────────────────────────────────────────────────────────────
function renderAbout() {
  const s = _status || {};
  const d = s.data || {};
  const by = d.by_source ? Object.entries(d.by_source).map(([k, v]) => `${sourceLabel(k)} ${v}`).join(', ') : '—';
  document.getElementById('panel-about').innerHTML = `
  <div class="about">
    <h3>How UrbanMind chooses a route</h3>
    <ol>
      <li><b>Collect.</b> Incident reports from TomTom live traffic and Kolkata news feeds are stored every hour.</li>
      <li><b>Read.</b> A language model extracts the event type, road and severity from each report. TomTom closures are graded high and delays under 15 minutes low.</li>
      <li><b>Score.</b> A Bayesian model turns the reports on each road into a delay distribution, so every route gets an expected time and a bad-case time.</li>
      <li><b>Choose.</b> <i>Most reliable</i> minimises the bad case (CVaR, the mean of the worst 10%). <i>Fastest</i> minimises the expected time.</li>
      <li><b>Explain.</b> Each report is removed in turn. If the choice changes, that report is shown as <b>decisive</b>.</li>
    </ol>
    <h4>This deployment</h4>
    <dl class="kv">
      <dt>Scoring</dt><dd>${esc(s.scoring_mode || '—')} · ${esc((s.risk_objective || '').toUpperCase())}</dd>
      <dt>Incidents</dt><dd>${esc(s.event_source === 'db' ? 'stored feed' : (s.event_source || '—'))}, last ${esc(s.event_window_hours || '—')} h</dd>
      <dt>Sources</dt><dd>${esc(by)}</dd>
      <dt>Latest report</dt><dd>${d.latest_fetched_at ? esc(_fmtIST(d.latest_fetched_at) + ' IST (' + _ageText(d.latest_fetched_at).replace('updated ', '') + ')') : '—'}</dd>
    </dl>
    <h4>Limits</h4>
    <p>Incident reports are sparse and can lag reality by up to an hour. Bus and metro times come from timetables and are not adjusted for incidents. Treat times as estimates.</p>
    <h4>Source</h4>
    <p><a href="https://github.com/sawarn-nik/UrbanMind" target="_blank" rel="noopener">github.com/sawarn-nik/UrbanMind</a></p>
  </div>`;
}

// ── Boot ─────────────────────────────────────────────────────────────────────
_fillIcons();
loadStatus();
loadLocations();
document.getElementById('map-legend').classList.add('visible');
loadMetroOverlay();
_updateModeHint();
