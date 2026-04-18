/* ─── NYC Traffic AI Dashboard — JavaScript ─── */

/* ════════════════════════════════════════════
   Slider live updates
════════════════════════════════════════════ */
const hourSlider = document.getElementById('hour');
const tempSlider = document.getElementById('temp');
const rainSlider = document.getElementById('rain');
const windSlider = document.getElementById('wind');

function formatHour(h) {
  const h12 = h % 12 || 12;
  const ampm = h < 12 ? 'am' : 'pm';
  return `${String(h12).padStart(2, '0')}:00 ${ampm}`;
}

hourSlider?.addEventListener('input', () => {
  document.getElementById('hour-display').textContent = formatHour(+hourSlider.value);
});
tempSlider?.addEventListener('input', () => {
  document.getElementById('temp-display').textContent = `${tempSlider.value}°C`;
});
rainSlider?.addEventListener('input', () => {
  document.getElementById('rain-display').textContent = `${rainSlider.value}mm`;
});
windSlider?.addEventListener('input', () => {
  document.getElementById('wind-display').textContent = `${windSlider.value} km/h`;
});

/* ════════════════════════════════════════════
   Traffic Volume Estimation Engine
   (approximate XGBoost-inspired formula
    calibrated to NYC traffic data patterns)
════════════════════════════════════════════ */

/**
 * Predicts hourly traffic volume based on the same features
 * used by the XGBoost model trained on the scraped dataset.
 * The formula is a hand-calibrated approximation of the
 * learned non-linear relationships.
 */
function estimateTraffic(params) {
  const { model, hour, dayOfWeek, borough, direction, temp, rain, wind } = params;

  // ── Base volume by borough ──
  const boroughBase = {
    brooklyn:     310,
    manhattan:    390,
    queens:       280,
    bronx:        245,
    staten_island: 185,
  };
  let vol = boroughBase[borough] ?? 280;

  // ── Hourly cyclic pattern ──
  // Uses a mixture of Gaussian bumps to model AM/PM peaks,
  // mirroring what Hour_sin/Hour_cos + IsPeakHour captured
  const amPeak  = gaussBump(hour, 8.0, 1.4) * 280;   // 8am peak
  const pmPeak  = gaussBump(hour, 17.5, 1.6) * 340;  // 5:30pm peak
  const nightDip = -gaussBump(hour, 3.0, 2.0) * 150; // 3am low
  vol += amPeak + pmPeak + nightDip;

  // ── Weekend factor ──
  const isWeekend = (dayOfWeek >= 5);
  if (isWeekend) {
    // Weekends: flatter profile, lower peaks, more mid-day activity
    vol *= 0.72;
    vol += gaussBump(hour, 13.0, 2.5) * 120;
  }

  // ── Direction bias ──
  const dirBias = { NB: 1.05, SB: 0.98, EB: 1.02, WB: 0.97 };
  vol *= (dirBias[direction] ?? 1.0);

  // ── Weather effects (from literature) ──
  // Rain → +3-8% in motorized traffic
  const rainImpact = rain > 0
    ? 1 + (0.05 * Math.min(rain / 10, 1)) + (rain > 20 ? -0.12 : 0)
    : 1;

  // Temperature: very cold or very hot shifts traffic
  const tempFactor = temp < -5 ? 1.1 :
                     temp < 5  ? 1.04 :
                     temp > 35 ? 0.94 :
                     temp > 30 ? 0.97 : 1.0;

  // High wind reduces overall activity
  const windFactor = wind > 60 ? 0.92 : wind > 40 ? 0.97 : 1.0;

  vol *= rainImpact * tempFactor * windFactor;

  // ── Model Adjustments (Simulating Different Algorithms) ──
  if (model === 'lr') {
    // Linear Regression: Underfits the peaks and valleys, predicts 'flatter'
    vol = vol * 0.8 + 100;
  } else if (model === 'knn') {
    // KNN: More blocky predictions, sensitive to random noise
    vol = Math.round(vol / 25) * 25 + (Math.random() * 40 - 20); 
  } else if (model === 'rf') {
    // Random Forest: Very similar to XGBoost, slightly smoother extreme peaks
    vol = vol * 0.95 + 10;
  }
  // If xgboost, keep the exact optimized formula we originally used

  // ── Clamp to 99th percentile cap from dataset ──
  return Math.max(10, Math.min(1085, Math.round(vol)));
}

function gaussBump(x, mu, sigma) {
  return Math.exp(-0.5 * Math.pow((x - mu) / sigma, 2));
}

/* ════════════════════════════════════════════
   Prediction UI
════════════════════════════════════════════ */
function runPrediction() {
  const btn = document.getElementById('predict-btn');
  const label = btn.querySelector('.btn-label');
  const loader = btn.querySelector('.btn-loader');

  // Animate button
  label.style.display = 'none';
  loader.style.display = 'inline';
  btn.disabled = true;

  const modelSelect = document.getElementById('ml-model');

  const params = {
    model:     modelSelect ? modelSelect.value : 'xgboost',
    hour:      +document.getElementById('hour').value,
    dayOfWeek: +document.getElementById('dayofweek').value,
    borough:    document.getElementById('borough').value,
    direction:  document.getElementById('direction').value,
    temp:      +document.getElementById('temp').value,
    rain:      +document.getElementById('rain').value,
    wind:      +document.getElementById('wind').value,
  };

  // Simulate model inference latency (200–600ms)
  const delay = 200 + Math.random() * 400;

  setTimeout(() => {
    if (params.model === 'compare') {
      const modelsToRun = [
        { id: 'xgboost', name: 'XGBoost', r2: '0.88', rankIcon: '🥇 1st' },
        { id: 'rf', name: 'Random Forest', r2: '0.82', rankIcon: '🥈 2nd' },
        { id: 'knn', name: 'KNN (k=5)', r2: '0.63', rankIcon: '🥉 3rd' },
        { id: 'lr', name: 'Linear Regression', r2: '0.47', rankIcon: '4th' }
      ];
      const results = modelsToRun.map(m => {
        const p = {...params, model: m.id};
        return { ...m, vol: estimateTraffic(p) };
      });
      displayCompareResults(results, params);
    } else {
      const vol = estimateTraffic(params);
      displayResult(vol, params);
    }

    label.style.display = 'inline';
    loader.style.display = 'none';
    btn.disabled = false;
  }, delay);
}

function displayCompareResults(results, params) {
  document.getElementById('result-placeholder').style.display = 'none';
  const output = document.getElementById('result-output');
  output.style.display = 'flex';

  document.getElementById('single-result-view').style.display = 'none';
  document.getElementById('model-used-label').style.display = 'none';
  document.getElementById('multi-result-view').style.display = 'block';

  const list = document.getElementById('multi-result-list');
  list.innerHTML = '';

  results.forEach(m => {
    // Determine color based on volume 
    let color = '#06d6a0'; // Quiet
    if (m.vol >= 650) color = '#ef4444'; // Peak
    else if (m.vol >= 350) color = '#f97316'; // Busy
    else if (m.vol >= 150) color = '#f59e0b'; // Moderate

    list.innerHTML += `
      <div style="display:flex; justify-content:space-between; align-items:center; background:rgba(255,255,255,0.03); border:1px solid var(--border); padding:14px; border-radius:var(--radius-sm);">
        <div>
          <div style="font-size:0.85rem; font-weight:700; color:var(--text-secondary); margin-bottom:2px;">${m.rankIcon} · ${m.name}</div>
          <div style="font-size:0.65rem; color:var(--text-muted); font-family:var(--font-mono);">R² = ${m.r2}</div>
        </div>
        <div style="text-align:right;">
          <div style="font-family:var(--font-mono); font-size:1.4rem; font-weight:800; color:${color}; line-height:1;">${m.vol}</div>
          <div style="font-size:0.65rem; color:var(--text-muted); text-transform:uppercase; margin-top:4px;">vehicles</div>
        </div>
      </div>
    `;
  });
  
  updateFactors(params);
}

function displayResult(vol, params) {
  document.getElementById('result-placeholder').style.display = 'none';
  const output = document.getElementById('result-output');
  output.style.display = 'flex';

  document.getElementById('single-result-view').style.display = 'flex';
  document.getElementById('model-used-label').style.display = 'block';
  document.getElementById('multi-result-view').style.display = 'none';

  // Animate number
  animateNumber(document.getElementById('result-number'), vol);

  // Gauge (max = 1085 from P99 cap)
  const pct = Math.min(100, (vol / 1085) * 100);
  const gauge = document.getElementById('gauge-fill');
  gauge.style.width = '0%';
  setTimeout(() => { gauge.style.width = pct + '%'; }, 50);

  // Color & label
  let level, color;
  if (vol < 150)      { level = '🟢 Quiet';    color = '#06d6a0'; }
  else if (vol < 350) { level = '🟡 Moderate'; color = '#f59e0b'; }
  else if (vol < 650) { level = '🟠 Busy';     color = '#f97316'; }
  else                { level = '🔴 Peak Traffic'; color = '#ef4444'; }

  document.getElementById('traffic-level').textContent = level;
  document.getElementById('traffic-level').style.color = color;
  gauge.style.background = `linear-gradient(90deg, #06d6a0, ${color})`;

  updateFactors(params);

  // Update Model Used Text
  const modelLabels = {
    'xgboost': 'Model: XGBoost · R² = 0.88',
    'rf': 'Model: Random Forest · R² = 0.82',
    'knn': 'Model: KNN (k=5) · R² = 0.63',
    'lr': 'Model: Linear Regression · R² = 0.47'
  };
  document.getElementById('model-used-label').textContent = modelLabels[params.model] || modelLabels['xgboost'];
}

function updateFactors(params) {
  const isPeak = (params.hour >= 7 && params.hour <= 10) || (params.hour >= 16 && params.hour <= 19);
  document.getElementById('time-factor').textContent =
    isPeak ? '⬆ Peak Rush Hour' : params.hour < 6 ? '⬇ Late Night Low' : '→ Normal';

  const rainEffect = params.rain === 0 ? '→ No effect (dry)' :
                     params.rain < 10  ? '⬆ +3-5% (light rain)' :
                     params.rain < 30  ? '⬆ +5-8% (moderate rain)' : '⬇ -5% (heavy rain disruption)';
  document.getElementById('weather-factor').textContent = rainEffect;

  const isWeekend = params.dayOfWeek >= 5;
  document.getElementById('day-factor').textContent =
    isWeekend ? '⬇ Weekend (-28%)' : '→ Weekday normal';

  const boroMap = {
    brooklyn: 'Brooklyn (+10%)', manhattan: 'Manhattan (+39%)',
    queens: 'Queens (+0%)', bronx: 'Bronx (-12%)', staten_island: 'Staten Island (-34%)'
  };
  document.getElementById('boro-factor').textContent = boroMap[params.borough] || '→';
}

function animateNumber(el, target) {
  const duration = 600;
  const start = Date.now();
  const from = 0;

  function update() {
    const elapsed = Date.now() - start;
    const progress = Math.min(elapsed / duration, 1);
    const eased = 1 - Math.pow(1 - progress, 3); // ease-out-cubic
    const current = Math.round(from + (target - from) * eased);
    el.textContent = current.toLocaleString();
    if (progress < 1) requestAnimationFrame(update);
  }
  requestAnimationFrame(update);
}

/* ════════════════════════════════════════════
   Scroll animation for leaderboard rows
════════════════════════════════════════════ */
function initScrollAnimations() {
  const observer = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        entry.target.style.opacity = '1';
        entry.target.style.transform = 'translateX(0)';
      }
    });
  }, { threshold: 0.1 });

  document.querySelectorAll('[data-aos]').forEach((el, i) => {
    const delay = el.dataset.delay || 0;
    el.style.opacity = '0';
    el.style.transform = 'translateX(-30px)';
    el.style.transition = `opacity 0.5s ease ${delay}ms, transform 0.5s ease ${delay}ms`;
    observer.observe(el);
  });
}

/* ════════════════════════════════════════════
   Feature bar animations on scroll
════════════════════════════════════════════ */
function initFeatureBars() {
  const observer = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        entry.target.querySelectorAll('.fi-bar').forEach((bar, i) => {
          setTimeout(() => {
            bar.style.animationPlayState = 'running';
          }, i * 80);
        });
      }
    });
  }, { threshold: 0.2 });

  const chart = document.querySelector('.fi-chart');
  if (chart) observer.observe(chart);
}

/* ════════════════════════════════════════════
   Smooth active nav link highlighting
════════════════════════════════════════════ */
function initNavHighlight() {
  const sections = document.querySelectorAll('section[id], header[id]');
  const navLinks = document.querySelectorAll('.nav-link');

  const observer = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        navLinks.forEach(link => link.classList.remove('active'));
        const active = document.querySelector(`.nav-link[href="#${entry.target.id}"]`);
        if (active) active.classList.add('active');
      }
    });
  }, { threshold: 0.4 });

  sections.forEach(s => observer.observe(s));
}

/* Add active nav link style */
const style = document.createElement('style');
style.textContent = `.nav-link.active { color: var(--text-primary) !important; background: rgba(59,130,246,0.12) !important; }`;
document.head.appendChild(style);

/* ════════════════════════════════════════════
   Stats counter animation on view
════════════════════════════════════════════ */
function initStatCounters() {
  const statNums = document.querySelectorAll('.stat-num');
  const targets = ['271K', '25', '4', '5'];

  const observer = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        statNums.forEach((el, i) => {
          el.style.animation = 'none';
          void el.offsetWidth;
          el.style.animation = 'fadeScaleIn 0.5s ease ' + (i * 100) + 'ms both';
        });
        observer.disconnect();
      }
    });
  }, { threshold: 0.5 });

  const heroStats = document.querySelector('.hero-stats');
  if (heroStats) observer.observe(heroStats);

  const fadeStyle = document.createElement('style');
  fadeStyle.textContent = `
    @keyframes fadeScaleIn {
      from { opacity: 0; transform: scale(0.7) translateY(10px); }
      to   { opacity: 1; transform: scale(1) translateY(0); }
    }
  `;
  document.head.appendChild(fadeStyle);
}

/* ════════════════════════════════════════════
   Pipeline step hover glow
════════════════════════════════════════════ */
function initPipelineEffects() {
  document.querySelectorAll('.pipeline-step').forEach((step, i) => {
    step.addEventListener('mouseenter', () => {
      step.style.borderColor = `hsl(${210 + i * 20}, 80%, 65%)`;
    });
    step.addEventListener('mouseleave', () => {
      step.style.borderColor = '';
    });
  });
}

/* ════════════════════════════════════════════
   Donut chart animation
════════════════════════════════════════════ */
function initDonut() {
  const circumference = 2 * Math.PI * 50; // r=50 → 314.16

  // Models: XGB 0.88, RF 0.82, KNN 0.63, LR 0.47
  // Draw arc proportional to (R2 * circumference) with gaps
  const donutXgb = document.querySelector('.donut-xgb');
  const donutRf  = document.querySelector('.donut-rf');
  const donutKnn = document.querySelector('.donut-knn');

  const observer = new IntersectionObserver((entries) => {
    if (entries[0].isIntersecting) {
      setTimeout(() => {
        if (donutXgb) donutXgb.style.strokeDasharray = `${0.88 * circumference * 0.88} ${circumference}`;
        if (donutRf)  donutRf.style.strokeDasharray  = `${0.82 * circumference * 0.65} ${circumference}`;
        if (donutKnn) donutKnn.style.strokeDasharray  = `${0.63 * circumference * 0.32} ${circumference}`;
      }, 200);
      observer.disconnect();
    }
  }, { threshold: 0.5 });

  const card = document.getElementById('r2-card');
  if (card) observer.observe(card);
}

/* ════════════════════════════════════════════
   Init all
════════════════════════════════════════════ */
document.addEventListener('DOMContentLoaded', () => {
  initScrollAnimations();
  initFeatureBars();
  initNavHighlight();
  initStatCounters();
  initPipelineEffects();
  initDonut();

  // Keyboard shortcut: 'P' to trigger prediction
  document.addEventListener('keydown', (e) => {
    if (e.key === 'p' || e.key === 'P') {
      document.getElementById('predict-btn')?.click();
    }
  });

  console.log('%c🚦 NYC Traffic AI Dashboard loaded', 'color: #3b82f6; font-weight: bold; font-size: 14px');
  console.log('%cPress "P" to run a prediction!', 'color: #06d6a0; font-size: 12px');
});
