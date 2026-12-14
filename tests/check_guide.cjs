// DOM behavior checks for the generated offline project documentation.
// Requires jsdom 26. It does not claim browser layout or real media validation.
const fs = require('fs'), assert = require('assert'), path = require('path');
const {JSDOM, VirtualConsole} = require('jsdom');
const root = path.resolve(__dirname, '..');
const html = fs.readFileSync(path.join(root, 'docs/index.html'), 'utf8');
const errors = []; let copied = '', mediaLoads = 0;
const vc = new VirtualConsole(); vc.on('jsdomError', e => errors.push(e.message));
const dom = new JSDOM(html, {
  runScripts: 'dangerously', url: 'https://offline-project.invalid/', virtualConsole: vc,
  beforeParse(w) {
    w.scrollTo = () => {}; w.HTMLElement.prototype.scrollIntoView = () => {};
    w.HTMLMediaElement.prototype.load = () => { mediaLoads++; };
    w.document.execCommand = () => true;
    Object.defineProperty(w, 'isSecureContext', {value: true});
    w.navigator.clipboard = {writeText: async text => { copied = text; }};
  }
});
const w = dom.window, d = w.document, $ = id => d.getElementById(id);
const tick = () => new Promise(resolve => setTimeout(resolve, 5));
async function navigate(hash) { w.location.hash = hash; await tick(); }
function input(id, value) { $(id).value = value; $(id).dispatchEvent(new w.Event('input')); }
(async () => {
  const payload = JSON.parse($('project-data').textContent);
  assert.equal(payload.modules.length, 13);
  assert.equal(payload.pages.length, 27);
  assert.equal(d.querySelectorAll('.page:not([hidden])').length, 1);
  assert.equal(d.querySelectorAll('.checkpoint,[data-complete],#progress-text').length, 0);
  // The encounter explorer remains usable with pointer and keyboard input.
  const stages = [...d.querySelectorAll('.encounter [role="tab"]')];
  assert.equal(stages.length, 5);
  for (const stage of stages) {
    stage.click();
    assert.equal(stage.getAttribute('aria-selected'), 'true');
    assert.equal(d.querySelectorAll('.encounter [role="tabpanel"]:not([hidden])').length, 1);
    assert(!$(stage.getAttribute('aria-controls')).hidden);
  }
  stages[4].dispatchEvent(new w.KeyboardEvent('keydown', {key:'ArrowDown',bubbles:true}));
  assert.equal(d.activeElement, stages[0]);
  stages[0].dispatchEvent(new w.KeyboardEvent('keydown', {key:'End',bubbles:true}));
  assert.equal(d.activeElement, stages[4]);
  assert.equal(d.querySelectorAll('#modules .module-row').length, payload.modules.length);
  input('change-search', 'supervisor');
  assert(d.querySelectorAll('.change-choice:not([hidden])').length > 0);
  assert(d.querySelectorAll('.change-choice:not([hidden])').length < d.querySelectorAll('.change-choice').length);
  input('change-search', 'unmatched-change-abcdefg');
  assert(!$('change-empty').hidden);
  $('change-reset').click();
  $('change-scope').value = 'Content'; $('change-scope').dispatchEvent(new w.Event('change'));
  const contentChanges = [...d.querySelectorAll('.change-choice:not([hidden])')];
  assert(contentChanges.length > 0);
  assert(contentChanges.every(a => a.dataset.scope === 'Content'));
  $('change-reset').click();
  assert($('change-empty').hidden);
  for (const page of [...payload.pages, {id:'source'}]) {
    await navigate(page.id); assert(!$(page.id).hidden, page.id);
    assert.equal(d.querySelectorAll('.page:not([hidden])').length, 1);
    if (page.id !== 'source') assert(d.querySelector(`[data-nav="${page.id}"][aria-current="page"]`));
  }
  // Dialogue architecture is directly visible in project navigation, not only within Modules.
  const architectureLink = d.querySelector('[data-nav="dialogue-architecture"]');
  assert(architectureLink && !architectureLink.closest('details'));
  await navigate('dialogue-architecture');
  assert.equal(d.querySelectorAll('#dialogue-architecture .architecture-map').length, 3);
  assert(d.querySelector('#module-dialogue .module-jumps a[href="#dialogue-architecture"]'));
  assert.equal(payload.pages.find(p => p.id === 'module-dialogue').headings[0].id, 'module-dialogue--internal-architecture');
  // GitHub text and offline source must agree exactly, including source containing HTML tokens.
  for (const source of payload.sources) {
    assert.equal(source.source, fs.readFileSync(path.join(root, source.path), 'utf8'), source.path);
  }
  await navigate('architecture--one-complete-supervisor-interaction');
  assert(!$('architecture').hidden);
  const node = d.querySelector('#architecture [data-component="mission"]');
  node.dispatchEvent(new w.MouseEvent('click', {bubbles:true,cancelable:true}));
  const inspector = node.closest('figure').nextElementSibling;
  assert(!inspector.hidden); assert(inspector.textContent.includes('app/robot_main.py'));
  assert(inspector.querySelector('a[href="#module-mission"]'));
  await navigate('source?file=' + encodeURIComponent('app/fast_agent/engine.py'));
  assert.equal($('source-path').textContent, 'app/fast_agent/engine.py');
  assert.equal([...d.querySelectorAll('#source-code .source-line')].map(n=>n.textContent).join('\n'), fs.readFileSync(root+'/app/fast_agent/engine.py','utf8'));
  assert($('source-symbol').options.length > 2);
  $('source-symbol').selectedIndex = 1; $('source-symbol').dispatchEvent(new w.Event('change'));
  assert(d.querySelector('.source-line.highlight'));
  $('copy-source').click(); await tick(); assert.equal(copied,fs.readFileSync(root+'/app/fast_agent/engine.py','utf8'));
  input('source-search','impossible-symbol-abcdefg'); assert.equal(d.querySelectorAll('.file-choice').length,0); assert(!$('source-empty').hidden);
  input('source-search','Bridge'); assert(d.querySelectorAll('.file-choice').length>0);
  $('source-clear').click(); assert.equal(d.querySelectorAll('.file-choice').length,payload.sources.length);
  $('source-module').value='enrollment'; $('source-module').dispatchEvent(new w.Event('change'));
  assert(d.querySelectorAll('.file-choice').length>0); assert(d.querySelectorAll('.file-choice').length<payload.sources.length);
  for(const b of d.querySelectorAll('.file-choice')) assert.equal(payload.sources.find(s=>s.path===b.dataset.file).module,'enrollment');
  await navigate('source?folder='+encodeURIComponent('app/knowledge'));
  assert(d.querySelectorAll('.file-choice').length>=40);
  for(const b of d.querySelectorAll('.file-choice')) assert(b.dataset.file.startsWith('app/knowledge/'));
  $('search-open').click(); assert(!$('search-panel').hidden); assert.equal(d.activeElement.id,'doc-search');
  input('doc-search','installation'); assert($('search-results').textContent.includes('Installation'));
  input('doc-search','impossible-topic-abcdefg'); assert.equal($('search-results').querySelectorAll('a').length,0);
  d.dispatchEvent(new w.KeyboardEvent('keydown',{key:'Escape',bubbles:true})); assert($('search-panel').hidden);
  $('menu-toggle').click(); assert.equal($('menu-toggle').getAttribute('aria-expanded'),'true');
  await navigate('requirements'); assert.equal($('menu-toggle').getAttribute('aria-expanded'),'false');
  await navigate('installation'); d.querySelector('#installation .copy').click(); await tick(); assert.equal(copied,'python3 scripts/verify_source.py');
  await navigate('demo-video'); assert(!$('video-placeholder').hidden);
  assert.equal($('video-placeholder').querySelector('h2').textContent, 'Soon to be published');
  assert.equal(d.querySelector('.demo-teaser strong').textContent, 'Soon to be published');
  assert.equal(mediaLoads,0); assert(!$('demo-player'));
  assert(!d.querySelector('.video-tools,#load-video,#video-status'));
  assert(!$('demo-video').textContent.includes('docs/assets/demo.mp4'));
  const ids=[...d.querySelectorAll('[id]')].map(n=>n.id); assert.equal(new Set(ids).size, ids.length);
  for(const a of d.querySelectorAll('a[href^="#"]')) {
    const hash=a.getAttribute('href'); const target=hash.slice(1).split('?')[0]; assert(d.getElementById(target), a.outerHTML);
    if(hash.includes('?file=')) assert(payload.sources.some(s=>s.path===new URLSearchParams(hash.split('?')[1]).get('file')));
  }
  // All CSS and active JavaScript are local. A video source is allowed but never auto-plays.
  assert.equal(d.querySelectorAll('script[src],link[rel="stylesheet"],video[autoplay]').length,0);
  assert.deepEqual(errors,[]);
  console.log(JSON.stringify({engine:'jsdom 26',project_pages:payload.pages.length,modules:payload.modules.length,embedded_files:payload.sources.length,navigation:'pass',architecture_components:'pass',source_fidelity_search_and_filters:'pass',definition_jump:'pass',document_search:'pass',menu_and_keyboard:'pass',anchors_and_unique_ids:'pass',clipboard:'pass (stubbed)',video_slot:'pass (public placeholder only)',javascript_errors:errors,visual_rendering:'not tested'},null,2));
  w.close();
})().catch(e=>{console.error(e);w.close();process.exitCode=1;});
