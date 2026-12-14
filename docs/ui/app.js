'use strict';
(() => {
  const data = JSON.parse(document.getElementById('project-data').textContent);
  const $ = id => document.getElementById(id);
  const pageMap = new Map(data.pages.map(p => [p.id, p]));
  const sourceMap = new Map(data.sources.map(s => [s.path, s]));
  const moduleMap = new Map(data.modules.map(m => [m.id, m]));
  let selected = null, folder = '', noticeTimer, previousFocus;
  const esc = value => String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  function notify(message) {
    $('notice').textContent = message;
    clearTimeout(noticeTimer); noticeTimer = setTimeout(() => { $('notice').textContent = ''; }, 3200);
  }
  async function copy(text) {
    try {
      let copied = false;
      if (navigator.clipboard && window.isSecureContext) {
        try { await navigator.clipboard.writeText(text); copied = true; } catch { /* Local file permissions may require the selection fallback. */ }
      }
      if (!copied) {
        const box = document.createElement('textarea');
        box.value = text; box.style.position = 'fixed'; box.style.opacity = '0';
        document.body.append(box); box.select();
        const ok = document.execCommand('copy'); box.remove();
        if (!ok) throw new Error('copy unavailable');
      }
      notify('Copied to clipboard');
    } catch { notify('Copy unavailable here. Select and copy the text manually.'); }
  }
  function closeMenu() {
    $('navigation').classList.remove('open'); $('menu-toggle').setAttribute('aria-expanded', 'false');
  }
  function route() {
    let hash = location.hash.slice(1) || 'overview';
    const [target, query = ''] = hash.split('?');
    const id = target.split('--')[0];
    const current = pageMap.has(id) || id === 'source' ? id : 'overview';
    document.querySelectorAll('.page').forEach(p => { p.hidden = p.id !== current; });
    document.querySelectorAll('[data-nav]').forEach(a => {
      if (a.dataset.nav === current) a.setAttribute('aria-current','page');
      else a.removeAttribute('aria-current');
    });
    if (current.startsWith('module-')) document.querySelector('.module-nav').open = true;
    document.body.classList.toggle('source-active', current === 'source');
    const page = pageMap.get(current);
    $('toc-links').innerHTML = (page ? page.headings : []).map(h => `<a href="#${esc(h.id)}">${esc(h.title)}</a>`).join('');
    const outline = $('page-outline');
    outline.hidden = !page || !page.headings.length;
    const slot = $(current).querySelector('.outline-slot');
    if (slot) slot.append(outline);
    else $(current).querySelector('h1').insertAdjacentElement('afterend', outline);
    document.title = (page ? page.title : 'Source explorer') + ' — Go1 Visitor Assistant';
    if (current === 'source') {
      const params = new URLSearchParams(query);
      if (params.has('file')) {
        folder = ''; $('source-search').value = ''; $('source-module').value = '';
        selectFile(params.get('file')); renderSources();
        if (/^[1-9][0-9]*$/.test(params.get('line') || '')) jumpToLine(Number(params.get('line')));
      } else if (params.has('folder')) {
        folder = params.get('folder'); $('source-search').value = ''; $('source-module').value = '';
        renderSources(); clearSource();
      }
    }
    closeMenu();
    if (target.includes('--') && $(target)) $(target).scrollIntoView({block:'start'});
    else { window.scrollTo({top:0}); $(current).querySelector('h1').focus({preventScroll:true}); }
  }
  function clearSource() { selected = null; $('source-file').hidden = true; $('source-empty').hidden = false; }
  function jumpToLine(line) {
    document.querySelectorAll('.source-line.highlight').forEach(el => el.classList.remove('highlight'));
    const row = $('source-code').querySelector(`[data-line="${line}"]`);
    if (!row) return;
    row.classList.add('highlight');
    $('source-code').scrollTop = row.offsetTop - $('source-code').querySelector('.source-line').offsetTop;
    $('source-symbol').value = [...$('source-symbol').options].some(o => o.value === String(line)) ? String(line) : '';
  }
  function renderSources() {
    const q = $('source-search').value.trim().toLowerCase();
    const module = $('source-module').value;
    const rows = data.sources.filter(s => (!module || s.module === module) && (!folder || s.path.startsWith(folder + '/') || s.path === folder) && (!q || `${s.path} ${s.detail} ${s.symbols.join(' ')} ${s.source}`.toLowerCase().includes(q)));
    $('source-count').textContent = `${rows.length} of ${data.sources.length} files` + (folder ? ` · ${folder}` : '');
    $('source-list').innerHTML = rows.length ? rows.map(s => `<button class="file-choice" type="button" data-file="${esc(s.path)}" aria-current="${selected === s.path}"><b>${esc(s.title)}</b><span>${esc(s.path)}</span></button>`).join('') : '<p class="empty-result">No files match. Try a filename or reset the filters.</p>';
    if (selected && !rows.some(s => s.path === selected)) clearSource();
  }
  function selectFile(path) {
    const source = sourceMap.get(path);
    if (!source) { clearSource(); notify('File not included in the source explorer'); return; }
    selected = path; $('source-empty').hidden = true; $('source-file').hidden = false;
    $('source-path').textContent = source.path; $('source-purpose').textContent = source.detail;
    $('source-module-link').href = '#module-' + source.module;
    $('source-module-link').textContent = (moduleMap.get(source.module)?.title || 'Module') + ' documentation';
    $('source-symbol').innerHTML = '<option value="">Top of file</option>' + source.definitions.map(d => `<option value="${d.line}">${esc(d.name)} · L${d.line}</option>`).join('');
    // textContent prevents source code from becoming executable HTML.
    const code = $('source-code').querySelector('code'); code.replaceChildren();
    const lines = source.source.split('\n');
    lines.forEach((line, index) => {
      const span = document.createElement('span'); span.className = 'source-line'; span.dataset.line = index + 1; span.textContent = line; code.append(span);
    });
    $('source-code').scrollTop = 0;
    document.querySelectorAll('.file-choice').forEach(b => b.setAttribute('aria-current', String(b.dataset.file === path)));
  }
  function component(target) {
    const m = moduleMap.get(target.dataset.component);
    if (!m) return;
    const figure = target.closest('figure'), panel = figure.nextElementSibling;
    figure.querySelectorAll('[data-component]').forEach(n => n.classList.toggle('selected', n === target));
    panel.hidden = false;
    const source = target.dataset.source || m.entry;
    const line = target.dataset.line ? '&line=' + encodeURIComponent(target.dataset.line) : '';
    const section = target.dataset.section ? '--' + target.dataset.section : '';
    panel.innerHTML = `<h3>${esc(target.dataset.title || m.title)}</h3><p>${esc(target.dataset.description || m.summary)}</p><p><code>${esc(source)}</code></p><a href="#module-${m.id}${esc(section)}">Read explanation</a><a href="#source?file=${encodeURIComponent(source)}${line}">View implementation${target.dataset.line ? ' · L' + esc(target.dataset.line) : ''}</a>`;
  }
  function selectStage(tab, focus = false) {
    const encounter = tab.closest('.encounter');
    encounter.querySelectorAll('[role="tab"]').forEach(button => {
      const active = button === tab;
      button.setAttribute('aria-selected', String(active));
      button.tabIndex = active ? 0 : -1;
      $(button.getAttribute('aria-controls')).hidden = !active;
    });
    if (focus) tab.focus();
  }
  const searchRows = data.pages.map(p => ({...p, text: $(p.id).innerText || $(p.id).textContent}));
  function filterChanges() {
    const words = $('change-search').value.toLowerCase().trim().split(/\s+/).filter(Boolean);
    const scope = $('change-scope').value;
    let visible = 0;
    const choices = [...document.querySelectorAll('.change-choice')];
    choices.forEach(choice => {
      const matches = (!scope || choice.dataset.scope === scope) && words.every(word => choice.textContent.toLowerCase().includes(word));
      choice.hidden = !matches;
      if (matches) visible++;
    });
    $('change-count').textContent = `${visible} of ${choices.length} modification guides`;
    $('change-empty').hidden = visible !== 0;
  }
  $('change-search').addEventListener('input', filterChanges);
  $('change-scope').addEventListener('change', filterChanges);
  $('change-reset').addEventListener('click', () => {
    $('change-search').value = ''; $('change-scope').value = ''; filterChanges();
  });
  filterChanges();
  function search() {
    const q = $('doc-search').value.trim().toLowerCase();
    const matches = searchRows.map(p => ({p, score:p.title.toLowerCase().includes(q)?2:1})).filter(({p}) => !q || p.text.toLowerCase().includes(q) || p.title.toLowerCase().includes(q)).sort((a,b)=>b.score-a.score).slice(0,30);
    $('search-count').textContent = q ? `${matches.length} matching pages` : 'Browse project pages or enter a search term';
    $('search-results').innerHTML = matches.length ? matches.map(({p}) => `<a href="#${p.id}"><b>${esc(p.title)}</b><small>${esc(p.group)} · ${esc(p.path)}</small></a>`).join('') : '<p class="empty-result">No matching page. Try source search for a code symbol.</p>';
  }
  function openSearch() { previousFocus = document.activeElement; $('search-panel').hidden = false; search(); $('doc-search').focus(); }
  function closeSearch() { $('search-panel').hidden = true; previousFocus?.focus(); }
  data.modules.forEach(m => { const option = document.createElement('option'); option.value = m.id; option.textContent = m.title; $('source-module').append(option); });
  $('source-search').addEventListener('input', renderSources);
  $('source-module').addEventListener('change', renderSources);
  $('source-clear').addEventListener('click', () => { folder=''; $('source-search').value=''; $('source-module').value=''; renderSources(); });
  $('source-symbol').addEventListener('change', () => {
    jumpToLine(Number($('source-symbol').value || 1));
  });
  $('copy-source').addEventListener('click', () => { if(selected) copy(sourceMap.get(selected).source); });
  document.addEventListener('click', event => {
    const stage = event.target.closest('.encounter [role="tab"]');
    if (stage) { selectStage(stage); return; }
    const node = event.target.closest('[data-component]');
    if (node) { event.preventDefault(); component(node); return; }
    const file = event.target.closest('[data-file]');
    if (file) { selectFile(file.dataset.file); return; }
    const copyButton = event.target.closest('.copy');
    if (copyButton) copy(copyButton.closest('.codebox').querySelector('code').textContent);
    const anchor = event.target.closest('a[href^="#"]');
    if (anchor && anchor.hash !== '#content') {
      if (!$('search-panel').hidden) closeSearch();
      if (location.hash === anchor.hash) { event.preventDefault(); route(); }
    }
  });
  $('menu-toggle').addEventListener('click', () => { const open=$('navigation').classList.toggle('open'); $('menu-toggle').setAttribute('aria-expanded',String(open)); });
  $('search-open').addEventListener('click',openSearch); $('search-close').addEventListener('click',closeSearch);
  $('doc-search').addEventListener('input',search);
  $('search-panel').addEventListener('click',e=>{if(e.target===$('search-panel'))closeSearch();});
  document.addEventListener('keydown',e=>{
    if (e.target.matches?.('.encounter [role="tab"]') && ['ArrowDown','ArrowUp','Home','End'].includes(e.key)) {
      e.preventDefault();
      const tabs = [...e.target.closest('[role="tablist"]').querySelectorAll('[role="tab"]')];
      const index = tabs.indexOf(e.target);
      const next = e.key === 'Home' ? 0 : e.key === 'End' ? tabs.length - 1 : (index + (e.key === 'ArrowDown' ? 1 : -1) + tabs.length) % tabs.length;
      selectStage(tabs[next], true);
      return;
    }
    if (e.key==='Escape') { if(!$('search-panel').hidden)closeSearch(); closeMenu(); }
    if (e.key==='/' && !['INPUT','TEXTAREA','SELECT'].includes(e.target.tagName)) { e.preventDefault(); openSearch(); }
    if (e.key==='Tab' && !$('search-panel').hidden) {
      const focusable=[...$('search-panel').querySelectorAll('button,input,a')];
      const first=focusable[0],last=focusable.at(-1);
      if(e.shiftKey&&document.activeElement===first){e.preventDefault();last.focus();}
      else if(!e.shiftKey&&document.activeElement===last){e.preventDefault();first.focus();}
    }
  });
  const demoPlayer = $('demo-player');
  if (demoPlayer) {
    const showVideo = () => { demoPlayer.hidden=false; $('video-placeholder').hidden=true; };
    const missingVideo = () => { demoPlayer.hidden=true; $('video-placeholder').hidden=false; };
    demoPlayer.addEventListener('loadedmetadata', showVideo);
    demoPlayer.addEventListener('error', missingVideo);
    demoPlayer.querySelector('source').addEventListener('error', missingVideo);
    if (demoPlayer.readyState >= 1) showVideo();
  }
  window.addEventListener('hashchange',route); renderSources(); route();
})();
