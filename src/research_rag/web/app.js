const dict = {
  en: {
    ask: 'Ask',
    search: 'Search',
    verify: 'Verify a claim',
    library: 'Library',
    code: 'Code ↔ paper',
    language: 'Language',
    theme: 'Light / dark',
    abstention: 'Abstention',
    deep: 'Deep comparison',
    submit: 'Submit',
    family: 'Source family',
    all: 'All',
    year: 'Year',
    sync: 'Sync library',
    digest: 'Last digest',
    documents: 'Documents',
    choose: 'Choose a code file',
    findlinks: 'Find links',
    question: 'Question',
    claim: 'Claim',
    query: 'Search query',
    loading: 'Working…',
    none: 'No results',
    open: 'Open PDF at page',
    copy: 'Copy BibTeX',
    exportc: 'Export CSL-JSON',
    exportr: 'Export RIS',
    coverage: 'Show coverage',
    retrieval: 'No matching passages were found. Try a more specific search.',
    context: 'No passage fit the available context. Try a shorter question.',
    generation: 'The model returned no claims. Review the matching passages.',
    validation: 'The proposed claims had no valid citations.',
    screening: 'The evidence did not pass the relevance or entailment check.',
    audit: 'The citation audit rejected all proposed claims.',
    inspect: 'Search for passages',
    gaps: 'Comparison gaps',
  },
  es: {
    ask: 'Preguntar',
    search: 'Buscar',
    verify: 'Verificar una afirmación',
    library: 'Biblioteca',
    code: 'Código ↔ artículo',
    language: 'Idioma',
    theme: 'Claro / oscuro',
    abstention: 'Abstención',
    deep: 'Comparación detallada',
    submit: 'Enviar',
    family: 'Tipo de fuente',
    all: 'Todas',
    year: 'Año',
    sync: 'Sincronizar biblioteca',
    digest: 'Último resumen',
    documents: 'Documentos',
    choose: 'Elige un archivo de código',
    findlinks: 'Buscar vínculos',
    question: 'Pregunta',
    claim: 'Afirmación',
    query: 'Consulta',
    loading: 'Procesando…',
    none: 'Sin resultados',
    open: 'Abrir PDF en la página',
    copy: 'Copiar BibTeX',
    exportc: 'Exportar CSL-JSON',
    exportr: 'Exportar RIS',
    coverage: 'Ver cobertura',
    retrieval: 'No se encontraron pasajes. Prueba una búsqueda más concreta.',
    context: 'Ningún pasaje cabía en el contexto disponible. Prueba una pregunta más corta.',
    generation: 'El modelo no formuló ninguna afirmación. Revisa los pasajes encontrados.',
    validation: 'Las afirmaciones propuestas no tenían citas válidas.',
    screening: 'La evidencia no superó la comprobación de relevancia o de respaldo.',
    audit: 'La auditoría de citas rechazó todas las afirmaciones propuestas.',
    inspect: 'Buscar pasajes',
    gaps: 'Aspectos sin verificar',
  },
};
const $ = (s) => document.querySelector(s);
let lang = (navigator.language || 'en').toLowerCase().startsWith('es') ? 'es' : 'en',
  tab = 'ask',
  last = null,
  sources = [];
const t = (k) => dict[lang][k] || k;
function el(tag, text, cls) {
  let n = document.createElement(tag);
  if (text != null) n.textContent = String(text);
  if (cls) n.className = cls;
  return n;
}
function translate() {
  document.documentElement.lang = lang;
  $('#language').value = lang;
  document.querySelectorAll('[data-i]').forEach((n) => (n.textContent = t(n.dataset.i)));
  $('#heading').textContent = t(tab);
  $('#query-label').textContent = t(
    tab === 'ask' ? 'question' : tab === 'search' ? 'query' : 'claim',
  );
}
async function api(path, data, signal) {
  let opts =
    data === undefined
      ? {}
      : {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-Research-Rag': '1' },
          body: JSON.stringify(data),
        };
  opts.signal = signal;
  let r = await fetch('/api/' + path, opts),
    v = await r.json();
  if (!r.ok) throw Error(v.detail || v.error || r.status);
  return v;
}
function citation(item, n, records) {
  let d = el('details'),
    s = el('summary', `[${n}] ${item.title || item.reference || ''}`);
  d.append(s);
  let quote = item.excerpt || item.quote || '',
    ref = records.find((r) => r.reference === item.reference) || {};
  d.append(el('blockquote', quote));
  d.append(
    el('small', [item.section, item.page ? 'p. ' + item.page : ''].filter(Boolean).join(' · ')),
  );
  if (item.reference && (/^(papers|code|notes):/.test(item.reference) || item.local_pdf)) {
    let pdf = item.local_pdf || item.reference.toLowerCase().endsWith('.pdf'),
      fragment = pdf
        ? item.page
          ? '#page=' + encodeURIComponent(item.page)
          : ''
        : item.line_start
          ? '#L' + item.line_start + '-L' + (item.line_end || item.line_start)
          : '';
    let a = el('a', pdf ? t('open') : lang === 'es' ? 'Abrir fuente' : 'Open source');
    a.href =
      (pdf ? '/api/source/' : '/viewer?ref=') + encodeURIComponent(item.reference) + fragment;
    a.target = '_blank';
    a.rel = 'noopener';
    d.append(el('br'), a);
  }
  let copy = el('button', lang === 'es' ? 'Copiar cita' : 'Copy quote with citation');
  copy.type = 'button';
  copy.onclick = async () => {
    let authors = (ref.authors || [])
      .map((a) => (typeof a === 'string' ? a : [a.given, a.family].filter(Boolean).join(' ')))
      .join(', ');
    let label = [
      authors,
      ref.year,
      ref.title || item.title || item.reference,
      item.page ? 'p. ' + item.page : '',
    ]
      .filter(Boolean)
      .join(', ');
    try {
      await navigator.clipboard.writeText(`\u201c${quote}\u201d (${label})`);
      copy.textContent = lang === 'es' ? 'Copiado' : 'Copied';
    } catch (e) {
      copy.textContent = e.message;
    }
  };
  d.append(el('br'), copy);
  return d;
}
function showResult() {
  let root = $('#result');
  root.replaceChildren();
  if (!last) return;
  let r = last;
  if (r.verdict)
    root.append(el('h3', r.verdict === 'INSUFFICIENT_EVIDENCE' ? 'NOT FOUND' : r.verdict));
  if (r.answer && !r.rows?.length && !r.entity_gaps?.length) root.append(el('p', r.answer));
  if (r.rows?.length) {
    let table = el('table'),
      head = el('tr');
    head.append(el('th', ''));
    for (let aspect of r.questions || r.rows[0].cells?.map((c) => c.aspect) || [])
      head.append(el('th', aspect));
    table.append(head);
    for (let row of r.rows) {
      let tr = el('tr');
      tr.append(el('th', row.title));
      for (let cell of row.cells || []) {
        let td = el('td');
        let rest = cell.text;
        for (let n of cell.citations || []) {
          // Leave bracketed numbers in the original quotation intact.
          const marker = '" [' + n + ']';
          const at = rest.indexOf(marker);
          if (at < 0) continue;
          td.append(document.createTextNode(rest.slice(0, at + 1)));
          rest = rest.slice(at + marker.length);
          let a = el('a', ' [' + n + ']');
          a.href = '#evidence-' + n;
          a.onclick = () => {
            let target = document.getElementById('evidence-' + n);
            if (target) target.open = true;
          };
          td.append(a);
        }
        td.append(document.createTextNode(rest));
        tr.append(td);
      }
      table.append(tr);
    }
    root.append(table);
  }
  for (const warning of r.warnings || []) root.append(el('p', warning, 'notice'));
  if (r.entity_gaps?.length) {
    const details = el('details');
    details.open = !r.rows?.length;
    details.append(el('summary', t('gaps') + ' (' + r.entity_gaps.length + ')'));
    const list = el('ul');
    for (const gap of r.entity_gaps)
      list.append(el('li', gap.entity + ' · ' + gap.aspect + ' (' + gap.reason + ')'));
    details.append(list);
    root.append(details);
  }
  let records = r.references || [],
    evidence = r.evidence || [];
  if (tab === 'search') {
    let family = $('#family').value,
      year = $('#year').value;
    evidence = evidence.filter((x) => {
      let ref = records.find((y) => y.reference === x.reference) || {};
      let kind = ref.source_type || x.reference?.split(':')[0];
      return (
        (!family ||
          (family === 'papers' ? ['papers', 'zotero'].includes(kind) : family === kind)) &&
        (!year || String(ref.year) === year)
      );
    });
    const visible = new Set(evidence.map((item) => item.reference));
    records = records.filter((record) => visible.has(record.reference));
  }
  if (!evidence.length && !r.answer) {
    root.append(el('p', t(r.failure_stage || 'none')));
    if (tab === 'ask' && r.failure_stage) {
      const inspect = el('button', t('inspect'));
      inspect.type = 'button';
      inspect.onclick = () => {
        setTab('search');
        $('#family').value = '';
        $('#year').value = '';
        $('#form').requestSubmit();
      };
      root.append(inspect);
    }
  }
  evidence.forEach((x, i) => {
    let d = citation(x, i + 1, records);
    d.id = 'evidence-' + (i + 1);
    if (tab === 'search') {
      let q = $('#text').value.trim().split(/\s+/).filter(Boolean);
      let quote = d.querySelector('blockquote');
      let text = quote.textContent;
      quote.replaceChildren();
      if (q.length) {
        let pattern = new RegExp(
          '(' + q.map((v) => v.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|') + ')',
          'gi',
        );
        text
          .split(pattern)
          .forEach((part, j) =>
            quote.append(j % 2 ? el('mark', part) : document.createTextNode(part)),
          );
      } else quote.textContent = text;
    }
    root.append(d);
  });
  if (records.length) {
    let bar = el('div', '', 'controls');
    for (let [label, fmt] of [
      ['copy', 'bibtex'],
      ['exportc', 'csl'],
      ['exportr', 'ris'],
    ]) {
      let b = el('button', t(label));
      b.onclick = async () => {
        try {
          let x = await api('cite', { references: records.map((r) => r.reference) });
          if (fmt === 'bibtex') await navigator.clipboard.writeText(x[fmt]);
          else {
            let a = el('a');
            a.href = URL.createObjectURL(new Blob([x[fmt]], { type: 'text/plain' }));
            a.download = 'references.' + (fmt === 'csl' ? 'json' : 'ris');
            a.click();
            URL.revokeObjectURL(a.href);
          }
        } catch (e) {
          root.append(el('p', e.message));
        }
      };
      bar.append(b);
    }
    root.append(bar);
  }
}
function setTab(name) {
  activeRequest?.abort();
  activeRequest = null;
  tab = name;
  document
    .querySelectorAll('nav button')
    .forEach((b) => b.setAttribute('aria-current', b.dataset.tab === tab));
  $('#query').hidden = !['ask', 'search', 'verify'].includes(tab);
  $('#library').hidden = tab !== 'library';
  $('#code').hidden = tab !== 'code';
  $('#deep-label').hidden = tab !== 'ask';
  $('#filters').hidden = tab !== 'search';
  last = null;
  $('#result').replaceChildren();
  translate();
  if (tab === 'library' || tab === 'code') loadLibrary();
}
async function loadLibrary() {
  try {
    sources = await api('sources');
    let out = $('#documents');
    out.replaceChildren();
    let select = $('#code-file');
    select.replaceChildren();
    sources.forEach((s) => {
      let author = (s.authors || [])
        .map((a) => (typeof a === 'string' ? a : [a.given, a.family].filter(Boolean).join(' ')))
        .join(', ');
      out.append(el('div', `${s.title} · ${author} · ${s.year || '—'} · ${s.source_type}`, 'card'));
      if (s.source_type === 'code') {
        let o = el('option', s.title || s.reference);
        o.value = s.reference.split(':').slice(1).join(':');
        select.append(o);
      }
    });
    let d = await api('digest');
    $('#digest').replaceChildren(el('pre', d ? JSON.stringify(d, null, 2) : t('none')));
  } catch (e) {
    $('#documents').textContent = e.message;
  }
}
let activeRequest = null;
$('#form').onsubmit = async (e) => {
  e.preventDefault();
  if (activeRequest) activeRequest.abort();
  let controller = new AbortController();
  activeRequest = controller;
  last = null;
  let root = $('#result'),
    started = Date.now(),
    progress = el('div', '', 'progress'),
    spinner = el('span', '', 'spinner'),
    label = el('span'),
    cancel = el('button', lang === 'es' ? 'Cancelar' : 'Cancel');
  cancel.type = 'button';
  cancel.onclick = () => controller.abort();
  progress.append(spinner, label, cancel);
  root.replaceChildren(progress);
  let update = () =>
    (label.textContent = t('loading') + ' ' + Math.floor((Date.now() - started) / 1000) + 's');
  update();
  let timer = setInterval(update, 1000);
  try {
    let deep = tab === 'ask' && $('#deep').checked;
    const response = await api(
      'query/' + tab,
      { text: $('#text').value, abstention: deep ? 'off' : $('#abstention').value, deep },
      controller.signal,
    );
    if (activeRequest === controller) {
      last = response;
      showResult();
    }
  } catch (e) {
    if (activeRequest === controller)
      root.textContent =
        e.name === 'AbortError'
          ? lang === 'es'
            ? 'Solicitud cancelada.'
            : 'Request cancelled.'
          : e.message;
  } finally {
    clearInterval(timer);
    if (activeRequest === controller) activeRequest = null;
  }
};
async function loadStatus() {
  let root = $('#status');
  try {
    let state = await api('status');
    root.replaceChildren();
    if (!state.index_present) {
      let d = el(
        'div',
        lang === 'es'
          ? 'No hay índice. Sincroniza la biblioteca para empezar. '
          : 'No index found. Sync the library to get started. ',
        'notice',
      );
      let b = el('button', t('sync'));
      b.onclick = () => {
        setTab('library');
        $('#sync').click();
      };
      d.append(b);
      root.append(d);
    }
    if (!state.ollama_reachable)
      root.append(
        el(
          'div',
          lang === 'es'
            ? 'No se puede conectar con Ollama. Inicia Ollama y comprueba la URL configurada.'
            : 'Ollama is unreachable. Start Ollama and check the configured backend URL.',
          'notice',
        ),
      );
    if (!state.reranker_enabled)
      root.append(
        el(
          'div',
          lang === 'es'
            ? 'El reranker está desactivado. La abstención no está disponible.'
            : 'The reranker is disabled. Calibrated abstention is unavailable.',
          'notice',
        ),
      );
  } catch (e) {
    root.textContent = e.message;
  }
}
$('#text').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    $('#form').requestSubmit();
  }
});
document.addEventListener('keydown', (e) => {
  if (e.key === '/' && !/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) {
    e.preventDefault();
    setTab('search');
    $('#text').focus();
  }
});
document.querySelectorAll('nav button').forEach((b) => (b.onclick = () => setTab(b.dataset.tab)));
$('#language').onchange = (e) => {
  lang = e.target.value;
  translate();
  if (!activeRequest) showResult();
  loadStatus();
};
$('#theme').onclick = () => document.body.classList.toggle('dark');
$('#family').onchange = showResult;
$('#year').oninput = showResult;
$('#sync').onclick = async () => {
  try {
    await api('sync', {});
    let timer = setInterval(async () => {
      try {
        let j = await api('job');
        $('#job').textContent = j.error || j.progress;
        if (j.state !== 'running') {
          clearInterval(timer);
          loadLibrary();
          loadStatus();
        }
      } catch (e) {
        clearInterval(timer);
        $('#job').textContent = e.message;
      }
    }, 1000);
  } catch (e) {
    $('#job').textContent = e.message;
  }
};
$('#link').onclick = async () => {
  let root = $('#links');
  root.textContent = t('loading');
  try {
    let r = await api('links', { target: $('#code-file').value });
    root.replaceChildren();
    for (let x of r.results || []) {
      for (let l of x.links || []) {
        let card = el('div', '', 'card');
        card.append(
          el('strong', `${x.code?.symbol || ''} · ${l.verdict || ''}`),
          el('blockquote', l.quote || ''),
        );
        let ref = l.reference || l.paper?.reference;
        if (ref) {
          let b = el('button', t('coverage'));
          b.onclick = async () => {
            try {
              b.disabled = true;
              const coverage = await api('coverage', { reference: ref });
              const list = el('ul');
              for (const component of coverage.components || []) {
                const item = el('li');
                item.append(el('strong', component.name + ' · ' + component.status));
                item.append(el('p', component.description), el('blockquote', component.quote));
                for (const match of component.implementations || [])
                  item.append(el('code', match.location + ' · ' + match.verdict));
                list.append(item);
              }
              b.replaceWith(list.children.length ? list : el('p', t('none')));
            } catch (e) {
              b.disabled = false;
              card.append(el('p', e.message));
            }
          };
          card.append(b);
        }
        root.append(card);
      }
    }
    if (!root.children.length) root.textContent = t('none');
  } catch (e) {
    root.textContent = e.message;
  }
};
translate();
setTab('ask');

api('settings')
  .then((s) => {
    lang = s.language;
    translate();
  })
  .catch(() => {});

loadStatus();
