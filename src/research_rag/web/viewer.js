const reference = new URLSearchParams(location.search).get('ref');
const source = document.querySelector('#source'),
  message = document.querySelector('#message');
async function load() {
  if (!reference) throw Error('Missing source reference');
  document.querySelector('#title').textContent = reference;
  let response = await fetch('/api/source/' + encodeURIComponent(reference));
  if (!response.ok) throw Error('Source not found');
  let text = await response.text();
  for (let [index, line] of text.split('\n').entries()) {
    let row = document.createElement('span');
    row.className = 'source-line';
    row.id = 'L' + (index + 1);
    let number = document.createElement('a');
    number.href = '#L' + (index + 1);
    number.textContent = String(index + 1);
    number.className = 'line-number';
    row.append(number, document.createTextNode(line + '\n'));
    source.append(row);
  }
  message.remove();
  highlight();
}
function highlight() {
  document
    .querySelectorAll('.source-line.highlight')
    .forEach((row) => row.classList.remove('highlight'));
  let match = location.hash.match(/^#L(\d+)(?:-L(\d+))?$/);
  if (!match) return;
  let start = Number(match[1]),
    end = Number(match[2] || match[1]);
  for (let i = start; i <= Math.min(end, source.children.length); i++)
    document.getElementById('L' + i)?.classList.add('highlight');
  document.getElementById('L' + start)?.scrollIntoView({ block: 'center' });
}
window.addEventListener('hashchange', highlight);
load().catch((error) => (message.textContent = error.message));
