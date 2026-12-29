const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const dialog = document.querySelector('dialog');
const replays = [...document.querySelectorAll('.gallery a')];
const player = dialog.querySelector('video');
const motion = document.querySelector('#motion');
const visible = new Set();
let selected = 0;
let enabled = !reduced.matches;

for (const link of replays) link.querySelector('video').dataset.src = link.href;

// Stream only the visible automatic replays. The reader controls the full
// bicycle recording and the expanded views independently.
function updatePlayback() {
  motion.querySelector('use').setAttribute('href', enabled ? '#pause' : '#play');
  motion.title = enabled ? 'Pause animations' : 'Play animations';
  motion.setAttribute('aria-label', motion.title);
  for (const video of document.querySelectorAll('video[data-src]')) {
    if (!enabled || document.hidden || dialog.open || !visible.has(video)) {
      video.pause();
      continue;
    }
    if (!video.src) video.src = video.dataset.src;
    if (video.paused) video.play().catch(error => {
      if (error.name === 'NotAllowedError' && enabled) {
        enabled = false;
        updatePlayback();
      }
    });
  }
}
const observer = new IntersectionObserver(entries => {
  for (const entry of entries) {
    if (entry.isIntersecting) visible.add(entry.target);
    else visible.delete(entry.target);
  }
  updatePlayback();
});
document.querySelectorAll('video[data-src]').forEach(video => observer.observe(video));
motion.hidden = false;
motion.addEventListener('click', () => {
  enabled = !enabled;
  updatePlayback();
});
reduced.addEventListener('change', () => {
  enabled = !reduced.matches;
  updatePlayback();
});
document.addEventListener('visibilitychange', updatePlayback);
updatePlayback();

function showReplay(index) {
  selected = (index + replays.length) % replays.length;
  const link = replays[selected];
  dialog.querySelector('h2').textContent = link.textContent.trim();
  dialog.querySelector('p').textContent = link.dataset.info;
  const guide = dialog.querySelector('a');
  guide.href = 'https://github.com/NickG-NZ/rapide/blob/main/' + link.dataset.guide;
  guide.querySelector('span').textContent = link.dataset.link;
  dialog.querySelector('.switcher span').textContent = (selected + 1) + ' / ' + replays.length;
  player.poster = link.querySelector('video').poster;
  player.src = link.href;
  if (!dialog.open) dialog.showModal();
  updatePlayback();
  player.play().catch(() => {}); // Native controls remain available if play is blocked.
}

replays.forEach((link, i) => {
  link.setAttribute('aria-haspopup', 'dialog');
  link.addEventListener('click', event => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    showReplay(i);
  });
});
dialog.querySelector('.next').addEventListener('click', () => showReplay(selected + 1));
dialog.querySelector('.back').addEventListener('click', () => showReplay(selected - 1));
dialog.querySelector('.close').addEventListener('click', () => dialog.close());
dialog.addEventListener('click', event => {
  if (event.target !== dialog) return;
  const bounds = dialog.getBoundingClientRect();
  if (event.clientX < bounds.left || event.clientX > bounds.right ||
      event.clientY < bounds.top || event.clientY > bounds.bottom) dialog.close();
});
dialog.addEventListener('close', () => {
  player.pause();
  updatePlayback();
});
for (const button of document.querySelectorAll('.code-head button')) {
  if (!navigator.clipboard) continue;
  button.hidden = false;
  const label = button.querySelector('span');
  label.setAttribute('aria-live', 'polite');
  const code = button.parentElement.nextElementSibling;
  button.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(code.textContent);
      label.textContent = 'Copied';
    } catch {
      window.getSelection().selectAllChildren(code);
      label.textContent = 'Selected';
    }
    setTimeout(() => { label.textContent = 'Copy'; }, 2000);
  });
}

// A block can couple two different joints only through a common moving
// body. Each list in "bodies" gives the zero-based joint IDs on one body.
// In particular, the two static mounts of the bimanual example do not couple.
function chain(first, count) {
  return Array.from({length: count - 1}, (_, i) => [first + i, first + i + 1]);
}
const left = [[41,192],[41,155],[31,120],[42,83],[69,57],[87,89],[100,127],[131,114]];
const mechanisms = {
  arm: {
    points: [[38,189],[37,137],[65,98],[115,90],[149,51],[204,52],[252,86]],
    bodies: chain(0, 7),
    description: 'Only neighboring hinges share a link on a serial arm.'
  },
  legs: {
    points: [[106,75],[68,51],[24,64],[204,75],[242,51],[286,64],
             [106,149],[68,173],[24,160],[204,149],[242,173],[286,160]],
    bodies: [chain(0,3),chain(3,3),chain(6,3),chain(9,3)].flat().concat([[0,3,6,9]]),
    description: 'The four hips share a trunk, so each hip couples directly to the other three.'
  },
  payload: {
    points: [...left, ...left.map(([x,y]) => [310-x,y])],
    bodies: [...chain(0,8), ...chain(8,8), [7,15]],
    description: 'The shared payload couples the two wrists even though the arms have separate fixed bases.'
  }
};

function svgElement(parent, name, attributes, label) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (label !== undefined) node.textContent = label;
  parent.appendChild(node);
  return node;
}
function showStructure(name) {
  const figure = document.querySelector('.coupling');
  const drawing = figure.querySelector('.mechanism');
  const matrix = figure.querySelector('.matrix');
  const {points, bodies, description} = mechanisms[name];
  const n = points.length;
  const size = 194 / n;
  const cells = [];
  drawing.replaceChildren();
  matrix.replaceChildren();
  for (const button of figure.querySelectorAll('button')) {
    button.setAttribute('aria-pressed', button.dataset.model === name);
  }
  for (const body of bodies) {
    if (body.length === 4) {
      svgElement(drawing, 'rect', {x:96,y:66,width:118,height:92,rx:18,fill:'#dce6ed'});
      svgElement(drawing, 'text', {x:155,y:112,fill:'#324e64'}, 'Trunk');
    } else {
      const [[x1,y1],[x2,y2]] = body.map(j => points[j]);
      svgElement(drawing, 'line', {x1,y1,x2,y2});
    }
  }
  if (name !== 'legs') {
    for (const i of name === 'arm' ? [0] : [0,8]) {
      const [x,y] = points[i];
      svgElement(drawing, 'path', {d:`M${x-20} ${y+16}h40l-11 -15h-18z`,fill:'#536575'});
    }
  }
  if (name === 'payload') {
    svgElement(drawing, 'rect', {x:129,y:95,width:52,height:38,rx:4,fill:'#8ba4b6'});
  }
  for (let i = 0; i < n; i++) {
    const mid = (i + .5) * size;
    svgElement(matrix, 'text', {x:13,y:23+mid}, i+1);
    svgElement(matrix, 'text', {x:26+mid,y:10}, i+1);
    for (let j = 0; j < n; j++) {
      const square = svgElement(matrix, 'rect', {
        x:26+j*size, y:23+i*size, width:size-1.5, height:size-1.5, rx:1.3
      });
      if (i === j || bodies.some(body => body.includes(i) && body.includes(j))) {
        cells.push({i,j,square});
      }
    }
  }
  const joints = points.map(([x,y], i) => {
    const group = svgElement(drawing, 'g', {role:'button', tabindex:0, 'aria-label':'Joint ' + (i+1)});
    svgElement(group, 'circle', {cx:x,cy:y,r:12});
    svgElement(group, 'text', {x,y}, i+1);
    group.addEventListener('click', () => highlight(i));
    group.addEventListener('keydown', event => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        highlight(i);
      }
    });
    return group;
  });
  function highlight(pick) {
    const neighbors = cells.filter(({i}) => i === pick).map(({j}) => j);
    joints.forEach((group,i) => {
      group.setAttribute('aria-pressed', pick === i);
      group.setAttribute('class', i === pick ? 'active' : neighbors.includes(i) ? 'neighbor' : '');
    });
    for (const {i,j,square} of cells) {
      square.setAttribute('class', i === pick || j === pick ? 'active' : i === j ? 'diagonal' : 'coupled');
    }
  }
  highlight({arm:3,legs:0,payload:7}[name]);
  figure.querySelector('figcaption span').textContent =
    `${description} Only ${cells.length} of ${n*n} blocks can be nonzero before elimination.`;
  figure.hidden = false;
}
for (const button of document.querySelectorAll('[data-model]')) {
  button.addEventListener('click', () => showStructure(button.dataset.model));
}
showStructure('legs');
