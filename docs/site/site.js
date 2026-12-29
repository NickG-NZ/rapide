const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const dialog = document.querySelector('dialog');
const replays = [...document.querySelectorAll('.gallery a')];
const player = dialog.querySelector('video');
let selected = 0;

// Load each movie on demand. Cards outside the viewport keep their last frame.
const groups = [
  { videos: [document.querySelector('.hero video')], button: document.querySelector('#hero-toggle') },
  { videos: replays.map(link => link.querySelector('video')), button: document.querySelector('#gallery-toggle') }
];
replays.forEach((link, i) => { groups[1].videos[i].dataset.src = link.href; });

const visible = new Set();
function updatePlayback() {
  for (const group of groups) {
    const { videos, button, enabled } = group;
    const action = enabled ? 'Pause' : 'Play';
    button.querySelector('use').setAttribute('href', enabled ? '#pause' : '#play');
    const label = button.querySelector('span');
    if (label) label.textContent = action + ' all';
    else button.setAttribute('aria-label', action + ' ANYmal C simulation');

    for (const video of videos) {
      if (!enabled || document.hidden || dialog.open || !visible.has(video)) {
        video.pause();
        continue;
      }
      if (!video.src) video.src = video.dataset.src;
      if (video.paused) video.play().catch(error => {
        // Mobile power-saving modes can require an explicit tap to start.
        if (error.name === 'NotAllowedError' && group.enabled) {
          group.enabled = false;
          updatePlayback();
        }
      });
    }
  }
}

const observer = new IntersectionObserver(entries => {
  for (const entry of entries) {
    if (entry.isIntersecting) visible.add(entry.target);
    else visible.delete(entry.target);
  }
  updatePlayback();
});
for (const group of groups) {
  group.enabled = !reduced.matches;
  group.videos.forEach(video => observer.observe(video));
  group.button.hidden = false;
  group.button.addEventListener('click', () => {
    group.enabled = !group.enabled;
    updatePlayback();
  });
}
reduced.addEventListener('change', () => {
  groups.forEach(group => { group.enabled = !reduced.matches; });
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
