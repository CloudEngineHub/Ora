// Line icons (24-unit grid, stroke = currentColor). icon(name) -> <svg>.
const P = {
  history: '<path d="M3 12a9 9 0 1 0 3-6.7"/><path d="M3 4v4h4"/><path d="M12 7v5l3 2"/>',
  gear: '<circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z"/>',
  send: '<path d="M4 12 20 4l-4.5 16-3.8-6.7z"/><path d="M11.7 13.3 20 4"/>',
  home: '<path d="M4 11.5 12 5l8 6.5"/><path d="M6.5 10v9h11v-9"/><path d="M10.5 19v-5h3v5"/>',
  bed: '<path d="M3 6v13M3 15h18v4M21 15v-2.5a2.5 2.5 0 0 0-2.5-2.5H11v5"/><circle cx="7" cy="11.5" r="1.8"/>',
  chevDown: '<path d="M4 6.5 12 18.5 20 6.5" fill="currentColor" stroke="none"/>',
  chevUp: '<path d="M4 17.5 12 5.5 20 17.5" fill="currentColor" stroke="none"/>',
  station: '<rect x="3.5" y="13" width="17" height="3" rx="1"/><path d="M6 16v4M18 16v4M8 13V9l3-3 3 2"/><circle cx="15.5" cy="8.5" r="1.3"/>',
  play: '<path d="M7 4.5v15l12.5-7.5z"/>',
  pause: '<path d="M7 5h3.2v14H7zM13.8 5H17v14h-3.2z"/>',
  step: '<path d="M5 5v14l9-7zM17 5v14"/>',
  reset: '<path d="M4 12a8 8 0 1 0 2.4-5.7"/><path d="M4 4.5V9h4.5"/>',
  close: '<path d="M6 6l12 12M18 6L6 18"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  // articulated arm: base, two links, gripper
  robot: '<path d="M4 20h9"/><path d="M8.5 20v-4"/><circle cx="8.5" cy="14.5" r="1.6"/><path d="M9.6 13.4l4.6-5"/><circle cx="15.2" cy="7.3" r="1.5"/><path d="M16.6 7.8l2.6 2.2"/><path d="M18.4 11.6l2.1-1.1M19.6 9.3l1.4-2"/>',
  // scene: a stage (frame, valance, floor) with hills and a sun
  scene: '<path d="M4 18.5v-14h16v14"/><rect x="2.5" y="18.5" width="19" height="3" rx="1"/><path d="M4 7.6q2 2.4 4 0 2 2.4 4 0 2 2.4 4 0 2 2.4 4 0"/><path d="M6.2 18.5l4-5.3 3.2 4M12.4 15.9l2.3-2.9 3.4 5.5"/><circle cx="15.6" cy="10.9" r="1.2"/>',
  box: '<path d="M4 8V4h4M16 4h4v4M20 16v4h-4M8 20H4v-4"/><rect x="8" y="8" width="8" height="8" rx="1" stroke-dasharray="2 2"/>',
  point: '<circle cx="12" cy="12" r="6.5"/><circle cx="12" cy="12" r="1.6" fill="currentColor"/><path d="M12 2.5v3M12 18.5v3M2.5 12h3M18.5 12h3"/>',
  image: '<rect x="3" y="4.5" width="18" height="15" rx="2"/><circle cx="8.5" cy="9.5" r="1.6"/><path d="M21 16l-5-5-8.5 8.5"/>',
  video: '<rect x="3" y="5.5" width="13" height="13" rx="2"/><path d="M16 10l5-3v10l-5-3z"/>',
  sliders: '<path d="M4 7h9M17 7h3M4 17h3M11 17h9"/><circle cx="15" cy="7" r="2"/><circle cx="9" cy="17" r="2"/>',
  mic: '<rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/>',
  speaker: '<path d="M4 9.5h3.5L12 5.5v13l-4.5-4H4z"/><path d="M15.5 9a4 4 0 0 1 0 6M18 6.5a7.5 7.5 0 0 1 0 11"/>',
  speakerOff: '<path d="M4 9.5h3.5L12 5.5v13l-4.5-4H4z"/><path d="M16 9.5l5 5M21 9.5l-5 5"/>',
  act: '<path d="M5 12h12"/><path d="M13 6l6 6-6 6"/>',
  msg: '<path d="M4 5.5h16v10.5H10l-4.5 3.5V16H4z"/>',
  ask: '<path d="M4 5.5h16v10.5H10l-4.5 3.5V16H4z"/><path d="M10.2 9a1.9 1.9 0 1 1 2.6 1.8c-.5.2-.8.6-.8 1.1v.3"/><path d="M12 14.2v.1"/>',
  top: '<path d="M5 4h14"/><path d="M12 20V8M7 13l5-5 5 5"/>',
  bottom: '<path d="M5 20h14"/><path d="M12 4v12M7 11l5 5 5-5"/>',
  expand: '<path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/>',
  collapse: '<path d="M9 4v5H4M15 4v5h5M9 20v-5H4M15 20v-5h5"/>',
  search: '<circle cx="10.5" cy="10.5" r="6"/><path d="M15 15l5 5"/>',
  list: '<path d="M8 6h12M8 12h12M8 18h12"/><circle cx="4" cy="6" r=".8" fill="currentColor"/><circle cx="4" cy="12" r=".8" fill="currentColor"/><circle cx="4" cy="18" r=".8" fill="currentColor"/>',
  eye: '<path d="M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12z"/><circle cx="12" cy="12" r="2.8"/>',
  dice: '<rect x="4" y="4" width="16" height="16" rx="3"/><circle cx="9" cy="9" r=".9" fill="currentColor"/><circle cx="15" cy="15" r=".9" fill="currentColor"/><circle cx="15" cy="9" r=".9" fill="currentColor"/><circle cx="9" cy="15" r=".9" fill="currentColor"/>',
  crop: '<path d="M6 2v14a2 2 0 0 0 2 2h14"/><path d="M2 6h14a2 2 0 0 1 2 2v14"/>',
  cams: '<rect x="3" y="6" width="12" height="12" rx="2"/><path d="M15 10.5l6-3.5v10l-6-3.5"/>',
  chunk: '<circle cx="5" cy="17" r="1.8"/><circle cx="10" cy="13" r="1.8"/><circle cx="15" cy="10" r="1.8"/><circle cx="20" cy="8" r="1.8"/>',
  ground: '<rect x="4" y="6" width="11" height="9" rx="1"/><path d="M15 15l5 5"/><path d="M4 19h6"/>',
  view: '<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z"/><path d="M12 12l8-4.5M12 12v9M12 12L4 7.5"/>',
  moon: '<path d="M20 14.5A8.5 8.5 0 0 1 9.5 4a8.5 8.5 0 1 0 10.5 10.5z"/>',
  wrench: '<path d="M14.5 6.5a4 4 0 0 0 5 5L12 19a2.1 2.1 0 0 1-3-3z"/><path d="M14.5 6.5L17 4l3 3-2.5 2.5"/>',
  check: '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
  gripper: '<path d="M12 3v5"/><path d="M7 8h10"/><path d="M7 8v8l2.5 3M17 8v8l-2.5 3"/>',
  rec: '<circle cx="12" cy="12" r="7.5"/><circle cx="12" cy="12" r="3.2" fill="currentColor"/>',  // record (idle)
  recOn: '<circle cx="12" cy="12" r="6" fill="currentColor"/>',  // recording
  crank: '<path d="M12 3v4"/><circle cx="12" cy="10" r="3"/><path d="M9.5 12l-3 6.5M14.5 12l3 6.5"/><path d="M6.5 18.5h3M14.5 18.5h3"/>',
};
export function icon(name, cls = '') {
  const s = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  s.setAttribute('viewBox', '0 0 24 24'); s.setAttribute('aria-hidden', 'true'); if (cls) s.setAttribute('class', cls);
  s.innerHTML = P[name] || ''; return s;
}
export const ICONS = Object.keys(P);
