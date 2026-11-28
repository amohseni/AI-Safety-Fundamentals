// Anonymous counting of page views and a few events, with GoatCounter (https://www.goatcounter.com).
// No cookie is set and nothing the reader writes is sent. What is sent: the address of the page, the
// referring address, the screen size, and for an event its name (for example "question 2.5-c1 right").
// The GoatCounter script is vendored at docs/vendor/goatcounter/count.js; only the count itself goes
// to GoatCounter's server.
//
// SITE is the GoatCounter site code (the "xyz" of xyz.goatcounter.com). While it is empty, nothing is
// counted. Counting also stays off anywhere but the published site, and for a reader whose browser
// sends Do Not Track or Global Privacy Control.
const SITE = 'primer-on-ai';
const HOSTS = ['aydinmohseni.com', 'www.aydinmohseni.com'];

// A test may set window.PRIMER_COUNT = { site, hosts } before the page loads.
const cfg = () => ({ site: SITE, hosts: HOSTS, ...(globalThis.PRIMER_COUNT || {}) });
function off() {
  try {
    const { site, hosts } = cfg();
    return !site || !hosts.includes(location.hostname) ||
      navigator.doNotTrack === '1' || navigator.globalPrivacyControl === true;
  } catch { return true; }
}

let loading = null;
function load() {
  if (loading) return loading;
  loading = new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.async = true;
    s.dataset.goatcounter = `https://${cfg().site}.goatcounter.com/count`;
    if (globalThis.PRIMER_COUNT) s.dataset.goatcounterSettings = JSON.stringify({ allow_local: true });
    s.src = new URL('../../vendor/goatcounter/count.js', import.meta.url).href;
    s.onload = resolve; s.onerror = reject;
    document.head.append(s);
  });
  return loading;
}

// Counts the page view. The vendored script does this itself when it loads.
export function countPage() {
  if (!off()) load().catch(() => {});
}

// Counts one event by name. Failures are silent: counting must never disturb the page.
export function countEvent(name) {
  if (off()) return;
  load().then(() => globalThis.goatcounter.count({ path: name, title: name, event: true })).catch(() => {});
}
