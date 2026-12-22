// Web Worker : télécharge le modèle, l'entraîne et répond, sans bloquer la page.
import { creer, REGLAGES } from './moteur.js';

let m, d, titres;
const dire = (type, x = {}) => postMessage({ type, ...x });
const chemin = (f) => new URL(f, import.meta.url);

async function telecharger(fichier) {
  const r = await fetch(chemin(fichier));
  if (!r.ok) throw new Error(`${fichier} : réponse ${r.status}`);
  return r;
}
async function charger() {
  const [meta, donnees, wasm, bin] = await Promise.all(['modele.json', 'donnees.json', 'moteur.wasm', 'modele.bin'].map(telecharger));
  const infos = await meta.json();
  const fin = infos.tenseurs.at(-1), taille = fin.debut + 4 * fin.forme[0];
  const octets = new Uint8Array(taille), lecteur = bin.body.getReader();
  let recu = 0;
  for (;;) {
    const { done, value } = await lecteur.read();
    if (done) break;
    if (recu + value.length > taille) throw new Error('Fichier du modèle plus long que prévu.');
    octets.set(value, recu); recu += value.length;
    dire('avancement', { etape: 'telechargement', part: recu / taille });
  }
  if (recu !== taille) throw new Error('Téléchargement incomplet.');
  d = await donnees.json();
  m = await creer(octets.buffer, infos, await wasm.arrayBuffer());
  titres = d.actions.map((a) => a.titre);
}
const juste = (p, lot) => p.filter((c, i) => c === lot[i][1]).length;
let dernier = 0;
function lecture(lot) {
  lot.forEach(([t], i) => { m.debut(t); if (i % 8 === 0) dire('avancement', { etape: 'lecture', part: i / lot.length }); });
}

const actions = {
  async charger() {
    await charger();
    lecture([...d.apprentissage, ...d.validation]);
    m.preparer(d.apprentissage.map((x) => x[0]), d.actions.map((a) => a.description));
    dire('pret', { titres, avant: juste(m.noter(d.validation), d.validation), total: d.validation.length });
  },
  entrainer({ n }) {
    const lot = d.apprentissage.slice(0, n), t0 = performance.now();
    m.preparer(lot.map((x) => x[0]), d.actions.map((a) => a.description));
    const avant = juste(m.noter(d.validation), d.validation);
    dernier = n;
    for (const e of m.entrainer(lot, REGLAGES[n])) {
      if (e.fin) dire('passe', { ...e, juste: juste(m.noter(d.validation), d.validation), total: d.validation.length });
      else dire('avancement', { etape: 'entrainement', part: e.avancement });
    }
    dire('entraine', { n, avant, secondes: (performance.now() - t0) / 1000 });
  },
  repondre({ texte }) {
    dire('reponse', { texte, avant: m.predire(texte, false), apres: dernier ? m.predire(texte, true) : null });
  },
  test() {
    lecture(d.test);
    const avant = m.noter(d.test, false), apres = m.noter(d.test, true);
    dire('test', {
      n: dernier, total: d.test.length, avant: juste(avant, d.test), apres: juste(apres, d.test),
      erreurs: d.test.map(([texte, c], i) => ({ texte, attendu: titres[c], choisi: titres[apres[i]], ok: apres[i] === c })).filter((x) => !x.ok),
    });
  },
};
onmessage = async ({ data }) => {
  try { await actions[data.action](data); } catch (e) { dire('erreur', { action: e instanceof WebAssembly.CompileError ? 'moteur' : data.action, message: e.message }); }
};
