// Web Worker : télécharge le modèle, l'entraîne et répond, sans bloquer la page.
import { creer, REGLAGES } from './moteur.js';

let m, d, titres;
const dire = (type, x = {}) => postMessage({ type, ...x });

async function telecharger(fichier) {
  const r = await fetch(new URL(fichier, import.meta.url));
  if (!r.ok) throw new Error(`${fichier} : réponse ${r.status}.`);
  return r;
}
async function preparerMoteur() {
  if (m) return;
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
  titres = d.actions.map((a) => a.titre);
  m = await creer(octets.buffer, infos, await wasm.arrayBuffer());
}
const juste = (p, lot) => p.filter((c, i) => c === lot[i][1]).length;
function lire(lot) {
  lot.forEach(([t], i) => { m.debut(t); if (i % 8 === 0) dire('avancement', { etape: 'lecture', part: i / lot.length }); });
}
const partir = (lot) => m.preparer(lot.map((x) => x[0]), d.actions.map((a) => a.description));
let entraine = false;

const actions = {
  // Chapitre 5
  async charger() {
    await preparerMoteur();
    lire([...d.apprentissage, ...d.validation]);
    partir(d.apprentissage);
    dire('pret', { titres, avant: juste(m.noter(d.validation), d.validation), total: d.validation.length });
  },
  entrainer({ n }) {
    const lot = d.apprentissage.slice(0, n), t0 = performance.now();
    partir(lot);
    const avant = juste(m.noter(d.validation), d.validation);
    let controle;
    for (const e of m.entrainer(lot, REGLAGES[n])) {
      if (e.fin) { controle = m.noter(d.validation); dire('passe', { ...e, juste: juste(controle, d.validation), total: d.validation.length }); }
      else dire('avancement', { etape: 'entrainement', part: e.avancement });
    }
    entraine = true;
    const apres = juste(controle, d.validation);
    dire('entraine', { n, avant, apres, total: controle.length, secondes: (performance.now() - t0) / 1000, sauvegarde: m.sauver({ n, avant, apres, controle }) });
  },
  repondre({ texte }) {
    dire('reponse', { texte, avant: m.predire(texte, false), apres: entraine ? m.predire(texte, true) : null });
  },
  // Chapitre 6
  async examiner({ sauvegarde }) {
    await preparerMoteur();
    const infos = m.reprendre(sauvegarde, d.actions.length);
    lire(d.test);
    const avant = m.noter(d.test, false), apres = m.noter(d.test, true), supprimer = d.actions.findIndex((a) => a.nom === 'calendar_remove');
    dire('examen', {
      n: infos.n, total: d.test.length, avant: juste(avant, d.test), apres: juste(apres, d.test),
      suppressions: apres.filter((c, i) => c === supprimer && d.test[i][1] !== supprimer).length,
      erreurs: d.test.map(([texte, c], i) => ({ texte, attendu: titres[c], choisi: titres[apres[i]], ok: apres[i] === c })).filter((x) => !x.ok),
    });
  },
  // Chapitre 7
  async verifier({ sauvegarde }) { dire('verifie', await controler(sauvegarde)); },
  async importer({ sauvegarde }) { dire('importe', { ...await controler(sauvegarde), sauvegarde }); },
};
async function controler(sauvegarde) {
  await preparerMoteur();
  const { controle, n } = m.reprendre(sauvegarde, d.actions.length);
  if (!Number.isInteger(n) || !Array.isArray(controle) || controle.length !== d.validation.length) throw new Error('Cette sauvegarde ne contient pas les réponses de contrôle.');
  lire(d.validation);
  return { n, total: controle.length, pareilles: m.noter(d.validation).filter((c, i) => c === controle[i]).length };
}
onmessage = async ({ data }) => {
  try { await actions[data.action](data); } catch (e) {
    dire('erreur', { action: e instanceof WebAssembly.CompileError ? 'moteur' : data.action, message: e.message });
  }
};
