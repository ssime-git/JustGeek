// Ateliers des chapitres 5 (entraîner), 6 (examiner) et 7 (retrouver). Le calcul se fait dans assets/finetune/travailleur.js.
// La correction apprise au chapitre 5 est gardée dans ce navigateur, pour les deux chapitres suivants.
(() => {
  const CLE = 'jg-correction';
  const nombre = (x, n = 0) => x.toLocaleString('fr-FR', { minimumFractionDigits: n, maximumFractionDigits: n });
  const ETAPES = {
    telechargement: 'Téléchargement du modèle', lecture: 'Le modèle lit les phrases', entrainement: 'Entraînement',
  };
  const memoire = {
    lire() {
      try { const t = localStorage.getItem(CLE); return t ? Uint8Array.from(atob(t), (c) => c.charCodeAt(0)).buffer : null; } catch { return null; }
    },
    ecrire(tampon) {
      try {
        let t = ''; for (const o of new Uint8Array(tampon)) t += String.fromCharCode(o);
        localStorage.setItem(CLE, btoa(t)); return true;
      } catch { return false; }
    },
    effacer() { try { localStorage.removeItem(CLE); return true; } catch { return false; } },
  };
  const element = (nom, texte, classe) => {
    const e = document.createElement(nom); if (texte) e.textContent = texte; if (classe) e.className = classe; return e;
  };

  // Commun aux trois ateliers : lancer le calcul, afficher l'avancement et les erreurs.
  function socle(box, recevoir) {
    const $ = (s) => box.querySelector(`[data-${s}]`);
    let ouvrier = null, apres = () => {};
    const dire = (t) => { $('etat').textContent = t; };
    const occuper = (oui) => {
      box.querySelectorAll('button,input').forEach((b) => { b.disabled = oui; });
      box.setAttribute('aria-busy', String(oui));
      if (!oui) { $('avancement').hidden = true; apres(); }
    };
    const arreter = () => { if (ouvrier) ouvrier.terminate(); ouvrier = null; };
    const erreur = ({ action, message }) => {
      if (action === 'moteur' || action === 'charger') arreter();
      occuper(false);
      dire(action === 'moteur' ? 'Ton navigateur ne sait pas faire ce calcul. Essaie avec une version récente.' : `Ça n’a pas marché. ${message}`);
    };
    const envoyer = (action, x = {}) => {
      if (typeof Worker !== 'function' || typeof WebAssembly !== 'object') { dire('Ton navigateur est trop ancien pour cet atelier.'); return; }
      if (!ouvrier) {
        ouvrier = new Worker(box.dataset.calcul, { type: 'module' });
        ouvrier.onmessage = ({ data }) => {
          if (data.type === 'avancement') {
            const b = $('avancement'); b.hidden = false; b.value = data.part;
            dire(`${ETAPES[data.etape]} : ${nombre(100 * data.part)} %`);
          } else if (data.type === 'erreur') erreur(data);
          else { if (data.type !== 'passe') occuper(false); recevoir[data.type](data); }
        };
        ouvrier.onerror = () => { arreter(); erreur({ message: 'Le module de calcul ne démarre pas.' }); };
      }
      occuper(true); ouvrier.postMessage({ action, ...x });
    };
    return { $, dire, envoyer, apresCalcul: (f) => { apres = f; } };
  }

  const ateliers = {
    entrainer(box) {
      let titres = [], n = 480, demande = '';
      function colonne(titre, p) {
        const bloc = element('div'); bloc.append(element('h4', titre));
        if (!p) { bloc.append(element('p', 'Entraîne le modèle pour voir sa nouvelle réponse.', 'af-vide')); return bloc; }
        const max = Math.max(...p), liste = element('ul');
        p.forEach((v, i) => {
          const li = element('li', '', v === max ? 'af-choix' : ''), barre = element('i'); barre.style.width = `${(100 * v).toFixed(1)}%`;
          li.append(element('span', titres[i] + (v === max ? ' (choisie)' : '')), element('span', `${nombre(100 * v)} %`), barre); liste.append(li);
        });
        bloc.append(liste); return bloc;
      }
      const { $, dire, envoyer } = socle(box, {
        pret(r) {
          titres = r.titres; $('accueil').hidden = true; $('banc').hidden = false;
          dire(`Le modèle est prêt. Avant l’entraînement, il réussit ${r.avant} phrases de validation sur ${r.total}.`);
          demander($('phrase').value);
        },
        passe({ passe, passes, juste, total }) {
          if (passe === 1) $('passes').replaceChildren();
          $('passes').append(element('li', `Passe ${passe} sur ${passes} : ${juste} / ${total}`));
        },
        entraine({ n: vus, avant, apres, total, secondes, sauvegarde }) {
          $('bilan').textContent = `Avec ${vus} exemples, le modèle réussit maintenant ${apres} phrases de validation sur ${total}, contre ${avant} au départ. Durée : ${nombre(secondes)} s.`;
          $('garde').textContent = memoire.ecrire(sauvegarde)
            ? 'Sa correction est gardée dans ce navigateur. Tu lui feras passer l’examen au chapitre 6.'
            : (memoire.lire() ? 'Ton navigateur refuse de garder cette correction. Le chapitre 6 utilisera celle de ton entraînement précédent.' : 'Ton navigateur refuse de garder la correction. Tu ne pourras pas la retrouver au chapitre 6.');
          $('details').hidden = false; dire('Entraînement terminé. Compare les deux réponses.');
          demander($('phrase').value.trim() || demande);
        },
        reponse({ avant, apres, texte }) {
          $('reponses').replaceChildren(colonne('Avant l’entraînement', avant), colonne('Après l’entraînement', apres));
          $('reponses').setAttribute('aria-label', `Réponses à : ${texte}`);
        },
      });
      function demander(texte) {
        const t = texte.trim().slice(0, 200);
        if (!t) { dire('Écris d’abord une phrase.'); return; }
        $('phrase').value = t; demande = t; envoyer('repondre', { texte: t });
      }
      $('charger').addEventListener('click', () => envoyer('charger'));
      const choix = [...box.querySelectorAll('[data-n]')];
      choix.forEach((b) => b.addEventListener('click', () => { n = Number(b.dataset.n); choix.forEach((x) => x.setAttribute('aria-pressed', String(x === b))); }));
      $('entrainer').addEventListener('click', () => envoyer('entrainer', { n }));
      $('question').addEventListener('submit', (e) => { e.preventDefault(); demander($('phrase').value); });
      box.querySelectorAll('[data-exemple]').forEach((b) => b.addEventListener('click', () => demander(b.textContent)));
    },

    examiner(box) {
      const { $, dire, envoyer } = socle(box, {
        examen({ n, total, avant, apres, suppressions, erreurs }) {
          dire('Examen terminé.'); $('resultat').hidden = false;
          $('note').textContent = `${apres} bonnes réponses sur ${total} après l’entraînement (${n} exemples), contre ${avant} avant.`;
          $('suppressions').textContent = `Suppressions injustifiées : ${suppressions}.`;
          $('erreurs').replaceChildren(...erreurs.map((e) => element('li', `« ${e.texte} » : il répond « ${e.choisi} », il fallait « ${e.attendu} ».`)));
          $('nb-erreurs').textContent = `Lire ses ${erreurs.length} erreurs`;
        },
      });
      const present = Boolean(memoire.lire());
      $('absent').hidden = present; $('pret').hidden = !present;
      $('examiner').addEventListener('click', () => {
        const sauvegarde = memoire.lire();
        if (sauvegarde) envoyer('examiner', { sauvegarde }); else dire('La correction n’est plus dans ce navigateur. Refais l’entraînement au chapitre 5.');
      });
    },

    retrouver(box) {
      const { $, dire, envoyer, apresCalcul } = socle(box, {
        importe({ n, total, pareilles, sauvegarde }) {
          if (!memoire.ecrire(sauvegarde)) { dire('Ton navigateur refuse de garder la correction.'); return; }
          peindre();
          dire(`Correction rechargée (${n} exemples). ${pareilles} réponses sur ${total} sont identiques à celles du chapitre 5.`);
        },
        verifie({ n, total, pareilles }) {
          dire(pareilles === total
            ? `Modèle retrouvé. Entraîné avec ${n} exemples, il donne les mêmes réponses qu’au chapitre 5 sur les ${total} phrases de contrôle.`
            : `Attention, seulement ${pareilles} réponses sur ${total} sont identiques à celles du chapitre 5.`);
        },
      });
      const peindre = () => {
        const s = memoire.lire();
        $('present').textContent = s ? `Ta correction est dans ce navigateur. Elle pèse ${nombre(s.byteLength / 1000)} Ko.` : 'Aucune correction dans ce navigateur. Recharge ton fichier, ou refais l’entraînement au chapitre 5.';
        for (const b of ['telecharger', 'effacer', 'verifier']) $(b).disabled = !s;
      };
      apresCalcul(peindre); peindre();
      $('telecharger').addEventListener('click', () => {
        const url = URL.createObjectURL(new Blob([memoire.lire()])), a = element('a');
        a.href = url; a.download = 'ma-correction.jgl'; a.click(); setTimeout(() => URL.revokeObjectURL(url), 10000);
        dire('Fichier téléchargé.');
      });
      $('effacer').addEventListener('click', () => { const fait = memoire.effacer(); peindre(); dire(fait ? 'Correction effacée de ce navigateur. Recharge ton fichier pour la retrouver.' : 'Ton navigateur a refusé d’effacer la correction.'); });
      $('verifier').addEventListener('click', () => envoyer('verifier', { sauvegarde: memoire.lire() }));
      $('fichier').addEventListener('change', async (e) => {
        const f = e.target.files[0]; e.target.value = '';
        if (!f) return;
        if (f.size > 1e6) { dire('Ce fichier n’est pas une correction de l’atelier.'); return; }
        // Le moteur vérifie le fichier en entier. La correction déjà gardée n'est remplacée qu'ensuite.
        envoyer('importer', { sauvegarde: await f.arrayBuffer() });
      });
    },
  };
  document.querySelectorAll('[data-affinage]').forEach((box) => ateliers[box.dataset.affinage](box));
})();
