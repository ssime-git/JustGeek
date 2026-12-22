// Atelier « Entraîne un vrai modèle » (_includes/atelier-affinage.html). Le calcul se fait dans assets/finetune/travailleur.js.
(() => {
  const nombre = (x, n = 0) => x.toLocaleString('fr-FR', { minimumFractionDigits: n, maximumFractionDigits: n });
  const ETAPES = {
    telechargement: 'Téléchargement du modèle', lecture: 'Le modèle lit les phrases', entrainement: 'Entraînement',
  };

  document.querySelectorAll('[data-affinage]').forEach((box) => {
    const $ = (s) => box.querySelector(`[data-${s}]`);
    const travail = { ouvrier: null, titres: [], n: 480, entraine: false, demande: '', depart: 0 };
    const boutons = [...box.querySelectorAll('button')];
    const occuper = (oui) => { boutons.forEach((b) => { b.disabled = oui; }); box.setAttribute('aria-busy', String(oui)); if (!oui) $('avancement').hidden = true; };
    const dire = (t) => { $('etat').textContent = t; };
    const envoyer = (action, x = {}) => { occuper(true); travail.ouvrier.postMessage({ action, ...x }); };
    const demander = (texte) => {
      const t = texte.trim().slice(0, 200);
      if (!t) { dire('Écris d’abord une phrase.'); return; }
      $('phrase').value = t; travail.demande = t; envoyer('repondre', { texte: t });
    };

    function colonne(titre, p) {
      const bloc = document.createElement('div');
      const h = document.createElement('h4'); h.textContent = titre; bloc.append(h);
      if (!p) { const x = document.createElement('p'); x.className = 'af-vide'; x.textContent = 'Entraîne le modèle pour voir sa nouvelle réponse.'; bloc.append(x); return bloc; }
      const max = Math.max(...p), liste = document.createElement('ul');
      p.forEach((v, i) => {
        const li = document.createElement('li'); if (v === max) li.className = 'af-choix';
        const nom = document.createElement('span'), part = document.createElement('span'), barre = document.createElement('i');
        nom.textContent = travail.titres[i]; part.textContent = `${nombre(100 * v)} %`; barre.style.width = `${(100 * v).toFixed(1)}%`;
        li.append(nom, part, barre); liste.append(li);
      });
      bloc.append(liste); return bloc;
    }
    const recevoir = {
      avancement({ etape, part }) {
        const b = $('avancement'); b.hidden = false; b.value = part;
        dire(`${ETAPES[etape]} : ${nombre(100 * part)} %`);
      },
      pret({ titres, avant, total }) {
        travail.titres = titres;
        $('accueil').hidden = true; $('banc').hidden = false;
        occuper(false); $('test').disabled = true;
        dire(`Le modèle est prêt. Avant l’entraînement, il réussit ${avant} phrases d’essai sur ${total}.`);
        demander($('phrase').value);
      },
      passe({ passe, passes, juste, total }) {
        if (passe === 1) $('passes').replaceChildren();
        const li = document.createElement('li'); li.textContent = `Lecture ${passe} sur ${passes} : ${juste} / ${total}`; $('passes').append(li);
        travail.juste = juste; travail.total = total;
      },
      entraine({ n, avant, secondes }) {
        travail.entraine = true; occuper(false); $('resultat').hidden = true;
        $('bilan').textContent = `Avec ${n} exemples, le modèle réussit maintenant ${travail.juste} phrases d’essai sur ${travail.total}, contre ${avant} au départ. Durée : ${nombre(secondes)} s.`;
        dire('Entraînement terminé. Compare les deux réponses.');
        $('details').hidden = false;
        if (travail.demande) demander(travail.demande);
      },
      reponse({ avant, apres, texte }) {
        occuper(false); $('test').disabled = !travail.entraine;
        $('reponses').replaceChildren(colonne('Avant l’entraînement', avant), colonne('Après l’entraînement', apres));
        $('reponses').setAttribute('aria-label', `Réponses à : ${texte}`);
      },
      test({ n, total, avant, apres, erreurs }) {
        occuper(false); $('resultat').hidden = false;
        dire('Examen terminé.');
        $('note').textContent = `${apres} bonnes réponses sur ${total} après l’entraînement (${n} exemples), contre ${avant} avant.`;
        $('erreurs').replaceChildren(...erreurs.map((e) => {
          const li = document.createElement('li'); li.textContent = `« ${e.texte} » : il répond « ${e.choisi} », il fallait « ${e.attendu} ».`; return li;
        }));
        $('nb-erreurs').textContent = `Voir ses ${erreurs.length} erreurs`;
      },
      erreur({ action, message }) {
        occuper(false); $('test').disabled = !travail.entraine;
        if (action === 'charger' || action === 'moteur') { travail.ouvrier.terminate(); travail.ouvrier = null; }
        dire(action === 'moteur' ? 'Ton navigateur ne sait pas faire ce calcul. Essaie avec une version récente.' : `Ça n’a pas marché. ${message} Tu peux réessayer.`);
      },
    };

    $('charger').addEventListener('click', () => {
      if (typeof Worker !== 'function' || typeof WebAssembly !== 'object') { dire('Ton navigateur est trop ancien pour cet atelier.'); return; }
      travail.ouvrier = new Worker(box.dataset.affinage, { type: 'module' });
      travail.ouvrier.onmessage = ({ data }) => recevoir[data.type](data);
      travail.ouvrier.onerror = () => recevoir.erreur({ action: 'charger', message: 'Le module de calcul ne démarre pas.' });
      dire('Téléchargement du modèle…'); envoyer('charger');
    });
    box.querySelectorAll('[data-n]').forEach((b) => b.addEventListener('click', () => {
      travail.n = Number(b.dataset.n);
      box.querySelectorAll('[data-n]').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
    }));
    $('entrainer').addEventListener('click', () => envoyer('entrainer', { n: travail.n }));
    $('test').addEventListener('click', () => envoyer('test'));
    $('question').addEventListener('submit', (e) => { e.preventDefault(); demander($('phrase').value); });
    box.querySelectorAll('[data-exemple]').forEach((b) => b.addEventListener('click', () => demander(b.textContent)));
  });
})();
