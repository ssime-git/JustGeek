// Scènes à manipuler de la série fine-tuning. Une scène = un <section class="ma-scene" data-fig="nom">
// (voir _includes/scene-*.html) et un appel scene('nom', ...) ici. Script chargé en defer.
(() => {
  const calm = matchMedia('(prefers-reduced-motion: reduce)');
  const scene = (nom, monter) => document.querySelectorAll('.ma-scene[data-fig="' + nom + '"]').forEach(monter);
  const make = (tag, cls, text) => Object.assign(document.createElement(tag), { className: cls || '', textContent: text ?? '' });
  const bouton = (text, cls, clic) => Object.assign(make('button', cls, text), { type: 'button', onclick: clic });
  const verdict = (s, text) => { s.querySelector('.ma-verdict').textContent = text; };

  /* ===== Chapitre 1 ===== */

  /* 1. L'horloge */
  scene('horloge', s => {
    const ecran = s.querySelector('.ma-ecran'), liste = s.querySelector('ul');
    const lire = s.querySelector('[data-lire]'), ajouter = s.querySelector('[data-ajouter]');
    let n = 1;
    const compte = () => n + (n > 1 ? ' alarmes' : ' alarme');
    const maj = () => { s.querySelector('[data-nombre]').textContent = n; ajouter.textContent = n < 3 ? 'Ajouter 07:00' : 'Tout remettre à une alarme'; };
    liste.append(make('li', '', '07:00'));
    lire.onclick = () => { ecran.classList.add('ma-lue'); verdict(s, 'Tu vois ' + compte() + '. Regarder n’a rien changé.'); };
    ajouter.onclick = () => {
      ecran.classList.remove('ma-lue');
      if (n === 3) { n = 1; liste.replaceChildren(make('li', '', '07:00')); verdict(s, 'Retour à une seule alarme.'); }
      else { n++; liste.append(make('li', '', '07:00')); verdict(s, 'L’horloge contient maintenant ' + compte() + '. Elle ne t’a pas demandé si c’était un doublon.'); }
      maj();
    };
    maj();
    verdict(s, 'Essaie les deux boutons. Lequel change quelque chose ?');
  });

  /* 2. L'enquête */
  scene('enquete', s => {
    const envoyer = s.querySelector('[data-envoyer]'), reponse = s.querySelector('.ma-reponse'), question = s.querySelector('.ma-question');
    const maillons = [...s.querySelectorAll('[data-maillon]')], accuses = [...s.querySelectorAll('[data-accuse]')];
    const preuves = { modele: 'alarm_set', programme: 'ajouter_alarme("07:00")', horloge: '07:00, 07:00' };
    const attente = ms => new Promise(r => setTimeout(r, calm.matches ? 0 : ms));
    verdict(s, 'Ta phrase va traverser trois maillons.');
    envoyer.onclick = async () => {
      envoyer.disabled = true;
      for (const m of maillons) { m.classList.add('ma-passe'); await attente(650); m.classList.remove('ma-passe'); }
      reponse.hidden = false;
      maillons.forEach(m => { m.disabled = false; m.querySelector('span').textContent = 'ouvrir ce maillon'; });
      verdict(s, 'Tu voulais seulement vérifier. Ouvre les trois maillons pour voir ce qui s’est passé.');
    };
    maillons.forEach(m => m.onclick = () => {
      if (m.classList.contains('ma-ouvert')) return;
      m.classList.add('ma-ouvert');
      m.querySelector('span').replaceWith(make('code', '', preuves[m.dataset.maillon]));
      const reste = maillons.filter(x => !x.classList.contains('ma-ouvert')).length;
      question.hidden = reste > 0;
      verdict(s, reste ? 'Encore ' + reste + (reste > 1 ? ' maillons' : ' maillon') + ' à ouvrir.' : 'Tu as toutes les preuves. À ton avis ?');
    });
    accuses.forEach(b => b.onclick = () => {
      const juste = b.dataset.accuse === 'modele';
      b.classList.add(juste ? 'ma-juste' : 'ma-faux');
      verdict(s, {
        modele: 'Oui. Il a choisi alarm_set, « créer une alarme ». Pour consulter la liste, il fallait alarm_query.',
        programme: 'Non. On lui a transmis alarm_set, il a appelé la fonction qui ajoute une alarme. Il a obéi.',
        horloge: 'Non. Elle contient deux alarmes parce qu’on lui a demandé d’en ajouter une.'
      }[b.dataset.accuse]);
      if (juste) { accuses.forEach(x => x.disabled = true); maillons[0].classList.add('ma-coupable'); }
    });
  });

  /* 3. Le tri */
  scene('tri', s => {
    const lignes = [...s.querySelectorAll('li')], cacher = s.querySelector('[data-cacher]'), revoir = s.querySelector('[data-revoir]');
    let masque = false;
    const boutons = l => [...l.querySelectorAll('button')];
    const vide = () => lignes.forEach(l => { delete l.dataset.fait; boutons(l).forEach(b => { b.className = ''; b.disabled = false; }); });
    function debut() {
      masque = false; vide();
      lignes.forEach(l => { l.classList.remove('ma-masque'); l.querySelector('.ma-mots').removeAttribute('aria-hidden'); });
      cacher.hidden = revoir.hidden = true;
      verdict(s, 'Choisis une action pour chaque phrase.');
    }
    lignes.forEach((l, i) => boutons(l).forEach(b => b.onclick = () => {
      if (masque) {
        boutons(l).forEach(x => x.disabled = true);
        b.classList.add('ma-faux');
        revoir.hidden = false;
        verdict(s, 'Tu as répondu « ' + b.textContent + ' », mais rien ne te permettait de le savoir. Sans les mots, les deux phrases sont identiques.');
        return;
      }
      const juste = b.textContent === l.dataset.attendu;
      boutons(l).forEach(x => x.className = '');
      b.classList.add(juste ? 'ma-juste' : 'ma-faux');
      if (!juste) return verdict(s, i ? 'C’est une question, mais elle demande un service : il faut créer l’alarme.' : 'La personne parle d’un réveil déjà réglé : elle veut vérifier.');
      l.dataset.fait = '1';
      boutons(l).forEach(x => x.disabled = true);
      cacher.hidden = !lignes.every(x => x.dataset.fait);
      verdict(s, cacher.hidden ? 'Oui. Et l’autre ?' : 'Facile, parce que tu lis les mots. Voyons sans eux.');
    }));
    cacher.onclick = () => {
      masque = true; vide(); cacher.hidden = true;
      lignes.forEach(l => { l.classList.add('ma-masque'); l.querySelector('.ma-mots').setAttribute('aria-hidden', 'true'); });
      const [a, b] = boutons(lignes[0]);
      a.classList.add('ma-juste'); a.disabled = b.disabled = true;
      verdict(s, 'Je t’apprends que la première veut dire « consulter ». Et la deuxième ?');
    };
    revoir.onclick = debut;
    debut();
  });

  /* 4 et 5. Le laboratoire : score = 1 + poids(?) × ? + poids(déjà) × déjà */
  const sigmoid = x => 1 / (1 + Math.exp(-x));
  const fr = n => n.toFixed(2).replace('.', ',').replace('-', '−');
  function labo(s, deuxPoids) {
    const cas = [
      { nom: 'A', texte: 'Mon réveil est déjà réglé pour sept heures ?', q: 1, d: 1, creer: false },
      { nom: 'B', texte: 'Tu peux me réveiller à sept heures ?', q: 1, d: 0, creer: true },
      { nom: 'C', texte: 'Réveille-moi à sept heures.', q: 0, d: 0, creer: true }
    ];
    const w = { q: 0, d: 0 }, vus = new Set();
    let final = false;
    const corps = make('div', 'ma-corps ma-labo'), plan = make('div', 'ma-plan'), cote = make('div');
    const place = (cls, text, css) => { const e = make('span', cls, text); Object.assign(e.style, css); plan.append(e); return e; };
    plan.innerHTML = '<svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><path/></svg>';
    const X = v => (v + 4) / 8 * 100, Y = v => (1 - sigmoid(v)) * 100;
    plan.querySelector('path').setAttribute('d', 'M' + Array.from({ length: 81 }, (_, i) => X(i / 10 - 4).toFixed(2) + ' ' + Y(i / 10 - 4).toFixed(2)).join('L'));
    place('ma-seuil');
    [100, 50, 0].forEach(p => place('ma-y', p + ' %', { top: 100 - p + '%' }));
    [[-2, '−2'], [0, 'score 0'], [2, '2']].forEach(([v, t]) => place('ma-x', t, { left: X(v) + '%' }));
    place('ma-zone', 'créer'); place('ma-zone ma-bas', 'consulter');
    const curseur = (cle, nom) => {
      const label = make('label', 'ma-reglage'), ligne = make('span'), valeur = make('output'), input = make('input');
      Object.assign(input, { type: 'range', min: -2.5, max: 1, step: .05, value: 0 });
      ligne.append(nom, valeur); label.append(ligne, input);
      input.oninput = () => { w[cle] = +input.value; dessine(); };
      label.maj = () => { valeur.textContent = fr(w[cle]); };
      cote.append(label);
      return label;
    };
    const reglages = [curseur('q', 'Poids du « ? »')];
    if (deuxPoids) reglages.push(curseur('d', 'Poids de « déjà »'));
    const liste = make('ul', 'ma-cas');
    cote.append(liste); corps.append(plan, cote);
    const message = make('p', 'ma-verdict'), actions = make('div', 'ma-actions'), encore = make('button', 'ma-fort', 'Essayer une phrase nouvelle');
    message.setAttribute('aria-live', 'polite');
    encore.type = 'button'; encore.hidden = true; actions.append(encore);
    s.append(corps, message, actions);
    encore.onclick = () => { final = true; encore.hidden = true; cas.push({ nom: 'D', texte: 'Donne-moi l’heure de mon réveil.', q: 0, d: 0, creer: false }); dessine(); };

    function dessine() {
      reglages.forEach(r => r.maj());
      plan.querySelectorAll('.ma-pion').forEach(p => p.remove());
      const pile = {};
      let justes = 0;
      liste.replaceChildren(...cas.map(c => {
        const score = 1 + w.q * c.q + w.d * c.d, cree = score > 0, ok = cree === c.creer, cle = score.toFixed(2);
        justes += ok;
        const rang = pile[cle] = (pile[cle] ?? -1) + 1;
        place('ma-pion' + (cree ? '' : ' ma-consulte'), c.nom, { left: X(score) + '%', top: 'calc(' + Y(score) + '% + ' + rang * 30 + 'px)' });
        const li = make('li', ok ? 'ma-ok' : '');
        li.append(make('strong', '', c.nom), make('span', '', c.texte), make('span', 'ma-etat', ok ? '✓ juste' : '✕ faux'), make('small', '', (cree ? 'créer' : 'consulter') + ' · score ' + fr(score) + ', soit ' + Math.round(sigmoid(score) * 100) + ' % pour créer'));
        if (c.nom === 'A' || c.nom === 'B') vus.add(c.nom + ok);
        return li;
      }));
      const total = justes + ' sur ' + cas.length + '. ';
      if (final) message.textContent = justes === 4 ? '' : total + 'La phrase D n’a ni « ? » ni « déjà » : aucun de tes deux poids ne peut la corriger. Il faudrait en ajouter un, puis un autre…';
      else if (justes === 3) { message.textContent = '3 sur 3. Un seul mot de plus a suffi à séparer A et B.'; encore.hidden = false; }
      else {
        encore.hidden = true;
        message.textContent = total + (deuxPoids ? 'A doit passer sous zéro, B doit rester au-dessus.'
          : vus.has('Atrue') && vus.has('Btrue') ? 'Quand A devient juste, B devient fausse. Elles ont toujours le même score : ce réglage n’existe pas.'
          : 'A veut consulter, B et C veulent créer.');
      }
    }
    dessine();
  }
  scene('labo', s => labo(s, false));
  scene('labo2', s => labo(s, true));

  /* 6. La mémoire */
  scene('memoire', s => {
    const bouton = s.querySelector('[data-nouvelle]'), corps = s.querySelector('.ma-memoire');
    s.querySelectorAll('[data-poids]').forEach(p => { const b = p.dataset.poids.split(' '); for (let i = 0; i < 16; i++) p.append(make('i', b.includes(String(i)) ? 'ma-bouge' : '')); });
    const maj = neuve => {
      corps.classList.toggle('ma-neuve', neuve);
      bouton.textContent = neuve ? 'Revenir au premier jour' : 'Ouvrir une nouvelle conversation';
      verdict(s, neuve ? 'Les exemples ont disparu des deux côtés. À gauche, il ne reste rien de la leçon. À droite, elle est dans les poids.' : 'Avant de cliquer : lequel des deux se souviendra de la leçon ?');
    };
    bouton.onclick = () => maj(!corps.classList.contains('ma-neuve'));
    maj(false);
  });

  /* ===== Outils des chapitres 2 à 7 ===== */

  const ETIQUETTES = ['alarm_set', 'alarm_query', 'calendar_set', 'calendar_query', 'calendar_remove', 'datetime_query'];
  const nb = (n, d = 0) => n.toLocaleString('fr-FR', { minimumFractionDigits: d, maximumFractionDigits: d });

  // Une barre légendée ; pleine(v) la remplit, repere(v) y pose un trait vertical (v en %).
  function barre(nom) {
    const ligne = make('div', 'ma-ligne'), valeur = make('strong', '', '?'), note = make('small'), piste = make('div', 'ma-piste'), plein = make('i');
    piste.append(plein);
    ligne.append(make('span', '', nom), valeur, piste, note);
    return Object.assign(ligne, {
      pleine(v, texte, detail, cls) { plein.style.width = v + '%'; plein.className = cls || ''; valeur.textContent = texte; note.textContent = detail || ''; },
      repere(v) { let r = piste.querySelector('b'); if (!r) piste.append(r = make('b')); r.style.left = v + '%'; }
    });
  }

  // Une carte à la fois, une réponse, une explication, puis un bilan.
  function quiz(s, { cartes, choix, code, fin }) {
    const corps = s.querySelector('.ma-corps');
    let i, notes;
    function carte() {
      const c = cartes[i], actions = make('div', 'ma-actions'), texte = make('p', 'ma-fiche' + (code ? ' ma-mono' : ''), c.texte);
      const boutons = choix.map(x => bouton(x, '', () => {
        const juste = x === c.bon;
        notes.push({ ...c, juste, reponse: x });
        boutons.forEach(b => { b.disabled = true; if (b.textContent === c.bon) b.classList.add('ma-juste'); });
        if (!juste) boutons[choix.indexOf(x)].classList.add('ma-faux');
        verdict(s, (juste ? 'Oui. ' : 'Non. ') + c.mot);
        const suite = bouton(i + 1 < cartes.length ? 'Suivante' : 'Voir le bilan', 'ma-fort', () => { i++; i < cartes.length ? carte() : bilan(); });
        corps.append(suite);
        suite.focus({ preventScroll: true });
      }));
      actions.append(...boutons);
      corps.replaceChildren(make('p', 'ma-rang', (i + 1) + ' sur ' + cartes.length), texte, actions);
      verdict(s, 'À toi.');
    }
    function bilan() {
      const liste = make('ul', 'ma-cas');
      liste.append(...notes.map(n => {
        const li = make('li', n.juste ? 'ma-ok' : '');
        li.append(make('strong', '', n.juste ? '✓' : '✕'), make('span', code ? 'ma-mono' : '', n.texte), make('span', 'ma-etat', n.bon));
        return li;
      }));
      corps.replaceChildren(liste, bouton('Recommencer', '', debut));
      verdict(s, fin(notes.filter(n => n.juste).length, notes));
    }
    function debut() { i = 0; notes = []; carte(); }
    debut();
  }

  /* ===== Chapitre 2 ===== */

  scene('format', s => quiz(s, {
    code: true,
    choix: ['Accepter', 'Refuser'],
    cartes: [
      { texte: 'alarm_query', bon: 'Accepter', mot: 'C’est une des six étiquettes, à la lettre près.' },
      { texte: 'Bien sûr, je vais ajouter ce rendez-vous', bon: 'Refuser', mot: 'Tu devines ce qu’il voulait dire, mais le programme attend une étiquette.' },
      { texte: '␣␣alarm_set␣', bon: 'Accepter', mot: 'Les espaces du début et de la fin sont tolérés.' },
      { texte: 'calendar_set.', bon: 'Refuser', mot: 'Le point final suffit : ce n’est plus une étiquette exacte.' },
      { texte: 'Alarm_Set', bon: 'Refuser', mot: 'Les majuscules comptent aussi.' }
    ],
    fin: n => n + ' sur 5. ' + (n === 5 ? 'Tu mesures le modèle, pas ton talent de correcteur.' : 'Chaque réponse rattrapée à la main aurait gonflé le score du modèle.')
  }));

  scene('erreurs', s => {
    const lots = JSON.parse(s.querySelector('script').textContent), noms = Object.keys(lots), liste = s.querySelector('.ma-cas');
    const boutons = noms.map(nom => bouton(nom, 'ma-mono', () => {
      boutons.forEach(b => b.setAttribute('aria-pressed', b.textContent === nom));
      const rates = lots[nom].filter(([, r]) => r !== nom), compte = {};
      rates.forEach(([, r]) => { compte[r] = (compte[r] || 0) + 1; });
      const detail = Object.entries(compte).sort((a, b) => b[1] - a[1]).map(([r, n]) => r + ' (' + n + ')').join(', ');
      verdict(s, nom + ' : ' + (12 - rates.length) + ' sur 12. ' + (detail ? 'À la place, il répond ' + detail + '.' : 'Aucune erreur.')
        + (nom === 'alarm_query' ? ' C’est celle qu’il rate à chaque fois.' : ''));
      liste.replaceChildren(...lots[nom].map(([texte, r]) => {
        const juste = r === nom, li = make('li', juste ? 'ma-ok' : '');
        li.append(make('strong', 'ma-etat', juste ? '✓' : '✕'), make('span', '', texte), make('small', '', 'Qwen répond ' + r));
        return li;
      }));
    }));
    boutons.forEach(b => b.setAttribute('aria-pressed', 'false'));
    s.querySelector('.ma-actions').append(...boutons);
    verdict(s, 'Choisis une étiquette.');
  });

  scene('pari', s => {
    const actions = s.querySelector('.ma-actions'), titre = s.querySelector('.ma-titre'), aide = s.querySelector('.ma-aide');
    const lignes = ['Aucun exemple', '2 exemples', '6 exemples'].map(barre);
    s.querySelector('.ma-barres').append(...lignes);
    const montre = (k, p, t) => lignes[k].pleine(p, p + ' %', t + ' tokens par requête', k ? '' : 'ma-neutre');
    montre(0, 56, 87);
    const demande = suite => {
      const choix = ['Il monte', 'Il baisse'].map(x => bouton(x, '', () => suite(x === 'Il monte')));
      actions.replaceChildren(...choix);
    };
    verdict(s, 'Fais ton pari.');
    demande(monte => {
      montre(1, 47, 211);
      verdict(s, (monte ? 'Perdu : 47 %. ' : 'Gagné : 47 %. ') + 'Avec deux classes montrées sur six, il se met à répondre calendar_set 36 fois sur 72.');
      actions.replaceChildren(bouton('Donner un exemple par étiquette', 'ma-fort', () => {
        titre.textContent = 'Et avec six exemples, un par étiquette ?';
        aide.textContent = 'Compare au score sans exemple : 56 %.';
        verdict(s, 'Nouveau pari.');
        demande(hausse => {
          montre(2, 64, 464);
          verdict(s, (hausse ? 'Gagné' : 'Perdu') + ' : 64 %. Huit points de mieux, mais 5,3 fois plus de tokens pour la demande mesurée.');
          actions.replaceChildren();
        });
      }));
    });
  });

  /* ===== Chapitre 3 ===== */

  scene('doublon', s => {
    const boutons = [...s.querySelectorAll('[data-cas]')];
    verdict(s, 'Compare les deux listes.');
    boutons.forEach(b => b.onclick = () => {
      const cas = b.dataset.cas;
      b.classList.add(cas === 'oui' ? 'ma-juste' : 'ma-faux');
      verdict(s, {
        autre: 'Non. Aucune phrase de l’apprentissage n’y ressemble.',
        sens: 'Presque. Le sens est voisin de « Réveille-moi à six heures », mais les mots changent. Le contrôle ne la repérerait pas non plus.',
        oui: 'Trouvé. Sans majuscules, espaces ni ponctuation, les deux donnent « queljoursommesnous ». Le modèle aurait récité.'
      }[cas]);
      if (cas !== 'oui') return;
      boutons.forEach(x => x.disabled = true);
      s.querySelector('[data-source]').classList.add('ma-trouve');
    });
  });

  scene('annoter', s => quiz(s, {
    choix: ETIQUETTES,
    cartes: [
      { texte: 'réveille-moi à huit heures', bon: 'alarm_set', mot: 'Celle-ci ne prête pas à discussion.' },
      { texte: 'aujourd’hui c’est le cinq mars', bon: 'calendar_query', mot: 'Le jeu de données dit calendar_query. Garde-la en tête.' },
      { texte: 'ouvre les alarmes', bon: 'alarm_set', mot: 'Le jeu de données dit alarm_set, alors qu’ouvrir une liste ressemble à une consultation.' },
      { texte: 'supprimer tout', bon: 'calendar_remove', mot: 'Le jeu de données dit calendar_remove. Rien dans la phrase ne parle pourtant d’agenda.' },
      { texte: 'c’est aujourd’hui le sixième mars', bon: 'datetime_query', mot: 'Le jeu de données dit datetime_query. Et pour le cinq mars, il disait quoi ?' }
    ],
    fin: n => 'Tu es d’accord avec le jeu de données ' + n + ' fois sur 5. Le cinq mars est classé calendar_query et le six mars datetime_query : là, c’est la règle d’annotation qu’il faut revoir.'
  }));

  scene('cible', s => {
    const corps = s.querySelector('.ma-jetons'), actions = s.querySelector('.ma-actions');
    const JETONS = [['Demande', 0], [':', 0], ['réveille-moi', 0], ['à', 0], ['huit', 0], ['heures', 0], ['Classe', 0], [':', 0], ['alarm', 1], ['_set', 1], ['fin', 2]];
    const boutons = JETONS.map(([t, r]) => bouton(t, r === 2 ? 'ma-fin' : '', e => {
      const on = e.currentTarget.getAttribute('aria-pressed') !== 'true';
      e.currentTarget.setAttribute('aria-pressed', on);
    }));
    boutons.forEach(b => b.setAttribute('aria-pressed', 'false'));
    corps.append(...boutons);
    verdict(s, 'Clique sur les morceaux, puis vérifie.');
    actions.append(bouton('Vérifier', 'ma-fort', e => {
      const pris = role => boutons.filter((b, i) => JETONS[i][1] === role && b.getAttribute('aria-pressed') === 'true').length;
      if (pris(0)) return verdict(s, 'Tu as gardé un morceau de la question. Le modèle gagnerait des points en la récitant.');
      if (pris(1) < 2) return verdict(s, 'Il manque une partie de l’étiquette : c’est elle qu’il doit apprendre.');
      if (!pris(2)) return verdict(s, 'Presque. Sans le marqueur de fin, le modèle n’apprend pas à s’arrêter après l’étiquette.');
      boutons.forEach((b, i) => { b.disabled = true; if (JETONS[i][1]) b.classList.add('ma-juste'); else b.dataset.ignore = '−100'; });
      e.currentTarget.disabled = true;
      verdict(s, 'Exact. Les morceaux marqués −100 seront ignorés dans le calcul de l’erreur.');
    }));
  });

  /* ===== Chapitre 4 ===== */

  scene('echelle', s => {
    const input = s.querySelector('input'), matrice = s.querySelector('.ma-matrice');
    const maj = () => {
      const r = 2 ** input.value;
      s.querySelector('output').textContent = r;
      input.setAttribute('aria-valuetext', 'Rang ' + r);
      matrice.style.setProperty('--r', r / 1024);
      verdict(s, nb(2048 * r) + ' nombres à ajuster au lieu de 1 048 576. C’est ' + 512 / r + ' fois moins.' + (r === 1 ? ' La correction devient presque invisible.' : ''));
    };
    input.oninput = maj;
    maj();
  });

  scene('carte', s => {
    const input = s.querySelector('input'), MAX = 5;
    const lora = barre('LoRA'), qlora = barre('QLoRA 4 bits');
    s.querySelector('.ma-barres').append(lora, qlora);
    const maj = () => {
      const libre = +input.value, ok = pic => libre >= pic;
      s.querySelector('output').textContent = nb(libre, 2) + ' Gio';
      [[lora, 3.48, '91,7'], [qlora, 2.27, '90,3']].forEach(([b, pic, score]) => {
        b.pleine(pic / MAX * 100, ok(pic) ? 'sous ta limite' : 'au-dessus', 'pic ' + nb(pic, 2) + ' Gio · ' + score + ' % sur la validation', ok(pic) ? 'ma-vert' : '');
        b.repere(libre / MAX * 100);
      });
      verdict(s, ok(3.48) ? 'Les deux pics sont sous ta limite. Commence par LoRA : il s’entraîne deux fois plus vite, pour un score équivalent.'
        : ok(2.27) ? 'Seul le pic de QLoRA est sous ta limite. Tu paies cette place en temps : l’entraînement dure deux fois plus longtemps.'
        : 'Les deux pics dépassent ta limite. Il faut réduire les lots ou changer de carte.');
    };
    input.oninput = maj;
    maj();
  });

  /* ===== Chapitre 5 ===== */

  scene('compteur', s => {
    const actions = s.querySelector('.ma-actions'), code = s.querySelector('.ma-code');
    const LIGNES = ['model.train()', 'for lot in donnees:', '    perte = model(**lot).loss', '    perte.bacward()', '    opt.step()'];
    const FAUTE = 3, LIMITE = 60, ENTRAINEMENT = .35; // 21 secondes
    let parts, phase, avant, horloge;
    const total = () => Object.values(parts).reduce((a, b) => a + b, 0);
    function affiche() {
      const t = total();
      s.querySelector('[data-temps]').textContent = nb(t, 1) + ' min';
      s.querySelector('[data-prix]').textContent = nb(t / 60 * .4, 3) + ' $';
      s.querySelectorAll('[data-part]').forEach(p => { p.style.flexGrow = parts[p.dataset.part]; });
    }
    function tic() {
      const t = performance.now();
      parts[phase] += (t - avant) / 1000;
      avant = t;
      if (phase === 'charge' && parts.charge >= 4) faute();
      if (phase === 'train' && parts.train >= ENTRAINEMENT) { parts.train = ENTRAINEMENT; phase = 'oubli'; verdict(s, 'Entraînement terminé. Tu lis ce message, et le compteur tourne toujours.'); actions.replaceChildren(bouton('Éteindre le GPU', 'ma-fort', eteindre)); }
      if (total() >= LIMITE) eteindre();
      affiche();
    }
    function faute() {
      phase = 'faute';
      verdict(s, 'Python s’arrête : une ligne contient une faute de frappe. Clique dessus.');
      code.hidden = false;
      code.replaceChildren(...LIGNES.map((l, i) => bouton(l, '', e => {
        if (i !== FAUTE) { e.currentTarget.classList.add('ma-faux'); return verdict(s, 'Cette ligne est correcte. Le compteur tourne.'); }
        e.currentTarget.textContent = '    perte.backward()';
        e.currentTarget.classList.add('ma-juste');
        code.querySelectorAll('button').forEach(b => b.disabled = true);
        verdict(s, 'Corrigé. L’entraînement part.');
        phase = 'train';
      })));
    }
    function eteindre() {
      clearInterval(horloge);
      affiche();
      const t = total();
      verdict(s, nb(t, 1) + ' minutes facturées' + (parts.train ? ', dont ' + nb(parts.train * 60) + ' secondes d’entraînement. ' : '. ') + (parts.train ? 'Le reste, c’est du chargement, une faute de frappe et de l’attente.' : 'L’entraînement n’a pas commencé.'));
      code.querySelectorAll('button').forEach(b => b.disabled = true);
      actions.replaceChildren(bouton('Rejouer', '', pret));
    }
    function pret() {
      parts = { charge: 0, faute: 0, train: 0, oubli: 0 };
      code.hidden = true;
      affiche();
      verdict(s, 'Le compteur part dès que tu allumes.');
      actions.replaceChildren(bouton('Allumer le GPU', 'ma-fort', () => {
        phase = 'charge'; avant = performance.now(); horloge = setInterval(tic, 100);
        verdict(s, 'Qwen se charge. Tu paies déjà.');
        actions.replaceChildren();
      }));
    }
    pret();
  });

  /* ===== Chapitre 6 ===== */

  scene('paresseux', s => {
    const actions = s.querySelector('.ma-actions'), grille = s.querySelector('.ma-grille'), grand = s.querySelector('.ma-grand'), vus = new Set();
    // Test équilibré : 25 demandes par étiquette.
    ETIQUETTES.forEach(e => { const ligne = make('div'); for (let i = 0; i < 25; i++) ligne.append(make('i')); grille.append(ligne); });
    verdict(s, 'Combien de bonnes réponses va-t-il obtenir ?');
    const boutons = ETIQUETTES.map((e, k) => bouton(e, '', () => {
      vus.add(e);
      boutons.forEach((b, i) => b.setAttribute('aria-pressed', i === k));
      grille.classList.add('ma-note');
      [...grille.children].forEach((l, i) => l.classList.toggle('ma-ok', i === k));
      grand.replaceChildren(make('span', '', '100 % valides'), ' ', make('span', '', '17 % justes'));
      verdict(s, vus.size > 1 ? 'Change d’étiquette tant que tu veux : toujours 25 sur 150, et jamais une réponse invalide.' : '150 réponses au bon format, 25 bonnes. Essaie une autre étiquette.');
    }));
    actions.append(...boutons);
  });

  scene('scelle', s => {
    const input = s.querySelector('input'), sortie = s.querySelector('output'), barres = s.querySelector('.ma-barres'), actions = s.querySelector('.ma-actions');
    const maj = () => { sortie.textContent = input.value + ' %'; };
    input.oninput = maj;
    maj();
    verdict(s, 'Le test est encore fermé.');
    actions.append(bouton('Sceller mon pari et ouvrir', 'ma-fort', e => {
      e.currentTarget.remove();
      input.disabled = true;
      barres.hidden = false;
      [['Base, consigne seule', 40, 'ma-neutre'], ['Base, 6 exemples', 58, 'ma-neutre'], ['LoRA', 90.7, ''], ['QLoRA 4 bits', 88.7, '']].forEach(([nom, v, cls]) => {
        const b = barre(nom);
        barres.append(b);
        b.pleine(0, '', '', cls);
        b.offsetWidth; // démarre la transition depuis zéro
        b.pleine(v, nb(v, 1) + ' %', '', cls);
        if (nom === 'LoRA') b.repere(+input.value);
      });
      const ecart = Math.abs(input.value - 90.7);
      verdict(s, 'LoRA : 90,7 %. Tu étais à ' + nb(ecart, 1) + ' points. Le test est ouvert : si tu règles encore quelque chose maintenant, il ne prouve plus rien.');
    }));
  });

  // Cinq des 14 erreurs mesurées de Qwen après LoRA (voir atelier-test.html).
  scene('gravite', s => quiz(s, {
    choix: ['Il ajoute quelque chose', 'Il ne modifie rien'],
    cartes: [
      { texte: 'mon réveil est-il réglé → alarm_set', bon: 'Il ajoute quelque chose', mot: 'Tu voulais vérifier, tu te retrouves avec une alarme de plus.' },
      { texte: 'préviens-moi quand les inscriptions sont ouvertes → calendar_query', bon: 'Il ne modifie rien', mot: 'Il lit ton agenda. Mais tu attends un rappel qui ne viendra pas.' },
      { texte: 's\'il vous plaît nettoyer mon calendrier → calendar_set', bon: 'Il ajoute quelque chose', mot: 'Tu voulais vider l’agenda, il y ajoute un événement.' },
      { texte: 'est-ce l\'anniversaire de quelqu\'un → calendar_set', bon: 'Il ajoute quelque chose', mot: 'Une simple question crée un événement.' },
      { texte: 'merci de me le rappeler demain → alarm_set', bon: 'Il ajoute quelque chose', mot: 'Une alarme sonnera à la place du rappel attendu dans l’agenda.' }
    ],
    fin: n => n + ' sur 5. Aucune de ces erreurs ne supprime quoi que ce soit, mais quatre sur cinq laissent une trace que tu devras effacer.'
  }));

  /* ===== Chapitre 7 ===== */

  scene('restaurer', s => {
    const actions = s.querySelector('.ma-actions'), place = n => s.querySelector('[data-place="' + n + '"]');
    let base, lora;
    const pose = (n, texte, cls) => { const p = place(n); p.textContent = texte; p.className = cls; };
    function vide() {
      base = lora = null;
      pose('base', 'Modèle de base', ''); pose('lora', 'Adaptateur', ''); pose('controle', 'Contrôle', '');
      verdict(s, 'La session est neuve. Rien n’est chargé.');
    }
    const charge = (revision, texte) => () => {
      base = revision; lora = null;
      pose('base', texte, 'ma-pose'); pose('lora', 'Adaptateur', ''); pose('controle', 'Contrôle', '');
      verdict(s, revision === 'notee' ? 'C’est exactement le livre que tu avais annoté.' : 'Un Qwen est chargé. Est-ce le même qu’il y a trois semaines ?');
    };
    actions.append(
      bouton('Charger l’adaptateur', '', () => {
        if (!base) return verdict(s, '2,1 Mo de corrections, et rien à corriger. L’adaptateur ne fonctionne pas seul.');
        lora = true;
        pose('lora', 'Adaptateur · 2,1 Mo', 'ma-pose'); pose('controle', 'Contrôle', '');
        verdict(s, 'La correction est posée sur le modèle. Reste à savoir si le résultat est le bon.');
      }),
      bouton('Charger le dernier Qwen', '', charge('derniere', 'Qwen · dernière version')),
      bouton('Charger Qwen à la révision notée', '', charge('notee', 'Qwen · révision notée')),
      bouton('Comparer les trois réponses', 'ma-fort', () => {
        if (!base || !lora) return verdict(s, 'Pas encore : il manque ' + (!base ? 'le modèle de base.' : 'l’adaptateur.'));
        if (base === 'derniere') { pose('controle', '? Aucune garantie', 'ma-doute'); return verdict(s, 'Peut-être les mêmes réponses, peut-être pas : tu ne sais pas quelle version tu as chargée. Reprends avec la révision notée.'); }
        pose('controle', '✓ 3 réponses identiques', 'ma-ok');
        verdict(s, 'Modèle retrouvé. Sur la RTX 3070 Ti, ce rechargement a pris 8,2 secondes.');
      }),
      bouton('Tout vider', '', vide));
    vide();
  });

  scene('seuil', s => {
    const min = s.querySelector('[data-min]'), eco = s.querySelector('[data-eco]'), plan = s.querySelector('.ma-plan'), grand = s.querySelector('.ma-grand');
    const N = 10000, COUT = .8;
    plan.innerHTML = '<svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><path data-cout/><path data-gain/></svg>';
    const place = (cls, texte, css) => { const e = make('span', cls, texte); Object.assign(e.style, css); plan.append(e); return e; };
    [[0, '0 $'], [50, '0,40 $'], [100, '0,80 $']].forEach(([v, t]) => place('ma-y', t, { top: 100 - v + '%' }));
    place('ma-x', '5 000 requêtes', { left: '50%' });
    const pion = place('ma-pion ma-consulte', '', {});
    const maj = () => {
      const cout = min.value / 60 * .4, gain = eco.value * .00005, y = v => 100 - v / COUT * 100;
      min.previousElementSibling.querySelector('output').textContent = min.value;
      eco.previousElementSibling.querySelector('output').textContent = nb(gain, 5) + ' $';
      const fin = gain ? Math.min(N, COUT / gain) : N;
      plan.querySelector('[data-cout]').setAttribute('d', 'M0 ' + y(cout) + 'H100');
      plan.querySelector('[data-gain]').setAttribute('d', 'M0 100L' + fin / N * 100 + ' ' + y(gain * fin));
      const seuil = gain ? Math.ceil(cout / gain - 1e-9) : Infinity;
      pion.hidden = seuil > N;
      if (seuil <= N) Object.assign(pion.style, { left: seuil / N * 100 + '%', top: y(cout) + '%' });
      grand.textContent = gain ? nb(seuil) : 'Jamais';
      verdict(s, gain ? 'Il faut ' + nb(seuil) + ' requêtes pour rembourser ' + nb(cout, 2) + ' $.' + (seuil > N ? ' C’est au-delà du graphique.' : ' Avant ce point, tu perds de l’argent.')
        : 'Sans économie par requête, les deux lignes ne se croisent jamais. Aucun volume ne rentabilise l’essai.');
    };
    min.oninput = eco.oninput = maj;
    maj();
  });
})();
