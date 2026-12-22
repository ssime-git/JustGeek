# JustGeek — design system

Le design system est figé. Les tokens sont définis à un seul endroit : les deux premiers blocs de `css/main.css` (`body`, puis `body.dark-mode`). Toutes les feuilles de style les utilisent.

Le test `node --test tests/*.test.mjs` vérifie ces règles. S'il échoue, c'est qu'une valeur brute s'est glissée dans une feuille.

## Principes

- Papier clair ou noir chaud, encre, **un seul accent rouge**, utilisé avec parcimonie.
- Formes carrées. Pas de pilule, pas de carte arrondie, pas d'ombre portée.
- Les bordures font 1px. Pas de barre colorée épaisse à gauche : une bordure fine fait le travail.
- Les labels sont en mono, en capitales, avec un interlettrage large (`--label`, `--track`).
- Les titres sont en Bricolage, très gras. Le texte courant est en Geist.

## Tokens

| Rôle | Tokens |
|---|---|
| Surfaces / texte | `--paper` (fond), `--panel` (surface), `--ink` (texte), `--soft` (texte secondaire), `--faint` (méta, commentaires), `--line` (filets) |
| Accent | `--accent`, `--on-accent` (texte posé sur l'accent), `--accent-bg` (teinte légère), `--link-decoration-color` |
| États | `--success`, `--warning`, `--danger` (= accent) |
| Code | `--code-bg`, `--code-line`, syntaxe `--k --s --c --fn --num --ty` |
| Terminal (Pyodide) | `--term-bg --term-fg --term-dim --term-line --term-red --term-ok` |
| Typo | `--font-display`, `--font-sans`, `--font-serif` (= sans), `--font-mono`, `--label`, `--track` |
| Forme | `--radius` (0), `--radius-round` (50 %, réservé aux points et aux avatars) |
| Texture | `--grain` (opacité du grain) |

Les alias hérités (`--bg-color`, `--text-color`, `--border-color`, `--bg-secondary`, `--text-secondary`, `--link-color`, `--code-*`…) pointent vers ces tokens. Ils servent aux feuilles des démos. N'en ajoute pas de nouveaux.

Teintes : utilise `color-mix(in srgb, var(--token) N%, transparent)` plutôt qu'un `rgba()`.

## Règles vérifiées par le test

1. Aucune couleur brute (hex, `rgb()`, `hsl()`, `white`, `black`) hors des blocs de tokens.
2. `font-family` vaut toujours `var(--font-*)` ou `inherit`.
3. `border-radius` vaut toujours `var(--radius)`, `var(--radius-round)`, `0` ou `inherit`.
4. Aucune bordure de plus de 1px.
5. Le thème sombre ne redéfinit que des tokens qui existent déjà dans le thème clair.
6. Tout `var(--x)` utilisé sans valeur de repli est défini.

7. Les attributs `style="…"` des pages, articles, layouts et includes ne contiennent ni couleur brute, ni `border-radius`, ni `font-family`.

Feuilles couvertes : `css/main.css`, `assets/css/agent-demos.css`, `codecoach-2026.css`, `rag-interactive.css`, `transformer-demo.css`, `lecture.css`.

**Hors couverture** : les styles générés en JavaScript (`assets/js/*`) ne sont pas vérifiés. Ils doivent eux aussi utiliser `var(--…)` ; par exemple, la heatmap d'attention utilise `color-mix(… var(--accent) …)`.

## Modifier le système

- **Changer de marque** : modifie `--accent`, `--on-accent`, `--accent-bg` et `--link-decoration-color` dans les deux blocs. Par exemple, l'ancien indigo vaut `#4B47D6` en clair et `#8E8BFF` en sombre.
- **Nouvelle couleur** : ajoute un token avec un nom qui décrit son rôle (pas `--green`). Déclare-le dans le bloc clair, et dans le bloc sombre s'il doit changer.
- **Nouveau composant** : n'utilise que les tokens. Pour un conteneur de démo, reprends le modèle des cellules Pyodide : une bordure 1px `--accent`, un fond transparent, des boutons mono en capitales et un CTA plein en `--accent`.
- Monaco (`assets/js/monaco-readonly.js`) lit `--panel`, `--ink`, `--faint`, `--soft`, `--accent`, `--accent-bg`, `--code-line` et `--c` au chargement, puis à chaque changement de thème.

## Organisation de `css/main.css`

1. Tokens : clair, puis sombre.
2. Base et composants : layout, nav, articles, sommaire, index, terminal, cellules Pyodide, footer, responsive.
3. Couche éditoriale : elle affine la nav, le hero, le manifeste, les lignes d'index et le CTA.
4. Sommaire repliable.

Hors périmètre : `presentations/`. `assets/css/style.scss` est un ancien thème que plus rien ne charge.
