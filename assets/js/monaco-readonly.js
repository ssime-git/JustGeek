(() => {
  'use strict';

  const MONACO_VERSION = '0.52.0';
  const MONACO_BASE_URL = `https://cdn.jsdelivr.net/npm/monaco-editor@${MONACO_VERSION}/min`;
  const languageAliases = {
    bash: 'shell',
    csharp: 'csharp',
    css: 'css',
    go: 'go',
    html: 'html',
    java: 'java',
    javascript: 'javascript',
    js: 'javascript',
    json: 'json',
    markdown: 'markdown',
    php: 'php',
    plaintext: 'plaintext',
    python: 'python',
    py: 'python',
    ruby: 'ruby',
    rust: 'rust',
    scss: 'scss',
    shell: 'shell',
    sql: 'sql',
    typescript: 'typescript',
    ts: 'typescript',
    xml: 'xml',
    yaml: 'yaml',
    yml: 'yaml',
  };

  function color(name, fallback) {
    // Tokens live on <body> (light/dark palettes), not on :root.
    const value = getComputedStyle(document.body).getPropertyValue(name).trim();
    return value && value !== 'transparent' ? value : fallback;
  }

  function detectLanguage(block) {
    const classes = [
      block.className,
      block.parentElement?.className,
      block.querySelector('code')?.className,
      block.querySelector('pre')?.className,
    ].filter(Boolean).join(' ');
    const match = classes.match(/(?:language-|lang-)([a-z0-9+#-]+)/i);
    return languageAliases[match?.[1]?.toLowerCase()] || 'plaintext';
  }

  function loadMonaco() {
    if (window.monaco) return Promise.resolve(window.monaco);

    return new Promise((resolve, reject) => {
      const loader = document.createElement('script');
      loader.src = `${MONACO_BASE_URL}/vs/loader.js`;
      loader.async = true;
      loader.onload = () => {
        window.require.config({ paths: { vs: `${MONACO_BASE_URL}/vs` } });
        window.require(['vs/editor/editor.main'], () => resolve(window.monaco), reject);
      };
      loader.onerror = reject;
      document.head.append(loader);
    });
  }

  // Monaco token rules want bare hex ("D7261E").
  function hex(value) {
    return value.replace('#', '').slice(0, 6);
  }

  function defineTheme(monaco) {
    const dark = document.body.classList.contains('dark-mode');
    const background = color('--panel', dark ? '#1A1818' : '#ECE9E2');
    const foreground = color('--ink', dark ? '#e7e4da' : '#202124');

    monaco.editor.defineTheme('justgeek-readonly', {
      base: dark ? 'vs-dark' : 'vs',
      inherit: true,
      rules: [
        { token: 'comment', foreground: hex(color('--c', '#8E8A82')), fontStyle: 'italic' },
        { token: 'keyword', foreground: hex(color('--accent', '#D7261E')) },
        { token: 'string', foreground: hex(color('--soft', '#55524C')) },
        { token: 'number', foreground: hex(color('--accent', '#D7261E')) },
        { token: 'delimiter', foreground: hex(color('--faint', '#8E8A82')) },
        { token: 'identifier', foreground: hex(foreground) },
        { token: 'type', foreground: hex(foreground) },
      ],
      colors: {
        'editor.background': background,
        'editor.foreground': foreground,
        'editor.lineHighlightBackground': background,
        'editorLineNumber.foreground': color('--faint', dark ? '#767773' : '#8e8c83'),
        'editorLineNumber.activeForeground': color('--soft', foreground),
        'editorGutter.background': background,
        'editorCursor.foreground': color('--accent', '#e45f35'),
        'editor.selectionBackground': color('--accent-bg', '#e45f3530'),
        'editorIndentGuide.background1': color('--code-line', '#d8d5cc'),
        // Belt and braces: neutral bracket colours even if pair colorization kicks in.
        ...Object.fromEntries([1, 2, 3, 4, 5, 6].map((i) => [`editorBracketHighlight.foreground${i}`, foreground])),
      },
    });
  }

  function createEditor(monaco, fallback) {
    const source = fallback.querySelector('.rouge-code pre') || fallback.querySelector('pre');
    if (!source || fallback.dataset.monacoEnhanced) return;

    const host = document.createElement('div');
    const lineCount = Math.max(source.textContent.split('\n').length, 1);
    const lineHeight = 22;
    host.className = 'monaco-code-editor';
    host.style.height = `${Math.min(Math.max(lineCount * lineHeight + 24, 82), 520)}px`;
    fallback.before(host);

    const editor = monaco.editor.create(host, {
      value: source.textContent.replace(/^\n/, '').replace(/\n$/, ''),
      language: detectLanguage(fallback),
      theme: 'justgeek-readonly',
      readOnly: true,
      domReadOnly: true,
      minimap: { enabled: false },
      lineNumbers: 'on',
      lineNumbersMinChars: 3,
      glyphMargin: false,
      folding: false,
      scrollBeyondLastLine: false,
      renderLineHighlight: 'none',
      roundedSelection: false,
      overviewRulerLanes: 0,
      guides: { indentation: false },
      hideCursorInOverviewRuler: true,
      lineHeight,
      fontFamily: 'Geist Mono, IBM Plex Mono, ui-monospace, SFMono-Regular, Menlo, monospace',
      fontSize: 14,
      wordWrap: 'off',
      automaticLayout: true,
      padding: { top: 12, bottom: 12 },
      scrollbar: { verticalScrollbarSize: 10, horizontalScrollbarSize: 10 },
    });

    editor.getModel()?.updateOptions({ bracketColorizationOptions: { enabled: false, independentColorPoolPerBracketType: false } });
    fallback.hidden = true;
    fallback.dataset.monacoEnhanced = 'true';
    host.addEventListener('monaco-dispose', () => editor.dispose(), { once: true });
  }

  // Pyodide cells: swap the <textarea> for a Monaco editor, keep the textarea
  // as the source of truth that pyodide-runner.js reads on "Exécuter".
  function createCellEditor(monaco, textarea) {
    if (textarea.dataset.monacoEnhanced) return;
    const readOnly = textarea.hasAttribute('readonly');
    const value = textarea.value.replace(/^\n/, '').replace(/\n+$/, '');
    const lineHeight = 21;
    const lines = Math.max(value.split('\n').length, 3);

    const host = document.createElement('div');
    host.className = 'monaco-cell-editor';
    host.style.height = `${Math.min(lines * lineHeight + 40, 480)}px`;
    textarea.before(host);

    const editor = monaco.editor.create(host, {
      value,
      language: 'python',
      theme: 'justgeek-readonly',
      readOnly,
      domReadOnly: readOnly,
      minimap: { enabled: false },
      lineNumbers: 'on',
      lineNumbersMinChars: 3,
      glyphMargin: false,
      folding: false,
      scrollBeyondLastLine: false,
      renderLineHighlight: readOnly ? 'none' : 'line',
      overviewRulerLanes: 0,
      guides: { indentation: false },
      hideCursorInOverviewRuler: true,
      lineHeight,
      fontFamily: 'Geist Mono, ui-monospace, SFMono-Regular, Menlo, monospace',
      fontSize: 13.5,
      tabSize: 4,
      wordWrap: 'off',
      automaticLayout: true,
      padding: { top: 14, bottom: 14 },
      scrollbar: { verticalScrollbarSize: 8, horizontalScrollbarSize: 8, alwaysConsumeMouseWheel: false },
    });

    editor.getModel()?.updateOptions({ bracketColorizationOptions: { enabled: false, independentColorPoolPerBracketType: false } });
    editor.onDidChangeModelContent(() => { textarea.value = editor.getValue(); });
    // Reset button: executeEdits (not setValue) so Ctrl+Z brings the reader's code back.
    textarea.addEventListener('input', () => {
      const text = textarea.value.replace(/^\n/, '').replace(/\n+$/, '');
      if (text === editor.getValue()) return;
      editor.pushUndoStop();
      editor.executeEdits('reset', [{ range: editor.getModel().getFullModelRange(), text }]);
      editor.pushUndoStop();
    });
    textarea.hidden = true;
    textarea.dataset.monacoEnhanced = 'true';
  }

  async function enhanceCodeBlocks() {
    if (!window.matchMedia('(min-width: 768px)').matches) return;
    const fallbacks = [...document.querySelectorAll('.highlight')].filter((block) => block.querySelector('pre'));
    const cells = [...document.querySelectorAll('.pyodide-cell textarea.pyodide-code')];
    if (!fallbacks.length && !cells.length) return;

    try {
      const monaco = await loadMonaco();
      defineTheme(monaco);
      fallbacks.forEach((fallback) => createEditor(monaco, fallback));
      cells.forEach((textarea) => createCellEditor(monaco, textarea));

      // Follow the light/dark toggle.
      new MutationObserver(() => {
        defineTheme(monaco);
        monaco.editor.setTheme('justgeek-readonly');
      }).observe(document.body, { attributes: true, attributeFilter: ['class'] });
    } catch {
      // Le HTML Rouge / le textarea visibles restent le repli en cas de CDN indisponible.
    }
  }

  // Resolves once Monaco is done (or skipped); pyodide-runner.js waits on it.
  window.jgMonacoReady = enhanceCodeBlocks();
})();
