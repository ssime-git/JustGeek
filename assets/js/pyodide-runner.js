(function () {
  const PYODIDE_VERSION = '0.24.1';
  const INDEX_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = src;
      script.onload = resolve;
      script.onerror = () => reject(new Error('Failed to load Pyodide runtime.'));
      document.head.appendChild(script);
    });
  }

  // Shared Pyodide boot (used by the cells below and by transformer-demo.js).
  // Monaco installs a global AMD `define`. Pyodide's UMD bundles (pyodide.js and
  // its error-stack-parser → "stackframe") would register through it and fetch
  // stackframe.js from this site, so `define` is parked from the moment
  // pyodide.js is injected until loadPyodide() resolves. We first wait for
  // Monaco to finish loading so its own modules never see `define` missing.
  let runtimePromise = null;
  window.jgLoadPyodide = function jgLoadPyodide() {
    if (!runtimePromise) {
      runtimePromise = (async () => {
        await Promise.resolve(window.jgMonacoReady).catch(() => {});
        const amdDefine = globalThis.define;
        globalThis.define = undefined;
        try {
          if (typeof globalThis.loadPyodide !== 'function') {
            await loadScript(`${INDEX_URL}pyodide.js`);
          }
          return await globalThis.loadPyodide({ indexURL: INDEX_URL });
        } finally {
          globalThis.define = amdDefine;
        }
      })();
      runtimePromise.catch(() => { runtimePromise = null; });
    }
    return runtimePromise;
  };

  const cells = document.querySelectorAll('.pyodide-cell');
  if (!cells.length) {
    return;
  }

  let pyodidePromise = null;

  function ensurePyodideLoaded() {
    if (!pyodidePromise) {
      pyodidePromise = window.jgLoadPyodide().then(async (pyodide) => {
        // Load NumPy and matplotlib automatically
        await pyodide.loadPackage(['numpy', 'matplotlib']);
        return pyodide;
      });
      pyodidePromise.catch(() => { pyodidePromise = null; });
    }
    return pyodidePromise;
  }

  function setStatus(statusEl, message, type = 'info') {
    if (!statusEl) return;
    statusEl.textContent = message;
    statusEl.dataset.statusType = type;
  }

  function clearOutput(outputEl) {
    if (outputEl) {
      outputEl.textContent = '';
    }
  }

  function appendOutput(outputEl, text, isError = false) {
    if (!outputEl || !text) {
      return;
    }
    const span = document.createElement('span');
    span.className = isError ? 'pyodide-output-line error' : 'pyodide-output-line';
    span.textContent = text;
    outputEl.appendChild(span);
  }

  function appendImage(outputEl, base64Data) {
    if (!outputEl || !base64Data) {
      return;
    }
    const img = document.createElement('img');
    img.src = `data:image/png;base64,${base64Data}`;
    img.style.maxWidth = '100%';
    img.style.height = 'auto';
    img.style.display = 'block';
    img.style.margin = '10px 0';
    outputEl.appendChild(img);
  }

  // Terminal chrome: a title bar above the output, prompt + exit code lines inside it.
  function setupTerminal(cell, outputEl, statusEl, fileName) {
    if (outputEl.closest('.pyodide-term')) return;
    const term = document.createElement('div');
    term.className = 'pyodide-term';
    const bar = document.createElement('div');
    bar.className = 'pyodide-term-bar';
    const title = document.createElement('span');
    title.className = 'pyodide-term-title';
    title.textContent = `zsh — python3 ${fileName}`;
    bar.appendChild(title);
    if (statusEl) bar.appendChild(statusEl);
    outputEl.before(term);
    term.appendChild(bar);
    term.appendChild(outputEl);
  }

  function appendPrompt(outputEl, command) {
    const line = document.createElement('span');
    line.className = 'pyodide-output-line pyodide-prompt';
    const sign = document.createElement('span');
    sign.className = 'pyodide-prompt-sign';
    sign.textContent = '$ ';
    line.appendChild(sign);
    if (command) {
      line.appendChild(document.createTextNode(command));
    } else {
      const cursor = document.createElement('span');
      cursor.className = 'pyodide-cursor';
      cursor.setAttribute('aria-hidden', 'true');
      line.appendChild(cursor);
    }
    outputEl.appendChild(line);
  }

  function appendExit(outputEl, code) {
    const line = document.createElement('span');
    line.className = `pyodide-output-line pyodide-exit${code ? ' error' : ''}`;
    line.textContent = `[process exited with code ${code}]`;
    outputEl.appendChild(line);
    appendPrompt(outputEl);
    outputEl.scrollTop = outputEl.scrollHeight;
  }

  cells.forEach((cell, index) => {
    const textarea = cell.querySelector('textarea.pyodide-code');
    const runButton = cell.querySelector('[data-pyodide-action="run"]');
    const clearButton = cell.querySelector('[data-pyodide-action="clear"]');
    const resetButton = cell.querySelector('[data-pyodide-action="reset"]');
    const outputEl = cell.querySelector('.pyodide-output');
    const statusEl = cell.querySelector('.pyodide-status');

    if (!textarea || !runButton || !outputEl) {
      return;
    }

    const fileName = `${(cell.id || `cell-${index + 1}`).replace(/-/g, '_')}.py`;
    setupTerminal(cell, outputEl, statusEl, fileName);

    runButton.addEventListener('click', async () => {
      setStatus(statusEl, 'chargement de python…', 'info');
      runButton.disabled = true;
      if (clearButton) clearButton.disabled = true;
      if (resetButton) resetButton.disabled = true;
      try {
        const pyodide = await ensurePyodideLoaded();
        setStatus(statusEl, 'exécution…', 'info');

        clearOutput(outputEl);
        appendPrompt(outputEl, `python3 ${fileName}`);
        const code = textarea.value;
        pyodide.globals.set('code_to_run', code);

        const result = await pyodide.runPythonAsync(`
import sys, io, traceback
import numpy as np
import matplotlib
matplotlib.use('agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import builtins
import base64

_stdout, _stderr = sys.stdout, sys.stderr
stdout = io.StringIO()
stderr = io.StringIO()
sys.stdout = stdout
sys.stderr = stderr
success = True
plot_images = []

# Create execution namespace with builtins and loaded modules
exec_globals = {
    '__builtins__': builtins,
    'np': np,
    'numpy': np,
    'plt': plt,
    'matplotlib': matplotlib
}

try:
    exec(code_to_run, exec_globals)

    # Capture any matplotlib figures
    figs = [plt.figure(num) for num in plt.get_fignums()]
    for fig in figs:
        buf = io.BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
        buf.seek(0)
        img_str = base64.b64encode(buf.read()).decode('utf-8')
        plot_images.append(img_str)
        buf.close()
    plt.close('all')  # Close all figures

except Exception:
    success = False
    traceback.print_exc(file=stderr)
finally:
    sys.stdout = _stdout
    sys.stderr = _stderr
stdout.getvalue(), stderr.getvalue(), success, plot_images
        `);

        const [stdoutText, stderrText, success, plotImages] = result.toJs({ create_proxies: false });

        if (stdoutText) {
          appendOutput(outputEl, stdoutText, false);
        }
        if (stderrText) {
          appendOutput(outputEl, stderrText, true);
        }

        // Display matplotlib plots
        if (plotImages && plotImages.length > 0) {
          plotImages.forEach(imgData => {
            appendImage(outputEl, imgData);
          });
        }

        if (!stdoutText && !stderrText && (!plotImages || plotImages.length === 0)) {
          appendOutput(outputEl, '(no output)', false);
        }
        appendExit(outputEl, success ? 0 : 1);
        setStatus(statusEl, success ? 'terminé' : 'terminé avec erreurs', success ? 'success' : 'error');
      } catch (error) {
        console.error('Pyodide execution failed', error); // eslint-disable-line no-console
        clearOutput(outputEl);
        appendPrompt(outputEl, `python3 ${fileName}`);
        appendOutput(outputEl, String(error), true);
        appendExit(outputEl, 1);
        setStatus(statusEl, 'échec', 'error');
      } finally {
        runButton.disabled = false;
        if (clearButton) clearButton.disabled = false;
        if (resetButton) resetButton.disabled = false;
      }
    });

    if (resetButton) {
      resetButton.addEventListener('click', () => {
        textarea.value = textarea.defaultValue;
        textarea.dispatchEvent(new Event('input')); // Monaco follows, see monaco-readonly.js
        clearOutput(outputEl);
        setStatus(statusEl, 'script d’origine rétabli', 'info');
      });
    }

    if (clearButton) {
      clearButton.addEventListener('click', () => {
        clearOutput(outputEl);
        setStatus(statusEl, 'sortie effacée', 'info');
      });
    }
  });
})();
