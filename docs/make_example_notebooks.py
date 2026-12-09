# Write a Jupyter notebook for each gallery example (examples/*.py -> examples/notebooks/*.ipynb).
"""
Write a Jupyter notebook for each gallery example, for the "Open in Colab" badges.

Colab can only open notebooks that are stored on GitHub, so the notebooks of the
gallery examples are generated from the example scripts and committed.  Run this
after changing an example (from the top folder of the repository):

    python docs/make_example_notebooks.py

tests/test_example_notebooks.py fails when a notebook differs from what this
script writes.  Each notebook starts with the Colab badge and the same install
cell as the tutorials, then the example: its docstring and the text blocks
after "# %%" lines become markdown cells, and the code between them code cells.
"""

import ast
import hashlib
import json
import re
import sys
from pathlib import Path

REPO = 'ContextLab/supereeg'
BRANCH = 'master'
ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / 'examples'
NOTEBOOKS = EXAMPLES / 'notebooks'

INSTALL_CELL = """\
# on Google Colab, install supereeg first (elsewhere, see the installation instructions).
# Colab's own pandas and numpy versions are kept: Colab's preinstalled packages need them.
import sys
if 'google.colab' in sys.modules:
    from importlib.metadata import version
    %pip install -q "supereeg>=0.3.0" "pandas=={version('pandas')}" "numpy=={version('numpy')}\""""


def colab_url(name):
    """The Colab address of the notebook of example ``name`` (e.g. 'plot_model')."""
    return f'https://colab.research.google.com/github/{REPO}/blob/{BRANCH}/examples/notebooks/{name}.ipynb'


def rst_to_markdown(text):
    """Convert the reStructuredText of the example docstrings to markdown."""
    lines = text.strip('\n').splitlines()
    out = []
    i = 0
    while i < len(lines):
        line = lines[i]
        # a title with an over- and underline of '='
        if re.fullmatch(r'=+', line.strip()) and i + 2 < len(lines) and re.fullmatch(r'=+', lines[i + 2].strip()):
            out.append('# ' + lines[i + 1].strip())
            i += 3
            continue
        # an image; its path is relative to docs/auto_examples, so point it to the file on GitHub
        m = re.match(r'\.\. image:: (\S+)', line)
        if m:
            path = m.group(1).replace('../', 'docs/', 1)
            alt = ''
            while i + 1 < len(lines) and lines[i + 1].startswith('   :'):
                i += 1
                opt = re.match(r'\s+:alt: (.*)', lines[i])
                if opt:
                    alt = opt.group(1)
            out.append(f'![{alt}](https://raw.githubusercontent.com/{REPO}/{BRANCH}/{path})')
            i += 1
            continue
        line = re.sub(r'`([^`<]+?) <([^>]+)>`_', r'[\1](\2)', line)  # links
        line = re.sub(r'``([^`]+)``', r'`\1`', line)  # inline code
        out.append(line)
        i += 1
    return '\n'.join(out)


def split_blocks(source):
    """Split an example into (kind, text) blocks: 'markdown' or 'code', in order."""
    docstring = ast.get_docstring(ast.parse(source), clean=False)
    body = source.split('"""', 2)[2]  # everything after the module docstring
    blocks = [('markdown', rst_to_markdown(docstring))]
    code, text, in_text = [], [], False
    for line in body.splitlines():
        if line.startswith('# sphinx_gallery_'):  # gallery settings, not part of the example
            continue
        if line.strip() == '# %%':
            blocks.append(('code', '\n'.join(code)))
            code, text, in_text = [], [], True
            continue
        if in_text:
            if line.startswith('#'):
                text.append(line[2:] if line.startswith('# ') else line[1:])
                continue
            blocks.append(('markdown', rst_to_markdown('\n'.join(text))))
            in_text = False
        code.append(line)
    blocks.append(('code', '\n'.join(code)))
    return [(kind, text.strip('\n')) for kind, text in blocks if text.strip()]


def cell(kind, text, name, index):
    """A notebook cell, with an id that is the same every time the notebook is written."""
    cell_id = hashlib.sha1(f'{name}:{index}'.encode()).hexdigest()[:8]
    lines = text.splitlines(keepends=True)
    c = {'cell_type': kind, 'id': cell_id, 'metadata': {}, 'source': lines}
    if kind == 'code':
        c.update(execution_count=None, outputs=[])
    return c


def notebook(path):
    """The notebook of the example at ``path``, as a JSON string."""
    name = path.stem
    blocks = split_blocks(path.read_text())
    badge = f'[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({colab_url(name)})'
    blocks = [('markdown', badge), blocks[0], ('code', INSTALL_CELL)] + blocks[1:]
    nb = {
        'cells': [cell(kind, text, name, i) for i, (kind, text) in enumerate(blocks)],
        'metadata': {
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python'},
        },
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    return json.dumps(nb, indent=1, ensure_ascii=False) + '\n'


def examples():
    return sorted(EXAMPLES.glob('*.py'))


def main():
    NOTEBOOKS.mkdir(exist_ok=True)
    written = {p.stem for p in examples()}
    for path in examples():
        (NOTEBOOKS / f'{path.stem}.ipynb').write_text(notebook(path))
    # notebooks of examples that no longer exist
    for old in NOTEBOOKS.glob('*.ipynb'):
        if old.stem not in written:
            old.unlink()
    print(f'wrote {len(written)} notebooks to {NOTEBOOKS.relative_to(ROOT)}')


if __name__ == '__main__':
    sys.exit(main())
