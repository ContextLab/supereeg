"""The committed notebooks of the gallery examples (opened by the Colab badges) match the examples."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('make_example_notebooks', ROOT / 'docs' / 'make_example_notebooks.py')
make_example_notebooks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_example_notebooks)


def test_every_example_has_an_up_to_date_notebook():
    stale = []
    for path in make_example_notebooks.examples():
        committed = make_example_notebooks.NOTEBOOKS / f'{path.stem}.ipynb'
        if not committed.exists() or committed.read_text() != make_example_notebooks.notebook(path):
            stale.append(path.name)
    assert not stale, f'run python docs/make_example_notebooks.py: out of date for {stale}'


def test_no_notebook_without_an_example():
    examples = {p.stem for p in make_example_notebooks.examples()}
    orphans = [p.name for p in make_example_notebooks.NOTEBOOKS.glob('*.ipynb') if p.stem not in examples]
    assert not orphans


def test_notebook_holds_the_example_code_badge_and_install_cell():
    path = make_example_notebooks.EXAMPLES / 'plot_make_gif.py'
    nb = json.loads(make_example_notebooks.notebook(path))
    sources = [''.join(c['source']) for c in nb['cells']]
    kinds = [c['cell_type'] for c in nb['cells']]
    assert make_example_notebooks.colab_url('plot_make_gif') in sources[0]
    assert sources[1].startswith('# Make gif\n')
    assert "if 'google.colab' in sys.modules:" in sources[2]
    # the '# %%' text blocks become markdown cells between the code cells
    assert kinds == ['markdown', 'markdown', 'code', 'code', 'markdown', 'code', 'markdown', 'code']
    assert sources[4] == 'Next we make the gifs and read the frames of one of them back in.'
    # all of the example's code is in the code cells
    code = '\n'.join(s for s, k in zip(sources[3:], kinds[3:]) if k == 'code')
    for line in path.read_text().split('"""', 2)[2].splitlines():
        if line.strip() and not line.startswith('#'):
            assert line in code
    assert len({c['id'] for c in nb['cells']}) == len(nb['cells'])


def test_rst_is_converted_to_markdown():
    md = make_example_notebooks.rst_to_markdown(
        '=====\nTitle\n=====\n\nSee ``x`` and `htfa <https://github.com/ContextLab/htfa>`_.\n\n'
        '.. image:: ../_static/gpu_backend.png\n   :alt: a figure\n'
    )
    assert md.splitlines() == [
        '# Title',
        '',
        'See `x` and [htfa](https://github.com/ContextLab/htfa).',
        '',
        '![a figure](https://raw.githubusercontent.com/ContextLab/supereeg/master/docs/_static/gpu_backend.png)',
    ]
