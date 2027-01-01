import inspect
import re
import runpy
from pathlib import Path

import pytest

import badcad
from badcad import docs


def test_package_intro(capsys):
    runpy.run_module('badcad', run_name='__main__')
    assert capsys.readouterr().out.strip() == inspect.getdoc(badcad)
    assert 'python -m badcad.docs --short' in badcad.__doc__


def test_api_coverage():
    names = [name for _, name, _ in docs.entries()]
    assert len(names) == len(set(names))
    public = {name for name, obj in vars(badcad).items()
              if not name.startswith('_') and (inspect.isfunction(obj) or inspect.isclass(obj))
              and obj.__module__.startswith('badcad.')}
    assert public == {name for name in names if '.' not in name}
    assert not [name for _, name, obj in docs.entries() if not obj.__doc__]


def test_full_reference():
    page = docs.reference()
    for _, name, obj in docs.entries():
        assert f'### `{name}{docs.signature(obj)}`' in page
        assert inspect.getdoc(obj) in page


def test_short(capsys):
    docs.main(['--short', 'Solid'])
    lines = capsys.readouterr().out.splitlines()
    assert 'Solid.move(x=0, y=0, z=0)' in lines
    assert 'Solid.faces' in lines
    assert all(line.startswith('Solid') for line in lines)
    assert 'dtype=np.float64' in docs.reference(short=True)


def test_topics(capsys):
    docs.main(['Solid.fillet', 'cylinder'])
    output = capsys.readouterr().out
    assert output.index('Solid.fillet(') < output.index('cylinder(')
    assert inspect.getdoc(badcad.cylinder) in output
    assert output.count('### ') == 2


def test_unknown_topic(capsys):
    with pytest.raises(SystemExit) as exc:
        docs.main(['Solid.typo'])
    assert exc.value.code == 2
    assert 'Solid.typo' in capsys.readouterr().err


def examples():
    for _, name, obj in docs.entries():
        for code in re.findall(r'^```(?:py|python)\n(.*?)^```$', inspect.getdoc(obj) or '', re.M | re.S):
            yield pytest.param(name, code, id=name)


@pytest.mark.parametrize('name, code', list(examples()))
def test_example(name, code):
    exec(compile('from badcad import *\n' + code, name, 'exec'), {})


def test_skill(tmp_path, monkeypatch):
    """The agent skill's snippets run from top to bottom, asserts included."""
    page = (Path(__file__).parents[1] / 'plugin/skills/badcad/SKILL.md').read_text(encoding='utf-8')
    monkeypatch.chdir(tmp_path)
    blocks = re.findall(r'^```py\n(.*?)^```$', page, re.M | re.S)
    assert blocks
    exec(compile('\n'.join(blocks), 'SKILL.md', 'exec'), {})
    assert {p.name for p in tmp_path.iterdir()} == {'above.png', 'under.png', 'cut.png', 'box.stl', 'box.3mf'}
