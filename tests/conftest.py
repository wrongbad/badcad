import pytest

import badcad


@pytest.fixture
def opencascade():
    pytest.importorskip('OCP')
    previous = badcad.engine('opencascade')
    yield
    badcad.engine(previous)


@pytest.fixture(params=['manifold', 'opencascade'])
def engine(request):
    if request.param == 'opencascade':
        pytest.importorskip('OCP')
    previous = badcad.engine(request.param)
    yield request.param
    badcad.engine(previous)
